"""Serves the page and streams the simulation to it, on this computer only.

    python -m bipedal_rl.simulator [--port 8000]

GET /               the page
GET /api/setup      the robot's shapes, the controllers and their checkpoints
GET /api/history    evaluations recorded while the policies were trained
GET /ws             WebSocket: frames out (50 per second), the user's actions in
"""
import asyncio
import csv
import json
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from aiohttp import WSMsgType, web

from .. import runs
from ..envs.config import CONFIG_DIR
from ..evaluation.evaluate import policy_controller, zero_controller
from ..evaluation.mirror import mirrored_controller
from .simulation import Controller, GetUp, Simulation

WEB = Path(__file__).parent / "web"
MIN_STEPS = 5                     # per 10 s, as for promotion in configs/env.yaml
RATES = (0.1, 0.25, 0.5, 1.0)     # simulated seconds per real second


def _standing_robot(robot: dict) -> dict:
    """The robot without its joint ranges, the only thing the flexible variant changes."""
    joints = {name: {k: v for k, v in j.items() if k != "range"} for name, j in robot["joints"].items()}
    return robot | {"variant": robot["variant"] | {"flexible": False}, "joints": joints}


def load_get_up(s: dict, config: dict, runs_dir=runs.RUNS_DIR):
    """(GetUp, configuration with its flexible robot, description for the page)."""
    from stable_baselines3 import PPO

    run = runs.load_run(runs_dir / s["run"])
    if _standing_robot(run["robot"]) != _standing_robot(config["robot"]):
        raise ValueError(f"{s['run']} was trained on a different robot")
    if run["env"]["observation"] | {"target": True} != config["env"]["observation"] | {"target": True}:
        raise ValueError(f"{s['run']} was trained with a different observation")
    path = runs.find_checkpoint(runs_dir / s["run"], s["checkpoint"])
    get_up = GetUp(policy_controller(PPO.load(path, device="cpu")), runs.make_env(run)._action_scale)
    return get_up, config | {"robot": run["robot"]}, {"file": f"{s['run']}/{path.name}", "hash": runs.file_hash(path)}


def load_policies(settings: dict, runs_dir=runs.RUNS_DIR):
    """(run configuration, controllers, description for the page)."""
    from stable_baselines3 import PPO

    controllers, about, config = {}, [], None
    for name, s in settings.items():
        entry, inputs = {"id": name, "label": s["label"], "note": s["note"], "told_speed": s.get("told_speed", False),
                 "steers": s.get("steers", False), "mirror": s.get("mirror", False),
                 "gets_up": s.get("gets_up", False)}, None
        if "run" in s:
            folder = runs_dir / s["run"]
            run = runs.load_run(folder)
            if config is None or run["env"]["observation"]["target"]:
                config = run                # the one with every input that any policy needs
            # One simulated robot serves all policies, so all must have learned on it.
            for key in ("observation", "action_scale", "contact_threshold"):
                # A policy without the target input ignores the last two numbers.
                mine, common = ({k: v for k, v in c["env"][key].items() if k != "target"}
                                if key == "observation" else c["env"][key] for c in (run, config))
                if mine != common:
                    raise ValueError(f"{s['run']} was trained with a different {key}")
            if run["robot"] != config["robot"]:
                raise ValueError(f"{s['run']} was trained on a different robot")
            path = runs.find_checkpoint(folder, s["checkpoint"])
            model = PPO.load(path, device="cpu")
            act = policy_controller(model)       # no exploration noise
            inputs = model.observation_space.shape[0]
            if s.get("mirror"):
                act = mirrored_controller(act)
            entry |= {"file": f"{s['run']}/{path.name}", "hash": runs.file_hash(path),
                      "steps": model.num_timesteps}
        else:
            act = zero_controller
        controllers[name] = Controller(act, entry["told_speed"], entry["steers"], inputs, entry["gets_up"])
        about.append(entry)
    if config is None:
        raise ValueError("at least one controller must be a trained run")
    return config, controllers, about


def load_history(settings: dict, runs_dir=runs.RUNS_DIR) -> dict:
    """Per policy: its metric at every noise-free evaluation of its training runs."""
    result = {}
    for name, s in settings.items():
        if "history" not in s:
            continue
        curves = []
        for run in s["history"]:
            with (runs_dir / run / "evaluations.csv").open(newline="") as f:
                rows = [r for r in csv.DictReader(f) if r.get(s["metric"])]
            for r in rows:
                # A share of almost no steps means nothing: one lucky step is "100%".
                if s["metric"] == "alternation" and float(r["steps_per_10s"]) < MIN_STEPS:
                    r["alternation"] = 0
            curves.append({"run": run, "steps": [int(r["steps"]) for r in rows],
                           "values": [float(r[s["metric"]]) for r in rows]})
        result[name] = {"metric": s["metric"], "runs": curves}
    return result


class Server:
    def __init__(self, simulation: Simulation, setup: dict, history: dict):
        self.sim = simulation
        self.setup = setup
        self.history = history
        self.rate = 1.0
        self.paused = False
        self.clients: set[asyncio.Queue] = set()
        self._wake = asyncio.Event()

    def app(self) -> web.Application:
        app = web.Application(middlewares=[_no_cache])
        app.router.add_get("/", self._page)
        app.router.add_get("/api/setup", self._get_setup)
        app.router.add_get("/api/history", self._get_history)
        app.router.add_get("/ws", self._socket)
        app.router.add_static("/", WEB)
        app.cleanup_ctx.append(self._run_simulation)
        return app

    async def _page(self, request):
        return web.FileResponse(WEB / "index.html")

    async def _get_setup(self, request):
        return web.json_response(self.setup)

    async def _get_history(self, request):
        return web.json_response(self.history)

    # -- simulation in real time ---------------------------------------------
    async def _run_simulation(self, app):
        task = asyncio.create_task(self._loop())
        yield
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _loop(self):
        clock = asyncio.get_running_loop().time
        due = clock()
        while True:
            if self.paused or not self.clients:     # nothing to do: use no CPU
                self._wake.clear()
                await self._wake.wait()
                due = clock()
                continue
            self.sim.step()
            self._broadcast()
            due += self.sim.dt / self.rate
            if clock() - due > 0.25:                # fell behind: do not rush to catch up
                due = clock()
            await asyncio.sleep(max(0.0, due - clock()))

    def _broadcast(self):
        text = json.dumps(self.sim.frame() | {"rate": self.rate, "paused": self.paused})
        for queue in self.clients:
            if queue.full():                        # a slow browser skips old frames
                queue.get_nowait()
            queue.put_nowait(text)

    # -- the user's actions ----------------------------------------------------
    def handle(self, message: dict):
        """Apply one message. Raises ValueError, KeyError or TypeError if it is not valid."""
        kind = message["type"]
        if kind == "policy":
            self.sim.select(message["id"])
        elif kind == "command":
            self.sim.set_command(message["speed"])
        elif kind == "push":
            self.sim.push(message["direction"], message["force"])
        elif kind == "objects":
            self.sim.set_objects(message["on"])
        elif kind == "go":
            self.sim.go_to(message["x"], message["y"])
        elif kind == "chase":
            self.sim.chase(message["on"])
        elif kind == "ball":
            self.sim.place_ball(message["x"], message["y"])
        elif kind == "reset":
            self.sim.reset()
        elif kind == "pause":
            self.paused = bool(message["on"])
        elif kind == "rate":
            if message["value"] not in RATES:
                raise ValueError(f"rate must be one of {RATES}")
            self.rate = message["value"]
        else:
            raise ValueError(f"unknown message {kind!r}")
        self._broadcast()                           # also while paused
        self._wake.set()

    async def _socket(self, request):
        # Other websites open in the same browser must not control the simulator.
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            raise web.HTTPForbidden()
        socket = web.WebSocketResponse(heartbeat=20, max_msg_size=4096)
        await socket.prepare(request)
        queue = asyncio.Queue(maxsize=5)
        self.clients.add(queue)
        sender = asyncio.create_task(self._send(socket, queue))
        self._broadcast()
        self._wake.set()
        try:
            async for message in socket:
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    self.handle(json.loads(message.data))
                except (ValueError, KeyError, TypeError) as error:
                    await socket.send_json({"error": str(error)})
        finally:
            self.clients.discard(queue)
            sender.cancel()
        return socket

    @staticmethod
    async def _send(socket, queue):
        try:
            while True:
                await socket.send_str(await queue.get())
        except ConnectionError:
            pass                                    # the page was closed


@web.middleware
async def _no_cache(request, handler):
    response = await handler(request)
    if not isinstance(response, web.WebSocketResponse):
        response.headers["Cache-Control"] = "no-cache"
    return response


def build(settings: dict | None = None, runs_dir=runs.RUNS_DIR, seed=0) -> Server:
    if settings is None:
        settings = yaml.safe_load((CONFIG_DIR / "simulator.yaml").read_text())
    config, controllers, about = load_policies(settings["policies"], runs_dir)
    get_up = about_get_up = None
    if settings.get("get_up"):
        get_up, config, about_get_up = load_get_up(settings["get_up"], config, runs_dir)
    simulation = Simulation(config, controllers, seed, settings.get("objects", ()), get_up)
    simulation.set_command(0.15)
    setup = {"model": simulation.model(), "policies": about, "get_up": about_get_up, "rates": RATES}
    return Server(simulation, setup, load_history(settings["policies"], runs_dir))
