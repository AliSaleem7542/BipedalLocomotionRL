"""M6: the page shows the real policy in the real environment, and cannot do more."""
import asyncio
import json

import numpy as np
import pytest
from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer

from bipedal_rl import runs
from bipedal_rl.envs import BipedEnv
from bipedal_rl.evaluation.evaluate import policy_controller, zero_controller
from bipedal_rl.robot import load_config
from bipedal_rl.simulator.server import WEB, Server, build
from bipedal_rl.simulator.simulation import (
    FALLEN_SECONDS, GET_UP_SECONDS, Controller, GetUp, Simulation)
from bipedal_rl.training.train import load_ppo_config, train

TINY = dict(steps_per_env=128, minibatch=128, epochs=1, eval_every=512, eval_episodes=2,
            checkpoint_every=512, hidden_layers=[16, 16])
SETTINGS = {"policies": {
    "walking": {"label": "Walking", "note": "", "run": "tiny", "checkpoint": "latest",
                "told_speed": True, "history": ["tiny"], "metric": "survival"},
    "untrained": {"label": "Untrained", "note": "", "run": "tiny", "checkpoint": "untrained"},
    "hold": {"label": "Holding still", "note": ""}}}
OBJECTS = [{"name": "football", "type": "sphere", "size": [0.035], "mass": 0.015, "pos": [0.3, 0.02]},
           {"name": "block", "type": "box", "size": [0.02, 0.02, 0.02], "mass": 0.005, "pos": [1.1, 0.0]}]


@pytest.fixture(scope="module")
def runs_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    config = runs.create_run(folder / "tiny", "first_steps", load_ppo_config(**TINY), seed=0)
    train(folder / "tiny", config, 512)
    return folder


@pytest.fixture
def server(runs_dir):
    return build(SETTINGS, runs_dir, seed=5)


def hold(config="stand", objects=()):
    env = BipedEnv(config)
    return Simulation({"env": env.cfg, "robot": env.robot.cfg},
                      {"hold": Controller(zero_controller), "walks": Controller(zero_controller, True)}, objects=objects)


def test_same_motion_as_offline_evaluation(server, runs_dir):
    """Same seed, checkpoint and command: every joint position is identical."""
    from stable_baselines3 import PPO

    folder = runs_dir / "tiny"
    config = runs.load_run(folder)
    act = policy_controller(PPO.load(runs.find_checkpoint(folder, "latest"), device="cpu"))
    env = runs.make_env(config)
    obs, _ = env.reset(seed=5, options={"command": 0.1})

    sim = server.sim
    sim.command = 0.1
    sim._start()
    for _ in range(env.max_steps):
        obs, _, fell, _, _ = env.step(act(obs[None], env.robot.num_joints)[0])
        sim.step()
        np.testing.assert_array_equal(sim.robot.data.qpos, env.robot.data.qpos)
        if fell:
            break
    assert (sim.fall is not None) == fell


def test_push_is_the_one_used_in_training():
    sim, env = hold(), BipedEnv("stand")
    env.reset(seed=0, options={"command": 0.0, "push": {"force": (2.0, 0.0), "time": 0.4}})
    for i in range(60):
        if i == 20:
            sim.env.push((2.0, 0.0))
        env.step(np.zeros(6))
        sim.step()
        np.testing.assert_array_equal(sim.robot.data.qpos, env.robot.data.qpos)
    assert sim.env._pushes == 1


def test_push_is_relative_to_where_the_robot_faces_and_ends():
    sim = hold()
    sim.robot.data.qpos[3:7] = np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)   # facing +y
    sim.robot.step(1)
    sim.push("forward", 3.0)
    sim.step()
    assert np.allclose(sim.frame()["push"], [0, 3], atol=0.1)
    for _ in range(5):
        sim.step()
    assert sim.frame()["push"] == [0, 0]


def test_a_second_push_replaces_the_first():
    sim = hold()
    sim.push("forward", 1.0)
    for _ in range(5):          # the first push would end at the next step
        sim.step()
    sim.push("left", 2.0)
    sim.step()
    assert np.allclose(sim.frame()["push"], [0, 2], atol=0.1)


def test_only_some_controllers_are_told_the_speed():
    sim = hold()
    sim.set_command(0.15)
    assert sim.env.command == 0.0
    sim.select("walks")
    assert sim.env.command == 0.15
    sim.set_command(0.05)
    assert sim.env.command == 0.05


def steering(objects=()):
    env = BipedEnv("steer")
    seen = []
    act = lambda obs, n: (seen.append(obs[0].copy()), np.zeros((1, n)))[1]
    return Simulation({"env": env.cfg, "robot": env.robot.cfg},
                      {"steer": Controller(act, True, True, 32), "old": Controller(act, True, False, 30)},
                      objects=objects), seen


def test_a_click_only_tells_the_policy_the_direction():
    sim, seen = steering()
    sim.set_command(0.1)
    sim.step()
    assert sim.env.command == 0 and seen[-1][30:].tolist() == [0, 1]    # waits for a click
    sim.go_to(0.0, 1.0)
    sim.step()
    sim.step()
    assert sim.env.command == 0.1 and seen[-1][30:] == pytest.approx([1, 0], abs=0.1)
    assert abs(sim.robot.heading) < 0.1                                 # nothing else turned it
    sim.go_to(*(sim.robot.torso_pos[:2] + [0.05, 0]))
    sim.step()
    assert sim.goal is None and sim.env.command == 0                    # arrived: stand
    sim.go_to(0.8, 0.0)                                                 # and again
    for _ in range(3):
        sim.step()
    assert sim.goal == (0.8, 0.0) and sim.env.command == 0.1
    for point in ((99, 0), (float("nan"), 0)):
        with pytest.raises(ValueError):
            sim.go_to(*point)


def test_policies_without_the_direction_input_never_get_a_target():
    sim, seen = steering()
    sim.set_command(0.1)
    sim.select("old")
    sim.step()
    assert seen[-1].shape == (30,) and sim.env.target is None and sim.env.command == 0.1
    with pytest.raises(ValueError):
        sim.go_to(0.5, 0)


def test_chasing_follows_the_ball():
    sim, _ = steering(OBJECTS)
    sim.set_command(0.1)
    sim.chase(True)
    for point in ((0.5, 0.5), (0.5, -0.5)):
        sim.place_ball(*point)
        sim.step()
        assert np.degrees(sim.env.direction_error) == pytest.approx(np.degrees(np.arctan2(*point[::-1])), abs=6)
        assert np.hypot(*sim.env.target) == pytest.approx(np.hypot(*point) + 0.3, abs=0.02)
    sim.chase(False)
    assert sim.goal is None and sim.env.command == 0


def test_changing_the_controller_keeps_the_same_start():
    sim = hold()
    start = sim.robot.data.qpos.copy()
    sim.step()
    sim.select("walks")
    np.testing.assert_array_equal(sim.robot.data.qpos, start)
    sim.reset()
    assert not np.array_equal(sim.robot.data.qpos, start)


def test_a_fall_is_counted_and_followed_by_a_new_start():
    sim = hold()
    sim.env.push((40.0, 0.0))
    for _ in range(150):
        sim.step()
        if sim.fall:
            break
    assert sim.fall and sim.falls == 1
    episode = sim.episode
    sim.push("forward", 4.0)                        # ignored while it lies there
    for _ in range(round(FALLEN_SECONDS / sim.dt) + 1):
        sim.step()
    assert sim.fall is None and sim.episode == episode + 1 and sim.falls == 1


def test_shapes_match_the_simulated_model():
    sim = hold(objects=OBJECTS)
    model = sim.model()
    assert model["bodies"][-2:] == ["football", "block"]
    assert len(model["bodies"]) == len(sim.frame()["poses"]) == 9
    robot = [s for s in model["shapes"] if s["body"] < 7]
    assert len(robot) == 8                          # torso, head and three per leg
    assert model["torque_limits"] == [0.4] * 6
    sim.set_objects(False)
    assert len(sim.frame()["poses"]) == 7 and sim.model() == model
    json.dumps(model, allow_nan=False)
    json.dumps(sim.frame(), allow_nan=False)


def test_objects_far_away_do_not_change_the_robot():
    sim, env = hold(objects=OBJECTS), BipedEnv("stand")
    env.reset(seed=0, options={"command": 0.0})
    for _ in range(100):
        sim.step()
        env.step(np.zeros(6))
    np.testing.assert_allclose(sim.robot.data.qpos[:13], env.robot.data.qpos, atol=1e-6)
    np.testing.assert_allclose(sim.env._obs, env._obs, atol=1e-5)
    assert sim.robot.total_mass == pytest.approx(env.robot.total_mass)


def test_touching_an_object_is_not_touching_the_floor():
    """Neither a fall nor a foot contact: the sensors are in the soles."""
    robot = hold(objects=OBJECTS).robot
    floor = robot.model.geom("floor").id
    for joint, foot in (("block", "left_foot"), ("football", "left_shank")):
        robot.reset(lift=0.3)
        robot.data.joint(joint).qpos[:3] = robot.data.body(foot).xpos
        robot.step(1)
        geoms = robot.data.contact.geom
        assert ((geoms != floor).all(axis=1)).any()     # it does touch the robot
        assert not robot.body_touches_floor() and not robot.foot_forces().any()


def test_the_ball_goes_where_it_is_put_but_never_into_the_robot():
    sim = hold(objects=OBJECTS)
    ball = lambda: sim.robot.data.body("football").xpos[:2]
    sim.place_ball(0.5, -0.4)
    assert np.allclose(ball(), [0.5, -0.4])
    for _ in range(50):
        sim.step()
    assert np.allclose(ball(), [0.5, -0.4], atol=0.01) and sim.fall is None
    for point in (sim.robot.torso_pos[:2], (0.01, 0.0)):
        sim.place_ball(*point)
        assert np.hypot(*(ball() - sim.robot.torso_pos[:2])) == pytest.approx(0.12)
    for point in ((50, 0), (float("nan"), 0)):
        with pytest.raises(ValueError):
            sim.place_ball(*point)
    sim.set_objects(False)
    with pytest.raises(ValueError):
        sim.place_ball(0.5, 0)


def test_setup_names_the_exact_checkpoint(server, runs_dir):
    walking, untrained, holding = server.setup["policies"]
    path = runs.find_checkpoint(runs_dir / "tiny", "latest")
    assert walking["file"] == f"tiny/{path.name}" and walking["hash"] == runs.file_hash(path)
    assert untrained["steps"] == 0 and "file" not in holding
    assert server.history["walking"]["runs"][0]["steps"][0] == 0


@pytest.mark.parametrize("message", [
    {}, {"type": "teleport"}, {"type": "policy", "id": "other"}, {"type": "command", "speed": 5},
    {"type": "command", "speed": float("nan")}, {"type": "command", "speed": "fast"},
    {"type": "push", "direction": "up", "force": 1}, {"type": "push", "direction": "left", "force": 500},
    {"type": "push", "direction": "left"}, {"type": "rate", "value": 0}, {"type": "rate", "value": 100},
    {"type": "ball", "x": 1}, {"type": "go", "x": 0.5, "y": 0.5}, {"type": "chase", "on": True}, {"type": "ball", "x": 0.5, "y": 0.5}])     # this server has no ball
def test_invalid_messages_are_refused(server, message):
    with pytest.raises((ValueError, KeyError, TypeError)):
        server.handle(message)


def test_web_server(server):
    async def scenario():
        async with TestClient(TestServer(server.app())) as client:
            await asyncio.sleep(0.1)
            assert server.sim.robot.time == 0        # nobody is watching: no work

            page = await client.get("/")
            assert page.status == 200 and "<canvas" in await page.text()
            assert len((await (await client.get("/api/setup")).json())["policies"]) == 3
            assert (await client.get("/../server.py")).status == 404

            with pytest.raises(WSServerHandshakeError):
                await client.ws_connect("/ws", headers={"Origin": "http://example.com"})

            async with client.ws_connect("/ws") as socket:
                await socket.send_json({"type": "policy", "id": "hold"})
                frames = []
                while len(frames) < 100:
                    frames.append(await socket.receive_json(timeout=2))
                clock = asyncio.get_running_loop().time
                started, first = clock(), frames[-1]["time"]
                while clock() - started < 1.5:
                    last = await socket.receive_json(timeout=2)
                pace = (last["time"] - first) / (clock() - started)
                assert 0.9 < pace < 1.1               # real time

                await socket.send_json({"type": "pause", "on": True})
                while not (last := await socket.receive_json(timeout=2))["paused"]:
                    pass
                stopped = server.sim.robot.time
                await asyncio.sleep(0.2)
                assert server.sim.robot.time == stopped

                await socket.send_str("not json")
                assert "error" in await socket.receive_json(timeout=2)

    asyncio.run(scenario())


def test_page_uses_only_local_files():
    """It must work without an internet connection."""
    for path in WEB.iterdir():
        if path.suffix in {".html", ".js", ".css"}:
            text = path.read_text().replace("http://www.w3.org/", "")
            assert "http://" not in text and "https://" not in text, path.name


# -- getting up after a fall ---------------------------------------------------
def helped(stands_up):
    """A simulation whose get-up policy is replaced by one that works at once, or never."""
    env = BipedEnv("steer", robot_config=load_config(flexible=True))
    sim = None

    def act(obs, n):
        assert obs.shape == (1, 30)
        if stands_up:
            sim.robot.reset()
        return np.zeros((1, n))

    sim = Simulation({"env": env.cfg, "robot": env.robot.cfg},
                     {"steering": Controller(zero_controller, True, steers=True, gets_up=True),
                      "hold": Controller(zero_controller)},
                     get_up=GetUp(act, np.array([1.9, 2.1, 1.6] * 2)))
    sim.set_command(0.1)
    return sim


def fall(sim):
    for i in range(300):
        if i % 5 == 0:
            sim.push("left", 4.0)                       # until it does fall
        sim.step()
        if sim.fall:
            return
    raise AssertionError("it did not fall")


def test_after_getting_up_it_goes_on_to_the_same_goal():
    sim = helped(True)
    usual, episode = sim.env._action_scale.copy(), sim.episode
    sim.go_to(3.0, 0.0)
    fall(sim)
    while not sim.getting_up:
        sim.step()
    assert sim.env.command == 0
    np.testing.assert_array_equal(sim.env._action_scale, sim.get_up.action_scale)
    while sim.getting_up:
        sim.step()
    assert (sim.falls, sim.get_ups, sim.fall, sim.episode) == (1, 1, None, episode)
    assert sim.goal == (3.0, 0.0) and sim.env.command == 0.1
    np.testing.assert_array_equal(sim.env._action_scale, usual)
    fall(sim)                                          # falls count again afterwards
    assert sim.falls == 2


def test_if_it_cannot_get_up_there_is_a_new_start():
    sim = helped(False)
    fall(sim)
    episode = sim.episode
    for _ in range(round((GET_UP_SECONDS + 2) / sim.dt)):
        sim.step()
    assert sim.episode == episode + 1 and sim.get_ups == 0 and not sim.getting_up


def test_controllers_that_did_not_learn_are_not_helped():
    sim = helped(True)
    sim.select("hold")
    fall(sim)
    for _ in range(round((FALLEN_SECONDS + 0.5) / sim.dt)):
        sim.step()
        assert not sim.getting_up
    assert sim.get_ups == 0
