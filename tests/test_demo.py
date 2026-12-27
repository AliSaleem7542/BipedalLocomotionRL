"""The side-by-side comparison is fair, and the guided demo only does what a user could."""
import json

import numpy as np
import pytest
import yaml

from bipedal_rl import runs
from bipedal_rl.envs import BipedEnv
from bipedal_rl.envs.config import CONFIG_DIR
from bipedal_rl.evaluation.evaluate import zero_controller
from bipedal_rl.simulator.comparison import Comparison
from bipedal_rl.simulator.server import Server, build, load_measured
from bipedal_rl.simulator.simulation import Controller, Simulation

OBJECTS = [{"name": "football", "type": "sphere", "size": [0.035], "mass": 0.015, "pos": [0.3, 0.02]}]
CHAPTERS = [
    {"title": "One", "note": "", "seconds": 1.0, "compare": True, "seed": 7,
     "actions": [{"at": 0, "do": {"type": "push", "direction": "left", "force": 2.0}}]},
    {"title": "Two", "note": "", "seconds": 1.0, "policy": "b", "speed": 0.1, "objects": True, "seed": 9,
     "actions": [{"at": 0.5, "say": "Hi"}, {"at": 0.2, "do": {"type": "command", "speed": 0.2}}]}]


def noisy(obs, n):                  # some controller that is not still and falls when pushed
    return np.full((len(obs), n), 0.8)


@pytest.fixture
def server():
    env = BipedEnv("steer")
    config = {"env": env.cfg, "robot": env.robot.cfg}
    controllers = {"a": Controller(zero_controller), "b": Controller(zero_controller, True), "c": Controller(noisy)}
    return Server(Simulation(config, controllers, objects=OBJECTS), {}, {},
                  Comparison(config, controllers, 0.1), CHAPTERS)


def play_round(comparison):
    while not comparison.over:
        comparison.step()


def test_all_robots_get_the_same_start_and_the_same_push(server):
    c = server.comparison
    c.push("left", 3.0)
    starts = [sim.robot.data.qpos.copy() for sim in c.sims.values()]
    for s in starts[1:]:
        np.testing.assert_array_equal(s, starts[0])
    seen = {name: [] for name in c.sims}
    while not c.over:
        c.step()
        for r in c.frame()["compare"]["robots"]:
            if any(r["push"]):
                seen[r["id"]].append((c.steps, r["push"]))
    assert seen["a"] == seen["b"] and len(seen["a"]) == 5          # 0.1 s
    assert seen["a"][0][1] == [0, 3]


def test_a_round_is_the_same_as_in_the_single_simulation(server):
    """Nobody is helped: same motion as the ordinary simulator with that push."""
    c, sim = server.comparison, server.sim
    c.push("forward", 2.0)
    sim.seed = c.seed
    sim.select("a")
    for i in range(200):
        if i == c._push_step:
            sim.env.push((2.0, 0.0))
        c.step()
        sim.step()
        np.testing.assert_array_equal(c.sims["a"].robot.data.qpos, sim.robot.data.qpos[:13])


def test_fallen_robots_stay_down_and_are_counted_once(server):
    c = server.comparison
    c.push("backward", 4.0)
    play_round(c)
    robots = {r["id"]: r for r in c.frame()["compare"]["robots"]}
    assert robots["a"]["fell"] and robots["a"]["fall"]              # holding still never survives this
    assert c.rounds == 1 and c.stayed_up["a"] == 0
    poses = c.frame()
    c.step()
    assert c.frame() == poses and c.rounds == 1                     # over: nothing moves or counts
    c.reset()
    assert not any(r["fell"] for r in c.frame()["compare"]["robots"])
    c.push("backward", 1.0)
    play_round(c)
    assert c.rounds == 2 and c.stayed_up["a"] == 1
    json.dumps(c.frame(), allow_nan=False)


def test_the_comparison_leaves_the_single_robot_alone(server):
    server.handle({"type": "policy", "id": "b"})
    server.handle({"type": "command", "speed": 0.2})
    before = server.sim.frame()
    server.handle({"type": "compare", "on": True})
    for _ in range(20):
        server.advance()
    for message in ({"type": "policy", "id": "a"}, {"type": "push", "direction": "up", "force": 1},
                    {"type": "push", "direction": "left", "force": 9}):
        with pytest.raises(ValueError):
            server.handle(message)
    server.handle({"type": "compare", "on": False})
    assert server.sim.frame() == before


def record(server):
    server.handle({"type": "demo", "on": True})
    frames = []
    while server.demo:
        server.advance()
        if server.demo:
            frames.append(server.shown.frame() | {"demo": server.demo.frame()})
    return frames


def test_the_demo_plays_its_chapters_and_repeats_exactly(server):
    server.handle({"type": "policy", "id": "c"})
    server.handle({"type": "command", "speed": 0.05})
    frames = record(server)
    assert len(frames) == 100
    assert ["compare" in f for f in frames] == [True] * 50 + [False] * 50
    second = frames[50:]
    assert second[0]["objects"] and second[0]["wanted"] == 0.1 and second[20]["wanted"] == 0.2
    assert [f["demo"]["line"] is None for f in second[24:26]] == [True, False]
    assert frames[-1]["demo"]["time"] == frames[-1]["demo"]["length"] == 2.0
    # Afterwards everything is as the user had it.
    assert (server.sim.selected, server.sim.command, server.sim.objects, server.comparing) == ("c", 0.05, True, False)
    again = record(server)
    drop = lambda f: {k: v for k, v in f.items() if k != "episode"}
    assert [drop(f) for f in again] == [drop(f) for f in frames]


def test_stray_clicks_cannot_disturb_the_demo_but_it_can_be_paused_and_stopped(server):
    server.handle({"type": "demo", "on": True})
    for message in ({"type": "reset"}, {"type": "push", "direction": "left", "force": 1}, {"type": "compare", "on": False}):
        with pytest.raises(ValueError):
            server.handle(message)
    server.handle({"type": "pause", "on": True})
    assert server.paused
    server.handle({"type": "demo", "on": False})
    assert server.demo is None and not server.comparing
    server.handle({"type": "reset"})


def test_recorded_results_are_shown_only_for_the_same_checkpoints(tmp_path):
    path = tmp_path / "r.csv"
    path.write_text("direction,force,robot,hash,rounds,stayed_up\nleft,4.0,a,111,50,7\nleft,4.0,b,old,50,9\n")
    assert load_measured([{"id": "a", "hash": "111"}, {"id": "b", "hash": "222"}], path) == {"left 4": {"a": [7, 50]}}
    assert load_measured([], tmp_path / "none.csv") == {}


SETTINGS = yaml.safe_load((CONFIG_DIR / "simulator.yaml").read_text())


@pytest.mark.skipif(not all((runs.RUNS_DIR / p["run"]).exists() for p in SETTINGS["policies"].values() if "run" in p),
                    reason="the trained runs are not in Git")
def test_the_real_demo_shows_what_its_captions_say():
    frames = record(build())
    chapters = [[f for f in frames if f["demo"]["chapter"] == i] for i in range(len(SETTINGS["demo"]))]
    hello, front, side, walking, chasing, speaking = chapters
    assert 60 <= frames[-1]["demo"]["length"] <= 90
    fell = lambda chapter: [r["fell"] for r in chapter[-1]["compare"]["robots"]]
    assert fell(front) == [True, False, False] and front[-1]["compare"]["over"]
    assert fell(side) == [True, False, True] and side[-1]["compare"]["over"]
    for chapter in (hello, walking, chasing, speaking):
        assert chapter[-1]["falls"] == 0
    assert walking[-1]["poses"][0][0] > 1.0                          # metres
    kicks = [np.hypot(*np.subtract(b["poses"][7][:2], a["poses"][7][:2])) / 0.02 for a, b in zip(chasing, chasing[1:])]
    placed = round(12 / 0.02)
    assert max(kicks[:placed - 10]) > 0.15 and max(kicks[placed + 50:]) > 0.15   # before and after it was moved
    assert any(any(f["push"]) for f in speaking)
