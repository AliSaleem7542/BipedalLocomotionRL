"""The match is fair, keeps its own rules, and its robots are the trained robots."""
import json
import math

import mujoco
import numpy as np
import pytest

from bipedal_rl.envs import BipedEnv
from bipedal_rl.evaluation.evaluate import zero_controller
from bipedal_rl.robot import Biped, load_config
from bipedal_rl.robot.shared import two_robots
from bipedal_rl.simulator.comparison import Comparison
from bipedal_rl.simulator.match import BALL_SECONDS, CLEAR, FALLEN_SECONDS, PASS, WAIT_SECONDS, Match, around
from bipedal_rl.simulator.server import Server
from bipedal_rl.simulator.simulation import Controller, Simulation

BALL = {"name": "football", "type": "sphere", "size": [0.035], "mass": 0.015, "pos": [0.3, 0.0]}
LEVELS = {"slower": 0.10, "equal": 0.15}
CHAPTERS = [{"title": "", "note": "", "seconds": 0.2, "policy": "a", "seed": 1, "actions": []}]


def make_config():
    env = BipedEnv("steer")
    return {"env": env.cfg, "robot": env.robot.cfg}


@pytest.fixture
def match():
    return Match(make_config(), Controller(zero_controller, True, True), BALL, LEVELS, points=2)


def away(match):
    return [np.hypot(*(match.ball - p.position)) for p in match.players]


def drop_ball_on(match, player):
    foot = next(iter(player.robot._feet))
    match._put_ball(match.data.geom_xpos[foot, :2] + [0.055, 0])


# -- two robots in one world ------------------------------------------------
def test_a_robot_moves_as_it_does_alone_and_as_its_twin():
    first, second = two_robots(load_config(), [BALL])
    alone = Biped(load_config(), [BALL])
    start = dict(roll=0.02, pitch=0.05, velocity=(0.05, 0.02))
    first.reset(**start)
    second.home = (0.0, 2.0, 0.0)
    second.reset(**start)
    alone.reset(**start)
    for i in range(50):
        targets = alone.nominal + 0.2 * math.sin(i / 5)
        for robot in (first, second, alone):
            robot.set_targets(targets)
        first.step()                            # moves both
        alone.step()
    for robot in (first, second):
        np.testing.assert_allclose(robot.joint_pos, alone.joint_pos, atol=1e-6)
        np.testing.assert_allclose(robot.foot_forces(), alone.foot_forces(), atol=1e-3)
    np.testing.assert_allclose(second.torso_pos - first.torso_pos, [0, 2, 0], atol=1e-6)


def test_a_new_start_leaves_the_rest_of_the_world_alone():
    first, second = two_robots(load_config(), [BALL])
    second.home = (0.5, 0.5, 2.0)
    second.reset()
    for _ in range(20):
        first.step()
    before = first.data.qpos.copy(), first.data.qvel.copy(), first.data.time
    first.home = (-1.0, 0.0, 1.0)
    first.reset()
    np.testing.assert_array_equal(first.data.qpos[13:], before[0][13:])     # the ball and the second robot
    np.testing.assert_array_equal(first.data.qvel[12:], before[1][12:])
    assert first.data.time == before[2]
    assert first.heading == pytest.approx(1.0) and first.torso_pos[0] == pytest.approx(-1.0, abs=1e-6)


def test_the_robots_can_bump_into_each_other():
    first, second = two_robots(load_config(), [BALL])
    second.home = (0.0, 0.12, 0.0)
    second.reset()
    first.set_push((0, 4, 0))
    met = False
    for _ in range(50):
        first.step()
        bodies = first.model.body_rootid[first.model.geom_bodyid[first.data.contact.geom]]
        met |= any({first._torso, second._torso} == set(pair) for pair in bodies.tolist())
    assert met and second.tilt > 0.05


# -- the rules ----------------------------------------------------------------
def test_every_ball_is_equally_far_from_both(match):
    for seed in range(20):
        match.reset()
        a, b = away(match)
        assert a == pytest.approx(b, abs=1e-3) and 0.55 < a < 1.05


def test_the_first_touch_scores_and_the_match_ends(match):
    for score in (1, 2):
        drop_ball_on(match, match.rival)
        for _ in range(50):
            match.step()
            if match.rival.score == score:
                break
        assert [match.you.score, match.rival.score] == [0, score]
    assert match.over
    drop_ball_on(match, match.you)
    for _ in range(50):
        match.step()
    assert match.you.score == 0                                     # it was over
    match.reset()
    assert not match.over and match.rival.score == 0
    json.dumps(match.frame(), allow_nan=False)


def test_a_kicked_ball_rolls_on_and_stops(match):
    match._put_ball([3.0, 3.0])
    match._ball.qvel[0], match._ball.qvel[4] = 0.6, 0.6 / 0.035
    places = [match.ball]
    for _ in range(500):
        match.step()
        places.append(match.ball)
    steps = np.hypot(*np.diff(places, axis=0).T)
    assert steps.max() < 0.02                                        # it never jumps
    assert 0.3 < places[-1][0] - 3.0 < 2.5 and steps[-1] < 1e-3


def test_one_kick_is_one_point_and_the_kicker_waits(match):
    match.points = 9
    match.chase(True)
    match._put_ball([2.0, 0.0])
    where = match.ball
    match._touched_by([match.you])
    assert match.you.score == 1 and match.waiting is match.you
    np.testing.assert_array_equal(match.ball, where)                 # the rule does not move the ball
    match._touched_by([match.you])                                   # still the same kick
    assert match.you.score == 1
    match._put_ball(match.you.position + [0.3, 0.0])
    match.waiting = match.you
    match.step()
    assert match.waiting is match.you and match.you.env.command == 0 and match.rival.env.command > 0
    match._put_ball(match.rival.position + [0.2, 0.0])
    match.waiting = match.you
    match.step()
    assert match.waiting is None                                     # the other one is nearer now
    match.step()
    assert match.you.env.command > 0


def test_the_wait_ends_even_if_the_other_robot_never_comes(match):
    match._put_ball(match.rival.position + [0.3, 0.0])
    match.waiting = match.rival
    match.ball_seconds = WAIT_SECONDS
    match.step()
    assert match.waiting is None


def test_touching_at_the_same_moment_gives_nobody_a_point(match):
    match._touched_by([match.you, match.rival])
    assert match.you.score == match.rival.score == 0


def test_the_way_leads_around_a_robot_that_stands_in_it():
    here, ball, goal = np.zeros(2), np.array([1.0, 0.0]), (1.3, 0.0)
    assert around(goal, here, ball, np.array([0.5, 0.05])) == pytest.approx((0.5, 0.05 - PASS))
    assert around(goal, here, ball, np.array([0.5, -0.05])) == pytest.approx((0.5, -0.05 + PASS))
    for elsewhere in ([0.5, 0.4], [-0.5, 0.0], [1.2, 0.0]):
        assert around(goal, here, ball, np.array(elsewhere)) == goal


def test_the_sides_are_drawn_by_lot(match):
    left = 0
    for _ in range(40):
        match.reset()
        left += match.you.position[1] > match.rival.position[1]
    assert 8 < left < 32


def test_a_fallen_robot_cannot_score_and_gets_a_new_start_nearby(match):
    match.you.robot.set_push((-6, 0, 0))
    while not match.you.fall:
        match.step()
    match.you.robot.set_push((0, 0, 0))
    match._put_ball(match.you.position)
    where = match.you.position
    for _ in range(round(FALLEN_SECONDS / match.dt) - 5):
        match.step()
    assert match.you.fall and match.you.score == 0 and match.you.falls == 1
    with pytest.raises(ValueError):
        match.go_to(0.5, 0.0)
    for _ in range(10):
        match.step()
    assert not match.you.fall and match.you.robot.tilt < 0.2
    assert min(away(match)[0], np.hypot(*(match.you.position - match.rival.position))) > CLEAR - 0.05
    assert np.hypot(*(match.you.position - where)) < 1.5
    assert match.rival.falls == 0


def test_a_ball_nobody_gets_is_moved(match):
    before = match.ball
    match.ball_seconds = BALL_SECONDS
    match.step()
    assert np.hypot(*(match.ball - before)) > 0.01 and match.ball_seconds == 0
    assert match.you.score == match.rival.score == 0


def test_you_choose_the_goal_and_the_other_robot_always_wants_the_ball(match):
    match.set_level("equal")
    direction, position = match.ball - match.rival.position, match.rival.position
    match.step()
    assert match.you.env.command == 0 and match.you.env.target is None       # it waits for you
    assert match.rival.env.command == 0.15
    aim = match.rival.env.target - position
    assert np.cross([*direction, 0], [*aim, 0])[2] == pytest.approx(0, abs=1e-6) and direction @ aim > 0
    match.go_to(1.0, -1.0)
    match.step()
    np.testing.assert_array_equal(match.you.env.target, [1.0, -1.0])
    match.go_to(*(match.ball + 0.05))
    assert match.you.goal == "ball"
    match._new_ball()
    assert match.you.goal is None                                    # not a free ride to the next ball
    match.chase(True)
    match.step()
    assert match.you.env.command == 0.15
    for bad in ((math.nan, 0), (50, 0)):
        with pytest.raises(ValueError):
            match.go_to(*bad)
    with pytest.raises(ValueError):
        match.set_level("superhuman")


def test_both_robots_get_their_actions_from_the_same_network(match):
    seen = []

    def act(obs, n):
        seen.append(obs.copy())
        return zero_controller(obs, n)
    match.act = act
    match.step()
    assert seen[0].shape == (2, 32)                                  # as in training, nothing about the opponent


# -- the server -----------------------------------------------------------------
def test_the_match_is_separate_from_the_other_views(match):
    config = make_config()
    controllers = {"a": Controller(zero_controller, True, True)}
    server = Server(Simulation(config, controllers, objects=[BALL]), {}, {},
                    Comparison(config, controllers, 0.1), CHAPTERS, match)
    before = server.sim.frame()
    server.handle({"type": "match", "on": True})
    assert server.shown is match
    server.handle({"type": "level", "name": "equal"})
    server.handle({"type": "chase", "on": True})
    for _ in range(10):
        server.advance()
    assert "match" in server.shown.frame()
    for message in ({"type": "push", "direction": "left", "force": 1.0}, {"type": "policy", "id": "a"}):
        with pytest.raises(ValueError):
            server.handle(message)                                   # no pushing the opponent
    server.handle({"type": "demo", "on": True})
    assert server.shown is server.sim
    server.handle({"type": "demo", "on": False})
    assert server.shown is match                                     # back to where the user was
    server.handle({"type": "compare", "on": True})
    assert server.shown is server.comparison
    server.handle({"type": "match", "on": True})
    server.handle({"type": "match", "on": False})
    assert server.shown is server.sim
    after = server.sim.frame()
    assert {**after, "episode": 0} == {**before, "episode": 0}
