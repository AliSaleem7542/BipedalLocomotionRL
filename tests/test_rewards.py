"""Each reward term responds to what it is named after, with the right sign."""
from dataclasses import replace

import numpy as np
import pytest

from bipedal_rl.envs.config import load_stage, merge, stage_names
from bipedal_rl.envs.rewards import StepState, reward_terms, weighted_reward

WALK = load_stage("walk")["reward"]


def state(**changes):
    """Ideal standing at zero command, changed as requested."""
    ideal = StepState(
        command=0.0, velocity=np.zeros(2), angular_velocity=np.zeros(3), heading_drift=0.0,
        gravity_dir=np.array([0, 0, -1.0]), height_error=0.0, capture_offset=0.0,
        foot_contact=np.array([True, True]), foot_speed=np.zeros(2), support_time=1.0, alternating=False,
        mean_power=0.0, mean_square_torque=0.0, action=np.zeros(6),
        previous_action=np.zeros(6), joint_limit_excess=0.0, fallen=False)
    return replace(ideal, **changes)


def terms(**changes):
    return reward_terms(state(**changes), WALK["tolerance"])


def total(weights=WALK["weights"], **changes):
    return sum(weighted_reward(terms(**changes), weights, 0.02).values())


def test_ideal_standing_values():
    t = terms()
    ones = {"alive", "upright", "height", "forward_velocity", "capture_point",
            "rise", "raise_body", "standing"}
    assert {k for k, v in t.items() if v == 1.0} == ones
    assert all(v == 0.0 for k, v in t.items() if k not in ones)


@pytest.mark.parametrize("changes, name, value", [
    ({"gravity_dir": np.array([0.2236, 0, -0.9747])}, "upright", np.exp(-1)),
    ({"height_error": -0.02}, "height", np.exp(-1)),
    ({"capture_offset": 0.06}, "capture_point", np.exp(-1)),
    ({"capture_offset": 0.0, "command": 0.1}, "capture_point", 0.0),   # not while walking
    ({"command": 0.2, "velocity": np.array([0.1, 0])}, "forward_velocity", np.exp(-1)),
    ({"command": 0.2, "velocity": np.array([0.3, 0])}, "forward_velocity", np.exp(-1)),
    ({"command": 0.1, "velocity": np.array([0.0, 0])}, "progress", 0.0),   # standing
    ({"command": 0.1, "velocity": np.array([0.05, 0])}, "progress", 0.5),
    ({"command": 0.1, "velocity": np.array([0.5, 0])}, "progress", 1.0),   # no bonus for rushing
    ({"command": 0.1, "velocity": np.array([-0.5, 0])}, "progress", -1.0),
    ({"command": 0.0, "velocity": np.array([0.5, 0])}, "progress", 0.0),
    ({"command": 0.1, "velocity": np.array([0.0, 0])}, "speed_match", 0.0),
    ({"command": 0.1, "velocity": np.array([0.1, 0])}, "speed_match", 1.0),
    ({"command": 0.1, "velocity": np.array([0.05, 0])}, "speed_match", 0.5),
    ({"command": 0.1, "velocity": np.array([0.15, 0])}, "speed_match", 0.5),   # same as too slow
    ({"command": 0.1, "velocity": np.array([0.9, 0])}, "speed_match", -1.0),
    ({"command": 0.0, "velocity": np.array([0.5, 0])}, "speed_match", 0.0),
    ({"velocity": np.array([0, -0.3])}, "lateral_velocity", 0.09),
    ({"angular_velocity": np.array([1.0, 2.0, 3.0])}, "tilt_rate", 5.0),
    ({"angular_velocity": np.array([1.0, 2.0, 3.0])}, "yaw_rate", 9.0),
    ({"heading_drift": -0.3}, "heading_drift", -0.3),
    ({"mean_power": 1.5}, "energy", 1.5),
    ({"mean_square_torque": 0.3}, "torque", 0.3),
    ({"action": np.full(6, 0.5)}, "action_change", 1.5),
    ({"joint_limit_excess": 0.1}, "joint_limit", 0.1),
    ({"fallen": True}, "fall", 1.0),
    ({"fallen": True}, "alive", 0.0),
])
def test_term_values(changes, name, value):
    assert terms(**changes)[name] == pytest.approx(value, rel=1e-3)


def test_foot_slip_counts_only_the_foot_on_the_floor():
    t = terms(foot_contact=np.array([True, False]), foot_speed=np.array([0.1, 5.0]))
    assert t["foot_slip"] == pytest.approx(0.01)


@pytest.mark.parametrize("contact, command, time, expected", [
    ((True, False), 0.2, 0.1, 1), ((False, True), 0.2, 0.1, 1),
    ((True, True), 0.2, 0.1, 0), ((False, False), 0.2, 0.1, 0),
    ((True, False), 0.0, 0.1, 0),     # not asked to walk
    ((True, False), 0.2, 0.5, 0),     # balancing on one leg
])
def test_single_support(contact, command, time, expected):
    on = dict(foot_contact=np.array(contact), command=command, support_time=time)
    assert terms(**on, alternating=True)["single_support"] == expected
    assert terms(**on, alternating=False)["single_support"] == 0   # same foot again


def test_weighting_scales_rates_by_time_but_not_the_fall():
    parts = weighted_reward(terms(fallen=True), WALK["weights"], 0.02)
    assert parts["fall"] == WALK["weights"]["fall"]
    assert parts["upright"] == pytest.approx(WALK["weights"]["upright"] * 0.02)


@pytest.mark.parametrize("stage", stage_names())
def test_every_stage_weights_every_term_with_the_right_sign(stage):
    weights = load_stage(stage)["reward"]["weights"]
    assert set(weights) == set(terms())
    rewards = {"alive", "upright", "height", "forward_velocity", "single_support",
               "capture_point", "progress", "speed_match", "facing", "reached",
               "rise", "raise_body", "standing"}
    assert weights.pop("heading_drift") <= 0   # only used for walking
    for name, weight in weights.items():
        assert (weight >= 0 if name in rewards else
                weight <= 0 if stage == "get_up" else weight < 0), name


def test_walking_pays_better_than_standing_still_when_told_to_walk():
    walking = total(command=0.2, velocity=np.array([0.2, 0]), support_time=0.1, alternating=True,
                    foot_contact=np.array([True, False]), mean_power=2.0,
                    mean_square_torque=0.15, action=np.full(6, 0.2),
                    angular_velocity=np.array([1.0, 1.0, 0.5]))
    assert walking > 1.5 * total(command=0.2)


def test_first_steps_reward_prefers_walking_over_every_way_of_standing():
    stage = load_stage("first_steps")["reward"]
    def rate(**changes):
        return sum(weighted_reward(reward_terms(state(**changes), stage["tolerance"]),
                                   stage["weights"], 1.0).values())
    left = np.array([True, False])
    for command in (0.05, 0.10, 0.15):
        walk = rate(command=command, velocity=np.array([command, 0]), foot_contact=left,
                    support_time=0.1, alternating=True, mean_power=2.0, mean_square_torque=0.15,
                    action=np.full(6, 0.2), angular_velocity=np.array([1.0, 1.0, 0.5]))
        march = rate(command=command, foot_contact=left, support_time=0.1, alternating=True)
        assert walk > 1.3 * march and walk > 1.7 * rate(command=command)
        slide = rate(command=command, velocity=np.array([command, 0]), mean_power=2.0,
                     foot_speed=np.full(2, 0.2))
        rush = rate(command=command, velocity=np.array([1.5 * command, 0]), foot_contact=left,
                    support_time=0.1, alternating=True)
        same_foot = rate(command=command, velocity=np.array([command, 0]), foot_contact=left,
                         support_time=0.1, alternating=False)
        assert walk > 1.3 * slide and walk > 1.1 * rush and walk > 1.3 * same_foot


def test_lunging_and_falling_pays_less_than_standing_still():
    lunge = 24 * total(command=0.2, velocity=np.array([0.2, 0])) + total(command=0.2, fallen=True)
    assert lunge < 0 < total(command=0.2)


def test_config_typos_are_rejected():
    with pytest.raises(KeyError):
        merge({"a": {"b": 1}}, {"a": {"c": 2}})
    with pytest.raises(ValueError):
        load_stage("no_such_stage")


def test_capture_variant_differs_from_balance_only_in_its_reward_term():
    plain, variant = load_stage("balance"), load_stage("balance_capture")
    assert plain["reward"]["weights"].pop("capture_point") == 0
    assert variant["reward"]["weights"].pop("capture_point") == 1
    assert plain == variant
