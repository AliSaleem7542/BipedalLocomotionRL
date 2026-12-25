"""M1: the simulated robot obeys physics and its interface means what it says."""
import math

import mujoco
import numpy as np
import pytest

from bipedal_rl.envs.terminations import fall_reason
from bipedal_rl.robot import Biped, load_config

VARIANTS = {
    "6joint": {},
    "8joint": {"hip_roll": True},
    "planar": {"planar": True},
}


@pytest.fixture(params=VARIANTS, ids=list(VARIANTS))
def robot(request):
    return Biped(load_config(**VARIANTS[request.param]))


@pytest.fixture
def biped():
    return Biped(load_config(hip_roll=False, planar=False))


def floating(robot):
    """High above the floor without gravity, to isolate joint behaviour."""
    robot.model.opt.gravity[:] = 0
    robot.reset(lift=1.0)
    return robot


def foot_in_torso(robot, side):
    d = robot.data
    torso = d.body("torso")
    return torso.xmat.reshape(3, 3).T @ (d.body(f"{side}_foot").xpos - torso.xpos)


# -- structure ---------------------------------------------------------------
def test_mass_and_joint_count(robot):
    assert robot.total_mass == pytest.approx(0.80, rel=0.01)
    assert robot.num_joints == (8 if robot.cfg["variant"]["hip_roll"] else 6)
    assert robot.model.nu == robot.num_joints


def test_default_robot_is_the_free_six_joint_biped():
    robot = Biped()
    assert robot.joint_names == [f"{s}_{j}" for s in ("left", "right")
                                 for j in ("hip_pitch", "knee", "ankle")]
    assert robot.model.nv == 6 + 6


def test_decoration_has_no_mass_or_contact(biped):
    m = biped.model
    visual = m.geom_group == 1
    assert visual.any()
    assert not m.geom_contype[visual].any() and not m.geom_conaffinity[visual].any()


def test_nominal_pose_is_statically_supported(biped):
    """Centre of mass lies over the feet with at least 1 cm to every edge."""
    lx, ly, _ = biped.cfg["foot"]["size"]
    ankle_x = biped.data.body("left_foot").xpos[0]
    centre_x = ankle_x + biped.cfg["foot"]["forward_offset"]
    com = biped.center_of_mass
    assert abs(com[0] - centre_x) < lx / 2 - 0.01
    assert abs(com[1]) < biped.cfg["leg"]["hip_spacing"] / 2 + ly / 2 - 0.01


# -- gravity and contact -----------------------------------------------------
def test_free_fall(robot):
    robot.reset(lift=1.0)
    z0, n = robot.center_of_mass[2], 100
    robot.step(n)
    t, dt = robot.time, robot.model.opt.timestep
    mujoco.mj_forward(robot.model, robot.data)
    drop = z0 - robot.center_of_mass[2]
    # The integrator's exact answer is g*t*(t+dt)/2, which tends to g*t^2/2.
    assert drop == pytest.approx(9.81 * t * (t + dt) / 2, rel=1e-3)
    assert not robot.foot_forces().any()


def test_floor_carries_the_weight_evenly(robot):
    robot.step(1000)
    left, right = robot.foot_forces()
    assert left + right == pytest.approx(robot.total_mass * 9.81, rel=0.02)
    assert left == pytest.approx(right, rel=0.02)
    assert robot.data.contact.dist.min() > -0.001   # under 1 mm penetration


def test_landing_from_a_small_drop_settles(robot):
    robot.reset(lift=0.02)
    robot.step(1000)
    assert fall_reason(robot) is None
    assert np.abs(robot.joint_vel).max() < 0.01


def test_zero_action_standing_is_stable_and_still(robot):
    """A property of the motors and feet. This is NOT learned balance."""
    robot.step(250)
    start = robot.torso_pos
    for _ in range(500):
        robot.step()
        assert fall_reason(robot) is None
    assert np.linalg.norm(robot.torso_pos - start) < 0.002
    assert robot.tilt < math.radians(3)


def test_contact_readings_match_mujoco_during_random_motion(robot):
    """The vectorised readings equal MuJoCo's own per-contact function."""
    rng, wrench = np.random.default_rng(2), np.zeros(6)
    feet = [robot.model.geom(f"{s}_foot").id for s in ("left", "right")]
    seen_body = seen_feet = 0
    for k in range(600):
        if k % 60 == 0:
            robot.reset()
        robot.set_targets(rng.uniform(robot.joint_low, robot.joint_high))
        robot.step()
        expected, body = np.zeros(2), False
        for i in range(robot.data.ncon):
            geom = max(robot.data.contact[i].geom)   # the floor is geom 0
            mujoco.mj_contactForce(robot.model, robot.data, i, wrench)
            if geom in feet:
                expected[feet.index(geom)] += wrench[0]
            else:
                body = True
        assert robot.foot_forces() == pytest.approx(expected, abs=1e-9)
        assert robot.body_touches_floor() == body
        seen_body += body
        seen_feet += expected.any()
    assert seen_body > 20 and seen_feet > 20


def test_all_readings_describe_the_same_instant(robot):
    """Poses and forces must not lag behind the joint angles after a step."""
    robot.set_targets(robot.nominal + 0.3)
    robot.step()
    before = robot.torso_height, robot.torso_velocity[0], robot.torques
    mujoco.mj_forward(robot.model, robot.data)
    after = robot.torso_height, robot.torso_velocity[0], robot.torques
    for old, new in zip(before, after):
        assert old == pytest.approx(new, abs=1e-9)


# -- joints and motors -------------------------------------------------------
def test_each_motor_drives_only_its_own_joint_to_target(robot):
    floating(robot)
    for i in range(robot.num_joints):
        robot.reset(lift=1.0)
        target = robot.nominal.copy()
        target[i] += 0.2
        robot.set_targets(target)
        robot.step(500)
        assert robot.joint_pos == pytest.approx(target, abs=0.01), robot.joint_names[i]


@pytest.mark.parametrize("side", ["left", "right"])
def test_positive_joint_directions(side):
    robot = floating(Biped(load_config(hip_roll=True)))
    out = 1 if side == "left" else -1

    def moved(joint):
        robot.reset(lift=1.0)
        before = foot_in_torso(robot, side)
        target = robot.nominal.copy()
        target[robot.joint_names.index(f"{side}_{joint}")] += 0.3
        robot.set_targets(target)
        robot.step(500)
        return foot_in_torso(robot, side) - before

    assert moved("hip_pitch")[0] > 0.01           # leg swings forward
    assert moved("knee")[0] < -0.01               # shank folds back
    assert moved("hip_roll")[1] * out > 0.01      # leg swings outward
    moved("ankle")
    foot = robot.data.body(f"{side}_foot").xmat.reshape(3, 3)
    torso = robot.data.body("torso").xmat.reshape(3, 3)
    assert (torso.T @ foot)[2, 0] > 0.1           # toes lift


def test_motor_torque_follows_the_pd_law_and_saturates(robot):
    motor, rng = robot.cfg["motor"], np.random.default_rng(0)
    saturated = 0
    for _ in range(300):
        target = rng.uniform(robot.joint_low, robot.joint_high)
        robot.set_targets(target)
        robot.step()
        mujoco.mj_forward(robot.model, robot.data)
        ideal = motor["kp"] * (target - robot.joint_pos) - motor["kd"] * robot.joint_vel
        limit = motor["max_torque"]
        assert robot.torques == pytest.approx(np.clip(ideal, -limit, limit), abs=1e-6)
        saturated += (np.abs(ideal) > limit).sum()
    assert saturated > 50   # the limit was really exercised


def test_targets_are_limited_to_the_joint_range(robot):
    robot.set_targets(np.full(robot.num_joints, 100.0))
    assert robot.data.ctrl == pytest.approx(robot.joint_high)


def test_joint_limits_hold_against_external_torque(robot):
    floating(robot)
    for sign, limit in ((1, robot.joint_high), (-1, robot.joint_low)):
        for i in range(robot.num_joints):
            robot.reset(lift=1.0)
            target = robot.nominal.copy()
            target[i] = limit[i]
            robot.set_targets(target)
            robot.data.qfrc_applied[robot._qvel[i]] = sign * 0.4
            robot.step(500)
            overshoot = sign * (robot.joint_pos[i] - limit[i])
            assert overshoot < math.radians(3), robot.joint_names[i]


# -- numerical quality -------------------------------------------------------
def test_push_response_does_not_depend_on_timestep():
    def peak_tilt(dt):
        cfg = load_config()
        cfg["physics"]["timestep"] = dt
        robot = Biped(cfg)
        peak = 0.0
        for k in range(100):
            robot.set_push([2.0 if 25 <= k < 30 else 0.0, 0, 0])
            robot.step()
            peak = max(peak, robot.tilt)
        assert fall_reason(robot) is None
        return peak

    assert peak_tilt(0.004) == pytest.approx(peak_tilt(0.001), rel=0.10)


def test_simulation_is_deterministic(robot):
    def run():
        robot.reset()
        rng = np.random.default_rng(3)
        for _ in range(100):
            robot.set_targets(rng.uniform(robot.joint_low, robot.joint_high))
            robot.step()
        return robot.data.qpos.copy()

    assert np.array_equal(run(), run())


def test_violent_random_control_stays_finite(robot):
    rng = np.random.default_rng(1)
    for _ in range(3000):
        robot.set_targets(rng.uniform(robot.joint_low, robot.joint_high))
        robot.step()
        assert fall_reason(robot) != "invalid_state"
        assert np.abs(robot.joint_vel).max() < 100


# -- fall detection ----------------------------------------------------------
def test_limp_robot_falls(robot):
    robot.model.actuator_gainprm[:] = 0
    robot.model.actuator_biasprm[:] = 0
    reasons = set()
    for _ in range(150):
        robot.step()
        reasons.add(fall_reason(robot))
    assert reasons - {None}


@pytest.mark.parametrize("direction", [(1, 0), (-1, 0), (0, 1), (0, -1)])
def test_hard_push_in_any_direction_is_detected_as_a_fall(biped, direction):
    for k in range(150):
        biped.set_push([*(12.0 * np.array(direction)), 0] if k < 10 else [0, 0, 0])
        biped.step()
        if fall_reason(biped):
            return
    pytest.fail("no fall detected")


def test_tilt_limit(biped):
    for degrees, expected in ((45, None), (55, "tilt")):
        biped.reset(lift=1.0)
        half = math.radians(degrees) / 2
        biped.data.qpos[3:7] = [math.cos(half), math.sin(half), 0, 0]
        mujoco.mj_forward(biped.model, biped.data)
        assert math.degrees(biped.tilt) == pytest.approx(degrees)
        assert fall_reason(biped) == expected


def test_height_limit(biped):
    for fraction, expected in ((0.65, None), (0.55, "height")):
        biped.reset()
        biped.model.geom("floor").contype = 0   # isolate height from contact
        biped.data.qpos[2] = fraction * biped.nominal_height
        mujoco.mj_forward(biped.model, biped.data)
        assert fall_reason(biped) == expected


def test_body_contact_and_invalid_state(biped):
    biped.data.qpos[2] = 0.04
    mujoco.mj_forward(biped.model, biped.data)
    assert fall_reason(biped) == "body_contact"
    biped.reset()
    biped.data.qvel[0] = np.nan
    assert fall_reason(biped) == "invalid_state"


def test_diverged_simulation_is_reported_not_silently_reset(biped):
    biped.data.qvel[0] = np.nan
    biped.step()
    assert fall_reason(biped) == "invalid_state"


def test_torso_velocity_is_in_the_torso_frame(biped):
    biped.reset(lift=1.0)
    s = math.sqrt(0.5)
    biped.data.qpos[3:7] = [s, 0, 0, s]     # face world +y
    biped.data.qvel[:3] = [0, 0.5, 0]       # move along world +y
    mujoco.mj_forward(biped.model, biped.data)
    linear, angular = biped.torso_velocity
    assert linear == pytest.approx([0.5, 0, 0], abs=1e-9)
    assert angular == pytest.approx([0, 0, 0], abs=1e-9)


def test_capture_offset_follows_the_pendulum_formula(robot):
    still = robot.capture_offset()
    assert still < 0.005                       # balanced over the feet
    robot.reset(velocity=(0.4, 0.0))
    fall_time = math.sqrt(robot.center_of_mass[2] / 9.81)
    assert robot.capture_offset() == pytest.approx(0.4 * fall_time, abs=0.005)
