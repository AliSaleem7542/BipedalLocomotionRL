"""Gymnasium environment for the biped.

Action: Box(-1, 1, (n,)), n = 6 or 8 joints in `robot.joint_names` order.
    joint target = nominal angle + action_scale * action; motors track it for 20 ms.

Observation: Box(-clip, clip, (12 + 3n,)), float32, scaled by fixed constants;
14 + 3n with observation.target:
    commanded forward speed           1
    gravity direction (torso frame)   3
    torso linear velocity             3
    torso angular velocity            3
    joint angles minus nominal        n
    joint velocities                  n
    previous action                   n
    foot contacts (left, right)       2
    direction to the target point     2   (sine, cosine), only with observation.target
Global position and heading are deliberately absent.

terminated: the robot fell (see terminations.py). truncated: time ran out.
"""
import functools
import math

import gymnasium as gym
import numpy as np

from ..robot import Biped, load_config
from .config import CONFIG_DIR, load_stage, merge
from .rewards import StepState, reward_terms, weighted_reward
from .terminations import fall_reason


# What counts as standing again after a fall:
UP_TILT, UP_HEIGHT = math.radians(20), 0.85   # at most this lean, at least this share of the height
MIN_SUPPORT_TIME = 0.06   # s on one foot before it counts as a phase, not contact flicker
LEVEL_SETTINGS = {"command", "push", "reset_noise", "target", "start"}   # what a curriculum level may change


@functools.cache
def load_ways(name):
    with np.load(CONFIG_DIR / name) as file:
        return dict(file)


class BipedEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, stage="stand", *, hip_roll=None, planar=None, config=None,
                 robot_config=None, objects=(), robot=None):
        """`config` and `robot_config` replace the settings read from configs/.
        `objects` are loose things on the floor (see build_model.py); the policy cannot sense them.
        `robot` is used instead of a new one, for two robots in one world (robot/shared.py)."""
        self.cfg = config if config is not None else load_stage(stage)
        self._stage_cfg = self._next_cfg = self.cfg
        self.robot = robot = robot or Biped(
            robot_config if robot_config is not None
            else load_config(hip_roll=hip_roll, planar=planar), objects)
        if robot.cfg["variant"]["planar"] and self.cfg["start"]["fallen"]:
            raise ValueError("the planar robot cannot start lying down")
        self.dt = robot.substeps * robot.model.opt.timestep
        self.max_steps = round(self.cfg["episode_seconds"] / self.dt)

        n = robot.num_joints
        joint_types = [name.split("_", 1)[1] for name in robot.joint_names]
        self._action_scale = np.array([self.cfg["action_scale"][j] for j in joint_types])
        middle = (robot.joint_low + robot.joint_high) / 2
        half = ((robot.joint_high - robot.joint_low) / 2
                * self.cfg["reward"]["tolerance"]["joint_limit"])
        self._soft_low, self._soft_high = middle - half, middle + half

        obs = self.cfg["observation"]
        scale = obs["scale"]
        self._obs_scale = np.concatenate([
            [scale["command"]], np.ones(3), np.full(3, scale["linear_velocity"]),
            np.full(3, scale["angular_velocity"]), np.ones(n),
            np.full(n, scale["joint_velocity"]), np.ones(n), np.ones(2),
            np.ones(2 if obs["target"] else 0)])
        self.observation_space = gym.spaces.Box(
            -obs["clip"], obs["clip"], (len(self._obs_scale),), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        self._running = False

    def set_level(self, changes: dict):
        """Apply a curriculum level: changes to the stage, from the next reset on."""
        if not changes.keys() <= LEVEL_SETTINGS:
            raise KeyError(f"a level may only change {sorted(LEVEL_SETTINGS)}")
        self._next_cfg = merge(self._stage_cfg, changes)

    def push(self, force):
        """Push with a horizontal world force (x, y) from the next step on, for the
        configured duration. Replaces a push still going on. Used by the simulator."""
        self._fixed_push = {"force": tuple(force)}
        self._next_push, self._push_end = self._steps, None

    # -- Gymnasium API ------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        """Options: {"command": speed} fixes the commanded speed;
        {"push": {"force": (x, y), "time": s}} replaces random pushes by one push;
        {"target": (x, y)} replaces random target points by this one (see go_to).
        """
        super().reset(seed=seed)
        self.cfg = self._next_cfg
        rng, robot, n = self.np_random, self.robot, self.robot.num_joints
        noise = self.cfg["reset_noise"]
        tilt = math.radians(noise["tilt"])
        while True:
            joints = robot.nominal + rng.uniform(-1, 1, n) * noise["joint_pos"]
            robot.reset(np.clip(joints, robot.joint_low, robot.joint_high),
                        roll=rng.uniform(-tilt, tilt), pitch=rng.uniform(-tilt, tilt),
                        velocity=rng.uniform(-1, 1, 2) * noise["velocity"],
                        joint_vel=rng.uniform(-1, 1, n) * noise["joint_vel"])
            if self.cfg["end_on_fall"] or not robot.overlaps_itself():
                break       # only the starts for getting up are wide enough to fold a leg into the body

        if self.cfg["start"]["fallen"] and rng.random() < self.cfg["start"]["fallen"]:
            self._lie_down()
        elif self.cfg["start"]["ways"]:
            self._start_on_a_way_up()
        elif not self.cfg["end_on_fall"]:
            robot.lift_out_of_floor()
            hold = rng.uniform(*self.cfg["start"]["fall_time"])
            robot.step(round(hold / robot.model.opt.timestep))

        command = self.cfg["command"]
        speed = rng.uniform(*command["speed"])
        self.command = 0.0 if rng.random() < command["stand_probability"] else float(speed)
        options = options or {}
        if "command" in options:
            self.command = float(options["command"])

        self._steps = 0
        self._up_time = 0.0         # s standing without interruption
        self._action = np.zeros(n)
        self._contact = self._foot_contact()
        self._support_time = 0.0
        self._start_heading = robot.heading
        self.target, self._single_target = None, "target" in options
        self._reached = 0           # target points so far
        if self._single_target:
            point = options["target"]          # None: no target at all
            self.target = None if point is None else np.array(point, dtype=float)
        elif self.cfg["observation"]["target"] and self.command > 0:
            self._new_target()
        self._deviation = self._direction_deviation()
        self._support_foot = None   # last foot the robot stood on alone
        self._alternating = False
        self._push_end = None
        self._pushes = 0
        self._fixed_push = options.get("push")
        self._next_push = (round(self._fixed_push["time"] / self.dt) if self._fixed_push
                           else self._schedule_push())
        self._running = True
        self._obs = self._observe()
        return self._obs.copy(), {"command": self.command, "lying": self._lying_on()}

    def step(self, action):
        self.begin_step(action)
        self.robot.step()
        return self.finish_step()

    def begin_step(self, action):
        """The part of a step before the physics: pushes and motor targets."""
        if not self._running:
            raise RuntimeError("call reset() before step(): no episode is running")
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(f"action must be {self.action_space.shape} finite numbers, "
                             f"got {action!r}")
        action = np.clip(action, -1.0, 1.0)
        self._previous, self._action = self._action, action

        self._update_push()
        self.robot.set_targets(self.robot.nominal + self._action_scale * action)

    def finish_step(self):
        """The part of a step after the physics: what happened, and what it is worth."""
        self._steps += 1

        reason = fall_reason(self.robot)
        self._up_time = self._up_time + self.dt if self._is_up(reason) else 0.0
        if not self.cfg["end_on_fall"] and reason != "invalid_state":
            reason = None
        terminated = reason is not None
        truncated = not terminated and self._steps >= self.max_steps
        self._running = not (terminated or truncated)
        info = {"command": self.command, "fall_reason": reason, "pushes": self._pushes}
        arrived = reason is None and self._arrived()
        reward_cfg = self.cfg["reward"]

        if reason == "invalid_state":
            # Nothing measured from a diverged simulation is usable: return the
            # last valid observation and only the fall penalty.
            terms = {name: 0.0 for name in reward_cfg["weights"]} | {"fall": 1.0}
        else:
            contact = self._foot_contact()
            same = np.array_equal(contact, self._contact)
            self._support_time = self._support_time + self.dt if same else 0.0
            self._contact = contact
            self._update_support(contact)
            state = self._step_state(self._previous, terminated, arrived)
            if arrived:
                self._next_target()
            terms = reward_terms(state, reward_cfg["tolerance"])
            self._obs = self._observe()
            info["velocity"] = float(state.velocity[0])
            info["power"] = state.mean_power
            info["foot_contact"] = contact
        info["reached"] = self._reached
        info["up_time"] = self._up_time
        parts = weighted_reward(terms, reward_cfg["weights"], self.dt)
        info["reward_terms"] = parts
        return self._obs.copy(), sum(parts.values()), terminated, truncated, info

    # -- lying on the floor -------------------------------------------------
    def _lie_down(self):
        """Drop the robot in a random position, until it lies on the floor."""
        robot, rng, start = self.robot, self.np_random, self.cfg["start"]
        for _ in range(100):
            robot.reset(rng.uniform(robot.joint_low, robot.joint_high))
            if robot.overlaps_itself():
                continue
            turn = rng.normal(size=4)
            robot.data.qpos[2:7] = start["drop_height"], *(turn / np.linalg.norm(turn))
            robot.step(round(start["settle"] / robot.model.opt.timestep))
            if fall_reason(robot) not in (None, "invalid_state"):
                return
        raise RuntimeError("the robot does not lie down")   # practically impossible

    def _start_on_a_way_up(self):
        """At a random moment of a random way up, half of them seen in a mirror."""
        ways, robot, rng = load_ways(self.cfg["start"]["ways"]), self.robot, self.np_random
        n, noise = robot.num_joints, self.cfg["reset_noise"]
        way = rng.choice(ways["way"].max() + 1)
        moments = np.flatnonzero((ways["way"] == way) & (ways["to_go"] <= self.cfg["start"]["to_go"]))
        i = rng.choice(moments)
        q, v = ways["qpos"][i].astype(float), ways["qvel"][i].astype(float)
        if rng.random() < 0.5:
            q[[1, 4, 6]] *= -1                              # y, and the turns about x and z
            v[[1, 3, 5]] *= -1
            q[7:], v[6:] = np.roll(q[7:], n // 2), np.roll(v[6:], n // 2)
        q[7:] += rng.uniform(-1, 1, n) * noise["joint_pos"]
        v[6:] += rng.uniform(-1, 1, n) * noise["joint_vel"]
        v[:2] += rng.uniform(-1, 1, 2) * noise["velocity"]
        robot.set_state(q, v)

    def _lying_on(self):
        """back, front, left, right, head, or None if the robot is not down."""
        if fall_reason(self.robot) is None:
            return None
        gx, gy, gz = self.robot.gravity_dir
        if gz > max(abs(gx), abs(gy)):
            return "head"
        if abs(gx) >= abs(gy):
            return "front" if gx > 0 else "back"
        return "left" if gy > 0 else "right"

    def _is_up(self, reason):
        robot = self.robot
        return (reason is None and robot.tilt < UP_TILT
                and robot.torso_height > UP_HEIGHT * robot.nominal_height)

    def continue_as(self, action_scale, end_on_fall=True):
        """Go on from the present position with another task's actions, told to stand.
        Used by the simulator to change between getting up and the other policies."""
        self.cfg = merge(self.cfg, {"end_on_fall": end_on_fall})
        self._action_scale = np.asarray(action_scale, dtype=float)
        self._action = np.zeros(self.robot.num_joints)      # as after a reset
        self._contact = self._foot_contact()
        self._support_time, self._support_foot, self._alternating = 0.0, None, False
        self._up_time = 0.0
        self.target, self.command = None, 0.0
        self._start_heading = self.robot.heading
        self._deviation = 0.0
        self._fixed_push = self._next_push = self._push_end = None
        self._running = True
        self._obs = self._observe()
        return self._obs.copy()

    # -- target points ------------------------------------------------------
    def go_to(self, point, speed):
        """Walk to a point of the floor (x, y) and stand there. Used by the simulator."""
        self.target, self._single_target = np.array(point, dtype=float), True
        self.command = float(speed)
        self._deviation = self._direction_deviation()

    @property
    def direction_error(self):
        """Angle (rad) from where the robot faces to the target; positive to its left."""
        if self.target is None:
            return 0.0
        dx, dy = self.target - self.robot.torso_pos[:2]
        return math.remainder(math.atan2(dy, dx) - self.robot.heading, 2 * math.pi)

    def _direction_deviation(self):
        """Unsigned angle to the wanted direction: the target's, else the starting one."""
        if self.target is not None:
            return abs(self.direction_error)
        return abs(math.remainder(self.robot.heading - self._start_heading, 2 * math.pi))

    def _new_target(self):
        rule, rng = self.cfg["target"], self.np_random
        distance, limit = rng.uniform(*rule["distance"]), math.radians(rule["angle"])
        direction = self.robot.heading + rng.uniform(-limit, limit)
        self.target = self.robot.torso_pos[:2] + distance * np.array(
            [math.cos(direction), math.sin(direction)])

    def _arrived(self):
        return (self.target is not None and
                np.hypot(*(self.target - self.robot.torso_pos[:2])) < self.cfg["target"]["reached"])

    def _next_target(self):
        """A new random point, or after a single one: stop and stand."""
        self._reached += 1
        if self._single_target:
            self.target, self.command = None, 0.0
            self._start_heading = self.robot.heading
        else:
            self._new_target()
        self._deviation = self._direction_deviation()

    # -- internals ----------------------------------------------------------
    def _foot_contact(self):
        return self.robot.foot_forces() > self.cfg["contact_threshold"]

    def _update_support(self, contact):
        """Track whether single-support phases alternate between the feet."""
        if contact[0] == contact[1]:
            self._alternating = False
            return
        foot = int(contact[1])
        if self._support_time == 0.0:   # this phase has just begun
            self._alternating = foot != self._support_foot
        if self._support_time >= MIN_SUPPORT_TIME - 1e-9:
            self._support_foot = foot

    def _observe(self):
        robot = self.robot
        linear, angular = robot.torso_velocity
        raw = np.concatenate([
            [self.command], robot.gravity_dir, linear, angular,
            robot.joint_pos - robot.nominal, robot.joint_vel, self._action, self._contact,
            self._target_observation()])
        clip = self.cfg["observation"]["clip"]
        return np.clip(raw * self._obs_scale, -clip, clip).astype(np.float32)

    def _target_observation(self):
        if not self.cfg["observation"]["target"]:
            return []
        return [math.sin(self.direction_error), math.cos(self.direction_error)]

    def _step_state(self, previous_action, fallen, reached):
        robot, q = self.robot, self.robot.joint_pos
        deviation, error = self._direction_deviation(), self.direction_error
        drift, self._deviation = (deviation - self._deviation) / self.dt, deviation
        excess = np.maximum(q - self._soft_high, 0) + np.maximum(self._soft_low - q, 0)
        return StepState(
            # Slower in turns, so that points beside the robot are not circled.
            command=self.command * (1 - self.cfg["target"]["slowdown"] * (1 - math.cos(error)) / 2),
            velocity=robot.heading_velocity,
            angular_velocity=robot.torso_velocity[1],
            heading_drift=drift,
            direction_error=error,
            reached=reached,
            gravity_dir=robot.gravity_dir,
            height_error=robot.torso_height - robot.nominal_height,
            capture_offset=robot.capture_offset(),
            foot_contact=self._contact,
            foot_speed=robot.foot_speeds(),
            support_time=self._support_time,
            alternating=self._alternating,
            mean_power=robot.mean_power,
            mean_square_torque=robot.mean_square_torque,
            action=self._action,
            previous_action=previous_action,
            joint_limit_excess=float(excess.sum()),
            fallen=fallen,
            height_share=robot.torso_height / robot.nominal_height,
            joint_speed=float(np.sqrt(np.mean(robot.joint_vel ** 2))),
            on_feet=not robot.body_touches_floor(),
        )

    def _schedule_push(self):
        """Step index of the next push, or None when pushes are disabled."""
        push = self.cfg["push"]
        if push["force"][1] <= 0:
            return None
        return self._steps + round(self.np_random.uniform(*push["interval"]) / self.dt)

    def _update_push(self):
        if self._steps == self._push_end:
            self.robot.set_push((0, 0, 0))
            self._push_end = None
            self._next_push = None if self._fixed_push else self._schedule_push()
        elif self._steps == self._next_push:
            force = self._fixed_push["force"] if self._fixed_push else self._random_push()
            self.robot.set_push((*force, 0))
            self._pushes += 1
            self._push_end = self._steps + max(1, round(self.cfg["push"]["duration"] / self.dt))

    def _random_push(self):
        force = self.np_random.uniform(*self.cfg["push"]["force"])
        if self.robot.cfg["variant"]["planar"]:
            angle = self.np_random.choice([0.0, math.pi])
        else:
            angle = self.np_random.uniform(-math.pi, math.pi)
        return force * math.cos(angle), force * math.sin(angle)
