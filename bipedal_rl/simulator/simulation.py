"""The simulated robot behind the web page. Knows nothing about the web.

Every movement comes from BipedEnv: the chosen controller reads the observation
and sets the motor targets 50 times per second, exactly as in training and
evaluation. After a fall the get-up policy takes over and hands back once the
robot stands; that switch is a fixed rule. The page can only change the commanded speed, choose a point to walk
to, push the robot, move the ball, or choose another controller.
"""
import math
from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from ..envs import BipedEnv
from ..envs.config import merge

MAX_COMMAND = 0.20         # m/s, the highest speed used in training
MAX_PUSH = 4.0             # N, the strongest push used in training
DIRECTIONS = {"forward": 0.0, "left": math.pi / 2, "backward": math.pi, "right": -math.pi / 2}
BALL = "football"
BALL_DISTANCE = (0.12, 3.0) # m from the robot within which the ball can be placed
# m/s. Measured on 100 points each: the steering policy circles points nearer than
# 0.5 m at 0.15 m/s but reaches them at 0.10, and hardly turns at all at 0.20.
STEER_SPEED, NEAR_SPEED, NEAR = 0.15, 0.10, 0.5
MAX_DISTANCE = 5.0         # m from the robot within which it can be sent somewhere
FALLEN_SECONDS = 2.0       # a fallen robot lies there this long before a new start,
LYING_SECONDS = 1.0        # or this long before it gets up by itself
GET_UP_SECONDS = 10.0      # time to get up, then a new start
STANDING_SECONDS = 0.5     # standing this long, it is up again


@dataclass
class GetUp:
    act: Callable
    action_scale: np.ndarray   # it moves the joints further than the other policies


@dataclass
class Controller:
    act: Callable          # (observations, joints) -> actions, as in evaluate.py
    told_speed: bool = False   # is given the chosen speed; the others are told 0
    steers: bool = False       # walks to a chosen point; stands while there is none
    inputs: int | None = None  # how many of the observation's numbers it was built for
    gets_up: bool = False      # the get-up policy helps it after a fall


def beyond(ball, position):
    """A point behind the ball: sent to the ball itself, a robot would stop beside it."""
    away = ball - position
    return tuple((ball + away / max(np.hypot(*away), 1e-6) * 0.3).tolist())


def measured(env) -> dict:
    """What the page shows of one robot, whoever controls it."""
    robot, data = env.robot, env.robot.data
    return {
        "time": round(robot.time, 4),
        "command": env.command,
        "speed": round(float(robot.heading_velocity[0]), 4),
        "tilt": round(math.degrees(robot.tilt), 2),
        "contact": (robot.foot_forces() > env.cfg["contact_threshold"]).tolist(),
        "torque": np.round(robot.torques, 4).tolist(),
        "push": np.round(data.xfrc_applied[robot._torso, :2], 3).tolist(),
    }


class Simulation:
    def __init__(self, config: dict, controllers: dict[str, Controller], seed=0, objects=(),
                 get_up: GetUp | None = None):
        """`config` is a run's configuration (runs.load_run). Its random pushes are
        switched off and its episodes do not end until the robot falls. `objects`
        are loose things on the floor; without them it is exactly the training world."""
        settings = merge(config["env"], {"push": {"force": [0.0, 0.0]}, "episode_seconds": 1e9})
        self._envs = {with_objects: BipedEnv(config=settings, robot_config=config["robot"], objects=things)
                      for with_objects, things in ((False, ()), (True, objects))}
        self.has_objects = bool(objects)
        self._use(self.has_objects)
        self.dt = self.env.dt
        self.get_up = get_up
        self._usual_scale = self.env._action_scale.copy()
        self.controllers = controllers
        self.selected = next(iter(controllers))
        self.command = 0.0     # what the user asked for
        self.goal = None       # (x, y) the robot was sent to
        self.chasing = False   # the ball is the goal, wherever it rolls
        self.seed = seed
        self.episode = 0       # changes at every start, so the page can tell them apart
        self.falls = 0
        self.get_ups = 0
        self._start()

    # -- what the user can do -----------------------------------------------
    def select(self, name: str):
        """Change the controller. It begins from the same start as the last one."""
        if name not in self.controllers:
            raise ValueError(f"unknown controller {name!r}")
        self.selected = name
        self.falls = self.get_ups = 0
        self._start()

    def set_objects(self, on: bool):
        """Put the loose things on the floor or take them away; begins again."""
        self._use(bool(on) and self.has_objects)
        self._start()

    def place_ball(self, x: float, y: float):
        """Drop the ball from just above the floor, at rest, at a point of the floor."""
        if not self.objects:
            raise ValueError("there is no ball")
        away = np.array([x, y], dtype=float) - self.robot.torso_pos[:2]
        distance = float(np.hypot(*away))
        if not distance <= BALL_DISTANCE[1]:            # also refuses nan
            raise ValueError("too far from the robot")
        if distance < BALL_DISTANCE[0]:                 # never inside the robot
            away = away / distance * BALL_DISTANCE[0] if distance > 1e-6 else np.array([BALL_DISTANCE[0], 0])
        data, ball = self.robot.data, self.robot.data.joint(BALL)
        radius = self.robot.model.geom(BALL).size[0]
        ball.qpos[:3] = *(self.robot.torso_pos[:2] + away), radius + 0.02
        ball.qvel[:] = 0
        mujoco.mj_forward(self.robot.model, data)

    def _use(self, objects: bool):
        self.objects = objects
        self.env = self._envs[objects]
        self.robot = self.env.robot

    def set_command(self, speed: float):
        if not 0.0 <= speed <= MAX_COMMAND:     # also refuses nan
            raise ValueError(f"speed must be between 0 and {MAX_COMMAND} m/s")
        self.command = float(speed)
        self._instruct()

    def go_to(self, x: float, y: float):
        """Send a steering controller to a point of the floor. It stands on arrival."""
        if not self.controllers[self.selected].steers:
            raise ValueError("this controller cannot steer")
        if not np.hypot(*(np.array([x, y], dtype=float) - self.robot.torso_pos[:2])) <= MAX_DISTANCE:
            raise ValueError("too far away")
        self.chasing = False
        self.goal = (float(x), float(y))
        self._instruct()

    def chase(self, on: bool):
        """Make the ball the goal of a steering controller, wherever it rolls."""
        if on and not (self.objects and self.controllers[self.selected].steers):
            raise ValueError("there is no ball, or this controller cannot steer")
        self.chasing = bool(on)
        self.goal = None
        self._instruct()

    def push(self, direction: str, force: float):
        """Push the torso for 0.1 s, in a direction relative to where the robot faces."""
        if direction not in DIRECTIONS:
            raise ValueError(f"unknown direction {direction!r}")
        if not 0.0 < force <= MAX_PUSH:
            raise ValueError(f"force must be above 0 and at most {MAX_PUSH} N")
        if self.fall is None:
            angle = self.robot.heading + DIRECTIONS[direction]
            self.env.push((force * math.cos(angle), force * math.sin(angle)))

    def reset(self):
        """A new start, with new small random differences."""
        self.seed += 1
        self._start()

    # -- time ---------------------------------------------------------------
    def step(self):
        """Advance one control period (20 ms)."""
        if self.getting_up:
            self._get_up()
            return
        if self.fall is not None:
            # Out of the policy's hands: the motors keep their last targets.
            self.robot.step()
            self._down += self.dt
            if not np.isfinite(self.robot.data.qpos).all():
                self.reset()
            elif self.get_up and self.controllers[self.selected].gets_up:
                if self._down >= LYING_SECONDS:
                    self._obs = self.env.continue_as(self.get_up.action_scale, end_on_fall=False)
                    self.getting_up, self._down = True, 0.0
            elif self._down >= FALLEN_SECONDS:
                self.reset()
            return
        if self.goal:
            self._instruct()                            # the distance or the ball has changed
        controller = self.controllers[self.selected]
        action = controller.act(self._obs[None, :controller.inputs], self.robot.num_joints)[0]
        self._obs, _, fell, _, info = self.env.step(action)
        if self.goal and self.env.target is None and not self.chasing:
            self.goal = None                            # the environment told it to stand
        self.upright += self.dt
        if fell:
            self.falls += 1
            self.fall = info["fall_reason"]
            self.robot.set_push((0, 0, 0))
            if self.fall == "invalid_state":
                self.reset()

    def _get_up(self):
        """One period of the get-up policy; hands back once the robot stands."""
        action = self.get_up.act(self._obs[None, :12 + 3 * self.robot.num_joints], self.robot.num_joints)[0]
        self._obs, _, broken, _, info = self.env.step(action)
        self._down += self.dt
        if info["up_time"] >= STANDING_SECONDS:
            self.fall, self.getting_up, self.upright = None, False, 0.0
            self.get_ups += 1
            self.env.continue_as(self._usual_scale)
            self._instruct()                            # a goal it had is still its goal
            self._obs = self.env._observe()
        elif broken or self._down >= GET_UP_SECONDS:
            self.reset()

    def _instruct(self):
        """Pass the user's wishes on to the environment, which tells the policy."""
        controller = self.controllers[self.selected]
        if self.getting_up:
            return                                      # it is told once it stands
        if self.chasing:
            self.goal = beyond(self.robot.data.body(BALL).xpos[:2], self.robot.torso_pos[:2])
        if controller.steers and self.goal and self.command > 0:
            distance = np.hypot(*(np.array(self.goal) - self.robot.torso_pos[:2]))
            limit = NEAR_SPEED if distance < NEAR and not self.chasing else STEER_SPEED
            self.env.go_to(self.goal, min(self.command, limit))
        else:
            self.env.target = None
            self.env.command = self.command if controller.told_speed and not controller.steers else 0.0

    def _start(self):
        controller = self.controllers[self.selected]
        self.getting_up = False
        self.env._action_scale = self._usual_scale
        self.goal = None
        self.chasing = self.chasing and self.objects and controller.steers
        told = self.command if controller.told_speed and not controller.steers else 0.0
        self._obs, _ = self.env.reset(seed=self.seed, options={"command": told, "target": None})
        self._instruct()
        self.fall = None
        self._down = 0.0
        self.upright = 0.0
        self.episode += 1

    # -- what the page draws ------------------------------------------------
    def frame(self) -> dict:
        data = self.robot.data
        poses = np.hstack([data.xpos[1:], data.xquat[1:]])
        return measured(self.env) | {
            "episode": self.episode,
            "poses": np.round(poses, 5).tolist(),
            "policy": self.selected,
            "wanted": self.command,
            "goal": self.goal,
            "chasing": self.chasing,
            "upright": round(self.upright, 2),
            "falls": self.falls,
            "objects": self.objects,
            "fall": self.fall,
            "getting_up": self.getting_up,
            "get_ups": self.get_ups,
        }

    def model(self) -> dict:
        """The shapes that touch things, read from the MuJoCo model that is simulated.

        The page draws the objects from these. The robot's own look is drawn by the
        page (robot_look.js); its shapes here can be shown on top of it.
        """
        robot = self._envs[True].robot
        m = robot.model
        shapes = [{
            "body": int(m.geom_bodyid[g]) - 1,       # index into frame()["poses"]
            "type": mujoco.mjtGeom(m.geom_type[g]).name.removeprefix("mjGEOM_").lower(),
            "size": m.geom_size[g].tolist(),
            "pos": m.geom_pos[g].tolist(),
            "quat": m.geom_quat[g].tolist(),
        } for g in range(m.ngeom) if m.geom_bodyid[g] and (m.geom_contype[g] or m.geom_conaffinity[g])]
        torque_limits = m.actuator_forcerange[robot._act, 1]
        return {
            "shapes": shapes,
            "bodies": [m.body(i).name for i in range(1, m.nbody)],
            "joints": self.robot.joint_names,
            "torque_limits": torque_limits.tolist(),
            "dt": self.dt, "max_command": MAX_COMMAND, "max_push": MAX_PUSH,
        }
