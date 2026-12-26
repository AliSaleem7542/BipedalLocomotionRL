"""The simulated robot behind the web page. Knows nothing about the web.

Every movement comes from BipedEnv: the chosen controller reads the observation
and sets the motor targets 50 times per second, exactly as in training and
evaluation. The page can only change the commanded speed, push the robot, move
the ball, or choose another controller.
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
FALLEN_SECONDS = 2.0       # a fallen robot lies there this long before a new start


@dataclass
class Controller:
    act: Callable          # (observations, joints) -> actions, as in evaluate.py
    told_speed: bool = False   # is given the chosen speed; the others are told 0


class Simulation:
    def __init__(self, config: dict, controllers: dict[str, Controller], seed=0, objects=()):
        """`config` is a run's configuration (runs.load_run). Its random pushes are
        switched off and its episodes do not end until the robot falls. `objects`
        are loose things on the floor; without them it is exactly the training world."""
        settings = merge(config["env"], {"push": {"force": [0.0, 0.0]}, "episode_seconds": 1e9})
        self._envs = {with_objects: BipedEnv(config=settings, robot_config=config["robot"], objects=things)
                      for with_objects, things in ((False, ()), (True, objects))}
        self.has_objects = bool(objects)
        self._use(self.has_objects)
        self.dt = self.env.dt
        self.controllers = controllers
        self.selected = next(iter(controllers))
        self.command = 0.0     # what the user asked for
        self.seed = seed
        self.episode = 0       # changes at every start, so the page can tell them apart
        self.falls = 0
        self._start()

    # -- what the user can do -----------------------------------------------
    def select(self, name: str):
        """Change the controller. It begins from the same start as the last one."""
        if name not in self.controllers:
            raise ValueError(f"unknown controller {name!r}")
        self.selected = name
        self.falls = 0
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
        self.env.command = self._told()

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
        if self.fall is not None:
            # Out of the policy's hands: the motors keep their last targets.
            self.robot.step()
            self._down += self.dt
            if self._down >= FALLEN_SECONDS or not np.isfinite(self.robot.data.qpos).all():
                self.reset()
            return
        action = self.controllers[self.selected].act(self._obs[None], self.robot.num_joints)[0]
        self._obs, _, fell, _, info = self.env.step(action)
        self.upright += self.dt
        if fell:
            self.falls += 1
            self.fall = info["fall_reason"]
            self.robot.set_push((0, 0, 0))
            if self.fall == "invalid_state":
                self.reset()

    def _told(self):
        return self.command if self.controllers[self.selected].told_speed else 0.0

    def _start(self):
        self._obs, _ = self.env.reset(seed=self.seed, options={"command": self._told()})
        self.fall = None
        self._down = 0.0
        self.upright = 0.0
        self.episode += 1

    # -- what the page draws ------------------------------------------------
    def frame(self) -> dict:
        robot, data = self.robot, self.robot.data
        poses = np.hstack([data.xpos[1:], data.xquat[1:]])
        forward, _ = robot.heading_velocity
        push = data.xfrc_applied[robot.model.body("torso").id, :2]
        return {
            "episode": self.episode,
            "time": round(robot.time, 4),
            "poses": np.round(poses, 5).tolist(),
            "policy": self.selected,
            "command": self.env.command,
            "speed": round(float(forward), 4),
            "tilt": round(math.degrees(robot.tilt), 2),
            "contact": (robot.foot_forces() > self.env.cfg["contact_threshold"]).tolist(),
            "torque": np.round(robot.torques, 4).tolist(),
            "push": np.round(push, 3).tolist(),
            "upright": round(self.upright, 2),
            "falls": self.falls,
            "objects": self.objects,
            "fall": self.fall,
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
