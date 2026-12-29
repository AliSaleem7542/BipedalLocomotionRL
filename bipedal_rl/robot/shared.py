"""Two robots and loose objects in one physics world. For the simulator only.

The robots are the same as in training. Only here can they touch each other, and the
physics advances for both at once: call `step()` on one of them.
"""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .biped import Biped
from .build_model import build_xml

# Two parts touch if one's `contype` shares a bit with the other's `conaffinity`. Bit 1 is
# the floor and the objects, as in training; bits 2 and 4 are the first and second robot.
# So each robot touches the other one but, as in training, not itself.
TOUCH = {"": {"contype": "2", "conaffinity": "5"}, "rival_": {"contype": "4", "conaffinity": "3"}}


def build_shared_xml(cfg, objects=()) -> str:
    """The usual model, plus a second robot whose parts are called rival_..."""
    root, second = (ET.fromstring(build_xml(cfg, things)) for things in (objects, ()))
    torsos = {"": root.find("worldbody/body[@name='torso']"), "rival_": second.find("worldbody/body[@name='torso']")}
    for prefix, torso in torsos.items():
        for geom in torso.iter("geom"):
            if geom.get("class") == "collision":
                geom.attrib.update(TOUCH[prefix])
    for part in (*torsos["rival_"].iter(), *second.find("actuator")):
        for key in ("name", "joint"):
            if key in part.attrib:
                part.set(key, "rival_" + part.get(key))
    root.find("worldbody").append(torsos["rival_"])
    root.find("actuator").extend(second.find("actuator"))
    return ET.tostring(root, encoding="unicode")


class SharedBiped(Biped):
    """One of the two robots. It starts at `home` (x, y, heading), and leaves the rest
    of the world as it is when it does."""
    home = (0.0, 0.0, 0.0)

    def reset(self, joint_pos=None, lift=0.0, *, roll=0.0, pitch=0.0, velocity=(0.0, 0.0), joint_vel=None):
        m, d = self.model, self.data
        x, y, heading = self.home
        root = m.jnt_qposadr[m.body_jntadr[self._torso]]        # position, then orientation
        own = m.body_rootid[m.dof_bodyid] == self._torso
        d.qvel[own] = d.qacc_warmstart[own] = 0
        d.qvel[np.flatnonzero(own)[:2]] = velocity
        if joint_vel is not None:
            d.qvel[self._qvel] = joint_vel
        self.set_push((0, 0, 0))
        turn = np.zeros(4)
        mujoco.mju_euler2Quat(turn, np.array([heading, pitch, roll]), "zyx")
        d.qpos[root:root + 7] = x, y, m.qpos0[root + 2], *turn
        q = self.nominal if joint_pos is None else np.asarray(joint_pos, dtype=float)
        d.qpos[self._qpos] = q
        self.set_targets(q)
        self.mean_power = self.mean_square_torque = 0.0
        mujoco.mj_forward(m, d)
        d.qpos[root + 2] += lift - self.lowest_foot_point()
        mujoco.mj_forward(m, d)


def two_robots(cfg, objects=()):
    if cfg["variant"]["planar"]:
        raise ValueError("two planar robots cannot share a world")
    model = mujoco.MjModel.from_xml_string(build_shared_xml(cfg, objects))
    world = model, mujoco.MjData(model)
    return [SharedBiped(cfg, world=world, prefix=prefix) for prefix in TOUCH]
