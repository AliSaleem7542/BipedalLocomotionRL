"""Simulated biped: the only module that touches MuJoCo indices.

Callers see joints in `joint_names` order and torso quantities read from body
poses, so the same code works for 6 joints, 8 joints (hip roll) and planar mode.
"""
import mujoco
import numpy as np

from .build_model import build_xml
from .config import SIDES, joint_names, load_config


class Biped:
    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else load_config()
        self.model = mujoco.MjModel.from_xml_string(build_xml(self.cfg))
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.joint_names = joint_names(self.cfg)
        self.num_joints = len(self.joint_names)
        joints = [m.joint(n).id for n in self.joint_names]
        self._qpos = m.jnt_qposadr[joints]
        self._qvel = m.jnt_dofadr[joints]
        self._act = np.array([m.actuator(n).id for n in self.joint_names])
        self.joint_low, self.joint_high = m.jnt_range[joints].T.copy()
        self.nominal = np.radians(
            [self.cfg["joints"][n.split("_", 1)[1]]["nominal"] for n in self.joint_names])

        self._torso = m.body("torso").id
        self._floor = m.geom("floor").id
        self._feet = {m.geom(f"{s}_foot").id: i for i, s in enumerate(SIDES)}
        self._root_z = 1 if self.cfg["variant"]["planar"] else 2
        self.total_mass = float(m.body_mass.sum())
        self.substeps = round(self.cfg["physics"]["control_period"] / m.opt.timestep)

        self.reset()
        self.nominal_height = self.torso_height

    # -- simulation ---------------------------------------------------------
    def reset(self, joint_pos=None, lift=0.0):
        """Upright, motionless, soles `lift` metres above the floor."""
        mujoco.mj_resetData(self.model, self.data)
        q = self.nominal if joint_pos is None else np.asarray(joint_pos, dtype=float)
        self.data.qpos[self._qpos] = q
        self.set_targets(q)
        mujoco.mj_forward(self.model, self.data)
        self.data.qpos[self._root_z] += lift - self.lowest_foot_point()
        mujoco.mj_forward(self.model, self.data)

    def set_targets(self, angles):
        """Desired joint angles (rad), limited to the joint ranges."""
        self.data.ctrl[self._act] = np.clip(angles, self.joint_low, self.joint_high)

    def step(self, substeps=None):
        """Advance one control period, or the given number of physics steps."""
        mujoco.mj_step(self.model, self.data, self.substeps if substeps is None else substeps)

    def set_push(self, force):
        """World-frame force (N) at the torso centre; stays on until changed."""
        self.data.xfrc_applied[self._torso, :3] = force

    # -- state --------------------------------------------------------------
    @property
    def time(self):
        return self.data.time

    @property
    def joint_pos(self):
        return self.data.qpos[self._qpos].copy()

    @property
    def joint_vel(self):
        return self.data.qvel[self._qvel].copy()

    @property
    def torques(self):
        return self.data.actuator_force[self._act].copy()

    @property
    def torso_pos(self):
        return self.data.xpos[self._torso].copy()

    @property
    def torso_height(self):
        return float(self.data.xpos[self._torso, 2])

    @property
    def center_of_mass(self):
        return self.data.subtree_com[self._torso].copy()

    @property
    def gravity_dir(self):
        """Unit gravity vector in the torso frame; (0, 0, -1) when upright."""
        return -self.data.xmat[self._torso].reshape(3, 3)[2]

    @property
    def tilt(self):
        """Angle (rad) between the torso axis and vertical."""
        return float(np.arccos(np.clip(-self.gravity_dir[2], -1.0, 1.0)))

    @property
    def torso_velocity(self):
        """(linear, angular) torso velocity in the torso frame."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY,
                                 self._torso, v, 1)
        return v[3:], v[:3]

    def lowest_foot_point(self):
        """Height of the lowest foot corner above the floor."""
        d, m = self.data, self.model
        return min(d.geom_xpos[g, 2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]
                   for g in self._feet)

    # -- contact ------------------------------------------------------------
    def foot_forces(self):
        """Vertical floor force (N) on the (left, right) foot."""
        forces, wrench = np.zeros(2), np.zeros(6)
        for i, c in enumerate(self.data.contact[:self.data.ncon]):
            foot = self._feet.get(int(c.geom[1]), self._feet.get(int(c.geom[0])))
            if foot is not None:
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                forces[foot] += wrench[0]   # the floor normal is vertical
        return forces

    def body_touches_floor(self):
        """True if anything other than a foot is on the floor."""
        return any(self._feet.keys().isdisjoint(map(int, c.geom))
                   for c in self.data.contact[:self.data.ncon])
