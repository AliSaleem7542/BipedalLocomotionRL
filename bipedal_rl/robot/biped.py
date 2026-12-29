"""Simulated biped: the only module that touches MuJoCo indices.

Callers see joints in `joint_names` order and torso quantities read from body
poses, so the same code works for 6 joints, 8 joints (hip roll) and planar mode.
"""
import mujoco
import numpy as np

from .build_model import build_xml
from .config import SIDES, joint_names, load_config


class Biped:
    def __init__(self, cfg=None, objects=(), world=None, prefix=""):
        """`world` (model, data) is one shared with another robot, in which the parts of
        this one are called prefix + name (see shared.py). By default it has its own."""
        self.cfg = cfg if cfg is not None else load_config()
        if world is None:
            model = mujoco.MjModel.from_xml_string(build_xml(self.cfg, objects))
            world = model, mujoco.MjData(model)
        self.model, self.data = world
        m = self.model

        self.joint_names = joint_names(self.cfg)
        self.num_joints = len(self.joint_names)
        joints = [m.joint(prefix + n).id for n in self.joint_names]
        self._qpos = m.jnt_qposadr[joints]
        self._qvel = m.jnt_dofadr[joints]
        self._act = np.array([m.actuator(prefix + n).id for n in self.joint_names])
        self.joint_low, self.joint_high = m.jnt_range[joints].T.copy()
        self.nominal = np.radians(
            [self.cfg["joints"][n.split("_", 1)[1]]["nominal"] for n in self.joint_names])

        self._torso = m.body(f"{prefix}torso").id
        self._floor = m.geom("floor").id
        self._feet = {m.geom(f"{prefix}{s}_foot").id: i for i, s in enumerate(SIDES)}
        # On the floor may be: its feet, and whatever is not a part of this robot.
        self._allowed_contacts = m.body_rootid[m.geom_bodyid] != self._torso
        self._allowed_contacts[[*self._feet]] = True
        self._root_z = 1 if self.cfg["variant"]["planar"] else 2
        self.total_mass = float(m.body_subtreemass[self._torso])
        self.substeps = round(self.cfg["physics"]["control_period"] / m.opt.timestep)

        self.reset()
        self.nominal_height = self.torso_height

    # -- simulation ---------------------------------------------------------
    def reset(self, joint_pos=None, lift=0.0, *, roll=0.0, pitch=0.0,
              velocity=(0.0, 0.0), joint_vel=None):
        """Start with the lowest foot point `lift` metres above the floor.

        Upright, nominal and motionless unless told otherwise. `velocity` is the
        horizontal world velocity. Planar mode ignores sideways components.
        """
        mujoco.mj_resetData(self.model, self.data)
        if self.cfg["variant"]["planar"]:
            self.data.qpos[2] = pitch
            self.data.qvel[0] = velocity[0]
        else:
            cr, sr = np.cos(roll / 2), np.sin(roll / 2)
            cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
            self.data.qpos[3:7] = cp * cr, cp * sr, sp * cr, -sp * sr
            self.data.qvel[:2] = velocity
        if joint_vel is not None:
            self.data.qvel[self._qvel] = joint_vel
        self.mean_power = 0.0
        self.mean_square_torque = 0.0
        q = self.nominal if joint_pos is None else np.asarray(joint_pos, dtype=float)
        self.data.qpos[self._qpos] = q
        self.set_targets(q)
        mujoco.mj_forward(self.model, self.data)
        self.data.qpos[self._root_z] += lift - self.lowest_foot_point()
        mujoco.mj_forward(self.model, self.data)

    def set_state(self, qpos, qvel):
        """Any position and velocity; the motors hold the joint angles. Not for planar mode."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:self._qpos.max() + 1] = qpos
        self.data.qpos[self._qpos] = np.clip(self.data.qpos[self._qpos], self.joint_low, self.joint_high)
        self.data.qvel[:self._qvel.max() + 1] = qvel
        self.set_targets(self.joint_pos)
        mujoco.mj_forward(self.model, self.data)
        self.lift_out_of_floor()

    def overlaps_itself(self):
        """True if a leg is inside the body or inside its own foot."""
        contact = self.data.contact
        own = ~(contact.geom == self._floor).any(axis=1)
        return bool(contact.dist[own].min(initial=0.0) < -1e-3)

    def lift_out_of_floor(self):
        """Raise the robot until no part of it is below the floor."""
        for _ in range(5):
            contact = self.data.contact
            depth = -contact.dist[(contact.geom == self._floor).any(axis=1)].min(initial=0.0)
            if depth < 1e-5:
                return
            self.data.qpos[self._root_z] += depth
            mujoco.mj_forward(self.model, self.data)

    def set_targets(self, angles):
        """Desired joint angles (rad), limited to the joint ranges."""
        self.data.ctrl[self._act] = np.clip(angles, self.joint_low, self.joint_high)

    def step(self, substeps=None):
        """Advance one control period, or the given number of physics steps.

        A control period also measures motor effort at every physics step.
        """
        m, d = self.model, self.data
        if substeps is not None:
            mujoco.mj_step(m, d, substeps)
        else:
            power = square = 0.0
            for _ in range(self.substeps):
                mujoco.mj_step(m, d)
                torque = d.actuator_force
                power += np.abs(torque * d.actuator_velocity).sum()
                square += torque @ torque
            self.mean_power = float(power) / self.substeps
            self.mean_square_torque = float(square) / self.substeps
        # mj_step leaves poses, contacts and forces one physics step behind the
        # joint angles. Recompute them so that every reading is simultaneous.
        mujoco.mj_forward(m, d)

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

    @property
    def heading_velocity(self):
        """(forward, left) speed along the floor, relative to where the torso faces."""
        rot = self.data.xmat[self._torso].reshape(3, 3)
        x, y = rot[0, 0], rot[1, 0]
        norm = np.hypot(x, y) or 1.0
        vx, vy, _ = rot @ self.torso_velocity[0]
        return np.array([x * vx + y * vy, x * vy - y * vx]) / norm

    @property
    def heading(self):
        """Direction (rad) the torso faces along the floor; positive to the left of +x."""
        rot = self.data.xmat[self._torso].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def foot_speeds(self):
        """Horizontal speed (m/s) of the (left, right) foot centre."""
        v, speeds = np.zeros(6), np.zeros(2)
        for geom, i in self._feet.items():
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, geom, v, 0)
            speeds[i] = np.hypot(v[3], v[4])
        return speeds

    def capture_offset(self):
        """Horizontal distance (m) from the capture point to the midpoint of the feet.

        The capture point, com + velocity * sqrt(height / g), is where a foot must
        be placed for the robot to come to rest (linear inverted pendulum).
        """
        m, d = self.model, self.data
        mujoco.mj_subtreeVel(m, d)
        com = d.subtree_com[self._torso]
        fall_time = np.sqrt(max(com[2], 0.0) / self.cfg["physics"]["gravity"])
        point = com[:2] + d.subtree_linvel[self._torso, :2] * fall_time
        feet = d.geom_xpos[list(self._feet), :2].mean(axis=0)
        return float(np.hypot(*(point - feet)))

    def lowest_foot_point(self):
        """Height of the lowest foot corner above the floor."""
        d, m = self.data, self.model
        return min(d.geom_xpos[g, 2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g]
                   for g in self._feet)

    # -- contact ------------------------------------------------------------
    def foot_forces(self):
        """Vertical floor force (N) on the (left, right) foot."""
        d = self.data
        forces = np.zeros(2)
        if d.ncon:
            # With MuJoCo's pyramidal friction cones, a contact's normal force is
            # the sum of its 4 edge forces (condim 3). This equals the result of
            # mj_contactForce without a Python call per contact.
            address = d.contact.efc_address
            # A contact at exactly zero depth has no force. Loose objects do not count.
            active = (address >= 0) & (d.contact.geom == self._floor).any(axis=1)
            edges = address[active, None] + np.arange(4)
            normal = d.efc_force[edges].sum(axis=1)
            geoms = d.contact.geom[active]
            for geom, i in self._feet.items():
                forces[i] = normal[(geoms == geom).any(axis=1)].sum()
        return forces

    def body_touches_floor(self):
        """True if anything other than a foot is on the floor."""
        if not self.data.ncon:
            return False
        geoms = self.data.contact.geom
        geoms = geoms[(geoms == self._floor).any(axis=1)]   # not robot against object
        return not self._allowed_contacts[geoms].all()
