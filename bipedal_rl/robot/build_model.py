"""Turn the robot configuration into a MuJoCo XML (MJCF) model.

Geoms come in two kinds:
  * collision geoms (group 3, hidden by default) carry all mass and contact;
  * visual geoms (group 1) are massless decoration, free to restyle without
    changing the physics.
"""
import math
import xml.etree.ElementTree as ET

from .config import SIDES, leg_joints

# Flexion-positive rotation axes (x forward, y left, z up).
PITCH_AXIS = {"hip_pitch": (0, -1, 0), "knee": (0, 1, 0), "ankle": (0, -1, 0)}


def _add(parent, tag, **attrs):
    """Append an element; sequences become space-separated numbers."""
    def fmt(v):
        return " ".join(f"{x:.6g}" for x in v) if isinstance(v, (list, tuple)) else str(v)
    return ET.SubElement(parent, tag, {k.rstrip("_"): fmt(v) for k, v in attrs.items()})


def nominal_hip_height(cfg) -> float:
    joints, leg = cfg["joints"], cfg["leg"]
    hip = math.radians(joints["hip_pitch"]["nominal"])
    knee = math.radians(joints["knee"]["nominal"])
    return (leg["thigh"]["length"] * math.cos(hip)
            + leg["shank"]["length"] * math.cos(knee - hip)
            + cfg["foot"]["ankle_height"])


def build_xml(cfg, objects=()) -> str:
    """`objects` are loose things on the floor, for the simulator only. Each has a
    name, type (sphere or box), size (radius or half lengths), mass and pos (x, y)."""
    physics = cfg["physics"]
    root = ET.Element("mujoco", model="biped")
    _add(root, "compiler", angle="degree", autolimits="true")
    option = _add(root, "option", timestep=physics["timestep"], integrator="implicitfast",
                  gravity=(0, 0, -physics["gravity"]))
    # By default MuJoCo silently resets a diverged simulation. Keep the bad state
    # so that fall detection can report it.
    _add(option, "flag", autoreset="disable")
    visual = _add(root, "visual")
    _add(visual, "headlight", ambient=(0.35, 0.35, 0.38), diffuse=(0.3, 0.3, 0.3),
         specular=(0.1, 0.1, 0.1))
    _add(visual, "global", offwidth=1280, offheight=960, azimuth=135, elevation=-15)
    _add(visual, "rgba", haze=(0.06, 0.07, 0.10, 1))
    _add(visual, "quality", shadowsize=2048)
    _add(root, "statistic", center=(0, 0, 0.12), extent=0.45)

    default = _add(root, "default")
    collision = _add(default, "default", class_="collision")
    # Robot parts touch the floor but not each other.
    _add(collision, "geom", group=3, contype=0, conaffinity=1, condim=3,
         friction=(physics["friction"], 0.005, 0.0001), rgba=(0.3, 0.7, 1, 0.4))
    shape = _add(default, "default", class_="visual")
    _add(shape, "geom", group=1, contype=0, conaffinity=0, mass=0)

    _add_scene_assets(root)
    world = _add(root, "worldbody")
    _add(world, "light", pos=(0.6, -0.8, 1.8), dir=(-0.3, 0.4, -1), diffuse=(0.5, 0.5, 0.5),
         directional="true", castshadow="true")
    _add(world, "geom", name="floor", type="plane", size=(0, 0, 0.05), material="floor",
         contype=1, conaffinity=0, condim=3, friction=(physics["friction"], 0.005, 0.0001))

    _add_torso(world, cfg)
    for thing in objects:           # after the robot, whose indices stay the same
        _add_object(world, thing, physics["friction"])
    _add_actuators(root, cfg)
    if cfg["variant"].get("flexible"):     # robots saved before this variant lack the key
        _add_self_contacts(root, physics["friction"])
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def _add_scene_assets(root):
    asset = _add(root, "asset")
    _add(asset, "texture", type="skybox", builtin="gradient", rgb1=(0.10, 0.12, 0.17),
         rgb2=(0.02, 0.02, 0.04), width=256, height=256)
    _add(asset, "texture", name="grid", type="2d", builtin="flat", mark="edge",
         rgb1=(0.11, 0.13, 0.17), rgb2=(0.11, 0.13, 0.17), markrgb=(0.25, 0.29, 0.37),
         width=512, height=512)
    _add(asset, "material", name="floor", texture="grid", texrepeat=(10, 10),
         texuniform="true", reflectance=0.08)


def _add_torso(world, cfg):
    length, width, height = cfg["torso"]["size"]
    look = cfg["appearance"]
    torso = _add(world, "body", name="torso",
                 pos=(0, 0, nominal_hip_height(cfg) + height / 2))
    if cfg["variant"]["planar"]:
        _add(torso, "joint", name="root_x", type="slide", axis=(1, 0, 0))
        _add(torso, "joint", name="root_z", type="slide", axis=(0, 0, 1))
        _add(torso, "joint", name="root_pitch", type="hinge", axis=(0, 1, 0))
    else:
        _add(torso, "freejoint", name="root")
    _add(torso, "geom", name="torso", class_="collision", type="box",
         size=(length / 2, width / 2, height / 2), mass=cfg["torso"]["mass"])

    # Shell, waist band and head. Head collision is massless: the configured
    # torso mass already includes it.
    top = height / 2
    head = (0.012, 0, top + 0.012)
    _add(torso, "geom", class_="visual", type="ellipsoid", pos=(0, 0, 0.004),
         size=(length * 0.56, width * 0.54, height * 0.54), rgba=look["shell"])
    _add(torso, "geom", class_="visual", type="cylinder", pos=(0, 0, -height * 0.36),
         size=(width * 0.40, 0.009), rgba=look["frame"])
    _add(torso, "geom", name="head", class_="collision", type="sphere", pos=head,
         size=(0.03,), mass=0)
    _add(torso, "geom", class_="visual", type="ellipsoid", pos=head,
         size=(0.034, 0.032, 0.029), rgba=look["shell"])
    _add(torso, "geom", class_="visual", type="ellipsoid",
         pos=(head[0] + 0.036, 0, head[2] - 0.006), size=(0.018, 0.015, 0.005),
         rgba=look["accent"])
    for y in (-1, 1):
        _add(torso, "geom", class_="visual", type="sphere",
             pos=(head[0] + 0.024, y * 0.019, head[2] + 0.008), size=(0.0055,),
             rgba=look["eye"])

    for side in SIDES:
        _add_leg(torso, cfg, side)


def _add_object(world, thing, friction):
    size = thing["size"]
    height = thing.get("height", 0.0) + size[-1]      # its lowest point at `height`
    body = _add(world, "body", name=thing["name"], pos=(*thing["pos"], height))
    _add(body, "freejoint", name=thing["name"])
    # Touches the floor, the robot and other objects. condim 6 adds rolling
    # resistance, without which a ball would never stop.
    _add(body, "geom", name=thing["name"], type=thing["type"], size=size, mass=thing["mass"],
         group=1, contype=1, conaffinity=1, condim=6, friction=(friction, 0.002, 0.0004))


def _add_leg(torso, cfg, side):
    leg, foot, look = cfg["leg"], cfg["foot"], cfg["appearance"]
    out = 1 if side == "left" else -1
    thigh, shank = leg["thigh"], leg["shank"]

    def joint(body, name):
        spec = cfg["joints"][name]
        # Roll is mirrored so that positive always moves the foot outward.
        axis = (out, 0, 0) if name == "hip_roll" else PITCH_AXIS[name]
        _add(body, "joint", name=f"{side}_{name}", type="hinge", axis=axis,
             range=spec["range"], armature=cfg["motor"]["armature"])

    def segment(body, name, part):
        end = (0, 0, 0, 0, 0, -part["length"])
        _add(body, "geom", name=f"{side}_{name}", class_="collision", type="capsule",
             fromto=end, size=(part["radius"],), mass=part["mass"])
        _add(body, "geom", class_="visual", type="capsule", fromto=end,
             size=(part["radius"],), rgba=look["shell"])
        r = part["radius"] + 0.003   # motor housing at the top of the segment
        _add(body, "geom", class_="visual", type="cylinder",
             fromto=(0, -r, 0, 0, r, 0), size=(r,), rgba=look["frame"])

    thigh_body = _add(torso, "body", name=f"{side}_thigh",
                      pos=(0, out * leg["hip_spacing"] / 2, -cfg["torso"]["size"][2] / 2))
    # Joints of one body apply in order, so roll (if present) carries pitch.
    if "hip_roll" in leg_joints(cfg):
        joint(thigh_body, "hip_roll")
    joint(thigh_body, "hip_pitch")
    segment(thigh_body, "thigh", thigh)

    shank_body = _add(thigh_body, "body", name=f"{side}_shank", pos=(0, 0, -thigh["length"]))
    joint(shank_body, "knee")
    segment(shank_body, "shank", shank)

    foot_body = _add(shank_body, "body", name=f"{side}_foot", pos=(0, 0, -shank["length"]))
    joint(foot_body, "ankle")
    lx, ly, lz = foot["size"]
    centre = (foot["forward_offset"], 0, -foot["ankle_height"] + lz / 2)
    half = (lx / 2, ly / 2, lz / 2)
    _add(foot_body, "geom", name=f"{side}_foot", class_="collision", type="box",
         pos=centre, size=half, mass=foot["mass"])
    _add(foot_body, "geom", class_="visual", type="box", pos=centre, size=half,
         rgba=look["accent"])
    _add(foot_body, "geom", class_="visual", type="cylinder",
         fromto=(0, -0.012, 0, 0, 0.012, 0), size=(0.012,), rgba=look["frame"])


def _add_self_contacts(root, friction):
    """Parts that can reach each other once the legs fold. The thigh is stopped by its
    joint range instead, as neighbouring bodies do not collide in MuJoCo."""
    contact = _add(root, "contact")
    for side in SIDES:
        for a, b in (("torso", "shank"), ("torso", "foot"), ("head", "shank"), ("head", "foot"),
                     ("thigh", "foot")):
            first = a if a in ("torso", "head") else f"{side}_{a}"
            _add(contact, "pair", geom1=first, geom2=f"{side}_{b}", condim=3,
                 friction=(friction, friction, 0.005, 0.0001, 0.0001))


def _add_actuators(root, cfg):
    """PD motors: torque = clip(kp * (target - q) - kd * qdot, +-max_torque)."""
    motor = cfg["motor"]
    actuator = _add(root, "actuator")
    for side in SIDES:
        for name in leg_joints(cfg):
            low, high = (math.radians(a) for a in cfg["joints"][name]["range"])
            _add(actuator, "position", name=f"{side}_{name}", joint=f"{side}_{name}",
                 kp=motor["kp"], kv=motor["kd"], ctrlrange=(low, high),
                 forcerange=(-motor["max_torque"], motor["max_torque"]))
