"""Open the robot in the MuJoCo viewer. No learning and no policy is involved.

    python scripts/view_robot.py                 hold the nominal pose
    python scripts/view_robot.py --mode sweep    hang in the air, move each joint in turn
    python scripts/view_robot.py --mode limp     motors off: the robot collapses
    python scripts/view_robot.py --image a.png   save a picture instead of opening a window

Viewer keys: Enter resets, the four arrow keys push the robot.
Drag with the mouse to orbit; Ctrl + drag on a selected part pulls it.
In "hold" mode the Control panel sliders set the joint targets.
"""
import argparse
import math
import os
import threading
import time

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--mode", choices=["hold", "sweep", "limp"], default="hold")
parser.add_argument("--hip-roll", action="store_true", help="8-joint variant")
parser.add_argument("--planar", action="store_true", help="sideways motion locked")
parser.add_argument("--push", type=float, default=2.0, help="push force in newtons")
parser.add_argument("--seconds", type=float, help="close automatically")
parser.add_argument("--image", help="save one frame to this file and exit")
parser.add_argument("--collision", action="store_true", help="show collision shapes")
args = parser.parse_args()
if args.image:
    os.environ.setdefault("MUJOCO_GL", "egl")   # must be set before importing mujoco

import mujoco
import mujoco.viewer

from bipedal_rl.envs.terminations import fall_reason
from bipedal_rl.robot import Biped, load_config

KEY_ENTER = 257
PUSH_KEYS = {265: (1, 0), 264: (-1, 0), 263: (0, 1), 262: (0, -1)}   # up, down, left, right
PUSH_TIME = 0.1


def sweep_targets(robot, t):
    """Move one joint at a time, two seconds each."""
    target = robot.nominal.copy()
    i = int(t / 2) % robot.num_joints
    target[i] += 0.4 * math.sin(math.pi * t)
    return target


def save_image(robot):
    import matplotlib.image

    options = mujoco.MjvOption()
    if args.collision:
        options.geomgroup[1], options.geomgroup[3] = 0, 1
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0, 0, 0.12)
    camera.distance, camera.azimuth, camera.elevation = 0.55, 145, -12
    robot.step(100)
    with mujoco.Renderer(robot.model, 720, 960) as renderer:
        renderer.update_scene(robot.data, camera, options)
        matplotlib.image.imsave(args.image, renderer.render())
    print("saved", args.image)


def run_viewer(robot):
    in_air = args.mode == "sweep"
    lift = 0.10 if in_air else 0.0
    if in_air:
        robot.model.opt.gravity[:] = 0
    if args.mode == "limp":
        robot.model.actuator_gainprm[:] = 0
        robot.model.actuator_biasprm[:] = 0
    robot.reset(lift=lift)

    pressed = []   # filled by the viewer thread, handled between physics steps
    push_until, fallen, frames = 0.0, False, 0
    other_threads = set(threading.enumerate())
    with mujoco.viewer.launch_passive(robot.model, robot.data,
                                      key_callback=pressed.append) as viewer:
        if args.collision:
            viewer.opt.geomgroup[1], viewer.opt.geomgroup[3] = 0, 1
        opened = time.perf_counter()
        while viewer.is_running():
            tick = time.perf_counter()
            if args.seconds and tick - opened > args.seconds:
                break
            with viewer.lock():
                while pressed:
                    key = pressed.pop(0)
                    if key == KEY_ENTER:
                        robot.reset(lift=lift)
                        push_until, fallen = 0.0, False
                    elif key in PUSH_KEYS:
                        x, y = PUSH_KEYS[key]
                        robot.set_push([args.push * x, args.push * y, 0])
                        push_until = robot.time + PUSH_TIME
                if push_until and robot.time >= push_until:
                    robot.set_push([0, 0, 0])
                    push_until = 0.0
                if in_air:
                    robot.set_targets(sweep_targets(robot, robot.time))
                robot.step()
                reason = fall_reason(robot)
            if reason and not fallen:
                print(f"fall detected after {robot.time:.2f} s: {reason} (Enter to reset)")
            fallen = reason is not None
            viewer.sync()
            frames += 1
            time.sleep(max(0.0, 0.02 - (time.perf_counter() - tick)))
        elapsed = time.perf_counter() - opened
    # Let the viewer thread finish closing its window. Otherwise Python's exit can
    # shut GLFW down underneath it and crash.
    for thread in set(threading.enumerate()) - other_threads:
        thread.join(timeout=5)
    print(f"viewer closed: {frames} frames in {elapsed:.1f} s, simulated {robot.time:.1f} s")


if __name__ == "__main__":
    biped = Biped(load_config(hip_roll=args.hip_roll, planar=args.planar))
    save_image(biped) if args.image else run_viewer(biped)
