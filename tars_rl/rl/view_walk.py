"""Walk TARS in the MuJoCo viewer using the firmware C controller.

The script loads the TARS MJCF model, drives its joints with the forward gait of the
firmware C controller (through ``CController``), and steps the simulation in real time
inside the MuJoCo passive viewer.

Usage
-----
Run from the ``tars_rl/`` folder::

    uv run python rl/view_walk.py [--cmd 20,0] [--T 60] [--xml model/tars.xml]

Inputs
------
Command-line arguments (see ``parse_args``)
    cmd : str, default "20,0"
        Forward and turn command "vx,vyaw" in servo counts.
    T : float, default 60.0
        Episode length in seconds.
    xml : pathlib.Path, default ``model/tars.xml``
        MJCF model file loaded by the simulator.
    gif : pathlib.Path, default None
        If set, render the walk offscreen into this GIF file and open no window.

Outputs
-------
MuJoCo viewer window
    Live view of the robot walking. The script returns exit code 0 when the viewer
    window is closed or the episode length ``T`` is reached.
GIF file (with ``--gif``)
    Animated walk saved at the given path.

Examples
--------
Walk forward for 30 seconds::

    >>> # uv run python rl/view_walk.py --cmd 20,0 --T 30

Turning is not supported yet: only the forward gait is loaded, so ``--cmd 0,10`` stands still.
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # tars_rl/ folder, parent of rl/
sys.path.insert(0, str(ROOT / "sim"))  # makes sim/ modules importable
sys.path.insert(0, str(ROOT / "rl"))  # makes rl/ modules importable

# Sources: tars_env.py:140 TarsEnv, tars_env.py:22 DT; c_in_loop.py:36 CController; test_c_loop.py:14 HIP, LIFT
from c_in_loop import CController  # noqa: E402
from gif_recorder import record_gif  # noqa: E402
from tars_env import DT, TarsEnv  # noqa: E402
from test_c_loop import HIP, LIFT  # noqa: E402

DEFAULT_MODEL = ROOT / "model" / "tars.xml"  # default MJCF file (same as tars_env.py:17 XML)
DEFAULT_CMD = "20,0"  # default vx,vyaw command in servo counts (see parse_command)
DEFAULT_SECONDS = 60.0  # default episode length in seconds (see make_env)

# Forward gait tars_gait_fwd_v9 from main/boards/tars/tars_gait_params_v9.h:7.
# Values are in the order of CController.NAMES (c_in_loop.py:37), which matches tars_ctrl.c:21.
# Meanings and units are from tars_ctrl.h:28-32; update when the firmware gait changes.
FWD_GAIT_V9 = [
    0.04045756,  # q0: hip pattern offset [rad]
    -0.03237862,  # a1: hip pattern, first harmonic cosine term [rad]
    -0.1813714,  # b1: hip pattern, first harmonic sine term [rad]
    0.0,  # a2: hip pattern, second harmonic cosine term [rad]
    0.0,  # b2: hip pattern, second harmonic sine term [rad]
    0.003341384,  # z0: lift pattern offset [m]
    -0.003807772,  # c1: lift pattern, first harmonic cosine term [m]
    0.0005028,  # d1: lift pattern, first harmonic sine term [m]
    -0.0008971671,  # c2: lift pattern, second harmonic cosine term [m]
    -0.0006089089,  # d2: lift pattern, second harmonic sine term [m]
    1.512238,  # f: gait frequency [Hz]
    -0.1611855,  # kp_h: hip feedback on torso tilt [rad/rad]
    -0.01880333,  # kd_h: hip feedback on torso rate [rad/(rad/s)]
    -0.006562697,  # kp_z: lift feedback on torso tilt [m/rad]
    -0.001202228,  # kd_z: lift feedback on torso rate [m/(rad/s)]
]

NO_GETUP_KEYFRAMES = np.zeros(28)  # placeholder get-up table: 2 * 14 zeros, unused while walking (test_c_loop.py:28)
GETUP_KEYFRAME_COUNT = 14  # keyframes per joint for the get-up table (test_c_loop.py:28)
GETUP_TIMEOUT_S = 7.0  # seconds covered by the get-up keyframes (tars_ctrl.h:37; test_c_loop.py:17)
GETUP_RATE = 8.0  # max hip speed during get-up stage 1 in rad/s (tars_ctrl.h:40; test_c_loop.py:17)
RESET_KP = 2.0  # controller gain used at reset (test_c_loop.py:37)
IMU_DT = 0.01  # IMU sample period in seconds (test_c_loop.py:38)


def parse_args():
    """Read the command-line options.

    Parameters
    ----------
    None
        Reads ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        Attributes used by the rest of the script:

        cmd : str
            Forward and turn command, parsed by ``parse_command``.
        T : float
            Episode length in seconds, used by ``make_env``.
        xml : pathlib.Path
            Model file, used by ``make_env``.

    Examples
    --------
    >>> args = parse_args()  # doctest: +SKIP
    >>> args.cmd
    '20,0'
    """
    parser = argparse.ArgumentParser(description="Walk TARS in the MuJoCo viewer.")  # CLI help header
    parser.add_argument("--cmd", default=DEFAULT_CMD, help='forward and turn command "vx,vyaw" in servo counts')
    parser.add_argument("--T", type=float, default=DEFAULT_SECONDS, help="episode length in seconds")
    parser.add_argument("--xml", type=Path, default=DEFAULT_MODEL, help="MJCF model to load")
    parser.add_argument(
        "--gif", type=Path, default=None, help="save an offscreen GIF to this path instead of opening the viewer"
    )
    parser.add_argument(
        "--azimuth", type=float, default=225.0, help="GIF camera angle in degrees (225 = front, 45 = back)"
    )
    parser.add_argument("--elevation", type=float, default=-10.0, help="GIF camera elevation in degrees")
    parser.add_argument("--distance", type=float, default=0.35, help="GIF camera distance in metres")
    parser.add_argument("--fps", type=int, default=10, help="GIF frames per second")
    parser.add_argument("--size", type=parse_size, default=(320, 240), help='GIF frame size "WIDTHxHEIGHT"')
    parser.add_argument("--colors", type=int, default=64, help="GIF colours per frame (fewer = smaller file)")
    parser.add_argument("--speed", type=float, default=1.0, help="GIF playback speed; 2 = fast-forward 2x")
    parser.add_argument("--max-kb", type=float, default=None, help="shrink the GIF until it is at most this size in KB")
    return parser.parse_args()


def parse_size(text):
    """Parse a "WIDTHxHEIGHT" string.

    Parameters
    ----------
    text : str
        Frame size such as ``"320x240"``.

    Returns
    -------
    tuple of int
        ``(width, height)`` in pixels.

    Examples
    --------
    >>> parse_size("320x240")
    (320, 240)
    """
    width, height = (int(v) for v in text.lower().split("x"))
    return width, height


def parse_command(text):
    """Split a "vx,vyaw" string into two floats.

    Parameters
    ----------
    text : str
        Command string such as ``"20,0"``. The first value is forward speed,
        the second is turn rate, both in servo counts.

    Returns
    -------
    tuple of float
        ``(vx, vyaw)``, passed to ``CController.step`` as the command.

    Examples
    --------
    >>> parse_command("20,0")
    (20.0, 0.0)
    """
    vx, vyaw = (float(v) for v in text.split(","))  # split the string and convert both values
    return vx, vyaw


def make_controller():
    """Build the firmware C controller with the v9 forward gait.

    Parameters
    ----------
    None
        Uses the module constants ``FWD_GAIT_V9`` and the get-up settings.

    Returns
    -------
    CController
        Controller with the forward gait loaded and the get-up table set to zeros.

    Examples
    --------
    >>> ctl = make_controller()  # doctest: +SKIP
    """
    gait = {"F": dict(zip(CController.NAMES, FWD_GAIT_V9, strict=True))}  # pair each name with its value
    getup = (NO_GETUP_KEYFRAMES, GETUP_KEYFRAME_COUNT, GETUP_TIMEOUT_S, GETUP_RATE)  # get-up table settings
    return CController(gait, getup)


def make_env(args):
    """Create the MuJoCo walking environment.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line options. Uses:

        T : float
            Episode length in seconds, converted to ``max_steps`` with ``DT``.
        xml : pathlib.Path
            Model file passed to the simulator as a string.

    Returns
    -------
    TarsEnv
        Environment with a fixed seed, no domain randomisation, no pushes and no
        early termination, so the viewer shows one clean walk.

    Examples
    --------
    >>> env = make_env(parse_args())  # doctest: +SKIP
    """
    return TarsEnv(
        seed=0,  # fixed seed for repeatable runs
        task="walk",  # walking task (not get-up)
        hip_scale=HIP,  # servo-to-radian scale for the hips (test_c_loop.py:14)
        lift_scale=LIFT,  # servo-to-metre scale for the lift (test_c_loop.py:14)
        max_steps=int(args.T / DT),  # number of simulation steps in the episode
        randomize=False,  # no domain randomisation
        difficulty=1.0,  # nominal difficulty
        cmd_fixed=(0, 0),  # environment's own (vx, vyaw) held for the episode; unused here, cmd goes to ctl.step
        no_terminate=True,  # never end the episode early, even after a fall (tars_env.py:110)
        push_prob_per_s=0.0,  # no random pushes (tars_env.py:106)
        obs_q_mode="cmd",  # observations use the previous commanded targets, no servo read-back (tars_env.py:120)
        xml=str(args.xml),  # model file path
    )


def start(ctl, env):
    """Reset the controller and environment and connect the IMU to the controller.

    Parameters
    ----------
    ctl : CController
        Controller to reset. Its gain is set from the environment filter.
    env : TarsEnv
        Environment to reset. Its IMU samples are passed to ``ctl`` through ``imu_hook``.

    Returns
    -------
    None
        Changes ``ctl`` and ``env`` in place.

    Examples
    --------
    >>> start(make_controller(), make_env(parse_args()))  # doctest: +SKIP
    """
    ctl.reset(RESET_KP)  # reset the controller with the start gain
    # The IMU hook must be installed before reset so the controller's filter starts from settled samples.
    env.imu_hook = lambda acc, gyr: ctl.imu(acc, gyr, IMU_DT)  # feed accelerometer and gyro to the controller
    env.reset()  # reset the simulation and run the first IMU samples
    ctl.set_kp(env.filter.kp)  # copy the environment's filter gain into the controller


def advance(ctl, env, cmd):
    """Advance the simulation by one control step.

    Parameters
    ----------
    ctl : CController
        Produces the joint targets from the IMU gyro and the command.
    env : TarsEnv
        Simulation stepped with the joint targets.
    cmd : tuple of float
        ``(vx, vyaw)`` command in servo counts.

    Returns
    -------
    None
        Changes ``env`` in place.

    Examples
    --------
    >>> advance(ctl, env, (20.0, 0.0))  # doctest: +SKIP
    """
    ql, qr, z, _ = ctl.step(env.imu_gyro, DT, *cmd)  # left hip, right hip, lift targets; state is unused
    env.step(np.array([ql / HIP, qr / HIP, z / LIFT]))  # convert targets to normalised actions and step


def walk(viewer, ctl, env, cmd):
    """Step the controller and environment in real time and update the viewer.

    Parameters
    ----------
    viewer : mujoco.viewer.Handle
        Passive viewer. The loop stops when its window is closed.
    ctl : CController
        Produces the joint targets from the IMU gyro and the command.
    env : TarsEnv
        Simulation stepped with the joint targets.
    cmd : tuple of float
        ``(vx, vyaw)`` command in servo counts, from ``parse_command``.

    Returns
    -------
    None
        Runs until the episode ends or the viewer window is closed.

    Examples
    --------
    >>> walk(viewer, ctl, env, (20.0, 0.0))  # doctest: +SKIP
    """
    for _ in range(env.max_steps):  # one iteration per simulation step
        if not viewer.is_running():  # stop when the window is closed
            return
        advance(ctl, env, cmd)
        viewer.sync()  # draw the new simulation state
        # Pace to real time; without this the episode finishes in seconds and closes the window.
        time.sleep(DT)


def follow_base(data):
    """Return the camera target that follows the robot base.

    Parameters
    ----------
    data : mujoco.MjData
        Simulation state. The first two generalised coordinates are the base x and y.

    Returns
    -------
    numpy.ndarray
        ``[x, y, 0.06]``, a point slightly above the floor.

    Examples
    --------
    >>> follow_base(env.d)  # doctest: +SKIP
    """
    return np.array([data.qpos[0], data.qpos[1], 0.06])


def main():
    """Run the walk demo from the command line.

    Parameters
    ----------
    None
        Reads the options with ``parse_args``.

    Returns
    -------
    None
        Opens the viewer and walks until the episode ends or the window is closed.
        With ``--gif``, writes the GIF instead and opens no window.

    Examples
    --------
    >>> # uv run python rl/view_walk.py --cmd 20,0 --T 30
    >>> # uv run python rl/view_walk.py --gif docs/imgs/walk.gif --T 10
    """
    args = parse_args()  # read --cmd, --T, --xml and --gif
    cmd = parse_command(args.cmd)  # turn "vx,vyaw" into two floats
    ctl = make_controller()  # firmware controller with the v9 gait
    env = make_env(args)  # simulation environment
    start(ctl, env)  # reset both and connect the IMU
    if args.gif is not None:
        kb = record_gif(
            env.m,
            env.d,
            lambda: advance(ctl, env, cmd),
            args.gif,
            n_steps=env.max_steps,
            dt=DT,
            fps=args.fps,
            size=args.size,
            colors=args.colors,
            speed=args.speed,
            max_kb=args.max_kb,
            azimuth=args.azimuth,
            elevation=args.elevation,
            distance=args.distance,
            lookat=follow_base,
        )
        print(f"saved {args.gif} ({kb:.0f} KB)")
        return
    # env.m is the compiled MuJoCo model and env.d its data (tars_env.py:145-146).
    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
        walk(viewer, ctl, env, cmd)


if __name__ == "__main__":
    main()
