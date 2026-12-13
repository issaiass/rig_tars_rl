"""Walk TARS in the MuJoCo viewer using the firmware C controller.

Run from tars_rl/:  uv run python rl/view_walk.py [--cmd 20,0] [--T 60]
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'sim'))
sys.path.insert(0, str(ROOT / 'rl'))
# sim/tars_env.py: simulation environment (TarsEnv) and control timestep (DT)
from tars_env import TarsEnv, DT  # noqa: E402
# sim/c_in_loop.py: ctypes wrapper around the firmware C controller
from c_in_loop import CController  # noqa: E402
# rl/test_c_loop.py: servo scaling used to map controller output to env actions
from test_c_loop import HIP, LIFT  # noqa: E402

DEFAULT_MODEL = ROOT / 'model' / 'tars.xml'
DEFAULT_CMD = '20,0'
DEFAULT_SECONDS = 60.0

# Copy of main/boards/tars/tars_gait_params_v9.h:7 (tars_gait_fwd_v9), in CController.NAMES order (sim/c_in_loop.py:37); update if the firmware gait changes.
FWD_GAIT_V9 = [0.04045756, -0.03237862, -0.1813714, 0.0, 0.0, 0.003341384, -0.003807772, 0.0005028, -0.0008971671, -0.0006089089,
               1.512238, -0.1611855, -0.01880333, -0.006562697, -0.001202228]

NO_GETUP_KEYFRAMES = np.zeros(28)
GETUP_KEYFRAME_COUNT = 14
GETUP_TIMEOUT_S = 7.0
GETUP_RATE = 8.0
RESET_KP = 2.0
IMU_DT = 0.01


def parse_args():
    parser = argparse.ArgumentParser(description='Walk TARS in the MuJoCo viewer.')
    parser.add_argument('--cmd', default=DEFAULT_CMD, help='forward and turn command "vx,vyaw" in servo counts')
    parser.add_argument('--T', type=float, default=DEFAULT_SECONDS, help='episode length in seconds')
    parser.add_argument('--xml', type=Path, default=DEFAULT_MODEL, help='MJCF model to load')
    return parser.parse_args()


def parse_command(text):
    vx, vyaw = (float(v) for v in text.split(','))
    return vx, vyaw


def make_controller():
    gait = {'F': dict(zip(CController.NAMES, FWD_GAIT_V9))}
    getup = (NO_GETUP_KEYFRAMES, GETUP_KEYFRAME_COUNT, GETUP_TIMEOUT_S, GETUP_RATE)
    return CController(gait, getup)


def make_env(args):
    # Deterministic, with no pushes or early termination, so the viewer shows one clean walk.
    return TarsEnv(seed=0, task='walk', hip_scale=HIP, lift_scale=LIFT, max_steps=int(args.T / DT), randomize=False,
                   difficulty=1.0, cmd_fixed=(0, 0), no_terminate=True, push_prob_per_s=0.0, obs_q_mode='cmd', xml=str(args.xml))


def start(ctl, env):
    ctl.reset(RESET_KP)
    # The IMU hook must be installed before reset so the controller's filter starts from settled samples.
    env.imu_hook = lambda acc, gyr: ctl.imu(acc, gyr, IMU_DT)
    env.reset()
    ctl.set_kp(env.filter.kp)


def walk(viewer, ctl, env, cmd):
    for _ in range(env.max_steps):
        if not viewer.is_running():
            return
        ql, qr, z, _ = ctl.step(env.imu_gyro, DT, *cmd)
        env.step(np.array([ql / HIP, qr / HIP, z / LIFT]))
        viewer.sync()
        # Pace to real time; without this the episode finishes in seconds and closes the window.
        time.sleep(DT)


def main():
    args = parse_args()
    cmd = parse_command(args.cmd)
    ctl = make_controller()
    env = make_env(args)
    start(ctl, env)
    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
        walk(viewer, ctl, env, cmd)


if __name__ == '__main__':
    main()
