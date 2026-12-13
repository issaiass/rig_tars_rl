# TARS Walk Viewer

<p align="center">
<img src = "imgs/view_walk_photo.png?raw=true" width="480"/>
</p>

<details open>
<summary> <b>Brief Review</b></summary>

`rl/view_walk.py` opens TARS in the MuJoCo viewer and walks it forward or turns it in place. It can also save the walk as an animated GIF without opening a window.

- The walk runs the firmware C controller (`main/boards/tars/tars_ctrl.c`), compiled as a shared library, so the simulated robot uses the same gait code as the real robot.
- The GIF recorder (`sim/gif_recorder.py`) is generic: it works with any MuJoCo model.
- The forward gait is the v9 gait from the firmware (`tars_gait_fwd_v9`).

</details>

<details open>
<summary> <b>Requirements</b></summary>

- Python 3.11 and a C compiler (`cc`), used to build the controller library on first run.
- The packages in `requirements.txt` (`mujoco`, `numpy`, `Pillow`, and the others listed there).
- `uv` to run the scripts, as in the rest of the project.

</details>

<details open>
<summary> <b>Using the Package</b></summary>

NOTE: run every command from the `tars_rl/` folder.

- Create the environment and install the dependencies (once):
~~~
    cd tars_rl
    uv venv --python 3.11
    uv pip install -r requirements.txt
~~~
- Load the TARS model without walking:
~~~
    uv run python -m mujoco.viewer --mjcf=model/tars.xml
~~~
- Open the viewer and walk forward for 60 seconds (default):
~~~
    uv run python rl/view_walk.py
~~~
- Walk forward for 30 seconds:
~~~
    uv run python rl/view_walk.py --cmd 20,0 --T 30
~~~
- Use another MJCF model:
~~~
    uv run python rl/view_walk.py --xml model/tars_f20.xml
~~~
- Save a GIF without opening the viewer (default: 10 fps, 320×240, 64 colours, about 1.2 MB for 10 s):
~~~
    uv run python rl/view_walk.py --gif doc/imgs/view_walk.gif --T 10
~~~
- Save a GIF under a size limit (shrinks frames and colours until the file fits):
~~~
    uv run python rl/view_walk.py --gif doc/imgs/view_walk.gif --T 10 --max-kb 500
~~~
- Fast-forward the GIF 2× (same motion in half the frames):
~~~
    uv run python rl/view_walk.py --gif doc/imgs/view_walk.gif --T 10 --speed 2
~~~

If you use the environment activated, replace `uv run python` with `python` after running `source .venv/bin/activate`.

</details>

<details open>
<summary> <b>Command-line options</b></summary>

| Option | Default | Meaning |
|---|---|---|
| `--cmd` | `20,0` | Forward and turn command `vx,vyaw` in servo counts |
| `--T` | `60` | Episode length in seconds |
| `--xml` | `model/tars.xml` | MJCF model to load |
| `--gif` | none | Save an offscreen GIF to this path instead of opening the viewer |
| `--fps` | `10` | GIF frames per second |
| `--size` | `320x240` | GIF frame size in pixels |
| `--colors` | `64` | GIF colours per frame (fewer = smaller file) |
| `--speed` | `1.0` | GIF playback speed; `2` fast-forwards 2× |
| `--max-kb` | none | Shrink the GIF until it is at most this size in KB |
| `--azimuth` | `225` | GIF camera angle in degrees (`225` front, `45` back, `90` side) |
| `--elevation` | `-10` | GIF camera elevation in degrees |
| `--distance` | `0.35` | GIF camera distance in metres |

</details>

<details open>
<summary> <b>How it works</b></summary>

1. The script reads the options and builds the controller with the v9 forward gait, copied from `main/boards/tars/tars_gait_params_v9.h`.
2. It creates the simulation environment (`sim/tars_env.py`) with a fixed seed, no randomisation, no pushes, and no early termination, so every run is the same.
3. It resets the controller and environment and feeds the simulated IMU to the controller.
4. Each control step, the controller turns the command and the IMU gyro into three targets (left hip, right hip, lift). The script scales them to actions and steps the simulation.
5. With a window, the viewer is updated each step and paced to real time. With `--gif`, frames are rendered offscreen and saved by `sim/gif_recorder.py`.

| Value or function | Source |
|---|---|
| `TarsEnv`, `DT` | `sim/tars_env.py:140`, `sim/tars_env.py:22` |
| `CController` and gait order (`NAMES`) | `sim/c_in_loop.py:36`, `sim/c_in_loop.py:37` |
| `HIP`, `LIFT` (servo scaling) | `rl/test_c_loop.py:14` |
| Forward gait values | `main/boards/tars/tars_gait_params_v9.h:7` |
| Gait parameter meanings and units | `main/boards/tars/tars_ctrl.h:28-32` |
| Get-up settings used as placeholders | `main/boards/tars/tars_ctrl.h:37-40`, `rl/test_c_loop.py:17` |

</details>

<details open>
<summary> <b>Project Tree</b></summary>

```sh
tars_rl/
├── model
│   └── tars.xml
├── rl
│   └── view_walk.py
├── sim
│   ├── c_in_loop.py
│   ├── gif_recorder.py
│   └── tars_env.py
└── doc
    ├── view_walk.md
    └── imgs
        ├── view_walk.gif
        └── view_walk_photo.png
```

</details>

<details open>
<summary> <b>Results</b></summary>

<p align="center">
<img src = "imgs/view_walk.gif?raw=true" width="480"/>
</p>

<p align="center">
  <a href="https://youtu.be/Dm4qPbbA2HI">
    <img src="https://img.youtube.com/vi/Dm4qPbbA2HI/0.jpg" alt="TARS walk in MuJoCo">
  </a>
</p>


</details>

<details open>
<summary> <b>Issues</b></summary>

- The GIF is shown at 480 px, but the file is 320×240 or smaller, so it looks soft when enlarged. Render at a larger `--size` for a sharper GIF.
- The robot is dark against the default floor lighting, which makes details hard to see in the GIF.
- Only the forward gait is loaded. A turn command such as `--cmd 0,10` makes the robot stand still, because the turn gait is not loaded.

</details>

<details open>
<summary> <b>Future Work</b></summary>

- Load the turn and backward gaits from `tars_gait_params_v9.h`.
- Add lighting and camera presets for the GIF.
- Use `sim/gif_recorder.py` with other MuJoCo robots.

</details>

<details open>
<summary> <b>Contributing</b></summary>

Your contributions are always welcome. Please fork the repository, make your changes, and open a pull request.

</details>

<details open>
<summary> <b>Having Problems?</b></summary>

- **The window closes after a few seconds.** The loop was not paced to real time. Check that the `time.sleep(DT)` line in `walk()` is still there.
- **The robot stands still.** The forward gait was not loaded. A forward command only walks when the controller has a forward gait, so check `make_controller()` and `FWD_GAIT_V9`.
- **`ModuleNotFoundError: No module named 'mujoco'`.** The command is using a Python without the project packages. Run `uv pip install -r requirements.txt` in `tars_rl/`, then run the script with `uv run`.
- **A `cc` error on the first run.** The controller library is built with the system C compiler. Install a compiler, for example `sudo apt install build-essential` on Ubuntu.
- **No display on a remote machine.** Use `--gif` to render offscreen, or set `MUJOCO_GL=egl` before running.

</details>

<details open>
<summary> <b>License</b></summary>

This file is part of the RIG-TARS repository, which is licensed under the Apache License, Version 2.0 (see the root `README.md`).

</details>
