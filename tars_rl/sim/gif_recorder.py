"""Record any MuJoCo simulation to an animated GIF.

Works with any MJCF model: the caller provides the step function and the
camera settings, so this module does not depend on a specific robot.

Examples
--------
>>> record_gif(env.m, env.d, lambda: env.step(action), Path("out/run.gif"), n_steps=500, dt=0.01)  # doctest: +SKIP
"""

from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

# Size reductions tried in order when a size limit is given: (scale, frame stride, colour cap or None).
# A stride of 2 keeps every second frame and holds it twice as long, so the timing stays the same.
_SHRINK_STEPS = (
    (1.0, 1, None),
    (0.8, 1, None),
    (0.8, 1, 32),
    (0.6, 1, 32),
    (0.6, 2, 32),
    (0.5, 2, 16),
)


def record_gif(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    step: Callable[[], None],
    path: Path,
    n_steps: int,
    dt: float,
    fps: int = 10,
    size: tuple[int, int] = (320, 240),
    colors: int = 64,
    speed: float = 1.0,
    max_kb: float | None = None,
    azimuth: float = 225.0,
    elevation: float = -10.0,
    distance: float = 0.35,
    lookat: Callable[[mujoco.MjData], np.ndarray] | None = None,
) -> float:
    """Advance a simulation and save the frames as an animated GIF.

    Parameters
    ----------
    model : mujoco.MjModel
        Compiled model, used for the offscreen renderer.
    data : mujoco.MjData
        Simulation state, read after each call to ``step``.
    step : callable
        Function with no arguments that advances the simulation by one control step.
    path : pathlib.Path
        Output GIF file. Missing parent folders are created.
    n_steps : int
        Number of calls to ``step``.
    dt : float
        Duration of one ``step`` call in seconds.
    fps : int, default 10
        Frames per second of the GIF at real-time speed.
    size : tuple of int, default (320, 240)
        Frame width and height in pixels.
    colors : int, default 64
        Number of colours per frame. Fewer colours give a smaller file.
    speed : float, default 1.0
        Simulated seconds per playback second. Values above 1 fast-forward the motion.
    max_kb : float or None, default None
        If set, shrink the GIF (smaller frames, fewer colours, fewer frames) until it is at most this size.
        A warning is printed when even the smallest setting is too large.
    azimuth : float, default 225.0
        Camera angle around the subject in degrees.
    elevation : float, default -10.0
        Camera angle above (positive) or below (negative) the horizon in degrees.
    distance : float, default 0.35
        Camera distance from the subject in metres.
    lookat : callable or None, default None
        Function ``lookat(data)`` returning the ``(x, y, z)`` point the camera looks at each frame.
        If None, the camera keeps its default target.

    Returns
    -------
    float
        Size of the saved GIF in kilobytes.

    Examples
    --------
    >>> record_gif(env.m, env.d, env_step, Path("doc/imgs/walk.gif"), n_steps=600, dt=0.01)  # doctest: +SKIP
    """
    renderer = mujoco.Renderer(model, height=size[1], width=size[0])  # offscreen renderer, no window
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
    frame_every = max(1, round(speed / (fps * dt)))  # simulation steps between two saved frames
    frames = []
    for i in range(n_steps):
        step()
        if i % frame_every == 0:
            if lookat is not None:
                camera.lookat[:] = lookat(data)
            renderer.update_scene(data, camera=camera)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()

    if max_kb is None:
        return _save(frames, path, fps, colors, scale=1.0, stride=1)
    for scale, stride, cap in _SHRINK_STEPS:
        kb = _save(frames, path, fps, min(colors, cap or colors), scale, stride)
        if kb <= max_kb:
            return kb
    print(f"warning: {path.name} is {kb:.0f} KB, above the {max_kb:.0f} KB limit even at the smallest setting")
    return kb


def _save(frames, path, fps, colors, scale, stride):
    kept = frames[::stride]
    if scale != 1.0:
        new_size = (round(kept[0].width * scale), round(kept[0].height * scale))
        kept = [f.resize(new_size, Image.Resampling.LANCZOS) for f in kept]
    kept = [f.convert("RGB").quantize(colors=colors) for f in kept]
    path.parent.mkdir(parents=True, exist_ok=True)  # create the output folder if it does not exist
    kept[0].save(path, save_all=True, append_images=kept[1:], duration=round(1000 * stride / fps), loop=0)
    return path.stat().st_size / 1024
