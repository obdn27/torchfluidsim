#!/usr/bin/env python3
"""Render the animated README demos with the simulator's own stepping code.

Run from the repository root:  .venv/bin/python scripts/render_demos.py
Writes the GIFs into assets/demos/.
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from config import SIM_PARAMS, SIM_PARAMS_DEFAULTS, SIM_PARAMS_SIZE  # noqa: E402
from sim_stepper import step_simulation  # noqa: E402
from solvers import Solver  # noqa: E402

GRID = 256
OUT_DIR = ROOT / "assets" / "demos"

# Settings shown in the original screenshot for the 256x256 Cybertruck run.
BASE_SETTINGS = {
    "decay_rate": 0.99,
    "simulation_speed": 0.25,
    "solver_iterations": 67,
    "over_relaxation": 1.8,
    "injection_strength": 50.0,
    "stream_spacing": 8.0,
    "stream_thickness": 6.0,
    "viscosity": 0.01,
    "diffusion_coeff": 0.05,
    "grid_width": GRID,
}


def make_params() -> np.ndarray:
    params = np.zeros(SIM_PARAMS_SIZE, dtype=np.float32)
    for name, (default, _low, _high, _step) in SIM_PARAMS_DEFAULTS.items():
        params[SIM_PARAMS[name]] = default
    for name, value in BASE_SETTINGS.items():
        params[SIM_PARAMS[name]] = value
    return params


def load_obstacle(path: Path):
    """Match SimulationStepper.load_obstacle_texture for a 256 grid."""
    arr = np.array(Image.open(path).convert("L").resize((GRID, GRID)))
    arr_t = torch.tensor(arr, dtype=torch.float32)
    mask = (arr_t / 255.0 < 0.5).float()
    fluid = 1 - mask.permute(1, 0)
    texture = arr_t.permute(1, 0).unsqueeze(-1).expand(-1, -1, 3)
    return fluid, texture


def colourise(frame: torch.Tensor, texture: torch.Tensor, field: str) -> Image.Image:
    """Return the same inferno view as the Qt window, for density/pressure/speed."""
    if field == "density":
        values = frame[..., 0]
    elif field == "pressure":
        values = frame[..., 4]
    elif field == "speed":
        values = torch.sqrt(frame[..., 1] ** 2 + frame[..., 2] ** 2)
    else:
        raise ValueError(field)

    values = values * frame[..., 5]
    lo, hi = values.min(), values.max()
    norm = (values - lo) / (hi - lo) if hi > lo else torch.zeros_like(values)
    coloured = torch.from_numpy(plt.cm.inferno(norm.cpu().numpy())[..., :3]).float()
    overlay = texture * (1 - frame[..., 5]).unsqueeze(-1)
    image = (coloured + overlay).clamp(0, 1).numpy()
    image = np.transpose(image, (1, 0, 2))  # same transpose as qt_window.update_visualisation_feed
    return Image.fromarray((image * 255).astype(np.uint8))


SCENARIOS = [
    # name, obstacle image, field, warmup steps, capture interval, number of frames
    ("cylinder_density", "liquid_cylinder.png", "density", 250, 3, 96),
    ("rocks_density", "liquid_rocks.png", "density", 250, 3, 96),
    ("sluice_gate_speed", "liquid_sluice_gate.png", "speed", 250, 3, 96),
    ("venturi_speed", "liquid_venturi.png", "speed", 250, 3, 96),
]


def render(name: str, obstacle: str, field: str, warmup: int, interval: int, count: int) -> Path:
    torch.manual_seed(0)
    frame = torch.zeros((GRID, GRID, 6), dtype=torch.float32)
    solver = Solver(frame)
    fluid, texture = load_obstacle(ROOT / "images" / obstacle)
    frame[..., 5] = fluid
    params = make_params()

    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(warmup):
            frame = step_simulation(solver, frame, params, (GRID, GRID))
        frames = []
        for i in range(count):
            if i:
                with contextlib.redirect_stdout(io.StringIO()):
                    for _ in range(interval):
                        frame = step_simulation(solver, frame, params, (GRID, GRID))
            frames.append(colourise(frame, texture, field))

    out = OUT_DIR / f"{name}.gif"
    # 10 fps; one shared adaptive palette generated from a mid-run frame.
    palette = frames[len(frames) // 2].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    paletted = [im.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG) for im in frames]
    paletted[0].save(
        out,
        save_all=True,
        append_images=paletted[1:],
        duration=100,
        loop=0,
        optimize=True,
        disposal=2,
    )
    print(f"wrote {out.relative_to(ROOT)}  ({out.stat().st_size / 1024:.0f} KB, {count} frames)")
    return out


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIOS:
        render(*scenario)
