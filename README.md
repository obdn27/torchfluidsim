# TorchFluidSim

A 2D Eulerian fluid simulator built with Python and PyTorch. It runs an incompressible flow solver on the GPU, with a real-time PyQt interface for tuning parameters, injecting fluid with the mouse, and loading images as obstacles.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/cylinder_density.gif" width="256" alt="Flow past a cylinder, density field"><br>
      <b>Flow past a cylinder</b><br>
      <sub>Density field around a circular obstacle</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/rocks_density.gif" width="256" alt="Flow around a cluster of rocks, density field"><br>
      <b>Stream around rocks</b><br>
      <sub>Density field through a cluster of obstacles</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/sluice_gate_speed.gif" width="256" alt="Flow through a sluice gate, speed field"><br>
      <b>Sluice gate</b><br>
      <sub>Speed field through a gate opening</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/venturi_speed.gif" width="256" alt="Flow through a Venturi tube, speed field"><br>
      <b>Venturi tube</b><br>
      <sub>Speed field through a converging-diverging channel</sub>
    </td>
  </tr>
</table>

The four recordings were rendered from the simulator's own `step_simulation` loop on a 256×256 grid.

## Highlights

- GPU vectorised PyTorch solver with CUDA, Apple MPS and CPU support
- Semi-Lagrangian advection, diffusion/viscosity and hierarchical pressure projection
- Arbitrary PNG images as obstacle masks
- Interactive PyQt6 interface: solver sliders, live field visualisation, mouse injection and six real-time metric plots
- Simulation metrics saved to CSV and NPZ
- Reproducible demo renderer in `scripts/render_demos.py`

## Interface

<img src="assets/program_ss.png" width="800" alt="TorchFluidSim PyQt interface showing the fluid field, parameter sliders and six metric plots">

The PyQt window: parameter sliders and obstacle loader on the left, the live field view in the centre and six real-time metric plots on the right.

## How the solver works

The simulation stores a density field, a 2D velocity field and an obstacle mask on a square Eulerian grid. Each step adds streamlines at the inlet, advects the fields with semi-Lagrangian sampling, applies diffusion/viscosity, and projects the velocity field with a coarse-to-fine Jacobi pressure solve. The displayed field can be switched between density, velocity components, divergence and pressure. The results are approximate and not fully accurate.

## Run it

```bash
git clone https://github.com/obdn27/torchfluidsim.git
cd torchfluidsim
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/qt_window.py
```

To regenerate the animated demos:

```bash
.venv/bin/python scripts/render_demos.py
```

## Project layout

- `scripts/solvers.py` — advection, diffusion and pressure projection
- `scripts/sim_stepper.py` — simulation loop and obstacle loading
- `scripts/qt_window.py` — PyQt6 interface
- `scripts/render_demos.py` — renders the README GIFs
- `images/` — obstacle masks used in the demos
- `assets/demos/` — demo GIFs

