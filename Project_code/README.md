# Bistable buckled strip as a fast soft gripper

MAE 263F course project (Fall 2026), Yuyang Liu.

A thin strip is clamped at both ends and buckled by pushing the ends together (`eps`).
It has two stable shapes, open and closed. A short actuator patch changes the natural
curvature of part of the strip and makes it snap from open to closed. The strip is
simulated as a planar discrete elastic rod (course notes). The code checks the solver
against known results and then chooses `eps`, the patch position `s_a` and the patch
length `l_a` so that the strip closes in 10 ms, holds 0.5 N and stays below 1% strain,
with the least actuator work.

## Requirements

Python 3.9+ with NumPy and Matplotlib. Nothing else.

## How to run

Run everything from this folder. Midterm results:

```
python beam.py              # vectorized derivatives vs the course routines
python validate.py          # validation, results/validation.txt, figures/val_*
python design.py grid       # 357 designs (midterm evaluation)
python design.py search     # Nelder-Mead search (midterm)
python make_figures.py
python convergence.py
```

Final results, in this order (times are rough, 2 cores):

```
python design.py search_final    # eps_min, map at eps_min, Nelder-Mead, N = 80 check (~30 min)
python design.py grid_final      # 357 designs with the final evaluation (~30 min)
python closing.py                # hold vs pulse, switch-off time, damping (~10 min)
python closing.py ringing        # 21 designs run for 4 t*: when the strain peak comes (~5 min)
python cycle.py                  # reopening with a second patch, patch stiffness (~2 min)
python convergence_final.py      # time step and mesh study of the final design (~10 min)
python robust.py search          # error corners and the robust design (~30 min)
python robust.py montecarlo      # 60 random error samples (~10 min)
python robust.py check80         # worst corners of the robust design at N = 80 (~1 min)
python make_figures_final.py     # report figures
python make_figures_slides.py    # presentation figures
```

## Files

- `beam.py`: geometry, energy, gradient and Hessian, Newton solver with stability check,
  implicit Euler and trapezoidal time steps
- `snap.py`: buckling, point-force loading, trigger curvature of the patch, indentation path
- `closing.py`: closing with an actuator pulse, energy barrier, energy criterion, peak strain
- `design.py`: design evaluation, grids, Nelder-Mead search, N = 80 check
- `cycle.py`: reopening and patch stiffness; `robust.py`: errors and the robust design
- `theory.py`, `validate.py`: reference results and the validation
- `convergence.py`, `convergence_final.py`, `make_figures*.py`, `plotstyle.py`: checks and figures
- `course/`: unchanged course routines, only used to check `beam.py`
- `results/`, `figures/`: output

## Model

- Strip: L = 100 mm, b = 10 mm, h = 0.5 mm, E = 3 GPa, rho = 1380 kg/m^3.
  Bending time scale t* = L^2 sqrt(rho b h / EI) = 47 ms.
- Energy `E = sum 1/2 EA dl (|e|/dl - 1)^2 + sum 1/2 EI/l_k (kappa_k - kappa0_k)^2`,
  with `kappa_k = 2 tan(phi_k/2)`. At the two clamp nodes `l_k = dl/2`.
- Actuator: a node gets `kappa0_k = kbar * (length of its Voronoi cell inside the patch)`.
- Damping ratio 0.02 on the lowest mode. Dynamics with the trapezoidal rule
  (implicit Euler removed about 38% of the energy released in a snap).

## Changes after the midterm

1. The actuator is driven with a pulse: it ramps up in 0.94 ms and is switched off when
   the midpoint stops on the closed side (end of the stroke).
2. An energy criterion decides when the strip can no longer return to the open state
   (actuator off, midpoint past the clamp line, energy below the barrier).
3. The strain is taken over the whole closing action, including 24 ms of ringing after
   the closed state is guaranteed. The first final search stopped too early (1.047%).
4. Work and strain grow with `eps`, so the search uses the smallest `eps` that holds
   0.5 N. Candidates are checked at N = 80 with a tightened N = 40 strain limit.
5. New: reopening with a second patch, patch stiffness, robustness to errors.
   The neural-network surrogate from the midterm was dropped (the search is 2D and cheap).

## Main results

Validation: buckled shape vs elastica 0.03%, snap-through force vs Pandey et al. 0.3%,
off-center critical force vs Yan et al. within 2.8%, lowest frequency 0.2%, snap-time
exponent -0.27 (Gomez et al.: -1/4). Details in `results/validation.txt`.

Final design (`results/search_final.json`), eps = 1.534%:

| | s_a | l_a | W_act | F_hold | strain | t_close |
|---|---|---|---|---|---|---|
| final, N = 40 | 0.280 | 0.164 | 0.290 mJ | 0.500 N | 0.973% | 7.17 ms |
| final, N = 80 | 0.280 | 0.164 | 0.294 mJ | 0.503 N | 0.998% | 7.19 ms |
| midterm optimum | 0.269 | 0.136 | 0.197 mJ | 0.500 N | 1.156% | 6.43 ms |
| centered patch | 0.500 | 0.164 | 3.555 mJ | 0.500 N | 1.742% | 5.42 ms |

- The largest strain can come in the ringing after closing, not in the snap itself.
- Switching the actuator off at the end of the stroke (7.2 ms) settles the strip in
  89 ms; with the command held it rebounds to +0.83 w0 and keeps ringing.
- With errors (eps +-5%, patch +-1 mm, curvature +-5%, E +-10%) the final design passes
  in 25 of 60 samples. A 14% wider strip (11.41 mm) with `s_a = 0.29`, `l_a = 0.18`
  passes in 60 of 60 (`results/robust.txt`).
- Reopening with a patch at `1 - s_a` on the other face costs the same work. If the
  patches stiffen the strip by 25%, the strain goes to 1.08% (`results/cycle.txt`).

## Attribution

The discrete beam energies and their derivatives follow the MAE 263F course notes and
the course repository https://github.com/StructuresComp/mae-263F (folder `appendix`).
The files in `course/` are unchanged copies. Generative AI tools were used to help
write the code, as permitted by the syllabus.
