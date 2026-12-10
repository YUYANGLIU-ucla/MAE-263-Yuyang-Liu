# Bistable buckled strip as a fast soft gripper

MAE 263F course project (Fall 2026), Yuyang Liu. Reports:
[proposal](../Proposal/Proposal.pdf),
[midterm report](../Midterm_report/MidtermReport.pdf),
[final report](../final_report/FinalReport.pdf),
[presentation](../final_report/Presentation.pdf).

A thin strip is clamped at both ends and buckled by pushing the ends together
(end shortening `eps`). It has two stable shapes, open and closed. A short
actuator patch changes the natural curvature of part of the strip and makes it
snap from open to closed. The code checks the solver against known results and
then chooses `eps`, the patch position `s_a` and the patch length `l_a` so that
the strip closes within 10 ms, holds 0.5 N and stays below 1% bending strain,
with the least actuator work.

## Model

- Strip: L = 100 mm, b = 10 mm, h = 0.5 mm, E = 3 GPa, rho = 1380 kg/m^3.
  Bending time scale t* = L^2 sqrt(rho b h / EI) = 47 ms.
- Planar discrete elastic rod with N = 40 edges between the clamps and one edge
  inside each clamp (43 nodes). The two nodes of each clamped edge are fixed.
- Energy `E = sum 1/2 EA dl (|e|/dl - 1)^2 + sum 1/2 EI/l_k (kappa_k - kappa0_k)^2`,
  with `kappa_k = 2 tan(phi_k/2)`. At the two clamp nodes `l_k = dl/2`.
- Actuator: node k gets `kappa0_k = kbar * a_k`, where `a_k` is the length of
  its Voronoi cell inside the patch, so the actuation changes smoothly with
  `s_a` and `l_a`.
- Dynamics: lumped mass, mass-proportional damping (2% of critical on the
  lowest mode), trapezoidal rule with `dt = t*/4000`, Newton's method on each
  step. Implicit Euler, the method of the course, removed about 38% of the
  energy released in a snap, so the final study uses the trapezoidal rule.
- Closing: the command ramps to 1.1 times the trigger curvature in 0.94 ms and
  is switched off when the midpoint velocity changes sign on the closed side.
  The strip counts as closed when the actuator is off, the midpoint is past the
  clamp line and the remaining energy is below the energy barrier. The strain
  is tracked for another 24 ms after that, because the peak can come in the
  ringing.

## Run

Run everything from this folder. Each command writes its numbers to
`results/` and its figures to `figures/`. The times are from a full rerun on
2 cores (the design and robustness scripts use `multiprocessing.Pool(2)`);
the whole sequence takes a little over 3 hours.

Midterm study:

```bash
python3 beam.py              # vectorized derivatives vs the course routines (<1 s)
python3 validate.py          # validation: results/validation.txt, figures/val_* (~3 min)
python3 design.py grid       # 357 designs, midterm evaluation (~16 min)
python3 design.py search     # Nelder-Mead search, midterm (~5 min)
python3 make_figures.py      # midterm figures
python3 convergence.py       # midterm convergence study (~1 min)
```

Final study, in this order (later scripts read earlier results):

```bash
python3 design.py search_final    # eps_min, map at eps_min, Nelder-Mead, N = 80 check (~22 min)
python3 design.py grid_final      # 357 designs with the final evaluation (~25 min)
python3 closing.py                # held vs pulsed command, switch-off time, damping (~10 min)
python3 closing.py ringing        # 21 designs run for 4 t*: when the strain peak comes (~5 min)
python3 cycle.py                  # reopening with a second patch, patch stiffness (~2 min)
python3 convergence_final.py      # time step and mesh study of the final design (~2 min)
python3 robust.py search          # error corners and the wide-strip design (~16 min)
python3 robust.py montecarlo      # 60 random error samples (~10 min)
python3 robust.py check80         # worst corners of the wide-strip design at N = 80 (~1 min)
python3 actuator.py               # what the command asks of a bonded active layer (~2 min)
python3 thickness.py              # design maps at eps_min for 7 strip thicknesses (~66 min)
python3 make_figures_final.py     # report figures
python3 make_figures_slides.py    # presentation figures (first version)
python3 make_figures_slides_v2.py # presentation figures used in the final slides
```

`search_final` needs the midterm `results/search.json`; `actuator.py` needs
`results/cycle.json` and `results/search_final.json`; `thickness.py` needs
`results/actuator.json`. The figure scripts only read saved results.

## Verification

`validate.py` compares the model with:

- the course routines `gradEs`, `hessEs`, `gradEb`, `hessEb` (relative
  difference about 1e-16) and finite differences (about 1e-8);
- the exact elastica of a clamped strip: midpoint height and axial force within
  0.03% and 0.04% from eps = 0.2% to 5%;
- Pandey et al. (2014): snap-through force under a midpoint load +0.29%, slope
  of the asymmetric branch +0.41%;
- the two-mode model of Yan et al. (2019): critical force for off-center loads
  within 2.8% (14 cases);
- beam theory for the lowest vibration frequency of the arch (-0.23%);
- Gomez et al. (2017): snap time near the threshold grows as delta^-0.273
  (predicted delta^-1/4);
- energy balance of the trapezoidal rule in a damped snap (0.05%).

`convergence_final.py` checks the final design from `dt = t*/4000` to
`t*/16000` and from N = 40 to 160 edges.

A full rerun from empty `results/` and `figures/` (Python 3.13, NumPy 2.5,
Matplotlib 3.11) reproduced every result file. Apart from the corrected
elastomer strain range listed in `results/actuator.txt`, all printed results
are the same; stored numbers differ by at most 2e-5 (relative), the tolerance of the
holding-force bisection. `results/search_log.txt` is the console output of
`design.py search`.

## Main results

Final design (`results/search_final.json`), eps = 1.534%:

| | s_a | l_a | W_act | F_hold | strain | t_close |
|---|---|---|---|---|---|---|
| final, N = 40 | 0.280 | 0.164 | 0.290 mJ | 0.500 N | 0.973% | 7.17 ms |
| final, N = 80 | 0.280 | 0.164 | 0.294 mJ | 0.503 N | 0.998% | 7.19 ms |
| midterm optimum | 0.269 | 0.136 | 0.197 mJ | 0.500 N | 1.156% | 6.43 ms |
| centered patch | 0.500 | 0.164 | 3.555 mJ | 0.500 N | 1.742% | 5.42 ms |

- The largest strain can come in the ringing after closing, not in the snap
  itself (`results/ringing_check.txt`).
- Switching the actuator off at the end of the stroke (7.2 ms) settles the
  strip in 89 ms; with the command held it rebounds to +0.83 w0 and keeps
  ringing (`results/closing.txt`).
- With errors (eps +-5%, patch +-1 mm, curvature +-5%, E +-10%) the final
  design passes in 25 of 60 samples. A 14% wider strip (11.41 mm) with
  `s_a = 0.29`, `l_a = 0.18` passes in 60 of 60 (`results/robust.txt`).
- Reopening with a patch at `1 - s_a` on the other face costs the same work.
  If the patches stiffen the strip by 25%, the strain goes to 1.08%
  (`results/cycle.txt`).
- Actuator: the command (28.9 1/m over the 16.4 mm patch) needs a bonded layer
  with at least 7.3% free strain, because the strain limit lets the layer
  stiffen the patch by only 11%; ramps longer than 3.5 ms make the closing
  slower than 10 ms (`results/actuator.txt`).
- Thickness: below 0.5 mm no patch meets all requirements. Thicker strips need
  less work (0.031 mJ at 0.8 mm) and much less actuator strain (2.4% at
  0.55 mm), but open less (arch height 2.2 mm at 0.8 mm against 7.8 mm)
  (`results/thickness.txt`, `results/thickness_actuator.txt`).

## Files

- `beam.py`: geometry, energy, gradient and Hessian, Newton solver with a
  stability check, implicit Euler and trapezoidal time steps
- `snap.py`: buckling, point-force loading, trigger curvature of the patch,
  indentation path
- `closing.py`: closing with an actuator pulse, energy barrier, energy
  criterion, peak strain
- `design.py`: design evaluation, grids, Nelder-Mead search, N = 80 check
- `cycle.py`: reopening and patch stiffness
- `robust.py`: manufacturing errors and the wide-strip design
- `actuator.py`: laminate model of a bonded active layer, stiffness budget,
  active materials
- `thickness.py`: the design repeated for other strip thicknesses
- `theory.py`, `validate.py`: reference results and the validation
- `convergence.py`, `convergence_final.py`: mesh and time-step studies
- `make_figures*.py`, `plotstyle.py`: figures
- `course/`: unchanged course routines, used only to check `beam.py`
- `results/`, `figures/`: output

## Sources and attribution

- The discrete stretching and bending energies and their derivatives follow the
  MAE 263F course notes and the course repository
  https://github.com/StructuresComp/mae-263F (folder `appendix`). The files in
  `course/` are unchanged copies.
- A. Pandey, D. E. Moulton, D. Vella and D. P. Holmes, "Dynamics of snapping
  beams and jumping poppers," *EPL*, 2014,
  https://doi.org/10.1209/0295-5075/105/24001.
- W. Yan, Y. Yu and A. Mehta, "Analytical modeling for rapid design of bistable
  buckled beams," *Theor. Appl. Mech. Lett.*, 2019,
  https://doi.org/10.1016/j.taml.2019.04.006.
- M. Gomez, D. E. Moulton and D. Vella, "Critical slowing down in purely
  elastic 'snap-through' instabilities," *Nature Physics*, 2017,
  https://doi.org/10.1038/nphys3915.
- J. D. W. Madden et al., "Artificial muscle technology: Physical principles
  and naval prospects," *IEEE J. Oceanic Eng.*, 2004,
  https://doi.org/10.1109/JOE.2004.833135 (active-material data in
  `actuator.py`).

Generative AI tools were used to help write the code, as the syllabus allows.
I am responsible for all of it.
