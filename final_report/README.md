# Final report

MAE 263F course project (Fall 2026), Yuyang Liu: a bistable buckled strip
used as a fast soft gripper. A planar discrete elastic rod model is used to
choose where an actuator patch should sit on the strip, how long it should
be and how to drive it, so that the strip closes within 10 ms, holds 0.5 N
and stays below 1% bending strain with the least actuator work.

## Contents of this folder

| File | What it is |
|---|---|
| `FinalReport.pdf` | Final report (8 pages, IEEE conference template): model, algorithms, results, verification and discussion |
| `Presentation.pdf` | Slides of the 10-minute final presentation (12 slides) |
| `README.md` | This file: links to all reports and how to run the code |

`FinalReport.pdf` and `Presentation.pdf` are the submission files. The
simulation code is not in this folder; it is in
[`Project_code/`](../Project_code/) at the top of the repository.

## Reports and code

- [Proposal](../Proposal/Proposal.pdf)
- [Midterm progress report](../Midterm_report/MidtermReport.pdf)
- [Final report](FinalReport.pdf)
- [Presentation slides](Presentation.pdf)
- [Project code README: model, files and results](../Project_code/README.md)
- [Repository README](../README.md)

## How to run the code

The code is in [`Project_code/`](../Project_code/). It needs Python 3.10 or
later with NumPy and Matplotlib.

### 1. Set up

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
cd Project_code
```

Run every script from `Project_code`. Each one writes its numbers to
`results/` and its figures to `figures/`.

### 2. Quick check (about 3 minutes)

```bash
python3 beam.py                    # derivatives vs the course routines
python3 validate.py                # elastica, Pandey et al., Yan et al., frequency, energy
```

`validate.py` writes `results/validation.txt` and the figure `val_pointforce`
(report Fig. 11). The numbers are those of Table III in the report.

### 3. Redraw the report figures from the saved results (about 2 minutes)

All result files are already in `results/`, so the figures can be drawn
without rerunning the simulations:

```bash
python3 make_figures_final.py      # Figs. 2, 5, 6, 7, 8
python3 robust.py figure           # Fig. 9
```

The other report figures are drawn by the scripts that compute them
(step 4): `closing.py` (Figs. 3, 4), `actuator.py` (Fig. 10) and
`convergence_final.py` (Fig. 12).

### 4. Rerun the whole study (a little over 3 hours on 2 cores)

Run in this order; later scripts read the results of earlier ones.

```bash
python3 design.py grid             # midterm design grid (~16 min)
python3 design.py search           # midterm search, needed by search_final (~5 min)
python3 design.py search_final     # final design: eps_min, map, Nelder-Mead, N = 80 check (~22 min)
python3 design.py grid_final       # 357 designs with the final measures (~25 min)
python3 closing.py                 # held vs pulsed command, switch-off time, damping (~10 min)
python3 closing.py ringing         # when the strain peak comes after closing (~5 min)
python3 convergence_final.py       # time step and mesh study of the final design (~2 min)
python3 cycle.py                   # reopening, patch stiffness (Table II) (~2 min)
python3 robust.py search           # manufacturing errors, wide-strip design (~16 min)
python3 robust.py montecarlo       # 60 random error samples (~10 min)
python3 robust.py check80          # wide-strip design on the finer mesh (~1 min)
python3 actuator.py                # bonded active layer, 7.3% free strain (~2 min)
python3 thickness.py               # other strip thicknesses (~66 min)
python3 make_figures_final.py      # report figures
```

The final design is in `results/search_final.json` (`final_N40` and
`final_N80`). A full rerun from empty `results/` reproduced every saved
result.
