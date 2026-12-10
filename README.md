# MAE 263F Coursework, Yuyang Liu

Coursework repository for UCLA MAE 263F, *Mechanics of Flexible Structures
and Soft Robots* (Fall 2026).

## Assignments

- [`Homework1/`](Homework1/): one-dimensional mass-spring-damper chain
  integrated with implicit Euler and Newton's method.
- [`Homework2/`](Homework2/): planar beam simulators for a beam falling in a
  viscous fluid and a simply supported beam under a point load.
- [`Homework3/`](Homework3/): three-dimensional discrete elastic rod with
  stretching, bending and twisting.
- [`Homework4/`](Homework4/): triangle-mesh edges and hinges, shell bending
  energy and a finite-difference gradient check.
- [`Project_code/`](Project_code/): course project, a bistable buckled strip
  that snaps shut as a fast soft gripper.

## Project reports and presentation

- [Proposal](Proposal/Proposal.pdf)
- [Midterm progress report](Midterm_report/MidtermReport.pdf)
- [Final report](final_report/FinalReport.pdf)
- [Presentation slides](final_report/Presentation.pdf)

The simulation code is in [`Project_code/`](Project_code/). The submission
folder is [`final_report/`](final_report/). The LaTeX source of each report
is next to its PDF.

Each homework folder has its own code and run instructions. Course handouts
and lecture files are not redistributed here. The few course routines that
the project reuses are unchanged copies in `Project_code/course/`.

## The project

A clamped strip, buckled by pushing its ends together, snaps between two
stable shapes when an actuator patch changes the natural curvature of part of
it. I simulated the strip with a planar discrete elastic rod (DER) model and
used it to choose the end shortening and the position and length of the patch
so that the strip closes within 10 ms, holds 0.5 N and stays below 1% bending
strain, with the least actuator work. The final design has a patch of length
0.164 L centered at 0.28 L. It closes in 7.2 ms, holds 0.50 N, reaches 0.97%
strain and needs 0.29 mJ of actuator work, 12 times less than a centered patch.

## Environment

The project code needs Python 3.10 or later with NumPy and Matplotlib. The
results were produced with Python 3.10 (NumPy 2.2, Matplotlib 3.10) and
reproduced from scratch with Python 3.13 (NumPy 2.5, Matplotlib 3.11). SciPy
is used only by Homework 3.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
```

## Run the project code

Run the scripts from `Project_code`. Results are written to
`Project_code/results/` and figures to `Project_code/figures/`.

```bash
cd Project_code
python3 validate.py                # checks against the elastica and published results
python3 design.py search_final     # final design search
python3 closing.py                 # held vs pulsed command, switch-off time, damping
python3 robust.py search           # manufacturing errors and the wide-strip design
python3 make_figures_final.py      # figures of the final report
```

All result files used in the report are already in `results/`, so the figure
scripts can be run on their own. Some scripts read the results of earlier ones.
The [project README](Project_code/README.md) gives the full run order, the run
times, what each script does and the main results.
