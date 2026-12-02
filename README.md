# MAE 263F, Fall 2026 — Yuyang Liu

Homework and course project for MAE 263F (Mechanics of Flexible Structures and Soft Robots,
UCLA). The homework folders `Homework1` to `Homework4` each have their own README.

## Course project: bistable buckled strip as a fast soft gripper

A clamped strip, buckled by pushing its ends together, snaps between two stable shapes
when an actuator patch changes the natural curvature of part of it. I simulated the strip
with a planar discrete elastic rod (DER) model and used it to choose the end shortening,
the patch position and the patch length so that the strip closes within 10 ms, holds
0.5 N and stays below 1% strain, with the least actuator work.

### Reports

- Proposal: [Proposal/Proposal.pdf](Proposal/Proposal.pdf)
- Midterm report: [Midterm_report/MidtermReport.pdf](Midterm_report/MidtermReport.pdf)
- Final report: [Final_report/FinalReport.pdf](Final_report/FinalReport.pdf)
- Presentation: [Final_report/Presentation.pdf](Final_report/Presentation.pdf)

### How to run the code

Python 3.9+ with NumPy and Matplotlib. The final code is in `Project_code`
(it also contains the midterm scripts). Run the scripts from that folder:

```
cd Project_code
python validate.py               # checks against the elastica and published results
python design.py search_final    # final design search (about 30 min)
python design.py grid_final      # design grid with the final measures (about 30 min)
python closing.py                # held vs pulsed command, switch-off time, damping
python closing.py ringing        # when the strain peak comes after closing (21 designs)
python cycle.py                  # reopening with a second patch, patch stiffness
python convergence_final.py      # time step and mesh study of the final design
python robust.py search          # manufacturing errors and the robust design
python robust.py montecarlo      # 60 random error samples
python robust.py check80         # robust design checked on the finer mesh
python make_figures_final.py     # figures of the final report
```

[Project_code/README.md](Project_code/README.md) lists every script, the
midterm runs, and the main results. Results are written to `results/` and figures to
`figures/` inside that folder. The LaTeX source of the final report is in
`Final_report/latex`.
