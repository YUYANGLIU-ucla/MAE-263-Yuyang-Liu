# Final report

`FinalReport.pdf` and `Presentation.pdf` are the submission files. The
LaTeX source of the report (IEEE conference template, `ieeeconf.cls`) is in
[`latex/`](latex/).

## Reports and code

- [Proposal](../Proposal/Proposal.pdf)
- [Midterm progress report](../Midterm_report/MidtermReport.pdf)
- [Final report](FinalReport.pdf)
- [Presentation slides](Presentation.pdf)
- [Project code README: run order, files and results](../Project_code/README.md)
- [Repository README](../README.md)

## Run the simulation

From the repository root, install the dependencies and run the validation and
the final design search:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
cd Project_code
python3 validate.py
python3 design.py search_final
```

`validate.py` writes `results/validation.txt` and the validation figures.
`design.py search_final` finds the smallest end shortening that holds 0.5 N,
maps the patch position and length there, refines the best point with
Nelder-Mead and checks it on a finer mesh (`results/search_final.json`).

To redraw the report figures from the saved results:

```bash
python3 make_figures_final.py
```

## Build the report

```bash
cd final_report/latex
pdflatex FinalReport.tex
pdflatex FinalReport.tex
```
