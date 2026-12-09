# Learner-profile replication in distance education

Code for the study *Stable but Not Transferable: A Multiverse Replication of Learner Engagement Profiles and Their Value for Targeting Support in Distance Education*.

The analysis transfers clustering-based engagement profiles learned on one presentation of an Open University module to the next presentation, for 432 profiling pipelines, and estimates stability, cross-cohort replicability, distinctness from a structureless Gaussian reference, information about non-completion, the share of next-cohort non-completers reached under a 20% support budget, and targeting gaps for learner groups.

## Data

The study uses the public Open University Learning Analytics Dataset (OULAD; Kuzilek, Hlosta & Zdrahal, 2017, *Scientific Data*, 4, 170171), released under CC BY 4.0. Download it from The Open University (https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/) or the UCI Machine Learning Repository (https://doi.org/10.24432/C5KK69) and place the CSV files (`studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv`, `vle.csv`, ...) in `data/`. The data are not redistributed here.

## Running

```
pip install -r requirements.txt
python src/run_all.py
```

Environment variables: `OULAD_DIR` (folder with the CSV files, default `data/`), `OUT_DIR` (outputs, default `results/`), `Q` (reference draws, default 10). The full run takes about 45 minutes on a two-core CPU; no GPU is needed. All random operations use fixed seeds.

## Outputs

* `results/results.json` – all statistics reported in the paper
* `results/budget_sensitivity.json` – targeting results for the three budgets
* `results/C_final.pkl` – one row per pipeline and source–target pair
* `results/figures/` – Figures 1–4

## Scripts

| Script | Purpose |
|---|---|
| `prep.py` | cohort definition and the three engagement representations (28- and 56-day windows) |
| `lib.py` | scaling, clustering algorithms, prediction strength, stability measures |
| `stage1.py` | profiles for every pipeline, cohort and number of profiles |
| `stage2.py` | seed and bootstrap stability on source cohorts |
| `stage3.py` | transfer to the next cohort, criterion validity, targeting and equity |
| `stage4.py` | structureless Gaussian reference |
| `analyze.py` | tables, confidence intervals, analysis of variance, prospective selection |
| `budget_sens.py` | targeting with 10%, 20% and 30% support budgets |
| `figs.py`, `fig1_design.py` | figures |

## License

MIT (code). OULAD is licensed separately under CC BY 4.0.
