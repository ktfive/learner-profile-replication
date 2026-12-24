# Learner-profile replication in online learning

Code for the study *Beyond Learner Typologies: A Multiverse Analysis of the Replicability, Distinctness, and Decision Value of Engagement Profiles in Online Learning*.

The analysis transfers clustering-based engagement profiles learned on one presentation of an Open University module to the next presentation, for 432 profiling pipelines, and estimates stability (seed, bootstrap Jaccard and bootstrap ARI), split-half and cross-cohort replicability on the same ARI scale, distinctness from two structureless references (Gaussian and Gaussian copula, with Monte Carlo tests) and a positive control with simulated groups, information about non-completion, the share of next-cohort non-completers reached under a 20% support budget by profile, hybrid, activity and continuous rules, and targeting gaps for learner groups. Learners who had withdrawn before the day of the support decision are excluded. Study 2 repeats the analysis (without the equity part) on two blended first-year courses at KU Leuven, 2018–2021.

## Data

The study uses the public Open University Learning Analytics Dataset (OULAD; Kuzilek, Hlosta & Zdrahal, 2017, *Scientific Data*, 4, 170171), released under CC BY 4.0. Download it from The Open University (https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/) or the UCI Machine Learning Repository (https://doi.org/10.24432/C5KK69) and place the CSV files (`studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv`, `vle.csv`, ...) in `data/`. The data are not redistributed here.

Study 2 uses the KU Leuven dataset (Tiukhova, Van Landuyt, Baesens & Snoeck, 2026, *Scientific Data*, 13, 548). Download `dataset.zip` from Zenodo (https://doi.org/10.5281/zenodo.17087849) and unzip it so that the files (`1819_log_activity.csv`, `1819_course_participation.xlsx`, ...) are in `data_kul/dataset/`.

## Running

```
pip install -r requirements.txt
python src/run_all.py        # Study 1 (OULAD)
python src/run_study2.py     # Study 2 (KU Leuven)
```

Environment variables: `OULAD_DIR` (folder with the CSV files, default `data/`), `OUT_DIR` (outputs, default `results/`), `Q_COPULA` and `Q_GAUSS` (reference draws, default 100 and 20). The full run takes about 9 hours on a two-core CPU (about 5 hours without the sensitivity analyses of Appendix A), most of it for the references (`stage4.py` can be stopped and restarted; finished pairs are kept); no GPU is needed. All random operations use fixed seeds. Study 2 uses `KUL_DIR` (default `data_kul/dataset/`) and `KUL_OUT_DIR` (default `results_kul/`) and takes about 1 hour.

## Outputs

* `results/results.json` – all statistics reported in the paper
* `results/budget_sensitivity.json` – targeting results for the three budgets
* `results/sim_control.json` – positive control
* `results/C_final.pkl` – one row per pipeline and source–target pair
* `results/figures/` – Figures 1–4
* `results_kul/results_kul.json` – Study 2 statistics (Section 5 and Table 9)
* `results/results_appendix.json`, `results_kul/results_appendix.json` – sensitivity analyses (Appendix A)
* `results/sim_control2.json` – extended positive control

## Scripts

| Script | Purpose |
|---|---|
| `prep.py` | cohort definition and the three engagement representations (28- and 56-day windows) |
| `lib.py` | scaling, clustering algorithms, prediction strength, stability measures |
| `stage1.py` | profiles for every pipeline, cohort and number of profiles |
| `stage2.py` | seed and bootstrap stability on source cohorts |
| `stage3.py` | transfer to the next cohort, criterion validity, targeting and equity |
| `stage4.py` | structureless references (Gaussian and Gaussian copula) |
| `sim_control.py` | positive control: simulated cohorts with and without groups |
| `analyze.py` | tables, confidence intervals, analysis of variance, prospective selection |
| `budget_sens.py` | targeting with 10%, 20% and 30% support budgets |
| `figs.py`, `fig1_design.py` | figures |
| `prep_kul.py` | Study 2: cohorts and representations for the KU Leuven dataset |
| `analyze_kul.py` | Study 2: statistics for Section 5 and Table 9 |
| `run_study2.py` | Study 2: runs all steps in order |
| `stage5_matched.py` | Appendix A: split-half and cross-cohort replicability on half samples of equal size, with splits independent of the choice of *k* |
| `stage3_overlap.py` | Appendix A (Study 1): replicability and targeting without students registered in both cohorts of a pair |
| `stage4b.py` | Appendix A: alternative structureless references (independent permutation; uniform on the principal-component box) |
| `stage4c.py` | Appendix A: copula reference with the complete pipeline, including the choice of *k*, repeated on each reference data set |
| `sim_control2.py` | Appendix A: positive control varying separation, group proportions, covariance, sample size and distribution shape |
| `analyze_appendix.py` | Appendix A: statistics of the analyses above, variance components, intervals for the equity gaps (writes `results_appendix.json`) |

## License

MIT (code). OULAD and the KU Leuven dataset are licensed separately under CC BY 4.0.
