# GeoGraph-HCG

Code and results for the paper **"Graph Structure Adds Little Beyond Actor Activity: A Leakage-Free Benchmark of Heterogeneous Graph Models for Predicting War Participation in Correlates of War Data"** (under review).

The study asks whether relational structure helps predict which actors took part in a war. It builds a heterogeneous graph from the Correlates of War (COW) inter-state, intra-state and extra-state war data, with two node types (539 actors, 592 wars) and three relations (1,468 participation, 736 rivalry, 32 recurrence). It then compares 14 models on actor–war link prediction under a leakage-free protocol. The models range from popularity heuristics to six graph neural networks and a relation-aware reference model, **HCG**: a type-specific input projection, a two-layer R-GCN over five directed relation types, and an MLP decoder.

Main findings: the graph models do not beat a feature-only MLP on random splits. HGT is best on later wars. No model ranks true participants better than actor popularity. Recurrence edges add nothing, and actors without earlier wars stay near chance.

## Repository contents

| File | Description |
|---|---|
| `GeoGraph_HCG.ipynb` | Full pipeline, from the raw COW files to every result in the paper (Kaggle notebook, with outputs) |
| `make_figures.py` | Draws Figures 2–6 of the paper from the result files |
| `Figure/fig_architecture.tex` | TikZ source of Figure 1 |
| `results/results_v2.zip` | All result files of the run reported in the paper |
| `results/leak_audit.csv` | Leakage audit (Section 4.5): the earlier protocol vs the leakage-free protocol |

### Notebook structure

The notebook has two parts.

- **Part B (cells 35–49) is the pipeline of the paper.** It is self-contained: it installs the packages, loads the data and defines all models itself. Run it from cell 35.
- **Part A (cells 0–34) is the earlier, superseded pipeline.** It is kept only because its cell 26 produces the leakage audit in Section 4.5 (`leak_audit.csv`). Its other results are **not** used in the paper; they were affected by issues fixed in Part B (one fixed temporal split, overwritten per-split results, varying data-efficiency test sets).

| Cell | Step | Paper |
|---|---|---|
| 35 | Setup and configuration | Section 3.8 |
| 36 | Data loading, harmonisation, graph; counts and missing values | Section 3.1, Tables 2–3 |
| 37 | Features, splits, negative sampling, leakage checks, split sizes | Sections 3.3–3.5, Tables 4–7 |
| 38 | All 14 models (HCG and baselines) | Sections 3.6–3.7 |
| 39 | Metrics, calibration, resumable run loop | Section 3.9 |
| 40 | Equal-budget hyperparameter search | Section 3.8, Table 8 |
| 41 | Random split, 20 splits | Table 9, Figures 2 and 4a |
| 42 | Rolling-origin temporal split, 5 origins × 5 seeds | Tables 10–11, Figures 2 and 4b |
| 43 | Data efficiency with a fixed test set | Figure 5a |
| 44–45 | Feature-leakage ablation (cell 45 reprints the summary after a print error at the end of cell 44; the runs in cell 44 completed) | Table 16 |
| 46 | Statistics: corrected *t*-test, Holm, TOST, bootstrap, Friedman–Nemenyi; gain over popularity | Tables 12–13, 17 |
| 47 | Calibration, cost, training curves, negative statistics, error analysis, worked example | Tables 7, 18–21, Figure 6 |
| 48 | Zip the results | – |
| 49 | Negative-sampling sensitivity | Table 15 |

## Data

The notebook uses the three COW war tables, 1816–2007:

- Inter-State War Data (v4.0)
- Intra-State War Data (v4.1)
- Extra-State War Data (v4.0)

They are available from the Correlates of War Project at <https://correlatesofwar.org/data-sets/cow-war/>. The paper's run used the Kaggle copy at <https://www.kaggle.com/datasets/umichigan/interstate-wars>. The notebook finds the three CSV files anywhere under `/kaggle/input` (or the current folder) and recognises them by file name and columns.

## How to run

**Kaggle (recommended)**

1. Create a new notebook and import `GeoGraph_HCG.ipynb`.
2. Attach the COW war dataset.
3. Settings: Accelerator = GPU, Internet = On (for `pip install`).
4. Run cells 35–49 in order. Results are written to `/kaggle/working/v2`; cell 48 zips them into `/kaggle/working/results_v2.zip`.

Every experiment saves its rows after each seed and skips finished runs when rerun, so a cell can be rerun after a session timeout. Set `FAST = True` in cell 35 for a quick test (about 10 minutes). The full run takes about one hour on a Tesla T4.

**Figures**

```bash
unzip results/results_v2.zip -d results_v2
python make_figures.py results_v2 Figure
```

## Evaluation protocol

- **Splits.** Random: participation edges split 70/15/15, seeds 0–19. Temporal: rolling origin; training on the first 50, 55, 60, 65 or 70% of wars by start year, validation on the next 15% and testing on the next 15%, five seeds per origin. Temporal test wars have no training links (event-inductive).
- **No leakage from held-out links.** Message passing and actor features use training edges only. Rivalry edges between co-participants of any validation, test or later war are removed. In each epoch, 20% of the training edges are hidden and used as supervision targets.
- **Negatives.** Each test positive gets one random and one hard negative. A hard negative is matched to the true actor's history status, and its activity lies within ±10 years of the war. If no such actor exists, the sampler falls back to any non-participant.
- **Tuning.** Every trainable model gets 10 configurations, selected by validation ROC-AUC. Test data are never used.
- **Metrics.** Accuracy and F1 at a validation-tuned threshold; ROC-AUC and PR-AUC against hard and random negatives; filtered and time-filtered MRR and Hits@10; Brier score and ECE under the balanced design and at the real base rate.
- **Statistics.** Random split: corrected resampled *t*-test (Nadeau–Bengio), Holm correction and TOST equivalence. Temporal split: event-level bootstrap plus a paired *t*-test on the origin means. Friedman test with the Nemenyi critical difference over all 14 models.

## Models

| Group | Models |
|---|---|
| Heuristics | Popularity, Recurrence + popularity |
| Tabular / no graph | Logistic regression, XGBoost, MLP (features only) |
| Graph baselines | Homogeneous GCN, Multiplex R-GCN, Typed GraphSAGE, HGT, HAN, RE-GCN-style (lite) |
| Reference model and ablations | HCG, HCG with dot-product decoder, HCG without recurrence edges |

## Main result files (`results_v2.zip`)

| File | Paper |
|---|---|
| `harmonisation_counts.csv`, `missingness_by_war_type.csv` | Table 2 |
| `split_manifest.csv` | Table 6 |
| `v2_negative_stats.csv` | Table 7 |
| `tuning.csv`, `tuning_summary.csv`, `model_cfg.json` | Table 8 |
| `v2_random.csv`, `v2_temporal.csv` (per run) | Tables 9–11, 14 |
| `v2_significance.csv` | Table 12 |
| `v2_friedman.csv` | Table 13 |
| `v2_negative_sensitivity.csv`, `v2_sens_*` | Table 15 |
| `v2_feature_ablation.csv`, `v2_feature_ablation_delta.csv` | Table 16 |
| `v2_gain_over_popularity.csv` | Table 17 |
| `v2_calibration.csv` | Table 18 |
| `v2_cost.csv`, `hardware.json` | Table 19 |
| `v2_error_by_type_history.csv`, `v2_error_diagnostic.csv` | Table 20 |
| `v2_worked_example.csv` | Table 21 |
| `v2_data_efficiency.csv` | Figure 5a |
| `v2_random_hist.csv`, `v2_temporal_hist.csv` | Figure 6 |
| `v2_random_pairs.csv`, `v2_temporal_pairs.csv` | Per-pair test scores used for the bootstrap and the error analysis |

## Software

Python 3.13, PyTorch 2.11, PyTorch Geometric 2.8.1, XGBoost 3.4.1, scikit-learn, SciPy, pandas, matplotlib. GPU training is not bit-for-bit deterministic, so a rerun can change the last digit of some results.

## Citation

```bibtex
@article{biswas2026graphstructure,
  title  = {Graph Structure Adds Little Beyond Actor Activity: A Leakage-Free Benchmark of Heterogeneous Graph Models for Predicting War Participation in Correlates of War Data},
  author = {Biswas, Apurbo and Momo, Morzia and Mim, Miyoko Mahzabin and Tonmoy, Tanvir Hasan and Gomes, Dipta Justin},
  year   = {2026},
  note   = {Under review}
}
```

Please also cite the COW war data: Sarkees, M. R. and Wayman, F. W. (2010). *Resort to War: A Data Guide to Inter-State, Extra-State, Intra-State, and Non-State Wars, 1816–2007*. CQ Press.
