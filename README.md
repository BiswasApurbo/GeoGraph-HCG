# GeoGraph-HCG

Code for the paper **"GeoGraph-HCG: A Heterogeneous Graph Learning Framework for Historical Conflict Dynamics and Actor–Event Relationship Modeling"**.

GeoGraph-HCG predicts whether an actor took part in a conflict event. It builds a heterogeneous graph from the Correlates of War (COW) inter-state, intra-state and extra-state war data, with two node types (539 actors, 592 conflict events) and three relations (1,468 participation, 736 rivalry, 32 recurrence). The model uses a type-specific feature projection, a two-layer relation-aware graph encoder (R-GCN, five directed relation types) and an MLP link decoder.

## Repository contents

| File | Description |
|---|---|
| `GeoGraph_HCG.ipynb` | Complete pipeline, from the raw COW files to every table and figure in the paper (Kaggle notebook) |
| `geograph_hcg.py` | The same code as a plain Python script (cells marked with `# %%`) |
| `requirements.txt` | Python packages |

## Data

The notebook builds the graph from the three COW war tables:

- Inter-State War Data (v4.0)
- Intra-State War Data (v4.1)
- Extra-State War Data (v4.0)

These are available from the Correlates of War Project at <https://correlatesofwar.org/data-sets/cow-war/>. On Kaggle, attach datasets that contain the three CSV files; the notebook finds them under `/kaggle/input` automatically. If a file is missing and Internet access is on, it is downloaded from the COW website. To run locally, put the three CSV files in a folder and set `RAW_DIR` to it.

## How to run

**Kaggle (recommended):**
1. Create a new notebook and import `GeoGraph_HCG.ipynb`.
2. Attach the COW war datasets.
3. Settings: Accelerator = GPU, Internet = On.
4. Run All. Results are written to `/kaggle/working` (CSV tables) and `/kaggle/working/Figure` (figures).

Set `FAST = True` in the configuration cell for a quick test run with fewer splits and epochs.

**Locally:**
```bash
pip install -r requirements.txt
RAW_DIR=/path/to/cow_csvs python geograph_hcg.py
```
Outputs go to `./outputs`. In the script, comment out the `!pip install` line, which only works inside a notebook.

## Evaluation protocol

- **Splits:** 20 repeated random 70/15/15 splits of the participation edges, and 20 temporal splits (training on the earliest 70% of wars, validation on the next 15%, testing on the latest 15%). Seeds 0–19.
- **No information from held-out links:** message passing and actor features use training edges only, and rivalry edges that would reveal a validation or test link are removed. In each training epoch, 20% of the training edges are hidden and used as supervision targets.
- **Negatives:** each validation or test positive gets one random negative and one hard negative. A hard negative is an actor whose training-period activity overlaps the event within ±10 years, matched to the true actor's history status.
- **Metrics:** accuracy and F1 at a threshold tuned on validation, ROC-AUC, PR-AUC, filtered MRR and Hits@k, Brier score and ECE.
- **Statistics:** paired Wilcoxon tests with Holm correction, Cohen's d_z, Friedman test with Nemenyi critical difference, and TOST equivalence tests.

## Models

| Group | Models |
|---|---|
| Heuristics | Popularity, Recurrence + Popularity |
| Tabular | Logistic Regression, XGBoost, MLP (features only) |
| Graph baselines | Homogeneous GCN, Multiplex R-GCN, GraphSAGE (typed), HGT, HAN, RE-GCN-style (lite) |
| Ablations | HetRGNN + Dot Product, GeoGraph-HCG without recurrence |
| Proposed | GeoGraph-HCG |

## Main outputs

| File | Paper |
|---|---|
| `table_random.csv`, `table_temporal.csv` | Tables 14–15 |
| `significance_*.csv`, `paired_hcg_vs_models_*.csv`, `friedman_ranks_*.csv` | Table 16, Section 4.3 |
| `table_ablation_*.csv` | Table 17 |
| `negative_sensitivity.csv` | Table 18 |
| `cost.csv`, `calibration.csv` | Table 19 |
| `error_by_*.csv` | Table 20 |
| `data_efficiency_models.csv` | Figure 5a |
| `results_hcg_v2.csv`, `results_stacked_baselines.csv` | Section 4.8 |
| `Figure/*.png` | Figures 2–6 (file names match the paper's `Figure/` folder) |

GPU training is not bit-for-bit deterministic, so rerunning the notebook can change the last digit of some results.

## Citation

```bibtex
@article{biswas2026geograph,
  title  = {GeoGraph-HCG: A Heterogeneous Graph Learning Framework for Historical Conflict Dynamics and Actor--Event Relationship Modeling},
  author = {Biswas, Apurbo and Momo, Morzia and Mim, Miyoko Mahzabin and Tonmoy, Tanvir Hasan and Gomes, Dipta Justin},
  year   = {2026},
  note   = {Under review}
}
```

Please also cite the COW war data: Sarkees, M. R. and Wayman, F. W. (2010). *Resort to War: A Data Guide to Inter-State, Extra-State, Intra-State, and Non-State Wars, 1816–2007*. CQ Press.
