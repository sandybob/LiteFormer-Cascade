# LiteFormer-Cascade

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24166636.svg)](https://doi.org/10.5281/zenodo.24166636)

Code, run configurations and saved test predictions for

> S. Y. Bobade, R. S. Apare, P. N. Mahalle, H. Joshi. *LiteFormer-Cascade: A Calibrated, Class-Aware Confidence Cascade for Cost-Efficient Fine-Grained IoT Botnet Detection.* Journal of Computers, Mechanical and Management (manuscript 261946, accepted 15 November 2026).

## Results

### CICIoT2023, 34 classes (mean of 10 random splits)

| Model | Accuracy (%) | Macro-F1 (%) | MCC | Latency (µs/flow) |
|---|---:|---:|---:|---:|
| Random Forest | 94.36 | 87.45 | 0.940 | 11,434 |
| XGBoost | 94.96 | 88.69 | 0.947 | 2,411 |
| LightGBM | 94.62 | 87.93 | 0.943 | 1,934 |
| MLP | 92.83 | 84.12 | 0.924 | 163 |
| CNN-LSTM | 91.68 | 82.00 | 0.912 | 679 |
| FT-Transformer | 92.06 | 82.58 | 0.916 | 935 |
| Soft-voting ensemble | 95.00 | 88.78 | 0.947 | 20,294 |
| Tree-only stack | 95.04 | 88.88 | 0.948 | 19,061 |
| Full stack (ungated) | 95.02 | 88.87 | 0.947 | 20,478 |
| **LiteFormer-Cascade** | **95.02** | **88.87** | **0.947** | **5,622** |

Latency is measured on one CPU thread, one flow per call (`latency_protocol` in `results/cic34/config_used.json`).

- **Same accuracy as the full stack at 72.5% lower latency:** 88.87% macro-F1 for both (paired difference +0.01, corrected 95% CI ±0.09), with 5,622 µs per flow instead of 20,478 µs.
- **Calibrated, class-aware routing:** temperature scaling (mean T = 1.34, fitted on the calibration half) lowers the calibration error (ECE) of XGBoost from 1.38% to 0.59% and the NLL from 0.162 to 0.153, without changing any prediction. XGBoost answers 90.7–94.3% of test flows in the 9 runs where a threshold qualifies; in the remaining run, every flow takes the full stack (safe fall-back).
- **Gate placement matters:** the same gate placed after the tree ensembles (tree-path gate) saves only 1.3% of latency; placed in front of the stack, it saves 72.5%.
- **Significance (Wilcoxon signed-rank, Holm-adjusted, 10 paired runs):** the cascade is better than Random Forest, LightGBM, MLP, CNN-LSTM and FT-Transformer (p = 0.020). The +0.18 gain over XGBoost alone is not significant (p = 0.244), and the transformer adds no measurable macro-F1 over the tree-only stack.
- **False alarms:** benign false-positive rate 13.96%, equal to the full stack; benign flows are confused only with low-rate attacks (reconnaissance, web, spoofing, brute force), never with floods (Table 6, `analysis/out/benign_fp_breakdown.csv`).

### N-BaIoT

| Setting | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| 3 classes, 10 random splits | 99.99 | 99.98 |
| 11 classes, 10 random splits | — | 99.74 |
| 3 classes, 9 held-out devices | 99.95 | 99.87 |
| 11 classes, 9 held-out devices (classes present) | — | 99.59 |

On N-BaIoT the gate accepts XGBoost for almost every flow, so the cascade costs about as much as XGBoost alone (611–922 µs per flow, against 14,657–15,124 µs for the full stack).

### Check the main numbers yourself

The CICIoT2023 predictions in this repository reproduce the accuracy, macro-F1 and MCC of the cascade and the full stack in a few seconds:

    python - <<'PY'
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
    for m in ["LiteFormer-Cascade", "Full stack (ungated)"]:
        r = [np.load(f"results/cic34/preds/cic34/{m}_run{i}.npz") for i in range(1, 11)]
        print(m,
              round(100 * np.mean([accuracy_score(d["y_true"], d["y_pred"]) for d in r]), 2),
              round(100 * np.mean([f1_score(d["y_true"], d["y_pred"], average="macro") for d in r]), 2),
              round(np.mean([matthews_corrcoef(d["y_true"], d["y_pred"]) for d in r]), 3))
    PY

Expected output: `95.02 88.87 0.947` for both.

## Contents

| Path | What it is |
|---|---|
| `code/liteformer_stack.py` | The one script that trains every model in every setting and writes every number in Tables 1–4 (see `code/RUNNING.md`) |
| `code/fill_editor_items.py` | Builds the Supplementary Data workbook from the outputs |
| `analysis/revision_analyses.py` | Tables 5 and 6 (tolerance sweep, benign false positives) from the saved predictions only |
| `analysis/out/` | Outputs of `revision_analyses.py` |
| `results/<setting>/config_used.json` | Hyperparameters, software versions, CPU, latency protocol, and for every run: seed, selected k, temperatures, global and per-class thresholds, fast-path fractions, measured component latencies, class counts per split |
| `results/<setting>/summary_*.csv, stats_*.csv, per_class_recall_*.csv` | Tables 1–2 and per-class recall (written by `code/liteformer_stack.py`; archived with the Zenodo release, not stored in this repository) |
| `results/<setting>/preds/*_run<r>.npz` | Saved test predictions of every model and run: `y_true`, `y_pred`; the cascade files also hold the temperature-scaled XGBoost probabilities of every test flow (`p_xgb_cal`) and the routing decision (`routed_full`) |

Settings: `cic34` (CICIoT2023, 34 classes, 10 random splits), `nb3_random`, `nb3_device`, `nb11_random`, `nb11_device` (N-BaIoT, 3 and 11 classes, 10 random splits or 9 leave-one-device-out runs).

## Reproduce Tables 5 and 6 (minutes, no training)

    pip install numpy pandas scikit-learn scipy
    python analysis/revision_analyses.py results/cic34 analysis/out

The script first checks that every saved cascade prediction equals the XGBoost label (fast path) or the full-stack label (routed), then runs the tolerance sweep by two-fold cross-fitting on the test flows and the benign false-positive breakdown.

## Post-publication improvement: one-sided gate rule (not in the paper)

The paper's rule accepts a confidence threshold only if the cascade's macro-F1 is within ±0.10 of the full stack's (two-sided). It therefore also rejects thresholds at which the cascade is *more* accurate. In run 10, XGBoost alone beats the full stack (88.66 vs 88.19 macro-F1), no threshold qualifies, and every flow takes the slow path. A one-sided rule (cascade macro-F1 ≥ full-stack macro-F1 − 0.10) rejects only thresholds that lose accuracy.

Both rules evaluated the same way (2-fold cross-fitting on the saved test predictions, 10 runs, Eq. 7 latency):

| Gate rule | Macro-F1 (%) | Δ vs full stack | Fast path ρ (%), mean [min] | Runs with ρ = 0 | Latency (µs/flow) | Saving vs full stack |
|---|---:|---:|---:|---:|---:|---:|
| Two-sided, ±0.10 (paper) | 88.88 | +0.01 | 78.4 [0.0] | 1 | 6,291 | 69.3% |
| **One-sided, −0.10** | **88.91** | **+0.04** | **93.7 [92.2]** | **0** | **3,552** | **82.7%** |

The one-sided rule removes the fall-back run and cuts the cascade's expected latency by 44% with no loss of macro-F1. Reproduce with `python analysis/gate_rule_analysis.py results/cic34 analysis/out`. To train with it, pass `--gate-rule one-sided` to `code/liteformer_stack.py`; the default stays the paper's rule, so the published numbers are unchanged.

## Reproduce everything (hours, needs the datasets)

See `code/RUNNING.md`. Datasets: CICIoT2023 (https://www.unb.ca/cic/datasets/iotdataset-2023.html) and N-BaIoT (UCI Machine Learning Repository); they are not redistributed here.

## Licence

MIT (see `LICENSE`). Cite the paper and the Zenodo DOI when you use this material.

## What is in this repository and what is on Zenodo

This repository holds the code, the CICIoT2023 run configuration (`results/cic34/config_used.json`), the CICIoT2023 test predictions of the cascade and the full stack for all 10 runs (`results/cic34/preds/cic34/`, enough to rebuild Tables 5–7), and the Supplementary Data workbook (`supplementary/`). The complete result folders of all settings (predictions of every model, CICIoT2023 and N-BaIoT) are archived with the Zenodo release of this repository.
