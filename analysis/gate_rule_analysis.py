"""Gate-rule analysis for LiteFormer-Cascade, computed only from the saved CICIoT2023 test predictions.

The paper's threshold rule accepts a global threshold tau only if |F1_cascade - F1_full| <= f1_tol for tau and all
larger thresholds (two-sided). It therefore also rejects thresholds at which the cascade is MORE accurate than the full
stack. In run 10 XGBoost alone beats the full stack by 0.47 macro-F1, no threshold qualifies, and every flow takes the
slow path (rho = 0). The one-sided rule (F1_cascade >= F1_full - f1_tol) only rejects thresholds that lose accuracy.

Both rules are evaluated with the same 2-fold cross-fitting on the test flows as analysis/revision_analyses.py
(thresholds chosen on one stratified half, applied to the other, then swapped), so no flow is scored with thresholds
chosen on itself. Latency follows Eq. 7 with the per-run component latencies in config_used.json.

Usage:  python analysis/gate_rule_analysis.py results/cic34 analysis/out
Writes: gate_rule_summary.csv, gate_rule_per_run.csv
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

D = sys.argv[1]; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
cfg = json.load(open(os.path.join(D, "config_used.json")))
S = cfg["settings"]["cic34"]; CL = S["classes"]; K = len(CL); BEN = CL.index("BenignTraffic")
GRID = cfg["hyperparameters"]["tau_grid"]; MINC = cfg["hyperparameters"]["min_cal_per_class"]
RUNS = {r["run"]: r for r in S["runs"]}
PD = os.path.join(D, "preds", "cic34") if os.path.isdir(os.path.join(D, "preds", "cic34")) else os.path.join(D, "preds")


def choose_thresholds(pT, yhat_T, yhat_F, y, f1_tol, err_tol, one_sided):
    """Selection rule of liteformer_stack.py; one_sided switches only the global-threshold acceptance test."""
    conf = pT.max(1); f_full = f1_score(y, yhat_F, average="macro") * 100
    d = [f1_score(y, np.where(conf >= t, yhat_T, yhat_F), average="macro") * 100 - f_full for t in GRID]
    ok = [x >= -f1_tol for x in d] if one_sided else [abs(x) <= f1_tol for x in d]
    tau = next((t for i, t in enumerate(GRID) if all(ok[i:])), 1.01)
    tau_c = {}
    for c in range(K):
        mask = yhat_T == c
        if mask.sum() < MINC: tau_c[c] = 1.01; continue
        cand = [t for t in GRID if t >= tau]; good = []
        for t in cand:
            acc = mask & (conf >= t)
            good.append(True if acc.sum() == 0 else (np.mean(yhat_T[acc] != y[acc]) - np.mean(yhat_F[acc] != y[acc]) <= err_tol))
        tau_c[c] = next((t for i, t in enumerate(cand) if all(good[i:])), 1.01)
    return tau_c


RULES = [("two-sided, tol 0.10 (paper)", 0.10, False), ("one-sided, tol 0.10", 0.10, True),
         ("one-sided, tol 0.05", 0.05, True), ("one-sided, tol 0.00", 0.00, True)]
rows = []
for r in sorted(RUNS):
    c = np.load(os.path.join(PD, f"LiteFormer-Cascade_run{r}.npz"))
    f = np.load(os.path.join(PD, f"Full stack (ungated)_run{r}.npz"))
    assert (c["y_true"] == f["y_true"]).all()
    y, pX, yF = c["y_true"], c["p_xgb_cal"], f["y_pred"]; yX = pX.argmax(1)
    tX = RUNS[r]["cascade"]["t_xgb_us"]; tFull = RUNS[r]["t_T_us"] + RUNS[r]["t_F_us"]
    f_full = f1_score(y, yF, average="macro") * 100
    for name, tol, one_sided in RULES:
        yp = np.empty_like(y); fast = np.zeros(len(y), bool)
        for a, b in StratifiedKFold(2, shuffle=True, random_state=1000 + r).split(pX, y):
            tc = choose_thresholds(pX[a], yX[a], yF[a], y[a], tol, 0.005, one_sided)
            fa = pX[b].max(1) >= np.array([tc[k] for k in yX[b]])
            yp[b] = np.where(fa, yX[b], yF[b]); fast[b] = fa
        rho = fast.mean()
        rows.append(dict(rule=name, run=r, macro_f1=f1_score(y, yp, average="macro") * 100, full_f1=f_full,
                         rho=rho * 100, latency_us=tX + (1 - rho) * (tFull - tX), full_latency_us=tFull,
                         benign_fpr=np.mean(yp[y == BEN] != BEN) * 100))
R = pd.DataFrame(rows); R["delta"] = R.macro_f1 - R.full_f1
R.round(4).to_csv(os.path.join(OUT, "gate_rule_per_run.csv"), index=False)
g = R.groupby("rule", sort=False)
T = pd.DataFrame({"macro_f1_mean": g.macro_f1.mean(), "macro_f1_sd": g.macro_f1.std(), "delta_vs_full": g.delta.mean(),
                  "delta_min": g.delta.min(), "rho_mean": g.rho.mean(), "rho_min": g.rho.min(), "rho_max": g.rho.max(),
                  "latency_us": g.latency_us.mean(),
                  "latency_saving_vs_full_pct": 100 * (1 - g.latency_us.mean() / g.full_latency_us.mean()),
                  "runs_all_full": g.rho.apply(lambda s: int((s == 0).sum())), "benign_fpr": g.benign_fpr.mean()})
T.round(3).to_csv(os.path.join(OUT, "gate_rule_summary.csv"))
pd.set_option("display.width", 200); print(T.round(3).to_string())
print("\nrun 10:"); print(R[R.run == 10].set_index("rule")[["macro_f1", "full_f1", "rho", "latency_us"]].round(2).to_string())
