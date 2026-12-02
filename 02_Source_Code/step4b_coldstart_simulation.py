"""
CloudTwin - Step 4b: Prediction-Before-Cost simulation re-run on the COLD-START
(Protocol B) risk scores, as an honesty check on the Section VI headline result.

WHY THIS SCRIPT EXISTS:
step4_simulation.py runs the Prediction-Before-Cost simulation using
failure_risk_score from Protocol A (random event-level split). Protocol A allows a
job to contribute events to both train and test, so a job that appears in training
can inflate the model's apparent skill on that job's held-out events. Section IV of
the paper already shows this gap directly (96.23% Protocol-A accuracy vs. 64.75%
Protocol-B accuracy). This script asks the harder, more honest question: does the
Prediction-Before-Cost trade-off (94.94% dangerous decisions avoided / 76.78%
savings retained) survive when the risk scores come from the cold-start model
instead, i.e. scores for jobs the model never saw in any form during training?

METHOD: reproduce the EXACT Protocol-B job split and windowing from step2_lstm.py
(same SEED=42, same window construction, same scaler), load the already-trained
state_dict_B weights from model_bilstm_failure.pt (no retraining), score the
Protocol-B test set, and re-run the identical simulate() logic from
step4_simulation.py on those scores.
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score)

SEED = 42
W = 5
np.random.seed(SEED)
torch.manual_seed(SEED)

df = pd.read_parquet("cloudtwin_clean.parquet")
FEATURES = open("outputs/feature_list.txt").read().split("\n")
print("Data:", df.shape, "| features:", len(FEATURES))

HEAVY = ["cpu_util_ratio", "mem_util_ratio", "cpu_burst_ratio", "mem_burst_ratio",
         "duration", "cycles_per_instruction", "memory_accesses_per_instruction"]
for c in HEAVY:
    df[c] = np.log1p(df[c].clip(lower=0))

df = df.sort_values(["collection_id", "time"], kind="mergesort").reset_index(drop=True)
X_raw = df[FEATURES].to_numpy(dtype=np.float32)
y_all = df["failed"].to_numpy(dtype=np.float32)
jobs = df["collection_id"].to_numpy()
N = len(df)

# ---- rebuild sliding windows (identical to step2_lstm.py) --------------------
_, first_idx = np.unique(jobs, return_index=True)
starts = np.zeros(N, dtype=np.int64)
for s, e in zip(first_idx, np.append(first_idx[1:], N)):
    starts[s:e] = s
idx = np.arange(N)
win_idx = np.empty((N, W), dtype=np.int64)
for k in range(W):
    win_idx[:, k] = np.maximum(idx - (W - 1 - k), starts)
wi = torch.from_numpy(win_idx)

# ---- rebuild PROTOCOL A split (needed only to confirm it's untouched here) ---
rng = np.random.RandomState(SEED)
perm = rng.permutation(N)  # must be drawn before Protocol B's RNG to match step2 order

# ---- rebuild PROTOCOL B split: cold-start / by job, identical to step2_lstm.py
uj = np.unique(jobs)
rng2 = np.random.RandomState(SEED)
rng2.shuffle(uj)
n = len(uj)
s_tr, s_va = set(uj[:int(.70 * n)]), set(uj[int(.70 * n):int(.85 * n)])
js = pd.Series(jobs)
b_tr = js.isin(s_tr).to_numpy()
b_va = js.isin(s_va).to_numpy()
b_te = ~(b_tr | b_va)
te_i = np.where(b_te)[0]
print(f"Protocol B (cold-start) test rows: {len(te_i):,}")


class BiLSTM(nn.Module):
    def __init__(self, n_feat, hidden=64, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)


device = "mps" if torch.backends.mps.is_available() else "cpu"
ckpt = torch.load("model_bilstm_failure.pt", map_location=device, weights_only=False)
assert ckpt["window"] == W and ckpt["features"] == FEATURES, "feature/window mismatch"

scB_mean, scB_scale = ckpt["scalerB_mean"], ckpt["scalerB_scale"]
Xs = (X_raw - scB_mean) / scB_scale
Xs = np.nan_to_num(Xs.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
Xt = torch.from_numpy(Xs)

model = BiLSTM(len(FEATURES)).to(device)
model.load_state_dict(ckpt["state_dict_B"])
model.eval()


@torch.no_grad()
def predict(indices, bs=8192):
    out = []
    for i in range(0, len(indices), bs):
        j = indices[i:i + bs]
        out.append(torch.sigmoid(model(Xt[wi[j]].to(device))).cpu().numpy())
    return np.concatenate(out)


p_test = predict(te_i)
y_test = y_all[te_i]
pred = (p_test >= 0.5).astype(int)

m = {"accuracy": accuracy_score(y_test, pred),
     "precision": precision_score(y_test, pred, zero_division=0),
     "recall": recall_score(y_test, pred, zero_division=0),
     "f1": f1_score(y_test, pred, zero_division=0),
     "roc_auc": roc_auc_score(y_test, p_test)}
cm = confusion_matrix(y_test, pred)
print("\n---- sanity check: reproduced PROTOCOL B metrics (should match paper) ----")
for k, v in m.items():
    print(f"{k:10s}: {v:.4f}")
print("Confusion matrix [rows=actual 0/1, cols=pred 0/1]:\n", cm)

# ---- export cold-start risk scores in the same schema as cloudtwin_risk_scores.parquet
out = df.iloc[te_i][["collection_id", "time", "failed"]].copy()
out["failure_risk_score"] = p_test
for c in ["avg_cpu", "avg_mem", "req_cpu", "req_mem", "max_cpu", "max_mem"]:
    out[c] = df.iloc[te_i][c].to_numpy()
out.to_parquet("cloudtwin_risk_scores_coldstart.parquet", index=False)
print(f"\nSaved cloudtwin_risk_scores_coldstart.parquet {out.shape}"
      f" | mean risk = {p_test.mean():.4f}")

# ======================= RE-RUN THE STEP-4 SIMULATION LOGIC ===================
P25 = out["avg_cpu"].quantile(0.25)
low_usage = out["avg_cpu"] < P25
total_req_cpu = out["req_cpu"].sum()
print(f"\nusage threshold (25th pct of avg_cpu, cold-start pop) = {P25:.8f}")
print(f"tasks in the low-usage candidate pool: {int(low_usage.sum())}")


def simulate(mask, name):
    marked = int(mask.sum())
    dangerous = int(out.loc[mask, "failed"].sum())
    saved = float(out.loc[mask, "req_cpu"].sum())
    return {
        "policy": name,
        "pods_marked_for_reduction": marked,
        "pct_of_population_marked": round(100 * marked / len(out), 2),
        "dangerous_decisions": dangerous,
        "pct_of_marked_that_failed": round(100 * dangerous / marked, 2) if marked else 0.0,
        "cpu_savings_units": round(saved, 4),
        "pct_of_total_cpu_saved": round(100 * saved / total_req_cpu, 2),
    }


TAU = 0.75
base = simulate(low_usage, "Baseline optimiser (usage-only, risk-blind)")
ct = simulate(low_usage & (out["failure_risk_score"] < TAU),
              f"CloudTwin optimiser, cold-start risk (usage + risk < {TAU})")

summary = pd.DataFrame([base, ct])
avoided = base["dangerous_decisions"] - ct["dangerous_decisions"]
summary["dangerous_decisions_avoided_vs_baseline"] = [0, avoided]
summary["pct_dangerous_decisions_avoided"] = [
    0.0, round(100 * avoided / base["dangerous_decisions"], 2) if base["dangerous_decisions"] else 0.0]
summary["pct_savings_retained_vs_baseline"] = [
    100.0, round(100 * ct["cpu_savings_units"] / base["cpu_savings_units"], 2)]

print("\n============ COLD-START: BASELINE vs CLOUDTWIN (tau=0.75) ============")
print(summary.T.to_string())
summary.to_csv("outputs/table_baseline_vs_cloudtwin_coldstart.csv", index=False)

rows = []
for tau in [0.5, 0.6, 0.7, 0.75, 0.8, 0.9]:
    r = simulate(low_usage & (out["failure_risk_score"] < tau), f"CloudTwin tau={tau}")
    r["tau"] = tau
    r["pct_savings_retained_vs_baseline"] = round(
        100 * r["cpu_savings_units"] / base["cpu_savings_units"], 2)
    r["pct_dangerous_decisions_avoided"] = round(
        100 * (base["dangerous_decisions"] - r["dangerous_decisions"])
        / base["dangerous_decisions"], 2) if base["dangerous_decisions"] else 0.0
    rows.append(r)
sweep = pd.DataFrame(rows)[
    ["tau", "pods_marked_for_reduction", "pct_of_population_marked",
     "dangerous_decisions", "pct_of_marked_that_failed",
     "pct_of_total_cpu_saved", "pct_savings_retained_vs_baseline",
     "pct_dangerous_decisions_avoided"]]
print("\n============ COLD-START THRESHOLD SWEEP ============")
print(sweep.to_string(index=False))
sweep.to_csv("outputs/table_threshold_sweep_coldstart.csv", index=False)

json.dump({"protocol_B_coldstart_reproduced": m, "confusion": cm.tolist(),
           "baseline": base, "cloudtwin_tau075": ct},
          open("outputs/coldstart_simulation_metrics.json", "w"), indent=2)
print("\nDone. Saved outputs/coldstart_simulation_metrics.json")
