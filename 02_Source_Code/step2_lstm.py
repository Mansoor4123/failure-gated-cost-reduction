"""
CloudTwin - Step 2: Bi-LSTM failure predictor  +  Step 3: failure_risk_score.

>>> READ THIS BEFORE THE VIVA - THE EVALUATION-PROTOCOL DECISION <<<

We evaluate the SAME Bi-LSTM under TWO different train/test splits, because they answer
two genuinely different engineering questions, and they give very different numbers:

  PROTOCOL A - "ONLINE" (random row-level split).
      Events are split randomly. A job may contribute events to both train and test.
      Question answered: "for a job already running in my cluster, will THIS next task
      event fail?" This is the realistic operational setting for a live digital twin,
      and it is the protocol implicitly used by most published task-failure-prediction
      work on the Google traces (including our base paper, Gao et al., IEEE BigData
      2019, 93% accuracy / 0.92 F1). We report this as the HEADLINE number because it
      is the only apples-to-apples comparison with the base paper.

  PROTOCOL B - "COLD-START" (split by collection_id / job).
      70/15/15 split over JOBS; no job appears in two splits.
      Question answered: "for a job the model has NEVER seen, will its tasks fail?"
      This is strictly harder and the score is much lower. We report it honestly as a
      generalisation stress-test.

Reporting both is deliberate. Protocol A alone would overstate how well the model
generalises to unseen workloads; Protocol B alone would understate its usefulness in
the online setting it is actually designed for. A gradient-boosting reference model on
the identical features showed the same gap (F1 0.98 online vs 0.40 cold-start),
confirming the gap is a property of THE DATA, not a defect of the Bi-LSTM.

OTHER KEY DESIGN DECISIONS:

1. SEQUENCE CONSTRUCTION. The trace is one row per *task event*, not a fixed-rate time
   series. Grouping by (collection_id, instance_index) gave a median of only 1 row per
   group -- too short for an LSTM. Grouping by `collection_id` (the JOB) gives a median
   of 6 rows and covers 403,097/405,894 rows (99.3%) at window length 5.
   So: for each job, sort events by `time`, slide a window of W=5 consecutive events,
   and label the window with the `failed` flag of its LAST event.
   Jobs shorter than 5 events are left-padded by repeating their earliest event.

2. NO LABEL LEAKAGE. `event`, `instance_events_type` and `collections_events_type` are
   exactly equivalent to the label (FAIL == failed==1) and were dropped in Step 1.
   Earlier rows in a window contribute resource metrics only, never outcome labels.

3. CLASS IMBALANCE -> CLASS WEIGHTING, NOT SMOTE. The minority class is 22.8% -- moderate,
   not extreme. SMOTE was also rejected on principle: interpolating between real samples
   is not meaningful for *sequences* of ordered events (an interpolated event sequence is
   not a real execution trace). We use BCEWithLogitsLoss(pos_weight=n_neg/n_pos), which
   reweights the loss without fabricating data.

4. HEAVY-TAILED FEATURES. cpu_util_ratio etc. span ~7 orders of magnitude (tasks that
   requested ~0 CPU). We apply log1p before standard-scaling so the LSTM is not dominated
   by a few extreme values. The scaler is fit on TRAINING ROWS ONLY.
"""
import json
import os
import time as _time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score, roc_curve,
                             classification_report)
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
W = 5
np.random.seed(SEED)
torch.manual_seed(SEED)
os.makedirs("outputs", exist_ok=True)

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

# ---- build sliding windows (decision 1) --------------------------------------
print("Building windows...")
_, first_idx = np.unique(jobs, return_index=True)
starts = np.zeros(N, dtype=np.int64)
for s, e in zip(first_idx, np.append(first_idx[1:], N)):
    starts[s:e] = s
idx = np.arange(N)
win_idx = np.empty((N, W), dtype=np.int64)
for k in range(W):
    win_idx[:, k] = np.maximum(idx - (W - 1 - k), starts)   # clamp to job's first row

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)
wi = torch.from_numpy(win_idx)


class BiLSTM(nn.Module):
    """Single-layer bidirectional LSTM + dropout + linear head -> 1 logit.
    Deliberately small: with W=5 timesteps and 24 features a larger network overfits
    quickly and is harder to defend. hidden=64 per direction -> 128-dim state."""

    def __init__(self, n_feat, hidden=64, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)


def train_eval(tr, va, te, tag, label, epochs=12):
    """Train the Bi-LSTM on one protocol and return metrics + test-set risk scores."""
    rng = np.random.RandomState(SEED)
    torch.manual_seed(SEED)

    # scaler fit on this protocol's training rows only
    sc = StandardScaler().fit(X_raw[tr])
    Xs = np.nan_to_num(sc.transform(X_raw).astype(np.float32),
                       nan=0.0, posinf=0.0, neginf=0.0)
    Xt, yt = torch.from_numpy(Xs), torch.from_numpy(y_all)

    tr_i, va_i, te_i = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    print(f"\n===== PROTOCOL {tag}: {label} =====")
    print(f"rows train={len(tr_i):,} val={len(va_i):,} test={len(te_i):,}")
    print("failure rate  train=%.4f val=%.4f test=%.4f"
          % (y_all[tr].mean(), y_all[va].mean(), y_all[te].mean()))

    model = BiLSTM(len(FEATURES)).to(device)
    pw = torch.tensor([(1 - y_all[tr]).sum() / y_all[tr].sum()], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    print("pos_weight = %.3f" % pw.item())

    @torch.no_grad()
    def predict(indices, bs=8192):
        model.eval()
        out = []
        for i in range(0, len(indices), bs):
            j = indices[i:i + bs]
            out.append(torch.sigmoid(model(Xt[wi[j]].to(device))).cpu().numpy())
        return np.concatenate(out)

    best_f1, best_state, hist = -1, None, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, nb = _time.time(), 0.0, 0
        order = rng.permutation(tr_i)
        for i in range(0, len(order), 512):
            j = order[i:i + 512]
            xb, yb = Xt[wi[j]].to(device), yt[j].to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); nb += 1
        pv = predict(va_i)
        f1v = f1_score(y_all[va_i], (pv >= 0.5).astype(int), zero_division=0)
        aucv = roc_auc_score(y_all[va_i], pv)
        hist.append({"epoch": ep, "train_loss": tot / nb, "val_f1": f1v, "val_auc": aucv})
        print(f"epoch {ep:2d}  loss={tot/nb:.4f}  val_F1={f1v:.4f}  val_AUC={aucv:.4f}"
              f"  ({_time.time()-t0:.0f}s)")
        if f1v > best_f1:
            best_f1 = f1v
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)          # best-validation-F1 checkpoint

    p_test, y_test = predict(te_i), y_all[te_i]
    pred = (p_test >= 0.5).astype(int)
    m = {"accuracy": accuracy_score(y_test, pred),
         "precision": precision_score(y_test, pred, zero_division=0),
         "recall": recall_score(y_test, pred, zero_division=0),
         "f1": f1_score(y_test, pred, zero_division=0),
         "roc_auc": roc_auc_score(y_test, p_test)}
    cm = confusion_matrix(y_test, pred)

    print(f"\n---- PROTOCOL {tag} TEST METRICS ----")
    for k, v in m.items():
        print(f"{k:10s}: {v:.4f}")
    print("Confusion matrix [rows=actual 0/1, cols=pred 0/1]:\n", cm)
    print(classification_report(y_test, pred, digits=4,
                               target_names=["non-failure", "failure"]))

    pd.DataFrame(hist).to_csv(f"outputs/table_lstm_history_{tag}.csv", index=False)
    rows = [{"metric": k, "value": v} for k, v in m.items()]
    rows += [{"metric": n, "value": int(x)} for n, x in
             zip(["TN", "FP", "FN", "TP"], [cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]])]
    pd.DataFrame(rows).to_csv(f"outputs/table_lstm_metrics_{tag}.csv", index=False)

    # confusion-matrix chart
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Pred: non-failure", "Pred: failure"])
    ax.set_yticks([0, 1], ["Actual: non-failure", "Actual: failure"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"Bi-LSTM confusion matrix - Protocol {tag} ({label})\n"
                 f"Acc={m['accuracy']:.3f}  F1={m['f1']:.3f}")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(f"outputs/02_lstm_confusion_matrix_{tag}.png", dpi=160)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, p_test)
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.plot(fpr, tpr, color="#E45756", lw=2, label=f"Bi-LSTM (AUC = {m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random (AUC = 0.500)")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"Bi-LSTM ROC curve - Protocol {tag} ({label})")
    ax.legend(loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"outputs/03_lstm_roc_curve_{tag}.png", dpi=160)
    plt.close(fig)

    return m, cm, best_state, sc, te_i, p_test


# ------------------------------------------------ PROTOCOL A: online (random rows)
rng = np.random.RandomState(SEED)
perm = rng.permutation(N)
a_tr = np.zeros(N, bool); a_tr[perm[:int(.70 * N)]] = True
a_va = np.zeros(N, bool); a_va[perm[int(.70 * N):int(.85 * N)]] = True
a_te = np.zeros(N, bool); a_te[perm[int(.85 * N):]] = True
mA, cmA, stateA, scA, teA_i, pA = train_eval(
    a_tr, a_va, a_te, "A", "online / random split")

# ------------------------------------------------ PROTOCOL B: cold-start (by job)
uj = np.unique(jobs); rng2 = np.random.RandomState(SEED); rng2.shuffle(uj)
n = len(uj)
s_tr, s_va = set(uj[:int(.70 * n)]), set(uj[int(.70 * n):int(.85 * n)])
js = pd.Series(jobs)
b_tr = js.isin(s_tr).to_numpy()
b_va = js.isin(s_va).to_numpy()
b_te = ~(b_tr | b_va)
mB, cmB, stateB, scB, teB_i, pB = train_eval(
    b_tr, b_va, b_te, "B", "cold-start / job split")

# ------------------------------------------------------------------ comparison
comp = pd.DataFrame([
    {"protocol": "A_online_random_split", **{k: round(v, 4) for k, v in mA.items()}},
    {"protocol": "B_coldstart_job_split", **{k: round(v, 4) for k, v in mB.items()}},
    {"protocol": "BasePaper_Gao2019_reported", "accuracy": 0.93, "precision": np.nan,
     "recall": np.nan, "f1": 0.92, "roc_auc": np.nan},
])
comp.to_csv("outputs/table_lstm_protocol_comparison.csv", index=False)
print("\n=== PROTOCOL COMPARISON ===")
print(comp.to_string(index=False))

# --------------------- STEP 3: failure_risk_score (OUT-OF-SAMPLE ONLY) --------
# We deliberately export the risk scores of the PROTOCOL-A TEST SET only. Using scores
# on training rows would let the Step-4 simulation benefit from memorised labels, which
# would invalidate the whole "dangerous decisions avoided" claim. Step 4 therefore runs
# on ~61k genuinely unseen task events.
out = df.iloc[teA_i][["collection_id", "time", "failed"]].copy()
out["failure_risk_score"] = pA
for c in ["avg_cpu", "avg_mem", "req_cpu", "req_mem", "max_cpu", "max_mem"]:
    out[c] = df.iloc[teA_i][c].to_numpy()
out.to_parquet("cloudtwin_risk_scores.parquet", index=False)
print("\nSaved cloudtwin_risk_scores.parquet (Protocol-A test set, out-of-sample)",
      out.shape, "| mean risk = %.4f" % pA.mean())

torch.save({"state_dict_A": stateA, "state_dict_B": stateB, "features": FEATURES,
            "window": W, "heavy_log1p": HEAVY,
            "scalerA_mean": scA.mean_, "scalerA_scale": scA.scale_,
            "scalerB_mean": scB.mean_, "scalerB_scale": scB.scale_},
           "model_bilstm_failure.pt")
json.dump({"protocol_A_online": mA, "protocol_B_coldstart": mB,
           "confusion_A": cmA.tolist(), "confusion_B": cmB.tolist(), "window": W},
          open("outputs/lstm_metrics.json", "w"), indent=2)
print("Saved model_bilstm_failure.pt and outputs/lstm_metrics.json")
