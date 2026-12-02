"""
CloudTwin - Step 2c: Protocol-B (cold-start) multi-seed variance check.

WHY: the paper claims failure behaviour is strongly job-specific. If that's true,
which particular jobs land in the Protocol-B test split (job-level, only 4,057
jobs total) could swing the result. This reruns Protocol B training end-to-end
across 5 different job-split seeds (same 70/15/15 ratio, same model/training
procedure, only the job-to-split assignment changes) and reports mean +/- std,
so the paper can report a variance-aware cold-start number instead of a single
lucky/unlucky split.
"""
import json
import time as _time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

W = 5
SEEDS = [42, 1, 7, 123, 2024]
MODEL_SEED = 42  # keep model init/training stochasticity fixed; vary only the job split

df = pd.read_parquet("cloudtwin_clean.parquet")
FEATURES = open("outputs/feature_list.txt").read().split("\n")

HEAVY = ["cpu_util_ratio", "mem_util_ratio", "cpu_burst_ratio", "mem_burst_ratio",
         "duration", "cycles_per_instruction", "memory_accesses_per_instruction"]
for c in HEAVY:
    df[c] = np.log1p(df[c].clip(lower=0))

df = df.sort_values(["collection_id", "time"], kind="mergesort").reset_index(drop=True)
X_raw = df[FEATURES].to_numpy(dtype=np.float32)
y_all = df["failed"].to_numpy(dtype=np.float32)
jobs = df["collection_id"].to_numpy()
N = len(df)

_, first_idx = np.unique(jobs, return_index=True)
starts = np.zeros(N, dtype=np.int64)
for s, e in zip(first_idx, np.append(first_idx[1:], N)):
    starts[s:e] = s
idx = np.arange(N)
win_idx = np.empty((N, W), dtype=np.int64)
for k in range(W):
    win_idx[:, k] = np.maximum(idx - (W - 1 - k), starts)
device = "mps" if torch.backends.mps.is_available() else "cpu"
wi = torch.from_numpy(win_idx)


class BiLSTM(nn.Module):
    def __init__(self, n_feat, hidden=64, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)


def run_one_split(split_seed, epochs=12):
    uj = np.unique(jobs)
    rng2 = np.random.RandomState(split_seed)
    rng2.shuffle(uj)
    n = len(uj)
    s_tr, s_va = set(uj[:int(.70 * n)]), set(uj[int(.70 * n):int(.85 * n)])
    js = pd.Series(jobs)
    b_tr = js.isin(s_tr).to_numpy()
    b_va = js.isin(s_va).to_numpy()
    b_te = ~(b_tr | b_va)
    tr_i, va_i, te_i = np.where(b_tr)[0], np.where(b_va)[0], np.where(b_te)[0]

    rng = np.random.RandomState(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)

    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X_raw[b_tr])
    Xs = np.nan_to_num(sc.transform(X_raw).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Xt, yt = torch.from_numpy(Xs), torch.from_numpy(y_all)

    model = BiLSTM(len(FEATURES)).to(device)
    pw = torch.tensor([(1 - y_all[b_tr]).sum() / y_all[b_tr].sum()], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    @torch.no_grad()
    def predict(indices, bs=8192):
        model.eval()
        out = []
        for i in range(0, len(indices), bs):
            j = indices[i:i + bs]
            out.append(torch.sigmoid(model(Xt[wi[j]].to(device))).cpu().numpy())
        return np.concatenate(out)

    best_f1, best_state = -1, None
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(tr_i)
        for i in range(0, len(order), 512):
            j = order[i:i + 512]
            xb, yb = Xt[wi[j]].to(device), yt[j].to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        pv = predict(va_i)
        f1v = f1_score(y_all[va_i], (pv >= 0.5).astype(int), zero_division=0)
        if f1v > best_f1:
            best_f1 = f1v
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    p_test, y_test = predict(te_i), y_all[te_i]
    pred = (p_test >= 0.5).astype(int)
    return {
        "split_seed": split_seed,
        "n_test": len(te_i),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, p_test),
    }


rows = []
for s in SEEDS:
    t0 = _time.time()
    r = run_one_split(s)
    print(f"split_seed={s:5d}  acc={r['accuracy']:.4f}  f1={r['f1']:.4f}  "
          f"auc={r['roc_auc']:.4f}  n_test={r['n_test']:,}  ({_time.time()-t0:.0f}s)")
    rows.append(r)

out = pd.DataFrame(rows)
summary = out[["accuracy", "precision", "recall", "f1", "roc_auc"]].agg(["mean", "std"])
print("\n=== PROTOCOL B, 5-SEED JOB-SPLIT VARIANCE ===")
print(out.to_string(index=False))
print()
print(summary.to_string())

out.to_csv("outputs/table_protocolB_multiseed.csv", index=False)
summary.to_csv("outputs/table_protocolB_multiseed_summary.csv")
json.dump({"per_seed": rows,
           "mean": summary.loc["mean"].to_dict(),
           "std": summary.loc["std"].to_dict()},
          open("outputs/protocolB_multiseed.json", "w"), indent=2)
print("\nSaved outputs/table_protocolB_multiseed.csv, "
      "outputs/table_protocolB_multiseed_summary.csv, outputs/protocolB_multiseed.json")
