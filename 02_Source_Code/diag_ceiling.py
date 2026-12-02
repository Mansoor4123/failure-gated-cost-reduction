"""Diagnostic (not a paper deliverable): what is the achievable signal ceiling?

Runs HistGradientBoosting on the SAME 24 features under two evaluation protocols:
  A) split by collection_id (job)  -- the strict protocol used for the Bi-LSTM
  B) random row-level split        -- the looser protocol most published papers use
This tells us whether the Bi-LSTM's F1 is model weakness or a genuine data ceiling.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

df = pd.read_parquet("cloudtwin_clean.parquet")
F = open("outputs/feature_list.txt").read().split("\n")
X = df[F].to_numpy(np.float32); y = df["failed"].to_numpy(int); jobs = df["collection_id"].to_numpy()
rng = np.random.RandomState(42)

def run(tr, te, name):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                       class_weight="balanced", random_state=42)
    m.fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]; pr = (p >= 0.5).astype(int)
    print(f"{name:28s} acc={accuracy_score(y[te],pr):.4f} "
          f"F1={f1_score(y[te],pr):.4f} AUC={roc_auc_score(y[te],p):.4f}")

uj = np.unique(jobs); rng.shuffle(uj)
tj = set(uj[:int(.85*len(uj))])
m = pd.Series(jobs).isin(tj).to_numpy()
run(m, ~m, "A) GBM, job-level split")

idx = rng.permutation(len(y)); cut = int(.85*len(y))
tr = np.zeros(len(y), bool); tr[idx[:cut]] = True
run(tr, ~tr, "B) GBM, random row split")
