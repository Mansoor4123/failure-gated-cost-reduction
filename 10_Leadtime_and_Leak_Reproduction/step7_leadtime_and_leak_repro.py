"""
CloudTwin - Step 7: (1) sanity re-run of the published Bi-LSTM numbers, (2) reproduction of
the "before the duration fix" numbers, (3) LEAD-TIME evaluation of Prediction-Before-Cost.

Run from the package root:
    python 10_Leadtime_and_Leak_Reproduction/step7_leadtime_and_leak_repro.py <mode>
with <mode> in {orig, leaky, leadtime}. Reads 08_Reproduction_Notebook/cloudtwin_clean.parquet
and borg_traces_data.csv; writes into 10_Leadtime_and_Leak_Reproduction/.

LEAD-TIME DEFINITION. A window of W=5 events ends at event t. The label is the failure flag of
event t+1 of the same job. Only events t that have NOT themselves failed and that have a next
event are used, because P(next fails | current failed) = 0.74 and a model could otherwise
score the failure that is already happening. Features of event t+1 are never seen.

In the simulation a "dangerous decision" is a candidate event t whose NEXT event fails.
Heuristics are chosen on the VALIDATION split, never on test labels.
"""
import json, sys, time as _t
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

MODE = sys.argv[1]
D = "08_Reproduction_Notebook/"
OUT = "10_Leadtime_and_Leak_Reproduction/"
W, EPOCHS, MODEL_SEED = 5, 12, 42
SEEDS = [42, 1, 7, 123, 2024]
device = "mps" if torch.backends.mps.is_available() else "cpu"

df = pd.read_parquet(D + "cloudtwin_clean.parquet")
FEATURES = open(D + "outputs/feature_list.txt").read().split("\n")
if MODE == "leaky":
    raw = pd.read_csv(D + "borg_traces_data.csv", usecols=["time", "collection_id", "start_time", "end_time"])
    assert (raw["collection_id"].to_numpy() == df["collection_id"].to_numpy()).all()
    assert (raw["time"].to_numpy() == df["time"].to_numpy()).all()
    df["duration"] = (raw["end_time"] - raw["start_time"]).to_numpy()   # the original, leaky definition
HEAVY = ["cpu_util_ratio", "mem_util_ratio", "cpu_burst_ratio", "mem_burst_ratio",
         "duration", "cycles_per_instruction", "memory_accesses_per_instruction"]
for c in HEAVY:
    df[c] = np.log1p(df[c].clip(lower=0))
df = df.sort_values(["collection_id", "time"], kind="mergesort").reset_index(drop=True)
X_raw = df[FEATURES].to_numpy(dtype=np.float32)
failed = df["failed"].to_numpy(dtype=np.float32)
jobs = df["collection_id"].to_numpy()
N = len(df)
_, first_idx = np.unique(jobs, return_index=True)
starts = np.zeros(N, dtype=np.int64)
ends = np.append(first_idx[1:], N)
for s, e in zip(first_idx, ends):
    starts[s:e] = s
idx = np.arange(N)
win_idx = np.stack([np.maximum(idx - (W - 1 - k), starts) for k in range(W)], axis=1)
wi = torch.from_numpy(win_idx)

# next-event label (lead-time) -------------------------------------------------------------
has_next = np.zeros(N, bool)
nxt_fail = np.zeros(N, np.float32)
for s, e in zip(first_idx, ends):
    has_next[s:e - 1] = True
    nxt_fail[s:e - 1] = failed[s + 1:e]

if MODE == "leadtime":
    y_all = nxt_fail
    eligible = has_next & (failed == 0)
else:
    y_all = failed
    eligible = np.ones(N, bool)
print(MODE, "eligible rows:", int(eligible.sum()), "positive rate: %.4f" % y_all[eligible].mean(), flush=True)


class BiLSTM(nn.Module):
    def __init__(self, n_feat, hidden=64, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :])).squeeze(-1)


def train_eval(tr, va, te):
    rng = np.random.RandomState(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    sc = StandardScaler().fit(X_raw[tr])
    Xs = np.nan_to_num(sc.transform(X_raw).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    Xt, yt = torch.from_numpy(Xs), torch.from_numpy(y_all)
    tr_i, va_i, te_i = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    model = BiLSTM(len(FEATURES)).to(device)
    pw = torch.tensor([(1 - y_all[tr]).sum() / y_all[tr].sum()], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    @torch.no_grad()
    def predict(indices, bs=8192):
        model.eval()
        return np.concatenate([torch.sigmoid(model(Xt[wi[indices[i:i + bs]]].to(device))).cpu().numpy()
                               for i in range(0, len(indices), bs)])

    best_f1, best_state = -1, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(tr_i)
        for i in range(0, len(order), 512):
            j = order[i:i + 512]
            opt.zero_grad()
            loss = crit(model(Xt[wi[j]].to(device)), yt[j].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        f1v = f1_score(y_all[va_i], (predict(va_i) >= 0.5).astype(int), zero_division=0)
        if f1v > best_f1:
            best_f1, best_state = f1v, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pv, pt = predict(va_i), predict(te_i)
    pred = (pt >= 0.5).astype(int)
    yt_ = y_all[te_i]
    m = dict(n_test=len(te_i), accuracy=accuracy_score(yt_, pred), precision=precision_score(yt_, pred, zero_division=0),
             recall=recall_score(yt_, pred, zero_division=0), f1=f1_score(yt_, pred, zero_division=0),
             roc_auc=roc_auc_score(yt_, pt), pos_rate=float(yt_.mean()))
    return m, va_i, pv, te_i, pt


def split_A():
    rng = np.random.RandomState(42)
    el = np.where(eligible)[0] if MODE == "leadtime" else np.arange(N)
    perm = el[rng.permutation(len(el))] if MODE == "leadtime" else rng.permutation(N)
    n = len(perm)
    m = [np.zeros(N, bool) for _ in range(3)]
    m[0][perm[:int(.70 * n)]] = True
    m[1][perm[int(.70 * n):int(.85 * n)]] = True
    m[2][perm[int(.85 * n):]] = True
    return m


def split_B(seed):
    uj = np.unique(jobs)
    np.random.RandomState(seed).shuffle(uj)
    n = len(uj)
    js = pd.Series(jobs)
    tr = js.isin(set(uj[:int(.70 * n)])).to_numpy()
    va = js.isin(set(uj[int(.70 * n):int(.85 * n)])).to_numpy()
    te = ~(tr | va)
    if MODE == "leadtime":
        tr, va, te = tr & eligible, va & eligible, te & eligible
    return tr, va, te


# ------------------------------------------------------------------ simulation (lead-time)
HEUR = ["max_cpu", "req_cpu", "avg_mem", "max_mem"]
cols = {c: df[c].to_numpy() for c in HEUR + ["avg_cpu"]}
req = df["req_cpu"].to_numpy()


def pool(ids):
    a = cols["avg_cpu"][ids]
    return ids[a < np.quantile(a, 0.25)]


def prefix_for_savings(ids, order_vals, direction, target):
    o = np.argsort(order_vals if direction == "lowest" else -order_vals)
    cum = np.cumsum(req[ids[o]])
    k = int(np.searchsorted(cum, target)) + 1
    return ids[o[:k]]


def simulate(va_i, pv, te_i, pt, tau=0.75):
    """Candidate pools use each split's own P25. Heuristic chosen on validation."""
    out = {}
    # validation: pick the heuristic at CloudTwin's validation savings
    vp = pool(va_i)
    risk_v = dict(zip(va_i, pv))
    kept_v = np.array([i for i in vp if risk_v[i] < tau])
    tgt_v = req[kept_v].sum()
    best = None
    for c in HEUR:
        for d in ("lowest", "highest"):
            k = prefix_for_savings(vp, cols[c][vp], d, tgt_v)
            nd = int(y_all[k].sum())
            if best is None or nd < best[0]:
                best = (nd, c, d)
    out["heur"] = f"{best[2]} {best[1]}"
    tp = pool(te_i)
    risk_t = dict(zip(te_i, pt))
    tot_req = req[te_i].sum()
    base_dang, base_sav = int(y_all[tp].sum()), req[tp].sum()
    kept = np.array([i for i in tp if risk_t[i] < tau])
    out.update(n_cand=len(tp), base_dang=base_dang, base_sav_pct=100 * base_sav / tot_req,
               ct_pods=len(kept), ct_dang=int(y_all[kept].sum()),
               ct_ret=100 * req[kept].sum() / base_sav)
    k = prefix_for_savings(tp, cols[best[1]][tp], best[2], req[kept].sum())
    out.update(h_pods=len(k), h_dang=int(y_all[k].sum()), h_ret=100 * req[k].sum() / base_sav)
    rng = np.random.default_rng(0)
    rd = [y_all[rng.choice(tp, len(kept), replace=False)].sum() for _ in range(1000)]
    out.update(rand_dang=float(np.mean(rd)), rand_sd=float(np.std(rd)))
    # same-pods heuristic
    k2 = prefix_for_savings(tp, cols[best[1]][tp], best[2], 1e18)[:len(kept)] if False else None
    return out


def sweep(te_i, pt):
    tp = pool(te_i)
    risk = dict(zip(te_i, pt))
    base_dang, base_sav = int(y_all[tp].sum()), req[tp].sum()
    rows = []
    for tau in [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9]:
        kept = np.array([i for i in tp if risk[i] < tau])
        d = int(y_all[kept].sum()) if len(kept) else 0
        rows.append(dict(tau=tau, pods=len(kept), dangerous=d, avoided=100 * (base_dang - d) / base_dang,
                         retained=100 * req[kept].sum() / base_sav if len(kept) else 0))
    return rows


results = {}
t0 = _t.time()
if MODE in ("orig", "leaky"):
    for tag, (tr, va, te) in {"A": split_A(), "B": split_B(42)}.items():
        m, va_i, pv, te_i, pt = train_eval(tr, va, te)
        # Original-protocol simulation (dangerous = the event itself failed), tau = 0.75
        P25 = np.quantile(cols["avg_cpu"][te_i], 0.25)
        pl = te_i[cols["avg_cpu"][te_i] < P25]
        rk = dict(zip(te_i, pt))
        kp = np.array([i for i in pl if rk[i] < 0.75])
        bd, bs_ = int(y_all[pl].sum()), req[pl].sum()
        m.update(sim_base_pods=len(pl), sim_base_dang=bd, sim_ct_pods=len(kp),
                 sim_ct_dang=int(y_all[kp].sum()),
                 sim_pct_avoided=100 * (bd - y_all[kp].sum()) / bd,
                 sim_pct_savings_retained=100 * req[kp].sum() / bs_)
        results[tag] = m
        print(MODE, tag, {k: round(v, 4) for k, v in m.items()}, "(%.0fs)" % (_t.time() - t0), flush=True)
    json.dump(results, open(OUT + f"result_{MODE}.json", "w"), indent=2, default=float)
else:
    rows, sims, sweeps = [], [], {}
    tr, va, te = split_A()
    m, va_i, pv, te_i, pt = train_eval(tr, va, te)
    m.update(protocol="A", seed=42); rows.append(m)
    s = simulate(va_i, pv, te_i, pt); s.update(protocol="A", seed=42); sims.append(s)
    sweeps["A"] = sweep(te_i, pt)
    print("A", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, "\n  sim", s, "(%.0fs)" % (_t.time() - t0), flush=True)
    for sd in SEEDS:
        tr, va, te = split_B(sd)
        m, va_i, pv, te_i, pt = train_eval(tr, va, te)
        m.update(protocol="B", seed=sd); rows.append(m)
        s = simulate(va_i, pv, te_i, pt); s.update(protocol="B", seed=sd); sims.append(s)
        sweeps[f"B{sd}"] = sweep(te_i, pt)
        print("B", sd, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, "\n  sim", s, "(%.0fs)" % (_t.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(OUT + "table_leadtime_metrics.csv", index=False)
    pd.DataFrame(sims).to_csv(OUT + "table_leadtime_simulation.csv", index=False)
    json.dump(sweeps, open(OUT + "leadtime_sweeps.json", "w"), indent=1)
print("done", MODE, "%.0fs" % (_t.time() - t0))
