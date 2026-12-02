"""
CloudTwin - Step 6: does the Bi-LSTM veto beat simple vetoes?

For each protocol we take the same low-usage candidate pool as step4 (avg_cpu below its
25th percentile) and ask: if we keep exactly as many tasks as the CloudTwin rule keeps,
how many dangerous decisions (kept AND failed) remain when the kept set is chosen by

  (a) the risk-blind baseline (no veto, keep the whole pool),
  (b) a random veto (1000 random draws of the same size),
  (c) the best of eight single-feature heuristics (max_cpu, req_cpu, avg_mem, max_mem,
      each keeping either the lowest or the highest values),
  (d) CloudTwin (failure_risk_score < 0.75).

Choosing the best heuristic after looking at the test labels favours the heuristics, so
the comparison is conservative with respect to CloudTwin.

Run from the package root:  python 09_Revised_Paper_v2/step6_simple_baselines.py
"""
import numpy as np
import pandas as pd

TAU = 0.75
FILES = {
    "A_online": "08_Reproduction_Notebook/cloudtwin_risk_scores.parquet",
    "B_coldstart": "08_Reproduction_Notebook/cloudtwin_risk_scores_coldstart.parquet",
}
HEUR = ["max_cpu", "req_cpu", "avg_mem", "max_mem"]
rows = []

for tag, path in FILES.items():
    df = pd.read_parquet(path)
    failed = df["failed"].to_numpy() == 1
    req = df["req_cpu"].to_numpy()
    total_req = req.sum()
    low = (df["avg_cpu"] < df["avg_cpu"].quantile(0.25)).to_numpy()
    idx = np.where(low)[0]
    ct = low & (df["failure_risk_score"].to_numpy() < TAU)
    n_keep = int(ct.sum())

    def row(name, kept_idx, extra=None):
        d = int(failed[kept_idx].sum())
        s = 100 * req[kept_idx].sum() / total_req
        base_s = 100 * req[idx].sum() / total_req
        r = dict(protocol=tag, policy=name, pods_marked=len(kept_idx),
                 dangerous=d, pct_marked_failed=round(100 * d / len(kept_idx), 2),
                 pct_cpu_saved=round(s, 2), pct_savings_retained=round(100 * s / base_s, 2))
        r.update(extra or {})
        rows.append(r)

    row("no veto (risk-blind baseline)", idx)

    rng = np.random.default_rng(0)
    draws = [rng.choice(idx, n_keep, replace=False) for _ in range(1000)]
    dang = np.array([failed[d].sum() for d in draws])
    sav = np.array([100 * req[d].sum() / total_req for d in draws])
    base_s = 100 * req[idx].sum() / total_req
    rows.append(dict(protocol=tag, policy="random veto (mean of 1000 draws)",
                     pods_marked=n_keep, dangerous=round(dang.mean(), 1),
                     pct_marked_failed=round(100 * dang.mean() / n_keep, 2),
                     pct_cpu_saved=round(sav.mean(), 2),
                     pct_savings_retained=round(100 * sav.mean() / base_s, 2),
                     dangerous_sd=round(dang.std(), 1)))

    best = None
    for c in HEUR:
        v = df[c].to_numpy()[idx]
        for direction, order in (("lowest", np.argsort(v)), ("highest", np.argsort(-v))):
            k = idx[order[:n_keep]]
            d = int(failed[k].sum())
            if best is None or d < best[0]:
                best = (d, c, direction, k)
    row("best single-feature heuristic (keep %s %s)" % (best[2], best[1]), best[3])

    row("CloudTwin (risk < %.2f)" % TAU, np.where(ct)[0])

    # Equal-savings comparison: for every single-feature ordering, keep the shortest prefix
    # whose CPU savings reach CloudTwin's savings, and report the best (fewest dangerous).
    target = req[np.where(ct)[0]].sum()
    best_m = None
    for c in HEUR:
        v = df[c].to_numpy()[idx]
        for direction, order in (("lowest", np.argsort(v)), ("highest", np.argsort(-v))):
            cum = np.cumsum(req[idx[order]])
            k = int(np.searchsorted(cum, target)) + 1
            kept = idx[order[:k]]
            d = int(failed[kept].sum())
            if best_m is None or d < best_m[0]:
                best_m = (d, c, direction, kept)
    row("best heuristic at CloudTwin's savings (keep %s %s)" % (best_m[2], best_m[1]), best_m[3])

out = pd.DataFrame(rows)
out.to_csv("table_simple_veto_baselines.csv", index=False)
pd.set_option("display.width", 200, "display.max_columns", 20)
print(out.to_string(index=False))
