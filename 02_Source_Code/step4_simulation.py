"""
CloudTwin - Step 4: retrospective trace-driven simulation of the resource-optimisation
rule ("Prediction-Before-Cost").

No new model is trained here. We replay the held-out task events and ask: if a cost
optimiser had been running, which tasks would it have down-sized, and how many of those
tasks actually went on to FAIL? Down-sizing a task that is about to fail is a
"dangerous decision" -- it makes a likely failure more likely still.

KEY DESIGN DECISIONS (explain these in the viva):

1. WHICH ROWS. We simulate ONLY on the Protocol-A test set (60,885 task events the
   failure model never saw during training). Running the simulation on training rows
   would let the optimiser benefit from memorised labels and would make the
   "dangerous decisions avoided" claim meaningless.

2. "LOW USAGE" DEFINITION. A task is a cost-reduction candidate if its avg_cpu is below
   the 25th percentile of avg_cpu across the simulated population -- the bottom-quartile
   rule named in the CloudTwin design. The percentile is computed on the test set itself,
   so both optimisers see exactly the same candidate pool.

3. BASELINE OPTIMISER (risk-blind): mark if usage < P25. This is the naive cost optimiser
   that most autoscalers implement today.

4. CLOUDTWIN OPTIMISER (Prediction-Before-Cost): mark if usage < P25 AND
   failure_risk_score < TAU (default TAU = 0.75). Identical savings logic, plus one
   veto from the Bi-LSTM.

5. SAVINGS METRIC. "Resource savings" = the sum of REQUESTED CPU (req_cpu) over marked
   tasks, expressed as a % of total requested CPU in the population. We use *requested*
   rather than *used* resources because that is what a scheduler actually reclaims when
   it down-sizes a task. We report savings retained as a % of the baseline's savings, so
   the safety/savings trade-off is explicit.

6. HONEST FRAMING. CloudTwin cannot increase savings -- its rule is strictly a subset of
   the baseline's. The claim is a TRADE: give up a small slice of savings to remove a
   large share of dangerous decisions. The table reports both sides.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_parquet("cloudtwin_risk_scores.parquet")
print("Simulating on %d out-of-sample task events" % len(df))
print("actual failure rate in this population: %.4f" % df["failed"].mean())

# ---- decision 2: bottom-quartile usage rule ---------------------------------
P25 = df["avg_cpu"].quantile(0.25)
low_usage = df["avg_cpu"] < P25
print("usage threshold (25th pct of avg_cpu) = %.8f" % P25)
print("tasks in the low-usage candidate pool: %d" % int(low_usage.sum()))

total_req_cpu = df["req_cpu"].sum()


def simulate(mask, name):
    """Score one optimiser policy over the population."""
    marked = int(mask.sum())
    dangerous = int(df.loc[mask, "failed"].sum())         # marked AND actually failed
    saved = float(df.loc[mask, "req_cpu"].sum())
    return {
        "policy": name,
        "pods_marked_for_reduction": marked,
        "pct_of_population_marked": round(100 * marked / len(df), 2),
        "dangerous_decisions": dangerous,
        "pct_of_marked_that_failed": round(100 * dangerous / marked, 2) if marked else 0.0,
        "cpu_savings_units": round(saved, 4),
        "pct_of_total_cpu_saved": round(100 * saved / total_req_cpu, 2),
    }


# ---- decisions 3 + 4 ---------------------------------------------------------
TAU = 0.75
base = simulate(low_usage, "Baseline optimiser (usage-only, risk-blind)")
ct = simulate(low_usage & (df["failure_risk_score"] < TAU),
              f"CloudTwin optimiser (usage + risk < {TAU})")

summary = pd.DataFrame([base, ct])
# decision 6: express the trade explicitly
avoided = base["dangerous_decisions"] - ct["dangerous_decisions"]
summary["dangerous_decisions_avoided_vs_baseline"] = [0, avoided]
summary["pct_dangerous_decisions_avoided"] = [
    0.0, round(100 * avoided / base["dangerous_decisions"], 2)]
summary["pct_savings_retained_vs_baseline"] = [
    100.0, round(100 * ct["cpu_savings_units"] / base["cpu_savings_units"], 2)]

print("\n================ BASELINE vs CLOUDTWIN (tau=0.75) ================")
print(summary.T.to_string())
summary.to_csv("outputs/table_baseline_vs_cloudtwin.csv", index=False)

# ---- threshold sweep --------------------------------------------------------
rows = []
for tau in [0.5, 0.6, 0.7, 0.75, 0.8, 0.9]:
    r = simulate(low_usage & (df["failure_risk_score"] < tau), f"CloudTwin tau={tau}")
    r["tau"] = tau
    r["pct_savings_retained_vs_baseline"] = round(
        100 * r["cpu_savings_units"] / base["cpu_savings_units"], 2)
    r["pct_dangerous_decisions_avoided"] = round(
        100 * (base["dangerous_decisions"] - r["dangerous_decisions"])
        / base["dangerous_decisions"], 2)
    rows.append(r)
sweep = pd.DataFrame(rows)[
    ["tau", "pods_marked_for_reduction", "pct_of_population_marked",
     "dangerous_decisions", "pct_of_marked_that_failed",
     "pct_of_total_cpu_saved", "pct_savings_retained_vs_baseline",
     "pct_dangerous_decisions_avoided"]]
print("\n================ THRESHOLD SWEEP ================")
print(sweep.to_string(index=False))
sweep.to_csv("outputs/table_threshold_sweep.csv", index=False)

# ---------------------------------------------------------------- CHART 5
fig, ax = plt.subplots(figsize=(7.4, 4.8))
ax.plot(sweep["tau"], sweep["pct_of_population_marked"], "o-", color="#4C78A8",
        lw=2, label="Savings opportunity (% of pods marked)")
ax.plot(sweep["tau"], sweep["pct_of_marked_that_failed"], "s-", color="#E45756",
        lw=2, label="Danger (% of marked pods that actually failed)")
ax.axvline(0.75, ls="--", color="gray", lw=1)
ax.text(0.752, ax.get_ylim()[1] * 0.95, "chosen tau = 0.75", fontsize=8, color="gray")
ax.axhline(base["pct_of_marked_that_failed"], ls=":", color="#B0413E", lw=1.2)
ax.text(0.5, base["pct_of_marked_that_failed"] + 0.4,
        f"risk-blind baseline danger = {base['pct_of_marked_that_failed']:.1f}%",
        fontsize=8, color="#B0413E")
ax.set_xlabel("Failure-risk threshold  tau")
ax.set_ylabel("Percent")
ax.set_title("CloudTwin threshold sweep: savings opportunity vs dangerous decisions")
ax.legend(fontsize=9); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("outputs/05_threshold_sweep.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- CHART 6
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
names = ["Baseline\n(risk-blind)", "CloudTwin\n(tau=0.75)"]
cols = ["#4C78A8", "#54A24B"]

ax = axes[0]
v = [base["dangerous_decisions"], ct["dangerous_decisions"]]
b = ax.bar(names, v, color=["#E45756", "#54A24B"], width=.6)
for bb, x in zip(b, v):
    ax.text(bb.get_x() + bb.get_width() / 2, x, f"{x:,}", ha="center", va="bottom")
ax.set_title(f"Dangerous decisions\n({summary['pct_dangerous_decisions_avoided'][1]:.1f}% avoided)")
ax.set_ylabel("Pods down-sized that actually failed")
ax.set_ylim(0, max(v) * 1.18)

ax = axes[1]
v = [base["pods_marked_for_reduction"], ct["pods_marked_for_reduction"]]
b = ax.bar(names, v, color=cols, width=.6)
for bb, x in zip(b, v):
    ax.text(bb.get_x() + bb.get_width() / 2, x, f"{x:,}", ha="center", va="bottom")
ax.set_title("Pods marked for cost reduction")
ax.set_ylabel("Number of pods")
ax.set_ylim(0, max(v) * 1.18)

ax = axes[2]
v = [100.0, summary["pct_savings_retained_vs_baseline"][1]]
b = ax.bar(names, v, color=cols, width=.6)
for bb, x in zip(b, v):
    ax.text(bb.get_x() + bb.get_width() / 2, x, f"{x:.1f}%", ha="center", va="bottom")
ax.set_title("CPU savings retained\n(relative to risk-blind baseline)")
ax.set_ylabel("% of baseline savings")
ax.set_ylim(0, 118)

for a in axes:
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Baseline vs CloudTwin resource optimiser (60,885 held-out task events)",
             fontsize=12)
fig.tight_layout()
fig.savefig("outputs/06_baseline_vs_cloudtwin.png", dpi=160)
plt.close(fig)
print("\nSaved outputs/05_threshold_sweep.png and outputs/06_baseline_vs_cloudtwin.png")
