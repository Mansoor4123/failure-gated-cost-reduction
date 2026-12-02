"""
CloudTwin - Step 1: EDA + cleaning + feature engineering.

KEY DESIGN DECISIONS (explain these in the viva):

1. LABEL. The column `failed` (0/1) is the ground truth. Inspection showed it is
   exactly equivalent to `event == 'FAIL'` (both = 92,678 rows). Therefore the columns
   `event`, `instance_events_type` and `collections_events_type` are PERFECT LABEL
   LEAKAGE and are DROPPED from the feature set. Keeping them would give a fake ~100%
   accuracy. This is the single most important preprocessing decision in the pipeline.

2. DICT COLUMNS. `resource_request`, `average_usage`, `maximum_usage`,
   `random_sample_usage` are stringified Python dicts like
   {'cpus': 0.02, 'memory': 0.014}. We parse them with a regex into separate numeric
   cpu/memory columns (regex is used instead of ast.literal_eval purely for speed on
   ~406k rows).

3. DERIVED FEATURES. We add utilisation ratios (used/requested) and task duration,
   because the failure-prediction literature (Gao et al., IEEE BigData 2019) shows that
   the *mismatch* between requested and actually-consumed resources is a much stronger
   failure signal than either raw value alone.

4. MISSING VALUES. cycles_per_instruction / memory_accesses_per_instruction are heavily
   missing (hardware counters are only sampled on some machines). We impute with the
   median and add binary "was missing" flags so the model can learn from missingness
   itself rather than us silently inventing data.
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("outputs", exist_ok=True)

USECOLS = [
    "time", "collection_id", "scheduling_class", "collection_type", "priority",
    "alloc_collection_id", "instance_index", "machine_id", "resource_request",
    "vertical_scaling", "scheduler", "start_time", "end_time",
    "average_usage", "maximum_usage", "random_sample_usage",
    "assigned_memory", "page_cache_memory", "cycles_per_instruction",
    "memory_accesses_per_instruction", "sample_rate", "cluster", "event", "failed",
]

print("Loading...")
df = pd.read_csv("borg_traces_data.csv", usecols=USECOLS, low_memory=False)
print("Loaded:", df.shape)

# ---------------------------------------------------------------- EDA: labels
print("\n=== CLASS BALANCE ===")
vc = df["failed"].value_counts().sort_index()
print(vc)
print("failure rate: %.4f (%.2f%%)" % (df["failed"].mean(), 100 * df["failed"].mean()))
print("\nLeakage check - crosstab(event, failed):")
print(pd.crosstab(df["event"], df["failed"]))

# ---------------------------------------------------------------- EDA: missing
print("\n=== MISSING VALUES (count, %) ===")
miss = pd.DataFrame({
    "n_missing": df.isna().sum(),
    "pct": (100 * df.isna().mean()).round(2),
})
print(miss[miss.n_missing > 0].sort_values("n_missing", ascending=False))

# ------------------------------------------------- parse the stringified dicts
_num = r"([-+0-9.eE]+|None)"


def dict_field(series, key):
    """Extract a numeric value for `key` out of a stringified dict column."""
    pat = re.compile(r"'" + key + r"':\s*" + _num)
    out = series.astype("string").str.extract(pat, expand=False)
    return pd.to_numeric(out.replace("None", np.nan), errors="coerce")


print("\nParsing dict columns...")
for col, prefix in [("resource_request", "req"), ("average_usage", "avg"),
                    ("maximum_usage", "max"), ("random_sample_usage", "rs")]:
    df[f"{prefix}_cpu"] = dict_field(df[col], "cpus")
    df[f"{prefix}_mem"] = dict_field(df[col], "memory")
df = df.drop(columns=["resource_request", "average_usage", "maximum_usage",
                      "random_sample_usage"])

# ------------------------------------------------------- derived features
# Utilisation ratio = what the task actually used / what it asked for.
# eps guards against divide-by-zero for tasks that requested ~0 resources.
eps = 1e-9
df["cpu_util_ratio"] = df["avg_cpu"] / (df["req_cpu"] + eps)
df["mem_util_ratio"] = df["avg_mem"] / (df["req_mem"] + eps)
# Burstiness: how spiky the task is (peak vs mean). Spiky tasks fail more often.
df["cpu_burst_ratio"] = df["max_cpu"] / (df["avg_cpu"] + eps)
df["mem_burst_ratio"] = df["max_mem"] / (df["avg_mem"] + eps)
# How long the task ran before this event.
# NOTE (fixed after paper review): originally computed as
# (end_time - start_time), i.e. the task's FINAL total lifetime. That value is
# constant across every event in a job (verified: identical on 95% of jobs'
# events, including the job's very first event) and is only knowable once the
# task has already ended -- a lookahead/label-leakage bug, since a task's end
# is exactly what "failed" labels. Fixed to genuine elapsed time so far,
# relative to the job's first observed event, which is legitimately known at
# every point in the sequence.
TIME_SENTINEL = 9223372036854775807  # int64-max "unbounded/unknown" sentinel (3 rows)
time_valid = df["time"].ne(TIME_SENTINEL)
job_start_time = (df["time"].where(time_valid)
                  .groupby(df["collection_id"]).transform("min"))
df["duration"] = (df["time"] - job_start_time).clip(lower=0)
df.loc[~time_valid, "duration"] = np.nan  # corrupted timestamp -> median-imputed below
# Whether this instance is part of an alloc set (0 == not allocated).
df["has_alloc"] = (df["alloc_collection_id"].fillna(0) != 0).astype(int)

# clip the ratio explosions caused by near-zero requests
for c in ["cpu_util_ratio", "mem_util_ratio", "cpu_burst_ratio", "mem_burst_ratio"]:
    df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    df[c] = df[c].clip(upper=df[c].quantile(0.999))

# ------------------------------------------------------- missingness flags
for c in ["cycles_per_instruction", "memory_accesses_per_instruction"]:
    df[c + "_missing"] = df[c].isna().astype(int)

print("\n=== BASIC STATS: CPU / MEMORY COLUMNS ===")
usage_cols = ["req_cpu", "req_mem", "avg_cpu", "avg_mem", "max_cpu", "max_mem",
              "assigned_memory", "page_cache_memory", "cpu_util_ratio",
              "mem_util_ratio", "duration"]
print(df[usage_cols].describe().T.to_string())

print("\n=== USAGE BY CLASS (mean, failed=0 vs failed=1) ===")
print(df.groupby("failed")[usage_cols].mean().T.to_string())

# ------------------------------------------------------- FINAL FEATURE SET
# 20 features. Deliberately excludes every leaky event-type column, and excludes
# raw IDs (collection_id / machine_id / instance_index) which are identifiers,
# not generalisable signals.
FEATURES = [
    "req_cpu", "req_mem",                      # requested resources
    "avg_cpu", "avg_mem",                      # actual mean usage
    "max_cpu", "max_mem",                      # actual peak usage
    "rs_cpu",                                  # random-sample cpu
    "assigned_memory", "page_cache_memory",    # memory detail
    "cpu_util_ratio", "mem_util_ratio",        # used-vs-requested mismatch
    "cpu_burst_ratio", "mem_burst_ratio",      # spikiness
    "duration",                                # runtime so far
    "priority", "scheduling_class",            # scheduling signals
    "collection_type", "scheduler", "vertical_scaling", "has_alloc",
    "cycles_per_instruction", "memory_accesses_per_instruction",
    "cycles_per_instruction_missing", "memory_accesses_per_instruction_missing",
]

keep = FEATURES + ["collection_id", "time", "failed"]
clean = df[keep].copy()

# impute remaining NaNs with the median of each column (documented in docstring)
for c in FEATURES:
    if clean[c].isna().any():
        clean[c] = clean[c].fillna(clean[c].median())

# scheduling_class / collection_type / scheduler / priority are small-cardinality
# categoricals but are already integer-coded and ORDINAL in Borg semantics
# (higher priority = more important, higher scheduling_class = more latency-sensitive),
# so we keep them as numeric rather than one-hot encoding. Documented choice.
print("\nCategorical cardinalities:",
      {c: int(clean[c].nunique()) for c in
       ["priority", "scheduling_class", "collection_type", "scheduler",
        "vertical_scaling"]})

print("\nRemaining NaNs after imputation:", int(clean[FEATURES].isna().sum().sum()))

clean.to_parquet("cloudtwin_clean.parquet", index=False)
print("Saved cloudtwin_clean.parquet", clean.shape)

with open("outputs/feature_list.txt", "w") as f:
    f.write("\n".join(FEATURES))

# ---------------------------------------------------------------- CHART 1
fig, ax = plt.subplots(figsize=(6, 4.5))
counts = [int(vc.get(0, 0)), int(vc.get(1, 0))]
bars = ax.bar(["Non-failure (0)", "Failure (1)"], counts,
              color=["#4C78A8", "#E45756"], width=0.6)
for b, c in zip(bars, counts):
    ax.text(b.get_x() + b.get_width() / 2, c, f"{c:,}\n({100*c/sum(counts):.1f}%)",
            ha="center", va="bottom", fontsize=10)
ax.set_ylabel("Number of task events")
ax.set_title("Class distribution: failure vs non-failure\n(Google Borg trace 2019, n=%d)"
             % len(df))
ax.set_ylim(0, max(counts) * 1.18)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("outputs/01_class_distribution.png", dpi=160)
print("Saved outputs/01_class_distribution.png")

# summary table CSV for the paper
pd.DataFrame({
    "class": ["non_failure", "failure"],
    "count": counts,
    "percent": [round(100 * c / sum(counts), 2) for c in counts],
}).to_csv("outputs/table_class_distribution.csv", index=False)
print("Saved outputs/table_class_distribution.csv")
