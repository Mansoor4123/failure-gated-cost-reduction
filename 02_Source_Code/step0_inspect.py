"""
CloudTwin - Step 0: Load and inspect the Google Borg / Cluster 2019 trace CSV.

Design note (for viva): the raw CSV contains several very large string columns
(cpu_usage_distribution, tail_cpu_usage_distribution) that are per-row histograms.
They are ~90% of the file size and are NOT used by any of our three modules, so we
load only the columns we actually need. This keeps the whole pipeline in memory.
"""
import pandas as pd

# Columns we care about for failure prediction / forecasting / optimisation.
USECOLS = [
    "time", "instance_events_type", "collection_id", "scheduling_class",
    "collection_type", "priority", "alloc_collection_id", "instance_index",
    "machine_id", "resource_request", "constraint", "collections_events_type",
    "vertical_scaling", "scheduler", "start_time", "end_time",
    "average_usage", "maximum_usage", "random_sample_usage",
    "assigned_memory", "page_cache_memory", "cycles_per_instruction",
    "memory_accesses_per_instruction", "sample_rate", "cluster", "event", "failed",
]

df = pd.read_csv("borg_traces_data.csv", usecols=USECOLS, low_memory=False)

print("SHAPE:", df.shape)
print("\nDTYPES:\n", df.dtypes)
print("\nFIRST 10 ROWS:\n", df.head(10).to_string())

print("\n--- candidate failure/label columns ---")
print("\n'failed' value counts:\n", df["failed"].value_counts(dropna=False))
print("\n'event' value counts:\n", df["event"].value_counts(dropna=False))
print("\n'instance_events_type' value counts:\n",
      df["instance_events_type"].value_counts(dropna=False))
print("\n'collections_events_type' value counts:\n",
      df["collections_events_type"].value_counts(dropna=False))

print("\n--- sequence structure check ---")
g = df.groupby(["collection_id", "instance_index"]).size()
print("num unique (collection_id, instance_index) groups:", len(g))
print("rows-per-group describe:\n", g.describe())
print("groups with >=3 rows:", (g >= 3).sum())
print("groups with >=5 rows:", (g >= 5).sum())

print("\n--- label consistency within a task instance ---")
lab = df.groupby(["collection_id", "instance_index"])["failed"].nunique()
print("groups with mixed 'failed' labels:", (lab > 1).sum(), "of", len(lab))
