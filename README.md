# Gating Cost Reduction on Predicted Task Failure

Code, results and trained weights for a trace-driven evaluation of **Prediction-Before-Cost**:
a cost optimizer down-sizes a task only if its usage is low **and** a failure predictor
(Bi-LSTM) says its failure risk is low. Evaluated on the Google Cluster Workload Traces 2019.

This is a **replay of recorded trace data**, not a running Kubernetes cluster.

## Main findings

| Setting | Dangerous down-sizing decisions avoided | CPU savings kept |
|---|---|---|
| Lead-time scores (predict next event), jobs seen in training | 76.6% | 87.8% |
| Lead-time scores, **unseen jobs** (mean of 5 job splits) | 49.2% (s.d. 12.6) | 74.7% (s.d. 19.2) |
| Same-event scores, jobs seen in training (upper bound) | 94.2% | 76.5% |
| Same-event scores, unseen jobs | 79.5% | 68.0% |

* Lead-time AUC on unseen jobs: 0.78 (s.d. 0.07) over 5 job splits.
* On unseen jobs a single request-size heuristic (chosen on validation data) avoids 57.5% on average,
  so the learned score is **not shown to be necessary** there.
* A duration feature leaked each job's final lifetime. Fixing it moved cold-start accuracy from 64.75% to 77.43%.
  Both versions are reproduced by `10_Leadtime_and_Leak_Reproduction/step7_leadtime_and_leak_repro.py`.
* A random event-level split overstates cold-start accuracy by 18 to 27 points.

## Layout

```
02_Source_Code/                  pipeline scripts (step0 ... step6)
03_Output_Charts/                charts produced by the scripts
04_Result_Tables_and_Metrics/    CSV / JSON result tables and results_summary.txt
05_Trained_Models/               Bi-LSTM and TFT weights (PyTorch)
08_Reproduction_Notebook/        end-to-end notebook, cleaned data, risk scores
10_Leadtime_and_Leak_Reproduction/   lead-time experiment, leak reproduction, logs and tables
```

## Reproducing

Python 3.11, PyTorch, scikit-learn, pandas, pyarrow, pytorch-forecasting (TFT only).
Run scripts from the repository root.

```
python 10_Leadtime_and_Leak_Reproduction/step7_leadtime_and_leak_repro.py orig      # published Bi-LSTM numbers
python 10_Leadtime_and_Leak_Reproduction/step7_leadtime_and_leak_repro.py leadtime  # lead-time experiment
python 02_Source_Code/step6_simple_baselines.py                                     # simple-veto baselines
```

`orig` and `leadtime` use `08_Reproduction_Notebook/cloudtwin_clean.parquet`, included here.
The `leaky` mode and `02_Source_Code/step1_eda_clean.py` need the raw extract
`borg_traces_data.csv` (about 313 MB, not included). Place it in `08_Reproduction_Notebook/`.
It is a pre-processed extract of the public
[Google cluster-data 2019 trace](https://github.com/google/cluster-data).

Training runs on Apple MPS when available, otherwise CPU, and takes about one minute per model.
