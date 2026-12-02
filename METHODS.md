docs/METHODS.md

# TransformLID starter
One-device N-BaIoT pilot: Isolation Forest, KNN distance, original-feature Euclidean LID, and masked-feature transformer + Euclidean LID.

## Start
Use Python 3.11 or 3.12. Extract the project ZIP. Install `pip install -r requirements.txt`. Extract the downloaded N-BaIoT ZIP AND the device's nested Mirai/Gafgyt RAR archives (7-Zip works). Keep attack family folders. The device folder should contain benign_traffic.csv and mirai_attacks/*.csv and/or gafgyt_attacks/*.csv.

Edit config.json: set device_dir to ONE device folder and output_dir to a new results directory. All other settings are starting hypotheses, not tuned best parameters.

Run in order:
```
python pipeline.py --stage prepare
python pipeline.py --stage phase1
python pipeline.py --stage phase2
python pipeline.py --stage explain
```
Start by reviewing inventory.csv and quality_report.csv after prepare. Do not treat outputs from smoke_test.py as research results.

## Method
Benign source-row blocks: first 48% training; next 12% transformer tuning; next 20% threshold calibration; final 20% benign test. Configured gaps separate blocks. Sampling within each block is uniform and capped. Attack samples are test-only. Row order is not verified chronological time. Source hashes and sampled source-row IDs are saved. Exact duplicate feature rows are removed globally in partition order; this changes the population and does not eliminate near-duplicate or overlapping-window dependence.

Training-only median imputation, signed log1p, and StandardScaler; training-constant features removed. Thus 'original-feature LID' means preprocessed features, not untouched CSV values. KNN and both LID methods use the same sampled benign reference row IDs and k. High LID is assumed anomalous; it is not guaranteed. Thresholds are the configured upper quantile of benign calibration scores. Actual test FPR may differ from the target. Undefined LID raises an error rather than silently fabricating a score.

Transformer: feature-specific numerical tokens, 32 dimensions, two attention layers, four heads, masked reconstruction on benign training rows. A fixed benign tuning mask selects the best checkpoint. Mean token pooling gives the representation for LID. This is a proposed prototype, not an exact implementation of any cited transformer paper. No supervised transformer classifier is included yet.

## Important research distinction
Gorbett et al. (2022), Local Intrinsic Dimensionality of IoT Networks for Unsupervised Intrusion Detection, uses entropy-weighted Hamming distances. This starter deliberately uses Euclidean distances for BOTH original and learned representations to isolate the representation change. It is an adaptation, not paper reproduction. Add the paper's method as a separately named baseline before claiming replication.
LID estimator: -1 / mean(log(r_i/r_k)), k positive nearest-neighbor distances.

## Outputs
metrics.csv: accuracy, precision, recall, F1, AP, ROC-AUC, FPR, confusion counts, prevalence, timing. Per-model predictions contain row provenance and attack category. Attack breakdown gives recall by attack type and benign FPR. prepared.npz and split_manifest.csv freeze comparisons; preprocessor.joblib and model checkpoints support reruns. Use new output directories for changed settings.

explain creates local score sensitivity: replace candidate features with benign medians and recompute the score. Positive reductions suggest sensitivity, not causal importance. Candidates are selected by standardized deviations, so this is not exhaustive. Correlated features and artificial combinations limit interpretation. Jaccard stability uses small artificial perturbations with a fixed candidate set, not a validated explanation-quality metric. Attention weights are not used as explanations.

## Team workflow
GitHub: code/config/README. Drive: data, results, checkpoints. One person owns preprocessing, another baselines, another transformer; everyone reviews evaluation. First run phase1 and understand its output before extending phase2. Measure runtime before considering a cluster. Samples are intentionally small and do not establish deployment performance. Repeat prespecified seeds and use independent captures/devices when available; never tune on test attacks. Record and disclose AI assistance, review and understand the implementation.

## Sources
Dataset: https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot (Meidan et al., 2018; CC BY 4.0).
LID: Gorbett, Shirazi & Ray (2022), pp.143–161, Data and Applications Security and Privacy XXXVI.
Related LID: Ma et al. (2018), https://arxiv.org/abs/1801.02613.
