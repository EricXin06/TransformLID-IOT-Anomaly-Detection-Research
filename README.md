# TransformLID: Explainable Anomaly Detection for IoT Networks

A student research project comparing Isolation Forest, KNN distance, original-feature LID, and a self-supervised transformer with LID on N-BaIoT traffic.

**Status:** Initial runs completed on Danmini Doorbell and Ecobee Thermostat. KNN performed best in both sampled experiments. TransformLID has not demonstrated an improvement. This is a research prototype, not a production intrusion detector.

## 1. Download and extract the dataset

Download [N-BaIoT from UCI](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot).
Extract the downloaded ZIP. For each device you work on, also extract its nested RAR files. Keep attack families in separate folders:

- `data/Danmini_Doorbell/benign_traffic.csv`
- `data/Danmini_Doorbell/gafgyt_attacks/` containing attack CSV files
- `data/Danmini_Doorbell/mirai_attacks/` containing attack CSV files

Data is downloaded separately and is not included in this repository.

## 2. Open the project in VS Code

Open the folder containing `pipeline.py`, then choose **Terminal > New Terminal**. Run every command below from this folder.

Python 3.11 or 3.12 is the suggested setup. On Windows, if Python 3.12 is installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the launcher cannot find Python 3.12, install that version first or use an existing compatible Python environment. The commands below call the environment directly, so PowerShell activation is not required.

For macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 3. Update config.json

Set `device_dir` to one device folder and `output_dir` to a new results folder. The included configuration uses relative paths:

```json
"device_dir": "data/Danmini_Doorbell",
"output_dir": "results/danmini_seed760"
```

These are entries in the existing JSON object, not the entire configuration. Absolute Windows paths should use forward slashes, for example `C:/datasets/N-BaIoT/Danmini_Doorbell`.

For Ecobee, change the device folder to `data/Ecobee_Thermostat` and use `results/ecobee_seed760` as the output folder. Keep settings unchanged between stages of a run. Use a new output folder for changed configurations.

## 4. Run the analysis

Run each command individually and wait for it to finish successfully.

### Windows PowerShell

```powershell
.\.venv\Scripts\python.exe pipeline.py --stage prepare
.\.venv\Scripts\python.exe pipeline.py --stage phase1
.\.venv\Scripts\python.exe pipeline.py --stage phase2
.\.venv\Scripts\python.exe pipeline.py --stage explain
```

### Activated environment on macOS/Linux

```bash
python pipeline.py --stage prepare
python pipeline.py --stage phase1
python pipeline.py --stage phase2
python pipeline.py --stage explain
```

- `prepare`: load, sample, split, deduplicate, and preprocess data.
- `phase1`: train and evaluate Isolation Forest, KNN distance, and original-feature LID.
- `phase2`: train the benign-only masked-feature transformer and evaluate embedding LID.
- `explain`: compute local feature sensitivity and preliminary stability checks.

## 5. Check the outputs

Outputs go to `output_dir`. Start with `quality_report.csv`, `metrics.csv`, and the attack breakdown CSV files. Other outputs preserve predictions, splits, configuration, calibration scores, checkpoints, and explanations.

If a package such as joblib is missing, rerun the requirements installation using the same Python executable used for the pipeline. Preparation refuses to overwrite an existing experiment; select a fresh output folder instead.

## Current findings and next work

See [preliminary results](docs/PRELIMINARY_RESULTS.md) and [method details](docs/METHODS.md).

Planned, not implemented:

1. Inspect extreme benign LID calibration scores and plot score distributions.
2. Add KNN distance on transformer embeddings.
3. Repeat seeds 760, 761, and 762.
4. Expand explanation checks and evaluate changes on fresh held-out data.

## Optional synthetic check

```powershell
.\.venv\Scripts\python.exe smoke_test.py
```

This generates temporary synthetic data and checks all four stages. Its scores are not research results.

## Research scope

Models train separately on benign traffic for each device. Attack labels are used for evaluation. Thresholds target approximately 1% false alarms on a separate benign calibration partition. Row blocks are not verified chronological periods. Exact deduplication does not remove all correlated observations.

The LID implementation uses Euclidean distances after preprocessing. Gorbett et al. use entropy-weighted Hamming distance; this code is an adaptation, not a reproduction of their paper. The transformer uses feature tokens within each row, not temporal sequences. Explanations measure score sensitivity, not causality.

## Collaboration

Keep code and documentation on GitHub. Store datasets, full predictions, and checkpoints separately. `.gitignore` excludes these artifacts when using Git; manually uploading files through GitHub still requires selecting only intended files. Your original setup notes are preserved in [Instructions.txt](Instructions.txt).

No software license is selected yet; the team should agree on licensing before inviting reuse. Dataset licensing is separate. Review and disclose AI assistance according to course policy.

## References

- Meidan et al. (2018), N-BaIoT dataset, UCI. https://doi.org/10.24432/C5RC8J
- Gorbett, Shirazi, and Ray (2022), Local Intrinsic Dimensionality of IoT Networks for Unsupervised Intrusion Detection. https://doi.org/10.1007/978-3-031-10684-2_9
- Homayouni et al. (2024), Anomaly Detection and Interpretation from Tabular Data Using Transformer Architecture. https://doi.org/10.1109/ICDMW65004.2024.00091
- Liu, Ting, and Zhou (2008), Isolation Forest. https://doi.org/10.1109/ICDM.2008.17
