# TransformLID | Explainable IoT Anomaly Detection

Graduate cybersecurity research investigating whether self-supervised transformer representations improve Local Intrinsic Dimensionality (LID) anomaly detection, compared with simpler methods on recorded IoT botnet traffic.

**Research status:** Development experiments completed for two devices; independent holdout validation remains open. This is an offline research prototype, not a production intrusion detection system.

![Research workflow](figures/figure_01_pipeline.png)

## Key findings

- **Original-feature KNN was the strongest overall baseline:** all 3,000 sampled attack records were detected on each device, with 3/920 Danmini and 7/999 Ecobee benign false alarms.
- **Transformer representations alone do not guarantee better detection.** Euclidean embedding LID detected 60.77% of Danmini attacks at seed 760 and none of the Ecobee attacks across three training seeds. Embedding KNN, using the same learned representations, detected all sampled Ecobee attacks across all three seeds.
- **Training stochasticity matters.** Danmini embedding LID recall ranged from 0.07% to 60.77%; Ecobee embedding KNN false alarms ranged from 6 to 58 out of 999 benign records.
- **Ensembling exposes trade-offs.** OR combines complementary detections but increases false alarms relative to at least one component in some runs; AND sacrifices recall. Neither consistently improves on original-feature KNN.
- **Explanations are exploratory.** Median-substitution sensitivity analysis of two Ecobee benign records yielded mean cross-seed top-three Jaccard similarity of 0.533; this does not establish causal feature importance.

## Baseline results

Fixed data seed 760; separately calibrated models. Recall and benign false-positive rate (FPR) are percentages of the sampled records.

| Method | Danmini recall | Danmini FPR | Ecobee recall | Ecobee FPR |
| --- | ---: | ---: | ---: | ---: |
| Isolation Forest | 100.00% | 0.98% | 80.00% | 0.50% |
| **Original-feature KNN** | **100.00%** | **0.33%** | **100.00%** | **0.70%** |
| Original-feature LID | 79.87% | 0.22% | 0.00% | 0.20% |
| Transformer + Euclidean LID | 60.77% | 0.54% | 0.00% | 0.10% |

![Baseline recall and false-positive rates](figures/figure_02_baseline_performance.png)

![Embedding method recall across training seeds](figures/figure_03_training_seed_recall.png)

A separate exploratory experiment reported in the midterm compared binned inverse-entropy Hamming LID with Euclidean embedding LID on a different sample from the same captures. The binned variant improved recall, but its original implementation and raw outputs are not included in this release. See [results and evidence boundaries](docs/FINAL_RESULTS.md) before interpreting those numbers.

## Dataset and evaluation

[N-BaIoT (UCI)](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot) provides 115 packet-stream statistics per record. We evaluate Danmini Doorbell and Ecobee Thermostat independently, using benign-only training/tuning/calibration and attack records for evaluation. Training-only preprocessing, fixed reference records, and separate benign calibration are used. The nominal false-alarm target is 1%; observed test FPR may differ. All reported results are development results; three training seeds share a fixed partition and do not establish cross-device or deployment generalization.

## Quick start

Use Python 3.11 or 3.12 as a suggested setup; the original run environment is recorded separately. From the repository root:

```bash
python -m venv .venv
```

Activate (`source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell), then:

```bash
python -m pip install -r requirements.txt
python smoke_test.py
python tools/verify_results.py
```

The smoke test uses temporary synthetic data, not N-BaIoT. The result check verifies the published summary arithmetic, not a model refit.

Download N-BaIoT separately and extract the device ZIP/nested RAR archives, preserving `gafgyt_attacks/` and `mirai_attacks/`. Expected paths:

```text
data/Danmini_Doorbell/benign_traffic.csv
data/Danmini_Doorbell/gafgyt_attacks/*.csv
data/Danmini_Doorbell/mirai_attacks/*.csv
data/Ecobee_Thermostat/benign_traffic.csv
```

The same attack subfolders are required for Ecobee. Edit the example configs if your data are stored elsewhere. The default `config.json` matches `configs/danmini.json`.

```bash
python pipeline.py --config configs/danmini.json --stage prepare
python pipeline.py --config configs/danmini.json --stage phase1
python pipeline.py --config configs/danmini.json --stage phase2
python pipeline.py --config configs/danmini.json --stage explain
```

Repeat with `configs/ecobee.json`. Each config uses a separate local output directory under `runs/`. To vary only the transformer training process while preserving prepared data, follow [reproduction instructions](docs/REPRODUCIBILITY.md). Historical checkpoint replay and fresh training are not equivalent.

To regenerate the six included figures from the curated public CSV tables (no dataset needed):

```bash
python tools/build_figures.py
```

## Repository guide

| Path | Purpose |
| --- | --- |
| `pipeline.py`, `transformer.py` | Core preparation, detection, training and sensitivity analysis |
| `configs/`, `config.json` | Portable CPU example configurations |
| `retrain_fixed_split.py` | Copy the seed-760 prepared data and train a new transformer |
| `check_repro.py` | Checkpoint replay and optional CPU retraining comparison |
| `compare_embedding_knn_overlap.py` | Historical six-run embedding comparison and overlap analysis |
| `explain_ecobee_knn.py`, `explain_danmini_disagreement.py` | Selected-record sensitivity investigations |
| `audit_evaluation_inputs.py` | Source hash and provenance audit |
| `tools/` | Summary validation and figure generation |
| `results/` | Curated CSV summaries and recorded environments |
| `figures/` | PNG and SVG research figures |
| `docs/` | Methods, detailed findings, reproducibility, limitations and references |

Read [methods](docs/METHODS.md), [final developmental results](docs/FINAL_RESULTS.md), [limitations](docs/LIMITATIONS.md), [reproducibility](docs/REPRODUCIBILITY.md), and [references](docs/REFERENCES.md). The name FINAL_RESULTS refers to the frozen development analysis, not a final independent test.

## Contributors and reuse

MIS 760 team project: Eric Xin, Eric Hilder and George Liao. Individual contribution assignments should be confirmed by the team. AI assistance was used in development and documentation; review and disclose according to course requirements. The public source is a research artifact; no software license has been selected in this update. Dataset terms are separate. Raw datasets, private logs, full prediction files and checkpoints are not distributed here.
