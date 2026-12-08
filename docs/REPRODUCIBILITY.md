# Reproducibility guide

Run all commands from the repository root. Install `requirements.txt` in an isolated Python environment. Original recorded versions are in `results/*_recorded_environment.json`; these are historical environment records, not a tested lockfile. Python 3.11/3.12 are suggested starting points; the original recorded runs used Python 3.14.8. CPU is the default in the portable example configs, unlike the original seed-760 `auto` setting. Exact results across hardware or package versions are not promised.

## 1. Public-only checks

```bash
python smoke_test.py
python tools/verify_results.py
python tools/build_figures.py
```

The first runs all four pipeline stages on temporary synthetic data. The second checks summary arithmetic. The third generates the figures from the public CSVs, without retraining or private files.

## 2. Fresh training on N-BaIoT

Download/extract the dataset separately as described in the README. Run the four stages for both devices using `configs/danmini.json` and `configs/ecobee.json`. Do not edit a config between stages; use a fresh output directory for new settings. To repeat the training-seed experiment, do not rerun preparation at seeds 761/762 (that would change the data split). The helper copies the seed-760 prepared arrays, metadata, feature list and preprocessing object into a new directory, changes the training seed and runs only phase2. Existing destinations are rejected.

```bash
python retrain_fixed_split.py --device Danmini --seed 761
python retrain_fixed_split.py --device Danmini --seed 762
python retrain_fixed_split.py --device Ecobee --seed 761
python retrain_fixed_split.py --device Ecobee --seed 762
```

This helper is new packaging glue; it does not represent a new experiment on the real dataset. The original code uses `seed` for both sampling and training, so preserving the prepared arrays is essential. The seed change also affects the fixed tuning mask.

## 3. Historical checkpoint and diagnostics replay

The following scripts were used for the original development analysis. They require local run artifacts (`prepared.npz`, `test_metadata.csv`, `prepared_config.json`, `transformer.pt`, saved prediction CSVs, and feature/preprocessor files as applicable). These files are not distributed. Only load checkpoints/joblib objects from trusted sources. Local run directories are expected at:

```text
runs/Output_Danmini/
runs/Output_Danmini_trainseed761/
runs/Output_Danmini_trainseed762/
runs/Output_Ecobee/
runs/Output_Ecobee_trainseed761/
runs/Output_Ecobee_trainseed762/
```

```bash
python check_repro.py --run runs/Output_Danmini
python compare_embedding_knn_overlap.py
python explain_ecobee_knn.py
python explain_danmini_disagreement.py
python audit_evaluation_inputs.py
```

`check_repro.py --retrain` additionally compares fresh CPU fits. The overlap and selected-record scripts deliberately assert historical scores, row counts, decisions or selected records; a new fit can fail these checks. They are replay diagnostics, not general-purpose benchmarks. `audit_evaluation_inputs.py` needs the source data paths in the saved initial configs to resolve on your machine; it reports known provenance, not a certified untouched holdout. The analysis scripts' output paths were changed to `runs/` for this package; model/scoring logic was retained. Earlier partial two-run/all-device comparisons are superseded by the overlap script.

## 4. Optional private archive verification

If the team has the original `final_research_evidence.zip`, run:

```bash
python tools/verify_results.py --evidence /path/to/final_research_evidence.zip
```

This checks recorded file hashes, saved prediction/threshold decisions, and derived metrics without extracting or publishing the private archive. It does not refit models, rehash the raw dataset or recreate the missing binned experiment.

## 5. Results and figure provenance

See [results index](../results/README.md) for units and origin. The public figures are derived from the curated CSVs, not recomputed model scores. `results/` is deliberately tracked by Git, whereas `runs/` and `data/` are ignored.
