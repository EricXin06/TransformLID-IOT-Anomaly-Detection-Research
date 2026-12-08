# Curated public result tables

- `table_01_partitions.csv`: original retained partition counts from split manifests.
- `table_02_baseline_metrics.csv`: seed-760 device metrics, rate columns in [0,1]; timing is historical, not a controlled runtime benchmark.
- `table_03_training_seed_metrics.csv`, `table_03b_training_seed_summary.csv`: embedding KNN and embedding LID results and descriptive means/ranges. Columns ending `_pct` use 0–100 units.
- `table_04_embedding_ensembles.csv`, `table_04b_attack_type_overlap.csv`: derived OR/AND counts and paired overlap for embedding KNN plus Euclidean embedding LID.
- `table_05_exploratory_binned_LID.csv`, `table_05b_exploratory_same_sample_comparison.csv`: transcribed midterm report results only, on a different sampled set. Blanks are undocumented, not zero; unscored attacks are separate from misses. No original binned outputs or implementation are included.
- `table_06_feature_stability.csv`, `table_06b_ecobee_top_features.csv`, `table_06c_danmini_top_features.csv`: selected-record sensitivity and cross-seed top-three stability. Source-row identifiers refer to the public dataset, not private user data.
- `ecobee_false_alarm_overlap.csv`: exact three-seed benign overlap counts.
- `transformlid_training_seed_summary.csv`: historical seed summary (percentages rounded in original).
- `source_availability.csv`, `*_source_inventory.csv`: archived dataset provenance; relative file names and recorded hashes. Original path separators may be normalized for display. These are not a new raw-data audit.
- `*_recorded_environment.json`: historical run environment records, not a dependency lockfile.

Tables are derived from the team's evidence archive except where explicitly labeled as midterm report only. The original evidence archive, full predictions, raw captures and trained model files are intentionally not included. All performance results are developmental.
