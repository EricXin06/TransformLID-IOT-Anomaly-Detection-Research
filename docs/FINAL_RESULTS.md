# Frozen development results

All numbers below refer to sampled development records, not an untouched final holdout. The baseline and training-seed tables derive from the collected experimental evidence. The earlier binned experiment is identified separately.

## Baselines and thresholds

See [complete baseline metrics](../results/table_02_baseline_metrics.csv) for thresholds, confusion counts, AP, ROC AUC and F1. Original-feature KNN detects 3,000/3,000 attacks for each device, with 3/920 and 7/999 false alarms. Danmini original-feature LID detects 2,396 attacks; TransformLID detects 1,823. Both Ecobee LID methods detect zero attacks despite ROC AUC of approximately 0.983 and 0.956, respectively. This illustrates why calibration and the chosen operating point matter even when ranking performance is high.

## Fixed-partition training-seed study

| Device | Seed | Embedding KNN recall / benign false alarms | Embedding LID recall / benign false alarms |
| --- | ---: | ---: | ---: |
| Danmini | 760 | 53.03% / 4 | 60.77% / 5 |
| Danmini | 761 | 46.00% / 6 | 27.40% / 5 |
| Danmini | 762 | 79.47% / 4 | 0.07% / 2 |
| Ecobee | 760 | 100% / 58 | 0% / 1 |
| Ecobee | 761 | 100% / 8 | 0% / 2 |
| Ecobee | 762 | 100% / 6 | 0% / 2 |

Denominators are 3,000 attacks per run, and 920 or 999 benign records depending on device. The learned representations separate sampled Ecobee attacks under KNN, whereas Euclidean LID on those same embeddings misses them at its threshold. The result implicates scoring and calibration, not just representation learning. The Danmini results are sensitive to training stochasticity.

![Attack-level recall](../figures/figure_04_attack_type_heatmap.png)

## Ensembles

The rules are embedding KNN OR/AND Euclidean embedding LID (not original-feature KNN, and not binned LID). The counts are derived from paired attack-type overlap, not a new fit. OR recall for Danmini was 79.87%, 73.23% and 79.53% with 9, 11 and 6 false alarms. AND recall was 33.93%, 0.17% and 0% with zero false alarms. For Ecobee OR recall was 100% with 59, 10 and 8 false alarms; AND missed every sampled attack with zero false alarms. These results do not show consistent improvement over original-feature KNN. See [ensemble metrics](../results/table_04_embedding_ensembles.csv) and [attack overlap](../results/table_04b_attack_type_overlap.csv).

## False alarms and selected-record explanations

Among 999 Ecobee benign records, 941 were never flagged by embedding KNN, 48 were flagged by one seed only (all seed 760), six by two seeds, and four by all three. Two selected benign records were examined across all three seeds (690 single-feature substitutions). Mean top-three cross-seed Jaccard similarity was 0.5333 over six pairs. Jitter-related features frequently appeared among the top features. A selected Danmini disagreement record (Gafgyt junk, seed 761) was investigated with 230 single-feature substitutions across KNN and LID; none reversed the original alert decisions. These are local sensitivity diagnostics, not causal explanations or representative validation.

![Ecobee false alarms](../figures/figure_05_ecobee_false_alarms.png)

![Feature stability](../figures/figure_06_feature_stability.png)

## Exploratory binned LID (midterm report only)

The midterm reports the following paired comparison on another sampled set from the same captures, with 3,000 attack and 500 benign records per device. This is not the six-run test set.

| Device | Original KNN attacks flagged | Euclidean embedding LID attacks flagged | Binned inverse-entropy LID attacks flagged | Binned LID benign false alarms |
| --- | ---: | ---: | ---: | ---: |
| Danmini | 3,000 | 996 | 2,745 | 4/500 |
| Ecobee | 3,000 | 0 | 2,999 | 19/500 |

Uniform weighting produced insufficient distinct neighbor distances: Danmini scored only 457 attacks (173 flagged); Ecobee scored zero attacks, so recall on scored attacks is undefined. On the same 457 Danmini attacks, inverse-entropy weighting flagged 247. Do not treat unscored cases as ordinary negative decisions. These results are transcribed from the team's midterm report, section 6; raw outputs and implementation are absent from the release. The table with `attacks_scored=0` records zero flagged counts, not zero recall. See [ablation summary](../results/table_05_exploratory_binned_LID.csv) and [same-sample comparison](../results/table_05b_exploratory_same_sample_comparison.csv).

## Evidence and conclusion

The supplied private evidence archive contained 77 inventoried files. Packaging validation matched all archived SHA-256 hashes and recalculated confusion counts, threshold decisions, accuracy, precision, recall, F1, AP and ROC AUC for 12 saved prediction sets. Embedding KNN summaries and paired overlap arithmetic agree; no model checkpoint or calibration-array replay was performed during packaging. The original audit recorded 22 matching source-file hashes and 16,799 source rows in the known split manifests; these are recorded audit results, not a new rehash of raw data. Missing provenance for the earlier benign sample prevents certifying a completely unused holdout.

The research supports a comparative conclusion: distance/scoring choice, threshold calibration, and training stochasticity can outweigh additional model complexity on these samples. It does not show that TransformLID is superior in deployment.
