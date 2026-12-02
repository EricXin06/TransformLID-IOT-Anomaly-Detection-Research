# Preliminary results

Source: the team's uploaded metrics and prediction outputs. One seed (760), separately trained models, 115 features, 3,000 sampled attacks per device. Danmini has 920 benign test records; Ecobee has 999.

| Device | Model | Recall | F1 | False alarms | Missed attacks |
|---|---|---:|---:|---:|---:|
| Danmini | Isolation Forest | 100.00% | 99.85% | 9 | 0 |
| Danmini | KNN | 100.00% | 99.95% | 3 | 0 |
| Danmini | Original-feature LID | 79.87% | 88.77% | 2 | 604 |
| Danmini | TransformLID | 60.77% | 75.52% | 5 | 1,177 |
| Ecobee | Isolation Forest | 80.00% | 88.81% | 5 | 600 |
| Ecobee | KNN | 100.00% | 99.88% | 7 | 0 |
| Ecobee | Original-feature LID | 0.00% | 0.00% | 2 | 3,000 |
| Ecobee | TransformLID | 0.00% | 0.00% | 1 | 3,000 |

Ecobee original-feature LID's threshold was 175.59, above the maximum attack score of 85.05. TransformLID's threshold was 55.18, above the maximum attack score of 25.76. High benign calibration scores need investigation. Do not tune thresholds on these test labels and claim independent improvement.

These samples are attack-heavy and are not deployment estimates. There is no multi-seed or cross-device transfer evidence yet. Future diagnostic and embedding-KNN changes are not included in this release.
