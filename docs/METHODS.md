# Methodology

## Data and partitions

The N-BaIoT source files provide 115 packet-stream statistics per record, with labels derived from the benign or attack-family paths. There are ten evaluated Gafgyt/Mirai categories for each device. Device-specific models use benign records only for training, tuning and calibration. The first 48%, next 12%, next 20% and last 20% of the benign file define source-row blocks, with 100 rows excluded on each side of internal boundaries. Row order is not timestamp-verified chronology. Within blocks the sample caps are 3,000, 500, 1,000 and 1,000; each attack file contributes up to 300 test records. Sampling uses seed 760 with partition-specific offsets. Exact feature hashes are deduplicated across partitions in processing order; near-duplicates and temporal dependence may remain.

| Retained records | Danmini | Ecobee |
| --- | ---: | ---: |
| Benign train | 2,945 | 3,000 |
| Benign tuning | 500 | 500 |
| Benign calibration | 935 | 1,000 |
| Benign test | 920 | 999 |
| Attack test | 3,000 | 3,000 |

Constant features are removed using training data only. Median imputation, signed log1p and standardization are fitted on training only. The source inventory, feature list, split manifest and prepared arrays record the experimental inputs. KNN and LID share up to 1,000 reference records sampled from benign training data; k = 20.

## Detectors

- **Isolation Forest:** 200 trees, negative `score_samples` as anomaly score.
- **Original-feature KNN:** distance to the kth positive Euclidean neighbor in preprocessed feature space.
- **Original-feature LID:** `-1 / mean(log(r_i / r_k))` using k positive neighbor distances. Exact duplicate reference vectors and zero distances are removed. Degenerate LID raises an error instead of fabricating a score.
- **Transformer:** feature-specific numerical tokens of dimension 32; two encoder layers, four attention heads, feed-forward dimension 64, zero dropout. Benign masked reconstruction uses 25% masking, Adam at 0.001, batch 64, 20 epochs and gradient clipping at 1. Best benign tuning loss selects the checkpoint. The mean of unmasked feature-token outputs gives a 32-dimensional row embedding. This is not a temporal model.
- **TransformLID / embedding LID:** Euclidean LID applied to the learned embeddings of the same reference rows. **Embedding KNN** instead uses the kth positive Euclidean neighbor distance on the same checkpoint.

## Threshold and evaluation

For each method the threshold is the benign calibration 99th percentile (`method="higher"`), with strict `score > threshold` for alerts. Report attack recall, benign FPR, confusion counts, precision, F1, ROC AUC and average precision where saved. Ranking metrics are distinct from operating-point performance. Attack-specific recall and the overlap of model alerts expose different failure patterns. OR and AND combine the two embedding methods' existing decisions; they are not recalibrated at a common ensemble FPR.

## Training-seed experiment

Data seed 760, prepared arrays and reference rows are held fixed. Transformer training seeds 760, 761 and 762 affect parameter initialization, minibatch order, masking, and the seed-specific fixed tuning mask. These are repeated fits on shared data, not independent dataset repetitions. The baseline models are not claimed to have been rerun at all seeds.

## Explainability

The original pipeline replaces up to 12 candidate features (largest absolute deviations from the benign transformed median) individually with their benign median, measures score reduction, and evaluates top-three Jaccard overlap under five artificial Gaussian perturbations (standard deviation 0.01 in transformed space). Expanded diagnostics substitute all 115 features individually for two selected Ecobee benign records across three seeds and for one Danmini attack disagreement record at seed 761 under two methods. The two analyses use different stability definitions (perturbation and cross-training-seed agreement). No causal or population-wide interpretation is established.

## Exploratory binned Hamming variant

The prior midterm documents an adaptation of inverse-entropy weighted Hamming distance on binned embeddings and a uniform-weight comparison. It is not an exact reproduction of the cited paper's exact-value Hamming approach. Those original source scripts, bin settings, and outputs are not present in the supplied source/evidence archives; the public tables explicitly identify the midterm report as their source. The included pipeline implements Euclidean scoring only. A normalized score ensemble involving the binned method was proposed, not established as completed.
