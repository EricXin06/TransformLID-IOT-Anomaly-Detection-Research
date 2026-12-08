# Packaging validation

Checks performed during preparation of this update:

- Python source syntax compilation.
- Four-stage synthetic smoke test: prepare, phase1, phase2, explain; four model metrics and explanation outputs generated.
- Fixed-split retraining helper: synthetic prepared arrays copied byte-for-byte; seed-761 transformer predictions generated.
- Public result consistency: baseline metrics, embedding counts, OR/AND counts, false-alarm overlap, feature stability.
- Private evidence archive: all 77 inventoried file sizes and SHA-256 hashes matched; 12 saved prediction sets recalculated and checked against their metrics; fixed test metadata verified across transformer seeds for each device.
- Six figures regenerated from public summary tables in PNG and SVG formats.

Packaging test environment: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, PyTorch 2.10.0 CPU. These checks do not establish exact reproduction of the original environment. Raw N-BaIoT data and original checkpoints were not available for this packaging test. Historical checkpoint diagnostics and selected-record scripts were inspected and syntax-checked, but were not rerun. The earlier binned-Hamming experiments remain report-only.
