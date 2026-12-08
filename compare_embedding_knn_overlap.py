"""Place beside pipeline.py and run: python compare_embedding_knn_all.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from pipeline import NeighborScores
from transformer import encode, load_encoder

BASE = Path(__file__).resolve().parent / "runs"
OUT = BASE / "All_devices_embedding_knn_comparison"


def summarize_overlap(rows):
    wide = pd.concat(rows).pivot(index=["file", "source_row_zero_based"],
                                 columns="seed", values=["score", "threshold", "flagged"])
    wide.columns = [f"{field}_{seed}" for field, seed in wide.columns]
    wide = wide.reset_index()
    flags = ["flagged_760", "flagged_761", "flagged_762"]
    if len(wide) != 999 or wide[flags].isna().any().any():
        raise ValueError("Expected the same 999 Ecobee benign records at all three seeds.")
    wide[flags] = wide[flags].astype(int)
    if wide[flags].sum().tolist() != [58, 8, 6]:
        raise ValueError("False-alarm totals differ from the verified 58, 8, 6.")
    wide["seeds_flagged"] = wide[flags].sum(axis=1)
    patterns = pd.MultiIndex.from_product([[0, 1]] * 3, names=flags)
    overlap = (wide.groupby(flags).size().reindex(patterns, fill_value=0)
               .rename("benign_records").reset_index())
    return wide, overlap


def main():
    summary, categories = [], []
    benign_scores = []
    for device in ("Danmini", "Ecobee"):
        first_meta = None
        for seed in (760, 761, 762):
            suffix = "" if seed == 760 else f"_trainseed{seed}"
            folder = BASE / f"Output_{device}{suffix}"
            print(f"Scoring {device}, training seed {seed} ...", flush=True)
            config = json.loads((folder / "prepared_config.json").read_text(encoding="utf-8-sig"))
            assert config["seed"] == seed, f"Unexpected seed in {folder}"
            torch.set_num_threads(config["threads"])
            meta = pd.read_csv(folder / "test_metadata.csv")
            if first_meta is None:
                first_meta = meta.copy()
            else:
                assert meta.equals(first_meta), f"Different test records: {folder}"

            # Both methods use identical checkpoint embeddings and reference rows.
            model, compute = load_encoder(config, folder)
            with np.load(folder / "prepared.npz", allow_pickle=False) as data:
                labels = data["y"]
                assert np.array_equal(meta["label"], labels), f"Label mismatch: {folder}"
                ref = data["train"][data["reference_indices"]]
                scorer = NeighborScores(encode(model, ref, compute), config["k"])
                cal = scorer.score(encode(model, data["calibration"], compute))
                test = scorer.score(encode(model, data["test"], compute))

            original = pd.read_csv(folder / "TransformLID_predictions.csv", float_precision="round_trip")
            assert original[meta.columns].equals(meta), f"Saved prediction order differs: {folder}"
            np.testing.assert_allclose(test[1], original["score"], rtol=1e-6, atol=1e-8,
                                       err_msg=f"LID score replay differs: {folder}")
            predictions = []
            for method, calibration, scores in zip(("Embedding KNN", "Embedding LID"), cal, test):
                # Separate thresholds, each calibrated on benign data only.
                threshold = np.quantile(calibration, 1 - config["target_fpr"], method="higher")
                flagged = scores > threshold
                if method == "Embedding LID":
                    assert np.array_equal(flagged, original["prediction"]), f"LID alert mismatch: {folder}"
                predictions.append(flagged)
                if device == "Ecobee" and method == "Embedding KNN":
                    mask = labels == 0
                    rows = meta.loc[mask, ["file", "source_row_zero_based"]].copy()
                    rows["seed"] = seed
                    rows["score"] = scores[mask]
                    rows["threshold"] = threshold
                    rows["flagged"] = flagged[mask].astype(int)
                    benign_scores.append(rows)
                attack, benign = labels == 1, labels == 0
                summary.append(dict(device=device, seed=seed, method=method, threshold=threshold,
                    calibration_false_alarm_pct=100 * (calibration > threshold).mean(),
                    attacks_detected=int(flagged[attack].sum()), attacks_total=int(attack.sum()),
                    recall_pct=100 * flagged[attack].mean(), false_alarms=int(flagged[benign].sum()),
                    benign_total=int(benign.sum()), test_false_alarm_pct=100 * flagged[benign].mean()))

            for category, group in meta.groupby("attack_type"):
                k, l = [v[group.index.to_numpy()] for v in predictions]
                categories.append(dict(device=device, seed=seed, attack_type=category, records=len(k),
                    knn_flagged=int(k.sum()), lid_flagged=int(l.sum()), knn_only=int((k & ~l).sum()),
                    lid_only=int((l & ~k).sum()), both=int((k & l).sum()), neither=int((~k & ~l).sum())))

    OUT.mkdir(exist_ok=True)
    wide, overlap = summarize_overlap(benign_scores)
    wide.to_csv(OUT / "ecobee_benign_scores_by_seed.csv", index=False)
    overlap.to_csv(OUT / "ecobee_false_alarm_overlap.csv", index=False)
    print("Ecobee benign records (1 = flagged):")
    print(overlap.to_string(index=False))
    overall = pd.DataFrame(summary)
    overall.to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(categories).to_csv(OUT / "attack_type_comparison.csv", index=False)
    print(overall.round(3).to_string(index=False))
    print(f"Saved both CSV files to {OUT}")


if __name__ == "__main__":
    main()
