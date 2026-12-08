"""Run beside transformer.py. Scores are kth-neighbor Euclidean distances."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from transformer import encode, load_encoder

base = Path(__file__).resolve().parent / "runs"
original = base / "Output_Ecobee"
features = json.loads((original / "features.json").read_text())
saved = pd.read_csv(base / "All_devices_embedding_knn_comparison" / "ecobee_benign_scores_by_seed.csv")
results = []
for seed in (760, 761, 762):
    folder = original if seed == 760 else base / f"Output_Ecobee_trainseed{seed}"
    cfg = json.loads((folder / "prepared_config.json").read_text(encoding="utf-8-sig"))
    torch.set_num_threads(cfg["threads"])
    model, device = load_encoder(cfg, folder)
    meta = pd.read_csv(folder / "test_metadata.csv")
    with np.load(folder / "prepared.npz", allow_pickle=False) as a:
        train, test = a["train"], a["test"]
        median = np.median(train, axis=0)
        ref = np.unique(encode(model, train[a["reference_indices"]], device), axis=0)
    assert len(features) == test.shape[1]
    k = cfg["k"]
    nn = NearestNeighbors(n_neighbors=k+1, metric="euclidean", n_jobs=1).fit(ref)
    def score(rows):
        distances = nn.kneighbors(encode(model, rows, device))[0]
        return np.array([d[d > 1e-12][k-1] for d in distances])
    for source in (11443, 11428):
        def match(frame):
            return (frame.file == "benign_traffic.csv") & (frame.source_row_zero_based == source)
        ids = meta.index[match(meta)]
        obs = saved.loc[match(saved)]
        assert len(ids) == len(obs) == 1 and meta.loc[ids[0],"label"] == 0
        x = test[ids[0]]
        variants = np.tile(x, (len(features)+1, 1))
        j = np.arange(len(features))
        variants[j+1, j] = median
        scores = score(variants)
        t = float(obs.iloc[0][f"threshold_{seed}"])
        np.testing.assert_allclose(scores[0], obs.iloc[0][f"score_{seed}"], rtol=1e-4, atol=1e-5)
        assert int(scores[0]>t) == int(obs.iloc[0][f"flagged_{seed}"])
        for i, feature in enumerate(features):
            after = scores[i+1]
            results.append(dict(source_row=source,seed=seed,feature=feature,
                original_value_scaled=x[i],replacement_scaled=median[i],
                original_score=scores[0],threshold=t,score_after=after,
                score_reduction=scores[0]-after,original_alert=scores[0]>t,
                alert_after=after>t,cleared_alert=scores[0]>t and after<=t))

out = base / "Ecobee_KNN_explanations"
out.mkdir(exist_ok=True)
df = pd.DataFrame(results).sort_values(["source_row","seed","score_reduction","feature"],
                                      ascending=[True,True,False,True])
df.to_csv(out/"all_feature_changes.csv",index=False)
top = df.groupby(["source_row","seed"]).head(3)
top.to_csv(out/"top3_features.csv",index=False)
from itertools import combinations
pairs = []
for row, group in top.groupby("source_row"):
    sets = {s:set(g.feature) for s,g in group.groupby("seed")}
    for s,t in combinations(sorted(sets),2):
        shared = sets[s] & sets[t]
        pairs.append(dict(source_row=row,seed_a=s,seed_b=t,shared_count=len(shared),
                          top3_jaccard=len(shared)/len(sets[s]|sets[t]),shared_features="; ".join(sorted(shared))))
pd.DataFrame(pairs).to_csv(out/"top3_stability.csv",index=False)
print(top[["source_row","seed","feature","score_reduction","original_alert","cleared_alert"]].to_string(index=False))
print("Saved results to",out)
