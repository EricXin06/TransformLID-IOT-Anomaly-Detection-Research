"""Run beside pipeline.py; reads checkpoints only, does not train."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from pipeline import NeighborScores
from transformer import encode, load_encoder

base = Path(__file__).resolve().parent / "runs"
run = base / 'Output_Danmini_trainseed761'
out = base / 'Danmini_disagreement_explanation'
cfg = json.loads((run/'prepared_config.json').read_text(encoding='utf-8-sig'))
assert cfg['seed'] == 761
torch.set_num_threads(cfg['threads'])
features = json.loads((base/'Output_Danmini/features.json').read_text())
meta = pd.read_csv(run/'test_metadata.csv')
saved = pd.read_csv(run/'TransformLID_predictions.csv',float_precision='round_trip')
assert saved[meta.columns].equals(meta)
ids = meta.index[meta.attack_type.eq('gafgyt_attacks/junk')]
assert len(ids)==300
# Select by source order, not by which explanation looks strongest.
i = meta.loc[ids,'source_row_zero_based'].idxmin()
source = int(meta.at[i,'source_row_zero_based'])
with np.load(run/'prepared.npz',allow_pickle=False) as data:
    train = data['train']
    ref = train[data['reference_indices']]
    calibration = data['calibration']
    x = data['test'][i]
    assert data['y'][i] == 1
assert len(features)==len(x)
model,device = load_encoder(cfg,run)
def embed(a):
    return encode(model,a,device)
scorer = NeighborScores(embed(ref),cfg['k'])
cal_scores = scorer.score(embed(calibration))
thresholds = [np.quantile(a,1-cfg['target_fpr'],method='higher') for a in cal_scores]
original = [a[0] for a in scorer.score(embed(x[None,:]))]
np.testing.assert_allclose(original[1],saved.at[i,'score'],rtol=1e-4,atol=1e-5)
assert original[0]>thresholds[0] and original[1]<=thresholds[1] and saved.at[i,'prediction']==0, 'Expected KNN detection and LID miss.'
median = np.median(train,axis=0)
variants = np.tile(x,(len(x),1))
j = np.arange(len(x))
variants[j,j] = median
after = scorer.score(embed(variants))
rows=[]
for name,original_score,threshold,changed in zip(['KNN','LID'],original,thresholds,after):
    for f,a,b,s in zip(features,x,median,changed):
        # Positive movement always means closer to reversing the ORIGINAL decision.
        movement = original_score-s if name=='KNN' else s-original_score
        rows.append(dict(source_row_zero_based=source,method=name,feature=f,
            original_scaled_value=a,benign_median_scaled=b,original_score=original_score,
            threshold=threshold,score_after=s,movement_toward_reversal=movement,
            reversed=bool((s>threshold)!=(original_score>threshold))))
df=pd.DataFrame(rows).sort_values(['method','movement_toward_reversal','feature'],ascending=[True,False,True])
out.mkdir(exist_ok=True)
df.to_csv(out/'all_changes.csv',index=False)
top=df.groupby('method',sort=False).head(3)
top.to_csv(out/'top_changes.csv',index=False)
print('Selected Gafgyt junk source row:',source)
print(top[['method','feature','original_score','threshold','score_after','reversed']].to_string(index=False))
print('Decision reversals out of',len(features),'replacements per method:')
print(df.groupby('method').reversed.sum().to_string())
print('Saved to:',out)
