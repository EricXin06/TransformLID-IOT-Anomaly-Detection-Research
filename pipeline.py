"""One-device benign-only N-BaIoT baselines and masked-feature TransformLID.

Run prepare, phase1, phase2, explain in that order. See README before reporting.
Labels and source paths never enter the feature matrix.
"""
import argparse
import copy
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, average_precision_score, roc_auc_score,
                             confusion_matrix)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str, allow_nan=False))


def signed_log(x):
    # Preserve signs of covariance/correlation features; no fitted parameters.
    return np.sign(x) * np.log1p(np.abs(x))


def stream_sample(path, lo, hi, cap, seed, columns):
    """Uniform capped sample in a source-row interval; bounded chunk memory."""
    rng = np.random.default_rng(seed)
    kept = None
    offset = 0
    for chunk in pd.read_csv(path, chunksize=10000):
        chunk.columns = chunk.columns.str.strip()
        if list(chunk.columns) != columns:
            raise ValueError(f'Feature schema mismatch: {path}')
        row_id = np.arange(offset, offset + len(chunk)); offset += len(chunk)
        select = (row_id >= lo) & (row_id < hi)
        if not select.any():
            continue
        part = chunk.loc[select].apply(pd.to_numeric, errors='raise')
        part = part.replace([np.inf, -np.inf], np.nan)
        part['_row'] = row_id[select]
        part['_priority'] = rng.random(len(part))
        kept = part if kept is None else pd.concat([kept, part], ignore_index=True)
        if len(kept) > cap:
            kept = kept.nsmallest(cap, '_priority')
    if kept is None or len(kept) == 0:
        raise ValueError(f'Empty sampling interval in {path}; check gap_rows/caps.')
    return kept.sort_values('_row').drop(columns='_priority')


def prepare(c, out):
    if (out / 'prepared.npz').exists():
        raise FileExistsError('Prepared data already exist. Use a NEW output_dir for new splits/settings.')
    root = Path(c['device_dir'])
    files = sorted(root.rglob('*.csv'))
    benign = [p for p in files if p.name.lower() == 'benign_traffic.csv']
    if len(benign) != 1:
        raise ValueError('device_dir must contain exactly ONE device and its benign_traffic.csv.')
    attacks = [p for p in files if p not in benign]
    if not attacks:
        raise ValueError('No attack CSVs. Extract gafgyt_attacks.rar / mirai_attacks.rar first.')
    # Reject ambiguous flat attack files rather than invent a botnet label.
    for p in attacks:
        if not any(s in str(p.relative_to(root)).lower() for s in ('mirai', 'gafgyt', 'bashlite')):
            raise ValueError(f'Keep attack family directory names (mirai/gafgyt): {p}')
    columns = pd.read_csv(benign[0], nrows=0).columns.str.strip().tolist()
    if len(columns) != len(set(columns)):
        raise ValueError('Duplicate feature names.')
    if len(columns) != 115:
        print(f'NOTE: found {len(columns)} features; standard N-BaIoT has 115. Verify your source.')
    forbidden = {'label', 'target', 'attack', 'attack_type', 'source_ip', 'destination_ip'}
    if forbidden.intersection(s.lower() for s in columns):
        raise ValueError('Unexpected label/identifier column in features.')
    inventory = []
    for p in files:
        # N-BaIoT CSVs have a single header and one numerical observation per line.
        digest = hashlib.sha256(); lines = 0
        with p.open('rb') as handle:
            for line in handle:
                digest.update(line); lines += 1
        inventory.append({'file': str(p.relative_to(root)), 'rows': lines-1,
                          'sha256': digest.hexdigest(), 'bytes': p.stat().st_size})
    pd.DataFrame(inventory).to_csv(out/'inventory.csv', index=False)
    n = next(a['rows'] for a in inventory if a['file'] == str(benign[0].relative_to(root)))
    g = c['gap_rows']
    # Ordered source-row blocks, not asserted to be timestamp-verified chronology.
    ranges = {'train': (0, int(.48*n)-g, c['max_train']),
              'tune': (int(.48*n)+g, int(.60*n)-g, c['max_tune']),
              'calibration': (int(.60*n)+g, int(.80*n)-g, c['max_calibration']),
              'test_benign': (int(.80*n)+g, n, c['max_test_benign'])}
    frames, meta, seen = {}, [], set()
    quality = []
    def add(name, path, lo, hi, cap, seed, attack):
        if hi <= lo:
            raise ValueError('Not enough source rows for gaps. Reduce gap_rows for a pilot.')
        f = stream_sample(path, lo, hi, cap, seed, columns)
        hashes = pd.util.hash_pandas_object(f[columns], index=False).astype(str)
        mask = ~hashes.duplicated() & ~hashes.isin(seen)
        quality.append({'partition':name, 'sampled':len(f), 'removed_exact_duplicates':int((~mask).sum()),
                        'missing_cells_before_imputation':int(f[columns].isna().sum().sum())})
        f = f.loc[mask]; hashes = hashes.loc[mask]; seen.update(hashes)
        if len(f) < 10:
            raise ValueError(f'{name}: too few unique rows after overlap removal.')
        frames[name] = f[columns].reset_index(drop=True)
        for row, hashed in zip(f['_row'], hashes):
            meta.append({'partition':name, 'file':str(path.relative_to(root)),
                         'source_row_zero_based':int(row), 'feature_hash':hashed,
                         'attack_type':attack, 'label':0 if attack=='benign' else 1})
    for i, (name, (lo,hi,cap)) in enumerate(ranges.items()):
        add(name, benign[0],lo,hi,cap,c['seed']+i,'benign')
    for i,p in enumerate(attacks):
        nrows = next(a['rows'] for a in inventory if a['file']==str(p.relative_to(root)))
        add('attack_'+str(i),p,0,nrows,c['max_test_per_attack'],c['seed']+100+i,
            p.relative_to(root).with_suffix('').as_posix())
    metadata = pd.DataFrame(meta)
    assert not metadata['feature_hash'].duplicated().any()
    metadata.to_csv(out/'split_manifest.csv',index=False)
    pd.DataFrame(quality).to_csv(out/'quality_report.csv',index=False)
    # Feature removal and all fitted transformations use training rows only.
    keep = frames['train'].columns[frames['train'].nunique(dropna=True) > 1].tolist()
    if not keep:
        raise ValueError('No variable numerical training features.')
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    train = imputer.fit_transform(frames['train'][keep])
    scaler.fit(signed_log(train))
    def convert(f):
        z = scaler.transform(signed_log(imputer.transform(f[keep]))).astype('float32')
        if not np.isfinite(z).all(): raise ValueError('Nonfinite transformed data.')
        return z
    arrays = {name:convert(f) for name,f in frames.items()}
    test_parts = ['test_benign'] + [name for name in arrays if name.startswith('attack_')]
    testmeta = pd.concat([metadata[metadata.partition==name] for name in test_parts],ignore_index=True)
    testmeta.to_csv(out/'test_metadata.csv',index=False)
    arrays['test'] = np.concatenate([arrays[name] for name in test_parts])
    arrays['y'] = testmeta.label.to_numpy(dtype='int64')
    # Same reference row IDs for raw-feature and embedding LID.
    rng = np.random.default_rng(c['seed'])
    arrays['reference_indices'] = np.sort(rng.choice(len(arrays['train']),
                                      min(c['reference_size'],len(arrays['train'])),replace=False))
    if len(arrays['reference_indices']) <= c['k']+1:
        raise ValueError('Need reference_size > k+1 after cleaning.')
    np.savez_compressed(out/'prepared.npz', **{k:arrays[k] for k in
                        ['train','tune','calibration','test','y','reference_indices']})
    joblib.dump({'imputer':imputer,'scaler':scaler,'features':keep},out/'preprocessor.joblib')
    write_json(out/'features.json',keep)
    write_json(out/'prepared_config.json',c)
    print('Saved immutable pilot splits:', {k:arrays[k].shape for k in ['train','tune','calibration','test']})


class NeighborScores:
    def __init__(self, reference, k):
        self.k = k
        # Remove duplicate reference representations (also possible after encoding).
        self.reference = np.unique(reference,axis=0)
        if len(self.reference) < k+1: raise ValueError('Too few unique reference vectors for LID.')
        self.nn = NearestNeighbors(n_neighbors=k+1, metric='euclidean', n_jobs=1).fit(self.reference)

    def score(self, X):
        knn, lids = [], []
        for batch in np.array_split(X,max(1,math.ceil(len(X)/128))):
            distances = self.nn.kneighbors(batch, return_distance=True)[0].astype('float64')
            for d in distances:
                # Skip exact matches; do not silently log zero or assign artificial finite LID.
                d = d[d>1e-12][:self.k]
                if len(d)<self.k: raise ValueError('Insufficient positive neighbor distances.')
                denominator = -np.mean(np.log(d / d[-1]))
                if denominator <= 1e-12:
                    raise ValueError('LID undefined for tied distances. Check k/reference/representation; do not report fabricated scores.')
                knn.append(d[-1]); lids.append(1.0/denominator)
        return np.asarray(knn), np.asarray(lids)


def evaluate(name, cal_scores, scores, data, c, out, seconds):
    # Higher score always means more anomalous. Freeze this direction before tests.
    if not np.isfinite(cal_scores).all() or not np.isfinite(scores).all():
        raise ValueError('Nonfinite anomaly scores.')
    threshold = float(np.quantile(cal_scores,1-c['target_fpr'],method='higher'))
    pred = (scores>threshold).astype(int)
    y = data['y']; tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    row = {'model':name,'threshold':threshold,'calibration_fpr':float(np.mean(cal_scores>threshold)),
           'accuracy':accuracy_score(y,pred), 'precision':precision_score(y,pred,zero_division=0),
           'recall':recall_score(y,pred,zero_division=0), 'f1':f1_score(y,pred,zero_division=0),
           'average_precision':average_precision_score(y,scores),'roc_auc':roc_auc_score(y,scores),
           'test_fpr':float(fp/(fp+tn)), 'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
           'test_prevalence':float(y.mean()),'fit_and_score_seconds':seconds}
    target = out/'metrics.csv'
    prior = pd.read_csv(target) if target.exists() else pd.DataFrame()
    if len(prior):prior = prior[prior.model!=name]
    pd.concat([prior,pd.DataFrame([row])],ignore_index=True).to_csv(target,index=False)
    metadata = pd.read_csv(out/'test_metadata.csv')
    metadata['score']=scores;metadata['prediction']=pred
    metadata.to_csv(out/(name+'_predictions.csv'),index=False)
    per = []
    for attack, group in metadata.groupby('attack_type'):
        per.append({'attack_type':attack,'n':len(group),'flagged':int(group.prediction.sum()),
                    'flag_rate':float(group.prediction.mean()),
                    'meaning':'false-positive rate' if attack=='benign' else 'attack recall'})
    pd.DataFrame(per).to_csv(out/(name+'_attack_breakdown.csv'),index=False)
    np.save(out/(name+'_calibration_scores.npy'),cal_scores)
    print(pd.DataFrame([row]).to_string(index=False))


def phase1(c,out,data):
    reference = data['train'][data['reference_indices']]
    joblib.dump(NeighborScores(reference,c['k']),out/'neighbors.joblib')
    start = time.perf_counter()
    model = IsolationForest(n_estimators=c['iforest_trees'],random_state=c['seed'],n_jobs=c['threads'])
    model.fit(data['train'])
    a,b = -model.score_samples(data['calibration']),-model.score_samples(data['test'])
    joblib.dump(model,out/'iforest.joblib')
    evaluate('IsolationForest',a,b,data,c,out,time.perf_counter()-start)
    start=time.perf_counter();neighbors=joblib.load(out/'neighbors.joblib')
    ac,al=neighbors.score(data['calibration']);bc,bl=neighbors.score(data['test'])
    elapsed=time.perf_counter()-start
    evaluate('KNN_distance',ac,bc,data,c,out,elapsed)
    evaluate('LID_original_features',al,bl,data,c,out,elapsed)


def phase2(c,out,data):
    from transformer import train_encoder, encode
    start=time.perf_counter()
    model,device=train_encoder(data['train'],data['tune'],c,out)
    reference=encode(model,data['train'][data['reference_indices']],device)
    neighbors=NeighborScores(reference,c['k'])
    joblib.dump(neighbors,out/'embedding_neighbors.joblib')
    a=neighbors.score(encode(model,data['calibration'],device))[1]
    b=neighbors.score(encode(model,data['test'],device))[1]
    evaluate('TransformLID',a,b,data,c,out,time.perf_counter()-start)


def explain(c,out,data):
    """Local score sensitivity, not causal attribution or an attack explanation."""
    names=json.loads((out/'features.json').read_text())
    baseline=np.median(data['train'],axis=0)
    from transformer import load_encoder, encode
    models={}
    if (out/'iforest.joblib').exists():
        forest=joblib.load(out/'iforest.joblib');models['IsolationForest']=lambda x:-forest.score_samples(x)
    if (out/'neighbors.joblib').exists():
        neighbor=joblib.load(out/'neighbors.joblib')
        models['KNN_distance']=lambda x:neighbor.score(x)[0]
        models['LID_original_features']=lambda x:neighbor.score(x)[1]
    if (out/'transformer.pt').exists():
        model,device=load_encoder(c,out)
        embedding_nn=joblib.load(out/'embedding_neighbors.joblib')
        models['TransformLID']=lambda x:embedding_nn.score(encode(model,x,device))[1]
    rows=[];stable=[];rng=np.random.default_rng(c['seed'])
    for name,scorer in models.items():
        predictions=pd.read_csv(out/(name+'_predictions.csv'))
        # Include detected attacks, missed attacks, false alarms where available.
        selected=[]
        for label,pred in [(1,1),(1,0),(0,1),(0,0)]:
            group=predictions[(predictions.label==label)&(predictions.prediction==pred)]
            selected.extend(group.sort_values('score',ascending=False).index[:1].tolist())
        selected=list(dict.fromkeys(selected+predictions.score.nlargest(c['explain_records']).index.tolist()))[:c['explain_records']]
        for index in selected:
            x=data['test'][index]
            candidates=np.argsort(-np.abs(x-baseline))[:min(c['explain_candidates'],len(names))]
            def sensitivity(point):
                variants=np.repeat(point[None,:],len(candidates),axis=0)
                variants[np.arange(len(candidates)),candidates]=baseline[candidates]
                return float(scorer(point[None,:])[0])-scorer(variants)
            change=sensitivity(x)
            top=set(candidates[np.argsort(-change)[:min(3,len(change))]])
            for j,delta in zip(candidates,change):
                rows.append({'model':name,'test_index':index,'label':int(predictions.iloc[index].label),
                             'prediction':int(predictions.iloc[index].prediction),'feature':names[j],
                             'transformed_value':float(x[j]),'benign_median':float(baseline[j]),
                             'score_reduction_if_replaced':float(delta)})
            overlaps=[]
            for _ in range(5):
                jitter=x+rng.normal(0,.01,len(x)).astype('float32')
                other=set(candidates[np.argsort(-sensitivity(jitter))[:min(3,len(change))]])
                overlaps.append(len(top&other)/len(top|other))
            stable.append({'model':name,'test_index':index,'mean_top3_jaccard':float(np.mean(overlaps)),
                           'perturbation':'Gaussian std 0.01 in standardized feature space; candidate set fixed'})
    pd.DataFrame(rows).to_csv(out/'local_score_sensitivity.csv',index=False)
    pd.DataFrame(stable).to_csv(out/'explanation_stability.csv',index=False)
    print('Saved local sensitivities and exploratory perturbation stability.')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='config.json')
    ap.add_argument('--stage',choices=['prepare','phase1','phase2','explain'],required=True)
    args=ap.parse_args();c=json.loads(Path(args.config).read_text())
    if not 0<c['target_fpr']<1:raise ValueError('target_fpr must be in (0,1).')
    out=Path(c['output_dir']);out.mkdir(parents=True,exist_ok=True)
    if args.stage=='prepare':prepare(c,out);return
    saved=json.loads((out/'prepared_config.json').read_text())
    # Every experiment must use its recorded config. New settings require a new run directory.
    if saved != c:raise ValueError('Config differs from prepared_config.json. Use a new output_dir and prepare again.')
    data=np.load(out/'prepared.npz')
    from importlib.metadata import version
    write_json(out/'environment.json',{'python':platform.python_version(),
               **{p:version(p) for p in ['numpy','pandas','scikit-learn','torch']}})
    {'phase1':phase1,'phase2':phase2,'explain':explain}[args.stage](c,out,data)

if __name__=='__main__':main()
