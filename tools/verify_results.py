"""Check published summary arithmetic; optionally verify the private evidence ZIP."""
import argparse
import hashlib
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

def read(name):
    return pd.read_csv(ROOT/'results'/name)

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-6)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,help='Optional original private final_research_evidence.zip')
    args=parser.parse_args()
    baseline=read('table_02_baseline_metrics.csv')
    close(baseline.recall,baseline.tp/(baseline.tp+baseline.fn))
    close(baseline.test_fpr,baseline.fp/(baseline.fp+baseline.tn))
    close(baseline.f1,2*baseline.tp/(2*baseline.tp+baseline.fp+baseline.fn))
    close(baseline.accuracy,(baseline.tp+baseline.tn)/(baseline.tp+baseline.tn+baseline.fp+baseline.fn))
    s=read('table_03_training_seed_metrics.csv')
    close(s.recall_pct,100*s.attacks_detected/s.attacks_total)
    close(s.test_false_alarm_pct,100*s.false_alarms/s.benign_total)
    a=read('table_04b_attack_type_overlap.csv')
    assert (a.knn_only+a.lid_only+a.both+a.neither==a.records).all()
    assert (a.knn_only+a.both==a.knn_flagged).all()
    assert (a.lid_only+a.both==a.lid_flagged).all()
    assert (a.or_flagged==a.knn_only+a.lid_only+a.both).all()
    assert (a.and_flagged==a.both).all()
    e=read('table_04_embedding_ensembles.csv')
    for r in e.itertuples():
        g=a[(a.device==r.device)&(a.seed==r.seed)]
        attack=g.attack_type!='benign'; key=r.rule.lower()+'_flagged'
        assert g.loc[attack,key].sum()==r.attacks_detected
        assert g.loc[~attack,key].sum()==r.false_alarms
        assert g.loc[attack,'records'].sum()==r.attacks_total
        assert g.loc[~attack,'records'].sum()==r.benign_total
    for r in s.itertuples():
        g=a[(a.device==r.device)&(a.seed==r.seed)]; attack=g.attack_type!='benign'
        key='knn_flagged' if r.method=='Embedding KNN' else 'lid_flagged'
        assert g.loc[attack,key].sum()==r.attacks_detected
        assert g.loc[~attack,key].sum()==r.false_alarms
    o=read('ecobee_false_alarm_overlap.csv')
    assert o.benign_records.sum()==999
    for seed in (760,761,762):
        n=(o[f'flagged_{seed}']*o.benign_records).sum()
        assert n==s[(s.device=='Ecobee')&(s.seed==seed)&(s.method=='Embedding KNN')].false_alarms.iloc[0]
    st=read('table_06_feature_stability.csv')
    close(st.top3_jaccard,st.shared_count/(6-st.shared_count))
    print('PASS: public baseline, embedding, ensemble, overlap and stability arithmetic.')
    if args.evidence:
        with zipfile.ZipFile(args.evidence) as z:
            assert z.testzip() is None
            inventory=pd.read_csv(z.open('evidence_inventory.csv'))
            included=inventory[inventory.status=='INCLUDED']
            for r in included.itertuples():
                data=z.read(r.relative_path)
                assert len(data)==r.size_bytes and hashlib.sha256(data).hexdigest()==r.sha256,r.relative_path
            n=0
            for device in ('Danmini','Ecobee'):
                first=None
                for seed in (760,761,762):
                    folder=f'Output_{device}'+('' if seed==760 else f'_trainseed{seed}')
                    metrics=pd.read_csv(z.open(folder+'/metrics.csv'))
                    for r in metrics.itertuples():
                        p=pd.read_csv(z.open(folder+'/'+r.model+'_predictions.csv'),float_precision='round_trip')
                        y=p.label.to_numpy(); pred=p.prediction.to_numpy(); score=p.score.to_numpy()
                        assert np.array_equal(pred,score>r.threshold)
                        tp=((y==1)&(pred==1)).sum(); tn=((y==0)&(pred==0)).sum()
                        fp=((y==0)&(pred==1)).sum(); fn=((y==1)&(pred==0)).sum()
                        assert (tp,tn,fp,fn)==(r.tp,r.tn,r.fp,r.fn)
                        close(r.recall,tp/(tp+fn)); close(r.test_fpr,fp/(fp+tn))
                        close(r.f1,2*tp/(2*tp+fp+fn)); close(r.accuracy,(tp+tn)/len(y))
                        close(r.precision,tp/(tp+fp) if tp+fp else 0)
                        close(r.average_precision,average_precision_score(y,score)); close(r.roc_auc,roc_auc_score(y,score))
                        if r.model=='TransformLID':
                            meta=p.drop(columns=['score','prediction'])
                            if first is None: first=meta
                            else: pd.testing.assert_frame_equal(meta,first)
                            row=s[(s.device==device)&(s.seed==seed)&(s.method=='Embedding LID')].iloc[0]
                            assert (row.attacks_detected,row.false_alarms)==(tp,fp)
                        n+=1
            print(f'PASS: {len(included)} archived file hashes and {n} saved prediction/metric sets; same test metadata per device across transformer seeds.')
        print('Not verified: raw source data, model refits, calibration arrays and earlier binned-LID outputs.')

if __name__=='__main__': main()
