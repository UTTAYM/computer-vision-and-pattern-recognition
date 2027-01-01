"""Validation only. Input frames contain image, confidence, is_tp after greedy class-aware matching."""
import pandas as pd, numpy as np
from scipy.stats import binomtest
def evaluate(inv, pred, dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]; details=[]; evidence=[]; tests=[]
    for label,v in [('low',inv[inv.risk_subset=='provisional_low_risk']),('full',inv)]:
        fold=pd.Series(-1,index=v.index)
        rng=np.random.default_rng(6101)
        for _,g in v.groupby(v.total_boxes.eq(0)):
            fold.loc[rng.permutation(g.index.to_numpy())]=np.arange(len(g))%2
        fold.rename('fold').to_csv(dest/(label+'_folds.csv'))
        for mode in ['crossfit','matched','fixed']:
            alarms={}
            for arm,q in pred.items():
                assert set(q.image)<=set(inv.index)
                tp=q[q.is_tp==1]; hits=[]; positives=0
                for j in ([0,1] if mode=='crossfit' else [-1]):
                    cal=v[fold!=j] if j>=0 else v
                    ev=v[fold==j] if j>=0 else v
                    ref=pred['E1']
                    target=int(ref.loc[ref.image.isin(cal.index)&(ref.confidence>=.25),'is_tp'].sum())
                    scores=tp[tp.image.isin(cal.index)].confidence.sort_values(ascending=False)
                    assert target>0
                    cut=.25
                    if mode!='fixed' and arm!='E1':
                        if len(scores)<target: raise ValueError((arm,label,j,'target unreachable'))
                        cut=float(scores.iloc[target-1])
                    act=q[q.image.isin(ev.index)&(q.confidence>=cut)]
                    bg=ev.index[ev.total_boxes==0]
                    flags=pd.Series(bg.isin(act.image).astype(int),index=bg)
                    hits.append(flags)
                    n=int(act.is_tp.sum()); positives+=n
                    assert (act.groupby('image').is_tp.sum().reindex(ev.index,fill_value=0)<=ev.total_boxes).all()
                    details.append([label,mode,arm,j,cut,target,int((scores>=cut).sum()),int(cal.total_boxes.sum()),flags.sum(),len(bg),n,ev.total_boxes.sum()])
                a=pd.concat(hits).sort_index()
                assert a.index.is_unique and len(a)==(v.total_boxes==0).sum()
                alarms[arm]=a
                rows.append([label,mode,arm,int(a.sum()),len(a),100*a.mean(),positives,v.total_boxes.sum(),100*positives/v.total_boxes.sum()])
            frame=pd.DataFrame(alarms)
            assert not frame.isna().any().any()
            evidence.append(frame.assign(subset=label,mode=mode))
            for arm in pred:
                if arm=='E4_v2':continue
                diff=(frame.E4_v2-frame[arm]).to_numpy()
                pos=int((diff==1).sum());neg=int((diff==-1).sum())
                p=binomtest(pos,pos+neg,.5).pvalue if pos+neg else 1.
                counts=np.array([neg,len(diff)-neg-pos,pos])
                draws=np.random.default_rng(6103).multinomial(len(diff),counts/len(diff),20000)
                lo,hi=np.percentile((draws[:,2]-draws[:,0])*100/len(diff),[2.5,97.5])
                tests.append([label,mode,arm,pos,neg,100*diff.mean(),lo,hi,p])
    s=pd.DataFrame(rows,columns='subset mode arm alarms backgrounds FAR_pct tp boxes recall_pct'.split())
    s.to_csv(dest/'metrics.csv',index=False)
    pd.DataFrame(details,columns='subset mode arm fold threshold cal_target_tp cal_actual_tp cal_boxes alarms backgrounds tp boxes'.split()).to_csv(dest/'thresholds.csv',index=False)
    pd.concat(evidence).to_csv(dest/'background_flags.csv')
    t=pd.DataFrame(tests,columns='subset mode reference E4_only ref_only diff_pp lo95 hi95 exact_p'.split())
    ix=np.argsort(t.exact_p.to_numpy())
    t.loc[ix,'Holm_within_seed']=np.minimum(1,np.maximum.accumulate(t.exact_p.to_numpy()[ix]*np.arange(len(ix),0,-1)))
    t.to_csv(dest/'paired_exploratory.csv',index=False)
    return s
