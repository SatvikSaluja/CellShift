"""Paired transfer experiment. Each rotation independently hides both comparison lines."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

LINES = {'A549':'A549','K562':'K-562','MCF7':'MCF7'}
OUT = Path('docs/evidence/paired')
SEED = 20261211


def partition(labels, drugs, source, seed=SEED):
    from .models import make_split
    matched = np.isin(labels[:,1], drugs)
    split = np.full(len(labels), 'train', dtype='U12')
    other = make_split(labels[~matched], seed)
    split[~matched] = np.where(other == 'tune', 'tune', 'train')
    split[matched & (labels[:,0] != source)] = 'test'
    for drug in drugs:
        if sorted(labels[labels[:,1] == drug,0]) != sorted(LINES):
            raise ValueError('Each matched compound requires three contexts')
    return split


def contrast_cv(features, target):
    """Predict one compound at a time. Fit centering and scaling inside each fold."""
    pred = np.empty(len(target))
    for i in range(len(target)):
        keep = np.arange(len(target)) != i
        x = features - features[keep].mean(axis=0)
        energy = np.mean(np.sum(x[keep]**2,axis=1))
        kernel = x @ x.T / max(energy,1e-12)
        y = target[keep]
        weights = np.linalg.solve(kernel[keep][:,keep]+10*np.eye(len(y)),y-y.mean())
        pred[i] = y.mean()+kernel[i,keep]@weights
    return pred


def run():
    from .data import aggregate,load_h5ad
    from .analysis import select_panel
    from .models import ensemble
    from .endpoints import compound_matches
    from .reliability import cluster_interval
    path=Path('data/sciplex3-scfate.h5ad')
    endpoint=Path('data/gdsc/response.csv')
    for file,digest in [(path,'3d28f89add1e0a0feb8f50fcb8516fd374b08680ab265721289f0feb32431ef3'),
                        (endpoint,'73d968832cbaffeeab73793eb1f1970a5f076398b285d9cb37ffd783296ab1b4')]:
        with file.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                raise ValueError(f'Unexpected study input {file}')
    data=load_h5ad(path,'cell_type','condition',['control'],'processed','dose_character','10000',batch_col='batch')
    data,_=select_panel(data,None,1000)
    y,labels,_,contexts,state,_=aggregate(*data,20)
    assert set(contexts)==set(LINES)
    curves=pd.read_csv(endpoint)
    registry=compound_matches(labels[:,1],curves)
    auc=curves[curves.CELL_LINE_NAME.isin(LINES.values())].pivot(index='DRUG_ID',columns='CELL_LINE_NAME',values='AUC').dropna()
    eligible=registry[(registry.status=='matched') & registry.drug_id.isin(auc.index)]
    drugs=sorted(d for d in eligible.perturbation if (labels[:,1]==d).sum()==3)
    ids=eligible.set_index('perturbation').loc[drugs,'drug_id'].astype(int)
    if ids.duplicated().any() or len(ids)<10:
        raise ValueError('Insufficient unique matches')
    index={tuple(label):i for i,label in enumerate(labels)}
    predictions=[]
    splits=[]
    for seed in range(SEED,SEED+5):
        for source in sorted(LINES):
            a,b=sorted(set(LINES)-{source})
            part=partition(labels,drugs,source,seed)
            splits.append(pd.DataFrame(dict(seed=seed,source=source,context=labels[:,0],compound=labels[:,1],split=part)))
            predicted,_,rank,_=ensemble(y,np.searchsorted(contexts,labels[:,0]),np.unique(labels[:,1],return_inverse=True)[1],
                                       state,part=='train',part=='tune',seed,8)
            first,second=[np.array([index[line,d] for d in drugs]) for line in (a,b)]
            target=(auc.loc[ids,LINES[b]]-auc.loc[ids,LINES[a]]).to_numpy()
            rms=lambda x: np.sqrt(np.mean(x*x,axis=1))
            for name,features in [('Line average',np.zeros((len(drugs),1))),
                                  ('Source profile',y[[index[source,d] for d in drugs]]),
                                  ('Magnitude',(rms(predicted[first])-rms(predicted[second]))[:,None]),
                                  ('Predicted profile',predicted[first]-predicted[second]),
                                  ('Measured profile',y[first]-y[second])]:
                estimate=contrast_cv(features,target)
                predictions.append(pd.DataFrame(dict(seed=seed,source=source,comparison=a+' vs '+b,model=name,compound=drugs,
                    error=abs(target-estimate),correct=np.where(estimate==0,.5,np.sign(estimate)==np.sign(target)),rank=rank)))
    results=pd.concat(predictions)
    seed_scores=results.groupby(['seed','model'],as_index=False).agg(mae=('error','mean'),direction=('correct','mean'))
    results=results.groupby(['source','comparison','model','compound'],as_index=False)[['error','correct']].mean()
    rows=[]
    for key,frame in [('All',results),*results.groupby('comparison')]:
        ref=frame[frame.model=='Line average'].set_index(['source','compound']).error
        for model,group in frame.groupby('model'):
            delta=group.set_index(['source','compound']).error-ref
            lo,hi=cluster_interval(delta.to_numpy(),delta.index.get_level_values('compound').to_numpy())
            rows.append(dict(comparison=key,model=model,drugs=len(ids),contrasts=len(group),mae=group.error.mean(),
                change=delta.mean(),lower=lo,upper=hi,direction=group.correct.mean()))
    OUT.mkdir(exist_ok=True,parents=True)
    seed_scores.to_csv(OUT/'seeds.csv',index=False)
    pd.concat(splits).to_csv(OUT/'splits.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False)
    print(pd.DataFrame(rows).head(5).to_string(index=False))


if __name__=='__main__':
    run()
