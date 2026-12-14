"""Predict per-gene detection frequency shifts in matched populations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .data import load_h5ad, aggregate
from .sensitivity import OUT


def transfer(values, labels, partition):
    train=partition=='train'
    pred=np.zeros_like(values)
    for drug in np.unique(labels[:,1]):
        rows=labels[:,1]==drug
        if not (rows & train).any():
            raise ValueError('No training support')
        pred[rows]=values[rows & train].mean(axis=0)
    tune=partition=='tune'
    weight=min(np.linspace(0,1,21),key=lambda w:abs(values[tune]-w*pred[tune]).mean())
    return pred,weight


def run():
    records=[]
    for dataset in ['op3','sciplex3']:
        folder=Path('runs/full')/(dataset+'-pca')
        p=json.loads((folder/'summary.json').read_text())['parameters']
        x,c,d,v,g,b=load_h5ad(p['input'],p['context'],p['treatment'],p['control'],p['scale'],
                              p['dose_column'],p['dose'],p['layer'],p['batch_column'])
        panel=pd.read_csv(folder/'panel.csv',keep_default_na=False).gene
        ix=pd.Index(g).get_indexer(panel)
        if min(ix)<0 or x.min()<0:
            raise ValueError('Detection requires nonnegative data and full panel support')
        binary=(x[:,ix]>0).astype('float32')
        del x
        vals,labels,sizes,*_=aggregate(binary,c,d,v,panel.to_numpy(),b,p['min_cells'],'constant')
        split=pd.read_csv(folder/'splits.csv',keep_default_na=False).set_index(['context','perturbation'])
        part=split.loc[list(map(tuple,labels)),'partition'].to_numpy()
        pred,w=transfer(vals,labels,part)
        for i in np.flatnonzero(part=='test'):
            records.append(dict(dataset=dataset,context=labels[i,0],compound=labels[i,1],cells=sizes[i],
                weight=w,vehicle=abs(vals[i]).mean(),transfer=abs(vals[i]-pred[i]).mean(),
                shrunk=abs(vals[i]-w*pred[i]).mean()))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(OUT/'detection.csv',index=False)


if __name__=='__main__':
    run()
