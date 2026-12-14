"""Conservative identity matching and descriptive external-endpoint association."""
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def name_key(value):
    # Normalize formatting only. Preserve salt, stereochemical and parenthetical names.
    return re.sub(r'[\s-]+','',str(value).casefold())


def compound_matches(names, response):
    registry=response[['DRUG_NAME','DRUG_ID']].drop_duplicates().copy()
    registry['key']=registry.DRUG_NAME.map(name_key)
    groups={key:group for key,group in registry.groupby('key')}
    rows=[]
    for name in sorted(set(names)):
        group=groups.get(name_key(name))
        status='unmatched'
        if group is not None:
            status='matched' if group.DRUG_ID.nunique()==1 else 'ambiguous_multiple_ids'
        rows.append(dict(perturbation=name,status=status,
            gdsc_name=str(group.iloc[0].DRUG_NAME) if status=='matched' else '',
            drug_id=int(group.iloc[0].DRUG_ID) if status=='matched' else None))
    return pd.DataFrame(rows)


def association(x,y,clusters,draws=2000,seed=20261213):
    x=np.asarray(x,float);y=np.asarray(y,float);clusters=np.asarray(clusters)
    if x.shape!=y.shape or x.shape!=clusters.shape or x.ndim!=1:
        raise ValueError('Endpoint inputs must be aligned vectors')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite endpoint inputs')
    names=np.unique(clusters)
    if len(x)<3 or len(names)<3 or np.ptp(x)==0 or np.ptp(y)==0:
        return np.nan,np.nan,np.nan
    observed=float(spearmanr(x,y).statistic)
    groups=[np.flatnonzero(clusters==name) for name in names]
    rng=np.random.default_rng(seed);boot=[]
    for _ in range(draws):
        index=np.concatenate([groups[i] for i in rng.integers(0,len(names),len(names))])
        if np.ptp(x[index]) and np.ptp(y[index]):
            boot.append(float(spearmanr(x[index],y[index]).statistic))
    low,high=np.quantile(boot,[.025,.975]) if boot else [np.nan,np.nan]
    return observed,float(low),float(high)
