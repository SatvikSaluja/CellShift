"""Link frozen out-of-fold transcription predictions to independent GDSC2 outcomes.

Only aggregate statistical results and an identity ledger are published. Source
response measurements and the local joined table remain in ignored data/runs paths.
"""
import hashlib
import json
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from cellshift.endpoints import compound_matches,association

SOURCE='https://cmp.cog.sanger.ac.uk/download/GDSC2_fitted_dose_response_27Oct23.xlsx'
ROOT=Path('data/gdsc');ROOT.mkdir(exist_ok=True)
PUBLIC=Path('docs/research/validation');PUBLIC.mkdir(exist_ok=True)
LOCAL=Path('runs/drug-response');LOCAL.mkdir(exist_ok=True)
raw=ROOT/'GDSC2_fitted_dose_response_27Oct23.xlsx'
if not raw.exists():urllib.request.urlretrieve(SOURCE,raw)
raw_hash=hashlib.sha256(raw.read_bytes()).hexdigest()
if raw_hash != '0e99120a14a003dcbd3c27c020f1cfd35e38ee091067a2406f66c0d4dbc1c899':
    raise ValueError('Unexpected GDSC2 workbook checksum')
cache=ROOT/'response.csv';cache_info=ROOT/'cache.json'
if not cache.exists() or not cache_info.exists() or json.loads(cache_info.read_text()).get('source_sha256')!=raw_hash:
    pd.read_excel(raw).to_csv(cache,index=False)
    cache_info.write_text(json.dumps({'source_sha256':raw_hash,'csv_sha256':hashlib.sha256(cache.read_bytes()).hexdigest()}))
if hashlib.sha256(cache.read_bytes()).hexdigest()!=json.loads(cache_info.read_text())['csv_sha256']:
    raise ValueError('GDSC cache changed')
response=pd.read_csv(cache)
paths=[Path('runs/full/sciplex3-pca')]+[Path(f'runs/repeated/sciplex3-pca-{seed}') for seed in range(20261212,20261216)]
models=['Low-rank ensemble','Shrunken transfer','Ridge']
pairs={};genes=None;inputs={}
for path in paths:
    predictions=path/'test_predictions.npz'
    inputs[str(predictions)]=hashlib.sha256(predictions.read_bytes()).hexdigest()
    panel=pd.read_csv(path/'panel.csv').gene.tolist()
    if genes is None:genes=panel
    if panel!=genes:raise ValueError('Cannot average predictions across different gene panels')
    saved=np.load(predictions)
    split=pd.read_csv(path/'splits.csv')
    for i,label in enumerate(saved['labels']):
        key=tuple(map(str,label))
        row=split[(split.context==key[0])&(split.perturbation==key[1])]
        if len(row)!=1 or row.iloc[0].partition!='test':raise ValueError('Non-test prediction in endpoint evaluation')
        if key not in pairs:pairs[key]={'actual':saved['actual'][i],'predictions':{model:[] for model in models}}
        np.testing.assert_allclose(pairs[key]['actual'],saved['actual'][i],rtol=1e-6,atol=1e-7)
        for model in models:pairs[key]['predictions'][model].append(saved[model][i])
records=[]
for (context,drug),item in pairs.items():
    records.append(dict(context=context,perturbation=drug,prediction_count=len(item['predictions'][models[0]]),
        **{'Observed response (diagnostic)':float(np.sqrt(np.mean(item['actual']**2)))},
        **{model:float(np.sqrt(np.mean(np.mean(item['predictions'][model],axis=0)**2))) for model in models}))
prediction=pd.DataFrame(records)
ledger=compound_matches(prediction.perturbation,response)
ledger.to_csv(PUBLIC/'compound-matches.csv',index=False)
matched=prediction.merge(ledger[ledger.status=='matched'],on='perturbation',validate='many_to_one')
cellmap={'A549':'A549','MCF7':'MCF7','K562':'K-562'}
matched['CELL_LINE_NAME']=matched.context.map(cellmap)
if matched.CELL_LINE_NAME.isna().any():raise ValueError('Unknown cell identity')
matched['DRUG_ID']=matched.drug_id.astype(int)
if response.duplicated(['CELL_LINE_NAME','DRUG_ID']).any():raise ValueError('Ambiguous response curves')
joined=matched.merge(response[['CELL_LINE_NAME','DRUG_ID','AUC','LN_IC50','MIN_CONC','MAX_CONC','NLME_CURVE_ID']],on=['CELL_LINE_NAME','DRUG_ID'],how='left',validate='many_to_one')
joined.to_csv(LOCAL/'joined-endpoints.csv',index=False)
missing=int(joined.AUC.isna().sum());joined=joined.dropna(subset=['AUC','LN_IC50']).copy()
joined['sensitivity_auc']=1-joined.AUC
joined['sensitivity_ic50']=-joined.LN_IC50
joined['dose_in_range']=(joined.MIN_CONC<=10)&(joined.MAX_CONC>=10)
features=['Observed response (diagnostic)',*models]
subsets=[('All matched pairs',joined)]
subsets += [(name,frame) for name,frame in joined.groupby('context')]
subsets.append(('10 uM within GDSC tested range',joined[joined.dose_in_range]))
within=joined[joined.groupby('DRUG_ID').DRUG_ID.transform('size')>=2].copy()
for name in [*features,'sensitivity_auc','sensitivity_ic50']:
    within[name]-=within.groupby('DRUG_ID')[name].transform('mean')
subsets.append(('Within-compound centered',within))
results=[]
for subset,frame in subsets:
    for endpoint in ['sensitivity_auc','sensitivity_ic50']:
        for feature in features:
            rho,low,high=association(frame[feature],frame[endpoint],frame.DRUG_ID)
            results.append(dict(subset=subset,endpoint=endpoint,predictor=feature,pairs=len(frame),
                compounds=frame.DRUG_ID.nunique(),spearman=rho,ci_low=low,ci_high=high))
metrics=pd.DataFrame(results);metrics.to_csv(PUBLIC/'endpoint-associations.csv',index=False)
# Identity ledger has no source response values and is sufficient to inspect match coverage.
joined[['context','perturbation','gdsc_name','DRUG_ID','prediction_count','dose_in_range']].to_csv(PUBLIC/'matched-pairs.csv',index=False)
manifest=dict(source_url=SOURCE,source_sha256=raw_hash,
    attribution='Genome Research Limited / Wellcome Sanger Institute, GDSC2 release 27Oct23',
    source_policy='https://depmap.sanger.ac.uk/documentation/data-usage-policy/',
    primary_endpoint='1 - GDSC2 dose-response AUC; larger values indicate greater sensitivity',
    secondary_endpoint='-ln(IC50)',matching='Case, whitespace and hyphen normalization only; multiple GDSC drug IDs excluded; explicit cell-line mapping; no fuzzy or salt-stripping matches',
    pairs=int(len(joined)),compounds=int(joined.DRUG_ID.nunique()),candidate_pairs=len(prediction),
    missing_endpoint_pairs=missing,dose_in_range_pairs=int(joined.dose_in_range.sum()),
    inputs=inputs,bootstrap_draws=2000,bootstrap_cluster='DRUG_ID',seed=20261213,
    method='Average gene-expression predictions only across runs where the pair was held out; RMS magnitude of averaged response; no GDSC outcome used in fitting or feature selection',
    limitations='Exploratory cross-assay association. sci-Plex at 24 h and 10 uM versus GDSC2 viability at 72 h over drug-specific dose ranges. Three shared cell lines; name-based compound identity; not calibrated viability prediction or clinical resistance classification. Pointwise intervals are not multiplicity-adjusted.',
    raw_response_redistribution=False)
(PUBLIC/'endpoint-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:manifest[k] for k in ['pairs','compounds','candidate_pairs','dose_in_range_pairs']},indent=2))
print(metrics[(metrics.subset=='All matched pairs')&(metrics.endpoint=='sensitivity_auc')].to_string(index=False))
