"""Reproduce a reliability audit from published CSVs; no raw matrices or model fitting required."""
import hashlib
import importlib.metadata
import platform
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from cellshift.reliability import diagnostics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/research/reliability'
OUT.mkdir(exist_ok=True)
SOURCES={
    'sci-Plex3 combinations': ROOT/'docs/study/sciplex3-pca/site',
    'OP3 combinations': ROOT/'docs/study/op3-pca/site',
    **{f'OP3 donor {i}':ROOT/f'docs/research/donor-{i}' for i in range(1,4)},
}
inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [ROOT/"cellshift/reliability.py", Path(__file__).resolve()]}
summaries=[];comparisons=[];bins=[]
for name,path in SOURCES.items():
    frames={}
    for filename in ['failure_atlas.csv','pair_metrics.csv']:
        file=path/filename
        frames[filename]=pd.read_csv(file)
        inputs[str(file.relative_to(ROOT))]=hashlib.sha256(file.read_bytes()).hexdigest()
    manifest=path/'summary.json'
    inputs[str(manifest.relative_to(ROOT))]=hashlib.sha256(manifest.read_bytes()).hexdigest()
    run=json.loads(manifest.read_text());atlas=frames['failure_atlas.csv']
    if not np.array_equal(atlas.flagged,atlas.risk>run['flag_cutoff']):
        raise ValueError(f'{name}: flags differ from the frozen calibration threshold')
    if not np.array_equal(atlas.large_error,atlas.rmse>run['large_error_cutoff']):
        raise ValueError(f'{name}: error labels differ from the calibration threshold')
    parts=diagnostics(atlas,frames['pair_metrics.csv'])
    for collection,part in zip([summaries,comparisons,bins],parts):
        part.insert(0,'experiment',name);collection.append(part)
summary=pd.concat(summaries,ignore_index=True)
comparison=pd.concat(comparisons,ignore_index=True)
calibration=pd.concat(bins,ignore_index=True)
for name,frame in [('summary',summary),('paired-comparisons',comparison),('risk-bins',calibration)]:
    frame.to_csv(OUT/f'{name}.csv',index=False)
allrows=summary[summary.context=='All contexts']
fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
colors=['#256f54','#1c598a','#98662d','#933e66','#726ab1']
for (name,_),color in zip(SOURCES.items(),colors):
    points=calibration[(calibration.experiment==name)&(calibration.context=='All contexts')]
    axes[0].plot(points.predicted_error,points.observed_error,'o-',label=name,color=color)
limit=max(calibration.predicted_error.max(),calibration.observed_error.max())*1.05
axes[0].plot([0,limit],[0,limit],'--',color='#66736b',label='Accurate mean error estimate')
axes[0].set(xlabel='Mean predicted RMSE',ylabel='Mean observed RMSE',title='Ranking is not numerical accuracy')
axes[0].legend(fontsize=8)
pos=np.arange(len(allrows)); axes[1].barh(pos-.18,allrows.precision,.35,label='Precision',color='#256f54');axes[1].barh(pos+.18,allrows.recall,.35,label='Recall',color='#bf692d')
axes[1].set_yticks(pos,allrows.experiment,fontsize=9);axes[1].set(xlim=(0,1),xlabel='Fraction',title='What do the fixed flags catch?');axes[1].legend()
fig.savefig(OUT/'reliability-audit.png',dpi=150);plt.close(fig)

def table(frame):
    return '<div class="scroll">'+frame.to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}',na_rep='Not estimable')+'</div>'

headline=allrows[['experiment','pairs','risk_bias','precision','recall','false_negative','coverage']].rename(columns={
    'experiment':'Experiment','pairs':'Pairs','risk_bias':'Predicted − observed RMSE','precision':'Flag precision',
    'recall':'Flag recall','false_negative':'Missed large errors','coverage':'Retained fraction'})
retained=comparison[(comparison.context=='All contexts')&(comparison.subset=='Retained pairs')&(comparison.baseline=='Shrunken transfer')]
retained_table=retained[['experiment','pairs','ensemble_rmse','baseline_rmse','delta','ci_low','ci_high']].rename(columns={
    'experiment':'Experiment','pairs':'Retained pairs','ensemble_rmse':'Ensemble RMSE','baseline_rmse':'Shrunken transfer RMSE',
    'delta':'Ensemble − baseline','ci_low':'95% lower','ci_high':'95% upper'})
context_table=summary[summary.context!='All contexts'][['experiment','context','pairs','risk_bias','spearman','precision','recall','false_negative']]
full_comparison=comparison[(comparison.context=='All contexts')&(comparison.subset=='All pairs')][['experiment','baseline','delta','ci_low','ci_high']]
underestimates=allrows[allrows.risk_bias<0]
intro=f'The error score underestimates average error in {len(underestimates)} of {len(allrows)} experiments. A useful error ranking does not by itself establish accurate error magnitudes or justify selecting the learned model over a baseline.'
body=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CellShift | Reliability under shift</title><style>
body{{margin:0;background:#f8f7f1;color:#19372e;font:16px/1.6 system-ui}}main,header,footer{{max-width:1120px;margin:auto;padding:24px}}a{{color:#17614d}}nav{{display:flex;gap:20px;flex-wrap:wrap}}h1,h2{{font-family:Georgia,serif;line-height:1.15;font-weight:500}}h1{{font-size:clamp(36px,6vw,64px);max-width:900px}}h2{{font-size:30px}}section{{border-top:1px solid #ccd8ce;padding:24px 0}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums;font-size:14px}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #ddd;white-space:nowrap}}th{{background:#e7eee7}}img{{width:100%;height:auto}}.notice{{background:#e7eee7;border-left:4px solid #17614d;padding:18px}}code{{overflow-wrap:anywhere}}summary{{cursor:pointer;font-weight:600}}figure{{margin:22px 0}}figcaption{{color:#52685a;font-size:14px}}</style></head><body><header><nav><a href="../">Research package</a><a href="#accuracy">Error estimates</a><a href="#retained">Retained predictions</a><a href="#contexts">Cell types</a><a href="#methods">Methods and downloads</a></nav></header><main><h1>When does the risk score stop being trustworthy?</h1><p>{intro}</p><p class="notice">This audit reuses frozen predictions and calibration thresholds. It does not retrain models, change flags or select a better threshold after observing test responses. All five experiments use PCA representations.</p><figure><img src="reliability-audit.png" alt="Mean predicted versus observed errors, and precision and recall of fixed risk flags across five experiments"><figcaption>Left: five risk bins defined from each run's test predictions. Points above the diagonal indicate underestimated error. Lines are descriptive, not a fitted recalibration. Expression scales and gene panels differ; compare each experiment with the diagonal rather than comparing absolute errors across datasets. Right: precision and recall use each run's original calibration thresholds. Differences across experiments include different thresholds, panels and pair composition.</figcaption></figure>
<section id="accuracy"><h2>Does predicted error match observed error?</h2><p>A negative bias means predicted RMSE is too low on average. Precision is the fraction of flagged pairs with a large error; recall is the fraction of large errors flagged. “Large” is determined separately by each experiment's calibration-set error threshold, not by a common clinical cutoff.</p>{table(headline)}<p>Low recall means many large errors remain unflagged. Even a positive Spearman correlation can coexist with biased error estimates and missed failures. These are empirical error scores, not probabilities or guaranteed bounds.</p></section>
<section id="retained"><h2>Are retained predictions better than a baseline?</h2><p>Both predictors are evaluated on the <strong>same unflagged pairs</strong>. The baseline is shrunken transfer, chosen in advance for this audit, rather than the best test-set baseline. A positive difference means the ensemble has higher error. Intervals resample whole compounds, retaining all their cell-type responses together.</p>{table(retained_table)}<p>These comparisons condition on the frozen model and retention rule. They do not measure variation from retraining or selecting the rule on a new calibration set. Reduced error after rejecting difficult pairs does not by itself show a modeling improvement.</p><details><summary>All-pair comparisons against every available predictor</summary>{table(full_comparison)}</details></section>
<section id="contexts"><h2>Which cell types account for missed failures?</h2><p>Each cell type uses the run's original global thresholds. No cell-type-specific threshold was tuned on these test outcomes. Small groups can produce unstable precision and recall; undefined quantities are marked “Not estimable”.</p>{table(context_table)}</section>
<section id="methods"><h2>Methods and reproducibility</h2><p>Model differences are pair-aligned by context and compound. A fixed seed (20261213) generates 5,000 compound-cluster bootstrap draws per comparison, using resampled sums divided by resampled pair counts. This preserves the pair-weighted estimand when compounds have different numbers of measured contexts. The 2.5th and 97.5th percentiles form descriptive pointwise intervals. They are not corrected for the many comparisons shown and do not establish superiority after model selection.</p><p>Every experiment is analyzed separately. In donor folds, intervals condition on the single held-out donor; three donors cannot support a population-level donor interval. Gene panels differ between folds. Neither the bootstrap nor these diagnostics remove donor–plate confounding or create independent biological replication.</p><p>The displayed risk bins use quintile boundaries from each run's test risk scores, merging duplicate boundaries. The same boundaries apply to its context-level bins. Test expression outcomes do not determine the bins. The binning is descriptive and does not alter any prediction or flag.</p><p><a href="summary.csv">All reliability metrics</a> · <a href="paired-comparisons.csv">All paired comparisons and intervals</a> · <a href="risk-bins.csv">All risk-bin measurements</a> · <a href="manifest.json">Input hashes and analysis settings</a></p><p>Reproduce from the published CSVs without downloading raw matrices: <code>PYTHONPATH=. python scripts/reliability-audit.py</code>. Verify the complete published package with <code>python scripts/verify-research.py</code>.</p></section></main><footer><a href="../">Return to CellShift research package</a> · <a href="https://github.com/SatvikSaluja/CellShift">Source code</a></footer></body></html>'''
(OUT/'index.html').write_text(body)
outputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.name!='manifest.json'}
manifest=dict(inputs=inputs,outputs=outputs,
    software={**{name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','matplotlib']},'python':platform.python_version()},
    seed=20261213,bootstrap_draws=5000,cluster='perturbation',
    estimand='Mean pair RMSE difference; compounds resampled as clusters within each experiment',
    thresholds='Frozen calibration thresholds from source summary.json files',
    model_refitting=False,intervals='Pointwise percentile intervals; no multiplicity adjustment')
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(headline.to_string(index=False));print(retained_table.to_string(index=False))
