"""Publish the research package after all three donor experiments finish."""
import html
import json
from pathlib import Path
import shutil
from textwrap import fill
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from cellshift.render import render

site=Path('docs/research')
root=Path('runs/donors')
shutil.copy2(root/'source.json',site/'donor-source.json')
comparison=pd.read_csv(root/'comparison.csv')
assert comparison.donor.nunique()==3
assert 'Shrunken cell type transfer' in comparison.model.values
comparison.to_csv(site/'donor-results.csv',index=False)
rows=[]
for donor in comparison.donor.unique():
    source=root/donor
    render(source)
    target=site/donor.replace(' ','-').lower()
    target.mkdir(exist_ok=True)
    shutil.copytree(source/'site', target, dirs_exist_ok=True)
    for path in source.iterdir():
        if path.suffix in {'.csv','.json','.png','.pdf','.html'}:
            shutil.copy2(path,target/path.name)
    s=json.loads((source/'summary.json').read_text())
    split=pd.read_csv(source/'splits.csv')
    is_target=split.context.str.startswith(donor+'::')
    assert not (is_target & split.partition.isin(['train','tune','calibration'])).any()
    table=comparison[comparison.donor==donor].set_index('model')
    rows.append(dict(donor=donor,pairs=s['counts']['test'],ensemble=table.loc['Low-rank ensemble','rmse'],
        matched_transfer=table.loc['Shrunken cell type transfer','rmse'],
        control=table.loc['Control','rmse'],best=table.rmse.idxmin(),
        risk_rho=s['spearman'],flagged=s['flagged'],precision=s['flag_precision'],recall=s['flag_recall'],
        supported=s['ridge']['celltype_transfer_supported_test_pairs']))
summary=pd.DataFrame(rows)
summary.to_csv(site/'donor-summary.csv',index=False)
headers=summary[['donor','pairs','ensemble','matched_transfer','control','risk_rho']].rename(columns={
    'donor':'Held-out donor','pairs':'Test pairs','ensemble':'Ensemble RMSE','matched_transfer':'Shrunken same-cell-type RMSE','control':'Zero-change RMSE','risk_rho':'Risk / error Spearman'})
donor_html='<p>All three donors are tested in separate folds. Each model sees treated responses from only the other two donors. Gene selection and PCA fitting use only source-donor vehicle cells; the target donor contributes untreated baseline cells at prediction time. Dose is 1 µM at 24 hours. Eligible test pairs require at least 20 treated cells and the same compound in source training data.</p><div class="scroll">'+headers.to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}')+'</div>'
donor_html+=f'<p>Risk–error Spearman correlations range from {summary.risk_rho.min():.3f} to {summary.risk_rho.max():.3f}. Flags recover {summary.recall.min():.0%}–{summary.recall.max():.0%} of calibration-defined large errors across folds. These donor-shift results are weaker than the headline combination-study result and limit its interpretation.</p>'
donor_html+='<p>The same-cell-type baseline transfers the response to the same compound from available training donors and tunes shrinkage on source tuning pairs. Where that exact match is absent, it falls back to the all-cell-type training mean for that compound. Support counts and all nine predictors are downloadable. Panels differ across folds, so compare predictors within each donor.</p><p>'
donor_html+=' · '.join(f'<a href="{r["donor"].replace(" ","-").lower()}/index.html">{r["donor"]} full report</a>' for r in rows)
donor_html+=' · <a href="donor-results.csv">All predictor scores</a> · <a href="donor-summary.csv">Risk metrics and support</a></p><p>These are source-calibrated risk scores under donor shift. No target-donor treated outcomes are used for tuning or calibration. With only three donors, this is an exploratory generalization test, not population-level validation.</p>'
cases=json.loads((site/'cases.json').read_text())
case_html=''
for c in cases:
    label=c['label'];pathways=pd.DataFrame(c['pathways'])[['gene_set','overlap','observed_mean','predicted_mean','rmse']]
    desc=('The model recovers the direction of the aggregate interferon-response gene-set changes. The measured mean change across 41 Interferon Alpha Response genes is −0.251; the predicted change is −0.266. This is consistency with a transcriptional signature, not proof of a drug mechanism.' if label=='lower-error' else 'The model performs worse than zero change, and the risk score flags this pair. Similar aggregate gene-set means can conceal substantial gene-level errors. For example, IL-2/STAT5 means are −0.063 observed and −0.062 predicted, while gene-level RMSE is 0.365 across 27 genes. A plausible average signature does not establish an accurate response.')
    case_html+=f'''<article class="case"><h3>{html.escape(c['context'])} · {html.escape(c['drug'])}</h3><p>{desc}</p><p>{c['cells']:,} treated cells · model RMSE {c['rmse']:.4f} · zero-change RMSE {c['control_rmse']:.4f} · {'risk flagged' if c['flagged'] else 'not risk flagged'}.</p><figure><img src="{label}.png" alt="Predicted and observed gene changes and matched cell-expression quartiles for {html.escape(c['drug'])}" loading="lazy"><figcaption>Left: ten strongest observed gene changes, selected for post-hoc explanation. Right: median and interquartile range for the strongest gene, separately by donor/plate and treatment. These bars show cell variation, not uncertainty in the mean.</figcaption></figure><details><summary>Gene-set measurements and downloadable evidence</summary><div class="scroll">{pathways.to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}')}</div><p><a href="{label}-genes.csv">Gene changes</a> · <a href="{label}-gene-sets.csv">All eligible gene sets</a> · <a href="{label}-cell-distributions.csv">Matched control and treated quartiles</a></p></details></article>'''
p=site/'index.html';s=p.read_text()
import re
s=re.sub(r'<div id="donor-content">.*?</div></section>',lambda m:'<div id="donor-content">'+donor_html+'</div></section>',s,flags=re.S)
s=re.sub(r'<div id="case-content">.*?</div><p>Hallmark',lambda m:'<div id="case-content">'+case_html+'</div><p>Hallmark',s,flags=re.S)
p.write_text(s)

questions=[
('What is the research question?', 'Can a perturbation response transfer to an unseen cellular context, and can a score computed before observing the response anticipate a large error? Distinguish a held-out context–compound combination from an entirely held-out donor.'),
('Give a 60-second project explanation.', 'CellShift benchmarks mean gene-expression changes using matched untreated cells. It compares simple predictors with a context-conditioned low-rank ensemble, then trains an error score on separate calibration pairs. Across two datasets the autoencoder improvement reversed, while PCA-based error ranking was strongest among the four tested representations. A separate three-donor holdout study tests a stronger shift. The contribution is the controlled comparison and failure analysis; the learned model does not consistently beat the baselines.'),
('What did you personally contribute?', 'Prepare a factual account of your own decisions, implementation, reviews and interpretation. Do not memorize an unsupported ownership claim. Be ready to open the split code, explain a real design choice you made, show a change you reviewed, and reproduce a figure. Project artifacts alone do not establish which work was personally performed.'),
('What is held out?', 'In the combination study, one eligible context per compound is assigned to tuning, calibration or testing. Training retains another context for that compound. In donor folds, every treated pair from the target donor is excluded from fitting, tuning and calibration. Untreated target cells remain available to construct the baseline. Source test pairs are excluded rather than recycled into training. See cellshift/models.py and cellshift/run.py.'),
('How do you avoid preprocessing leakage?', 'OP3 counts are normalized per cell over all genes before panel selection. Each donor fold selects 1,000 genes using source-donor vehicle variance. PCA and its state scale fit source controls only. Target treated cells contribute evaluation outcomes only. Original sci-Plex3 features were selected upstream, which is an acknowledged limitation. See cellshift/op3.py, data.py and analysis.py.'),
('Why predict changes rather than absolute expression?', 'Absolute expression can look accurate when baseline expression dominates. CellShift evaluates treated-minus-matched-vehicle changes, with controls matched by donor, plate and cell type in OP3. Pair RMSE is averaged equally across pairs; it is not weighted by cell counts. Top-50 metrics select genes from observed changes and are evaluation-only.'),
('What does the model learn?', 'A training-response SVD supplies gene programs. A perturbation embedding is modulated by the untreated context representation, then projected back to genes. Rank is chosen using tuning pairs. Eight members use positive Bayesian-bootstrap weights. The representation study compares PCA, random projection, an autoencoder and a constant state. See cellshift/models.py.'),
('Which baseline is hardest to beat?', 'Shrunken transfer is a serious baseline. For donor transfer, the same-cell-type compound response from source donors is an especially relevant comparator. Its shrinkage is tuned using source tuning pairs. Read donor-results.csv before quoting which predictor wins in a specific fold. Do not claim ensemble superiority from selected examples.'),
('How does the risk score work?', 'A standardized ridge regression predicts ensemble RMSE from disagreement, nearest training-context distance for the same compound, and transferred effect magnitude. It fits calibration pairs only. Both flag and large-error thresholds are calibration 75th percentiles. The risk score is not a probability or a conformal coverage guarantee. Target-donor risk performance may deteriorate under shift.'),
('What is the main measured finding?', 'In the combination study, the autoencoder reduced ensemble RMSE by 9.9% relative to PCA on sci-Plex3 but increased it by 4.7% on OP3. PCA had the strongest risk–error Spearman correlation among the four tested representations on both datasets. OP3 PCA flagged 22 of 71 test pairs; 20 were among the 23 large errors. These comparisons use one exploratory split per dataset.'),
('Explain the two case studies.', 'The rule selects the best and worst error-to-zero-change ratio among the stronger half of observed OP3 responses. Saracatinib in T cells is the lower-error example; IMD-0354 in myeloid cells is worse than zero change and flagged. Hallmark gene-set averages aid interpretation but can hide gene-level errors. Cell-level quartiles show heterogeneity, not paired-cell trajectories or confidence intervals.'),
('Can this identify drug-sensitive populations?', 'Not yet. Transcriptional changes alone do not establish viability, sensitivity or resistance. A suitable next study would pair predictions with independently measured viability or dose-response outcomes, use donor-aware evaluation and test whether predictions improve the relevant endpoint.'),
('Does rejecting high-risk predictions make the ensemble best?', 'Not consistently. The reliability audit compares the ensemble with shrunken transfer on exactly the same retained pairs. In Donor 2, the ensemble has higher RMSE by 0.00962, with a compound-cluster 95% interval of [0.00663, 0.01282]. The flags can identify difficult predictions without establishing an advantage over a simpler predictor. Whole-compound resampling keeps cell-type responses together; intervals condition on the observed donor and frozen model, and are not corrected for multiple comparisons.'),
('What would you improve with a research mentor?', 'Prioritize additional donors and independent datasets, experimental endpoint alignment, compound-grouped resampling, donor-specific calibration diagnostics, and biological review of failure cases. Test distribution models against the vehicle baseline because the implemented quantile transfer did not improve that reference. Keep GPU performance claims separate until measured.'),
('How do I reproduce this?', 'Run scripts/prepare-study.py for source data, cellshift.study with scripts/study.json for the eight combination runs, scripts/donor-study.py for all donor folds, scripts/research-package.py for cases and walkthrough data, and scripts/publish-research.py for the brief and pages. Use the README commands. Raw matrices and run directories are ignored by Git; published tables include parameters and hashes.'),
]
md='# CellShift interview preparation\n\nPreparation guide, not an application statement. Use only claims you can substantiate.\n\n'+'\n\n'.join('## '+q+'\n\n'+a for q,a in questions)+'\n'
(site/'interview-guide.md').write_text(md)
(site/'interview-guide.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CellShift interview guide</title><style>body{max-width:850px;margin:40px auto;padding:20px;font:17px/1.65 system-ui;color:#19372e;background:#f8f7f1}h1,h2{line-height:1.2}section{border-top:1px solid #ccc;margin-top:30px;padding-top:12px}a{color:#17614d}</style><a href="./">Back to research package</a><h1>CellShift interview preparation</h1><p>Preparation guide, not an application statement. Use only claims you can substantiate.</p>'+''.join('<section><h2>'+html.escape(q)+'</h2><p>'+html.escape(a)+'</p></section>' for q,a in questions)+'</html>')

fig=plt.figure(figsize=(8.27,11.69));fig.patch.set_facecolor('#f8f7f1')
fig.text(.085,.945,'SATVIK SALUJA  /  RESEARCH PROJECT BRIEF',fontsize=10,color='#17614d',weight='bold')
fig.text(.085,.895,'CellShift',fontsize=34,color='#19372e',weight='bold')
fig.text(.085,.858,'Context transfer and failure prediction for virtual cells',fontsize=13,color='#19372e')
items=[('Question','Can a model transfer drug-induced gene-expression changes to an unseen cellular context and identify unreliable predictions before observing the response?'),
('Approach','Python / JAX benchmark with matched vehicle controls, held-out context–compound pairs, a context-conditioned low-rank ensemble, strong statistical baselines and calibration-only error scoring. Two public datasets: sci-Plex3 cancer cell lines and OP3 primary blood cells.'),
('Finding 1 · representation benefits reverse','Relative to PCA, the autoencoder lowered ensemble RMSE by 9.9% on sci-Plex3 but raised it by 4.7% on OP3. The two datasets contain 93 and 71 test pairs, respectively. This argues for testing representation choices across biological contexts.'),
('Finding 2 · failure flags can be informative','PCA-based risk scores ranked errors best among the four tested representations on both datasets. In OP3, 20 of 22 flagged pairs were among 23 large errors. Thresholds were defined on separate calibration pairs; this is not a guaranteed error bound.'),
('New validation · hold out an entire donor',f'All three OP3 donors are evaluated separately, totaling {summary.pairs.sum():,} donor–cell-type–compound test pairs. Source donors alone determine the gene panel, PCA fit, model tuning and risk calibration. Untreated target cells provide the baseline. Risk–error correlations span 0.40–0.70; shrinkage baselines lead RMSE in all three folds.'),
('Biological interpretation','Deterministically selected success and failure cases compare gene changes, Hallmark gene-set summaries and matched cell-level quartiles. Saracatinib / T cells recovers a response signature; IMD-0354 / myeloid cells is worse than zero change and flagged. The interactive walkthrough reveals measured outcomes after displaying prediction and risk.'),
('Limits and next research step','The learned model is not consistently the best predictor. Three donors, donor–plate confounding and one exploratory split per representation limit generalization. Mean transcriptional changes do not establish drug sensitivity or resistance. Next steps are independent donors, experimental response endpoints and calibration under shift.')]
y=.815
for title,body in items:
    fig.text(.085,y,title,fontsize=11,weight='bold',color='#17614d');y-=.024
    wrapped=fill(body,103)
    fig.text(.085,y,wrapped,fontsize=9.5,va='top',linespacing=1.35,color='#19372e')
    y-=.0155*len(wrapped.splitlines())+.025
assert y>.075, y
fig.text(.085,.057,'Interactive evidence  satviksaluja.github.io/CellShift/research/',fontsize=9,color='#17614d',url='https://satviksaluja.github.io/CellShift/research/')
fig.text(.085,.038,'Source & reproduction  github.com/SatvikSaluja/CellShift',fontsize=9,color='#17614d',url='https://github.com/SatvikSaluja/CellShift')
fig.savefig(site/'CellShift-research-brief.pdf');plt.close(fig)
print(summary.to_string(index=False))
