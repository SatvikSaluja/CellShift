"""Collect the independent analyses from the repository root and render their tables."""
from pathlib import Path
import json
import hashlib
import pandas as pd

out = Path('docs/research/validation')
runs = pd.read_csv('runs/repeated/comparison.csv')
assert len(runs)==40
scores = []
for (dataset,seed), group in runs.groupby(['dataset','seed']):
    assert len(group)==4 and group.representation.nunique()==4
    assert group.split_sha256.nunique()==group.panel_sha256.nunique()==1
    for r in group.itertuples():
        for name, digest in [('panel',r.panel_sha256),('splits',r.split_sha256)]:
            file=Path(r.run)/(name+'.csv')
            assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
    methods = group.set_index('representation')
    scores.append(dict(dataset=dataset, seed=seed,
        delta=methods.loc['autoencoder','ensemble_rmse']-methods.loc['pca','ensemble_rmse'],
        lowest_rmse=methods.ensemble_rmse.idxmin(),best_error_ranking=methods.risk_spearman.idxmax()))
runs.to_csv(out/'seeds.csv',index=False)
scores=pd.DataFrame(scores)
scores.to_csv(out/'seed-comparison.csv', index=False)
rows=[]
for root in [Path('runs/tahoe'),Path('runs/tahoe-holdout')]:
    for path in sorted(root.glob('tahoe-*')):
        s=json.loads((path/'summary.json').read_text())
        split=pd.read_csv(path/'splits.csv')
        test=split[split.partition=='test']
        assert set(split.context)=={'A549','HT-29','PANC-1'}
        assert set(test.perturbation)<=set(split[split.partition=='train'].perturbation)
        hold=s['parameters']['holdout_context']
        if hold:
            assert (test.context==hold).all() and not split[split.context==hold].partition.isin(['train','tune','calibration']).any()
        name='A549' if hold else 'Pairs'
        key=out/(name+'-splits.csv')
        if not hold and rows:
            assert key.read_bytes()==(path/'splits.csv').read_bytes()
        key.write_bytes((path/'splits.csv').read_bytes())
        for model in pd.read_csv(path/'benchmark.csv').to_dict('records'):
            rows.append(dict(split=name,method=s['parameters']['representation'],pairs=len(test),
                             risk_rho=s['spearman'] if model['model']=='Low-rank ensemble' else None,**model))
t=pd.DataFrame(rows)
t.to_csv(out/'tahoe.csv',index=False)
a=pd.read_csv(out/'endpoint-associations.csv')
auc=a[(a.endpoint=='sensitivity_auc') & (a.predictor=='Low-rank ensemble')]
assert len(t)==35 and len(auc)==6
def table(frame):
    return '<div>'+frame.to_html(index=False,border=0,float_format=lambda v:f'{v:.5f}')+'</div>'
models=t.pivot(index=['split','method','pairs'],columns='model',values='rmse').reset_index()
(out/'index.html').write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>CellShift | Validation</title>
<style>body{{margin:auto;padding:5vw;max-width:1040px;background:#f9f8f2;color:#17372d;font:17px/1.55 system-ui}}h1,h2{{font:normal 2em/1.15 Georgia}}h1{{font-size:clamp(40px,6vw,70px)}}a{{color:#15634c}}div{{overflow:auto}}table{{border-collapse:collapse;width:100%;background:white;font:14px system-ui;font-variant-numeric:tabular-nums}}th,td{{padding:12px;white-space:nowrap;border-bottom:1px solid #dde5db;text-align:left}}th{{background:#dfebe2}}section{{border-top:1px solid #b6cabe;margin-top:36px}}p{{max-width:85ch}}</style>
<a href="../">← CellShift research</a><h1>Which findings hold up?</h1>
<p>Across five splits, the best representation changed. Across drugs, predicted expression changes tracked sensitivity. Within the same drug, the evidence was much weaker.</p>
<section><h2>Does the model distinguish cell lines for the same drug?</h2>
<p>Of 339 unique held-out sci-Plex3 pairs, 56 had usable GDSC2 curves for 32 compounds. We averaged PCA ensemble predictions only over runs where the pair was tested, then took the root mean square across genes. We compared that magnitude with 1 − viability curve AUC using Spearman correlation. No GDSC2 values entered training.</p>
<p><b>Overall ρ = 0.581.</b> For 19 drugs with multiple matched lines, subtracting each drug’s mean from both measures gave ρ = 0.100 across 43 pairs. The interval spans zero. The pooled result alone cannot establish that the model ranks cell lines by sensitivity to the same drug.</p>
{table(auc[['subset','pairs','compounds','spearman','ci_low','ci_high']])}
<p>The 95% intervals use 2,000 whole-drug bootstrap draws and apply separately to each comparison. Names were matched after formatting normalization and ambiguous drug IDs excluded. The assays differ in exposure and dose. <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC7289078/">sci-Plex3</a> measures transcription at 24 hours, here at 10 µM. <a href="https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/">GDSC2</a> measures viability at 72 hours across drug-specific concentrations. Source credit goes to Genome Research Limited, <a href="https://cellmodelpassports.sanger.ac.uk/downloads">Cell Model Passports</a>.</p>
<a href="endpoint-associations.csv">AUC, IC50 and baselines</a> · <a href="compound-matches.csv">Compound matches</a> · <a href="matched-pairs.csv">Pair coverage</a> · <a href="endpoint-manifest.json">Methods</a></section>
<section><h2>How much does the split matter?</h2>
<p>In 40 runs, the autoencoder beat PCA on three of five seeds in each dataset. The original reversal appeared on two of five matched seed numbers. PCA led error ranking on one sci-Plex3 split and two OP3 splits. Negative delta means lower autoencoder RMSE than PCA. Winners compare the four ensemble representations.</p>
{table(scores)}
<p>Each seed changes pair assignment and model randomness. Methods share a panel and split within each comparison. Test sets overlap across seeds, so win counts describe stability and cannot establish independent replication.</p>
<a href="seeds.csv">40 runs and split hashes</a> · <a href="seed-comparison.csv">Seed differences</a></section>
<section><h2>Does the workflow generalize to a third dataset?</h2>
<p>We refit on 43,355 cells from A549, HT-29 and PANC-1, the three candidate lines present in the first 16 <a href="https://huggingface.co/datasets/tahoebio/Tahoe-100M">Tahoe-100M</a> shards. Plate 4 used 0.05 µM and matched vehicle controls. The A549 experiment excluded all A549 treated outcomes from fitting, tuning and calibration. Only source controls determined its gene panel and PCA fit.</p>
{table(models[['split','method','pairs','Low-rank ensemble','Ridge','Shrunken transfer','Control']])}
<p>Lower RMSE is better. Ridge beat the ensemble on the A549 holdout. This evaluates a refitted workflow on one plate. Shared wells limit independence, and the study adds no new human donors.</p>
<a href="tahoe.csv">All scores</a> · <a href="Pairs-splits.csv">Pair split</a> · <a href="A549-splits.csv">A549 split</a> · <a href="tahoe-coverage.csv">Coverage</a> · <a href="tahoe-preparation.json">Selection</a> · <a href="tahoe-sources.json">Input hashes</a></section></html>""")
print(scores)
