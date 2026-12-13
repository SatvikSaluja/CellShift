"""Export measured cases and an offline prediction walkthrough; never refit on test data."""
import html
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from cellshift.data import load_h5ad
from cellshift.analysis import dense

site = Path('docs/research')
site.mkdir(parents=True, exist_ok=True)
sets = pd.read_csv('data/hallmark.csv')
records, cases = [], []
for name in ['sciplex3', 'op3']:
    root = Path('runs/full') / (name+'-pca')
    summary = json.loads((root/'summary.json').read_text())
    atlas = pd.read_csv(root/'failure_atlas.csv')
    splits = pd.read_csv(root/'splits.csv')
    metrics = pd.read_csv(root/'pair_metrics.csv')
    arrays = np.load(root/'test_predictions.npz')
    genes = pd.read_csv(root/'panel.csv').gene.to_numpy()
    actual, predicted = arrays['actual'], arrays['Low-rank ensemble']
    assert np.array_equal(arrays['labels'], atlas[['context','perturbation']].to_numpy())
    strength = np.sqrt(np.mean(actual**2, axis=1))
    for i, row in atlas.iterrows():
        top = np.argsort(-np.abs(predicted[i]), kind='stable')[:12]
        sources = splits[(splits.partition=='train') & (splits.perturbation==row.perturbation)]
        scores = metrics[(metrics.context==row.context)&(metrics.perturbation==row.perturbation)]
        records.append(dict(dataset=name, context=row.context, drug=row.perturbation,
            risk=float(row.risk), cutoff=summary['flag_cutoff'], flagged=bool(row.flagged),
            cells=int(row.cells), rmse=float(row.rmse), large_error=bool(row.large_error),
            source_contexts=sources.context.tolist(), genes=genes[top].tolist(),
            predicted=predicted[i,top].tolist(), observed=actual[i,top].tolist(),
            benchmark=dict(zip(scores.model, scores.rmse))))
    # Select examples within OP3 using a deterministic post-hoc rule, including nontrivial effects.
    if name != 'op3':
        continue
    candidates = np.flatnonzero(strength >= np.median(strength))
    relative = atlas.rmse.to_numpy()/np.maximum(strength,1e-12)
    chosen = [('lower-error', candidates[np.argmin(relative[candidates])]),
              ('failure', candidates[np.argmax(relative[candidates])])]
    args=summary['parameters']
    dataset=load_h5ad(args['input'],args['context'],args['treatment'],args['control'],args['scale'],
                       args['dose_column'],args['dose'],args['layer'],args['batch_column'])
    matrix, contexts, treatments, control, input_genes, batch = dataset
    lookup={g:i for i,g in enumerate(input_genes)}
    for label,i in chosen:
        row=atlas.iloc[i]
        top=np.argsort(-np.abs(actual[i]),kind='stable')[:10]
        gene_rows=pd.DataFrame({'gene':genes[top],'observed':actual[i,top],'predicted':predicted[i,top]})
        gene_rows.to_csv(site/f'{label}-genes.csv',index=False)
        pathways=[]
        for group,members in sets.groupby('gene_set'):
            mask=np.isin(genes,members.gene)
            if mask.sum()>=10:
                pathways.append(dict(gene_set=group,overlap=int(mask.sum()),
                    observed_mean=float(actual[i,mask].mean()),predicted_mean=float(predicted[i,mask].mean()),
                    response_rms=float(np.sqrt(np.mean(actual[i,mask]**2))),
                    rmse=float(np.sqrt(np.mean((actual[i,mask]-predicted[i,mask])**2)))))
        pathways=pd.DataFrame(pathways).sort_values('response_rms',ascending=False)
        pathways.to_csv(site/f'{label}-gene-sets.csv',index=False)
        cells=(contexts==row.context)&(treatments==row.perturbation)&~control
        raw_indices=[lookup[g] for g in genes[top]]
        spread=[]
        for stratum in np.unique(batch[cells]):
            matched=(contexts==row.context)&(batch==stratum)
            for condition, mask in [('vehicle',matched&control),('treated',matched&cells)]:
                values=dense(matrix[mask][:,raw_indices])
                q=np.quantile(values,[.25,.5,.75],axis=0)
                for j,gene in enumerate(genes[top]):
                    spread.append(dict(batch=stratum,condition=condition,gene=gene,cells=int(mask.sum()),
                                       q25=q[0,j],median=q[1,j],q75=q[2,j]))
        spread=pd.DataFrame(spread)
        spread.to_csv(site/f'{label}-cell-distributions.csv',index=False)
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        pos=np.arange(len(top))
        axes[0].barh(pos-.18,actual[i,top],.36,label='Observed',color='#185c4c')
        axes[0].barh(pos+.18,predicted[i,top],.36,label='Predicted',color='#bf692d')
        axes[0].set_yticks(pos,genes[top]);axes[0].invert_yaxis();axes[0].axvline(0,color='gray',lw=.5)
        axes[0].set_xlabel('Change from matched vehicle (log-normalized expression)');axes[0].legend()
        first=spread[spread.gene==genes[top[0]]]
        for k,(_,r) in enumerate(first.iterrows()):
            axes[1].errorbar(r['median'],k,xerr=[[r['median']-r.q25],[r.q75-r['median']]],fmt='o',color='#185c4c' if r.condition=='vehicle' else '#bf692d')
        axes[1].set_yticks(np.arange(len(first)),[r.batch+' / '+r.condition for _,r in first.iterrows()],fontsize=8)
        axes[1].set_title(str(genes[top[0]])+' cell variation');axes[1].set_xlabel('Median and interquartile range; not confidence intervals')
        fig.suptitle(row.context+' / '+row.perturbation,fontsize=12,wrap=True)
        fig.savefig(site/f'{label}.png',dpi=150);plt.close(fig)
        case=dict(label=label,context=row.context,drug=row.perturbation,rmse=float(row.rmse),
                  control_rmse=float(strength[i]),relative_rmse=float(relative[i]),risk=float(row.risk),
                  flagged=bool(row.flagged),large_error=bool(row.large_error),cells=int(row.cells),
                  pathways=pathways.head(5).to_dict('records'))
        cases.append(case)
(site/'walkthrough.json').write_text(json.dumps(records,allow_nan=False))
(site/'cases.json').write_text(json.dumps(cases,indent=2,allow_nan=False))
print(json.dumps(cases,indent=2))
