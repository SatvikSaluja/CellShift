"""Build paper, poster and interactive comparison from checked-in aggregate results."""
from pathlib import Path
from textwrap import fill
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from cellshift.sensitivity import OUT, MODES

r=Path('docs/research')
v=r/'validation'
s=pd.read_csv(OUT/'sensitivity.csv')
c=pd.read_csv(OUT/'intervals.csv')
d=pd.read_csv(OUT/'detection.csv')
assert len(s)==60 and len(c)==60 and len(d)==164
assert s.groupby('seed').test.nunique().max()==1
assert not s.duplicated(['seed','model','mode']).any()
mean=s.groupby(['mode','model']).rmse.mean().unstack().loc[MODES,['Mean','Identity','Annotated']]
cover=c.groupby(['mode','target']).coverage.mean().unstack().loc[MODES]
width=c[c.target==.9].groupby('mode').width.mean().loc[MODES]
g=d.groupby('context')[['vehicle','transfer','shrunk']].mean()*100
g.columns=['Vehicle','Transfer','Shrunk']
seed=pd.read_csv(v/'seed-comparison.csv').pivot(index='seed',columns='dataset',values='delta')
seed.index=range(1,6)
donor=pd.read_csv(r/'donor-summary.csv').set_index('donor')[['precision','recall','risk_rho']]
endpoint=pd.read_csv(v/'endpoint-associations.csv')
end=endpoint[(endpoint.endpoint=='sensitivity_auc') & endpoint.subset.isin(['All matched pairs','Within-compound centered'])].pivot(index='predictor',columns='subset',values='spearman')
end.index=['Ensemble','Observed','Ridge','Shrunk']
t=pd.read_csv(v/'tahoe.csv')
t=t[t.method=='pca'].pivot(index='split',columns='model',values='rmse')[['Control','Ridge','Low-rank ensemble','Shrunken transfer']]
t.columns=['Control','Ridge','Ensemble','Shrunk']
within=s[s.model=='Annotated'].groupby('mode')[['rho','within']].mean().loc[MODES]
within.columns=['Pooled rank correlation','Within-drug rank correlation']
print(mean,cover,width,within,sep='\n')
pages=[
('Predicting measured drug sensitivity',mean,'Mean RMSE across five splits · lower is better',
'Can a prediction model distinguish responses when the compound or cell line is unfamiliar? Across five matched splits, annotated ridge achieved 0.0868 RMSE for unseen pairs and 0.1393 for unseen lines and drugs together. In the latter setting the training mean scored 0.1404.',
'We modeled 1 − fitted viability AUC in GDSC2. Of 242,036 curves, 203,728 had a standard InChIKey. We grouped by the first 14 characters to keep the same molecular connectivity together and averaged repeated line–group measurements. This can merge stereoisomers. The analysis covers 969 cell lines and 232 groups.',
'The direct model uses screen annotations. Its performance measures how much information those annotations and known identities provide. The separate transcription analysis on page 4 asks whether predicted gene changes carry sensitivity information.'),
('What changes with a new compound?',within,'Annotated ridge · average rank correlations',
'For each seed from 41 to 45 we shuffled lines and drug groups separately. The first fifth of each set formed a calibration rectangle at their intersection. The next fifth formed the test rectangle. All four designs evaluated exactly the same test rows. Pair training excludes both rectangles. New-line and new-drug training exclude the corresponding axes. Both-new training excludes both axes.',
'Identity ridge uses one-hot line and compound IDs. Annotated ridge adds cancer type, drug pathway and their interaction. Both use penalty 10, fit categories on training rows and clip scores to [0, 1]. Unseen categories contribute zero. The mean predictor uses only training outcomes.',
'Within each drug we ranked predicted and observed responses and centered both ranks. Their pooled correlation emphasizes larger groups. Test sets overlap across seeds. Harder designs also have fewer training rows, so differences combine novelty with reduced training support.'),
('Coverage comes at a cost',cover,'Observed coverage · legend shows nominal target',
'For each design we applied split conformal intervals to the annotated model. For nominal coverage p, the radius is the absolute calibration residual at one-based rank ceil((n + 1)p). We clipped each symmetric interval to the feasible response range.',
'At 90% nominal coverage, mean interval width grew from 0.217 for pairs to 0.335 when both identities were new. Empirical coverage averaged about 91% in both settings. A wide range can cover the outcome while providing little resolution for ranking responses.',
'Lines and drugs repeat within rectangles. Exchangeability of individual residuals is uncertain. These are measured coverage rates, with no guarantee for a specific drug, cell line or future screen. Per-seed files allow inspection of variation around the means.'),
('Does expression predict sensitivity?',end,'Spearman correlation with 1 − GDSC2 AUC',
'We averaged sci-Plex3 gene-change predictions across PCA runs only when the pair was held out. The root mean square of each averaged vector measures predicted response magnitude. Of 339 distinct test pairs, 56 matched usable curves across 32 compounds. Matching normalized formatting and excluded ambiguous identifiers.',
'The low-rank ensemble gave a pooled correlation of 0.581. Subtracting each compound mean from both variables gave 0.100 on 43 pairs spanning 19 compounds. Whole-compound bootstrap intervals were [0.297, 0.777] and [−0.213, 0.445]. Observed expression serves as a diagnostic.',
'The assays differ. sci-Plex3 measures 24-hour responses at a fixed concentration here. GDSC2 measures viability across dose ranges at 72 hours. Compound-level variation may explain much of the pooled association. Within-compound sensitivity remains unresolved.'),
('Do representation rankings persist?',seed,'Autoencoder minus PCA RMSE · negative favors autoencoder',
'The expression benchmark predicts the mean treated response minus matched vehicle expression. A training-only decomposition estimates gene programs. A perturbation embedding interacts with baseline cellular state to predict changes along those programs. Calibration pairs fit an error score using disagreement, baseline distance and transfer magnitude.',
'Each seed from 20261211 through 20261215 uses a shared split and panel across PCA, random projection, an autoencoder and a constant state. The original split showed opposite autoencoder effects on the two datasets. Across five splits the autoencoder beat PCA three times on each.',
'The constant state led the four OP3 ensembles on every split. State features can introduce extra variance. This design cannot isolate that explanation because each seed changes both the split and the model fit. Separate expression scales also limit cross-dataset comparisons.'),
('Variation within cell populations',g,'Detection shift MAE · percentage points',
'For each gene, we estimated the fraction of cells with positive expression and subtracted the vehicle fraction, matching batches and weighting by treated group size. The target is the change in detection frequency. This complements the average expression benchmark.',
'Transfer averages the same drug’s changes across training contexts. Shrinkage selects a multiplier from 0 to 1 in steps of 0.05 on tuning pairs. Vehicle predicts no change. We averaged absolute errors across 1,000 genes and then equally across held-out pairs on the original split.',
'The selected multiplier was 0.50 for OP3 and 0.15 for sci-Plex3. Myeloid cells showed little gain relative to vehicle. Detection depends on sequencing depth and preprocessing. This analysis cannot distinguish technical zeros from biological absence or reconstruct individual cell trajectories.'),
('When do warning flags fail?',donor,'OP3 held-out donors · precision, recall and Spearman correlation',
'Each donor fold uses only source controls to select genes and fit PCA. Vehicle cells from the held-out donor provide baseline state. Calibration sets define separate upper-quartile cutoffs for predicted and measured error. Precision counts true large errors among flagged predictions. Recall counts flagged cases among all large errors.',
'In the original OP3 pair test the score flagged 20 of 23 large errors. Under donor shift recall ranged from 35% to 55% across 1,598 evaluated pairs. Shrinkage baselines achieved the lowest RMSE in all three folds.',
'Donor and plate effects are confounded. With three donors, the folds provide limited evidence on generalization to other individuals. The drug sensitivity intervals on page 3 target a different outcome and use a separate calibration procedure.'),
('Independent screen and limitations',t,'Tahoe · PCA workflow RMSE on held-out responses',
'The first 16 Tahoe-100M shards contained three of six candidate lines. We included 43,355 cells from A549, HT-29 and PANC-1 on plate 4. After full-library normalization, control variance selected 1,000 genes. We evaluated 48 combinations and separately held out all 94 eligible A549 responses.',
'Ridge led the A549 comparison. The analysis tests a refitted workflow on a different screen. Shared wells and a single plate limit independence. Future validation should hold out replicate wells and evaluate expression and viability at aligned exposures.',
'Sources and data credit. Genome Research Limited, GDSC2 release 27Oct23. Srivatsan et al., Science 2020, sci-Plex3. Open Problems, OP3 GSE279945. Tahoe Bio, Tahoe-100M. The companion site links the data records, split files, release hashes and source code.')]
ink='#123831'
colors=['#17695b','#cc662f','#5971a5','#996289']
def chart(ax,item):
    _,frame,label,*_=item
    frame.plot.bar(ax=ax,color=colors,rot=0,width=.77)
    ax.set_xlabel('')
    ax.set_title(label,loc='left',fontsize=10,color=ink,pad=12)
    ax.legend(fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.31 if len(frame)>5 else -.16),frameon=False)
    ax.tick_params(labelsize=8)
    ax.spines[['right','top']].set_visible(False)
    ax.axhline(0,color=ink,lw=.7)
    if len(frame)>5: ax.tick_params(axis='x',rotation=25)
with PdfPages(OUT/'CellShift.pdf',metadata={'CreationDate':None,'Title':'CellShift | Transfer and drug sensitivity','Author':'Satvik Saluja'}) as pdf:
    for i,item in enumerate(pages,1):
        fig=plt.figure(figsize=(8.5,11))
        fig.text(.09,.94,f'CELLSHIFT    /    SATVIK SALUJA                                      RESEARCH REPORT     {i} / 8',color=ink,weight='bold')
        fig.text(.09,.86,item[0],fontsize=21,color=ink,weight='bold')
        y=.81
        for para in item[3:]:
            lines=fill(para,86)
            fig.text(.09,y,lines,va='top',fontsize=10.4,linespacing=1.35,color=ink)
            y-=.020*len(lines.splitlines())+.022
        assert y>.384,(i,y)
        chart(fig.add_axes([.13,.155,.77,.205]),item)
        fig.text(.09,.035,'Data, methods and interactive results   /   satviksaluja.github.io/CellShift/evidence/',url='https://satviksaluja.github.io/CellShift/evidence/',size=9,color=ink)
        pdf.savefig(fig)
        plt.close(fig)
fig=plt.figure(figsize=(17,11),facecolor='#f7f6ee')
fig.text(.055,.92,'CELLSHIFT    /    SATVIK SALUJA     •     GDSC2   /   SCI-PLEX3   /   OP3   /   TAHOE',color=ink,weight='bold',size=14)
fig.text(.055,.84,'Drug sensitivity is harder to predict for unseen compounds',size=29,color=ink,weight='bold')
fig.text(.055,.785,'Across five matched splits, losing drug identity raised RMSE from 0.087 to 0.136. Losing both identities brought error close to the training mean.',size=14,color=ink)
for i in range(3):
    x=.055+.306*i
    chart(fig.add_axes([x+.025,.455,.247,.235]),pages[i])
    fig.text(x,.32,['01   /   Matched test pairs','02   /   Ranking cell lines','03   /   Uncertainty'][i],size=16,color=ink,weight='bold')
    fig.text(x,.275,fill(['Annotated ridge adds cancer type and pathway to identity features. It nearly ties the mean baseline when both identities are new.','Pooled scores can mask poor discrimination within a compound. Held-out expression changes correlated only weakly with drug-centered sensitivity.','At 90% nominal coverage, average interval width rose from 0.217 to 0.335. Repeated lines and drugs limit coverage guarantees.'][i],49),va='top',size=12,linespacing=1.5,color=ink)
fig.text(.055,.067,'Genome Research Limited  /  GDSC2     •     969 lines     •     232 chemical groups     •     satviksaluja.github.io/CellShift/evidence/',color=ink,size=14)
fig.savefig(OUT/'poster.pdf',metadata={'CreationDate':None})
plt.close(fig)
cards=[]
for mode,blurb in zip(MODES,[
    'Both identities occur in training. The model can learn how a drug usually performs across familiar lines.',
    'The cell line is absent from training. Cancer type still offers some context, but within-drug ranking weakens.',
    'Training excludes the entire chemical connectivity group. Adding pathway information barely changes error relative to identity ridge.',
    'Both identities are unfamiliar. The annotated model approaches the training mean in error, even as its intervals widen.']):
    bars=''.join(f'<label>{k}<meter min="0" max=".16" value="{val}"></meter><b>{val:.4f}</b></label>' for k,val in mean.loc[mode].items())
    cards.append(f'<article><h2>{mode}</h2><p>{blurb}</p>{bars}<p>Within-drug rank correlation <b>{within.loc[mode].iloc[1]:.3f}</b><br>90% interval coverage <b>{cover.loc[mode,.9]:.1%}</b> · mean width <b>{width.loc[mode]:.3f}</b></p></article>')
section=''.join(f'<details><summary>{item[0]}</summary>'+''.join(f'<p>{para}</p>' for para in item[3:])+f'<div class="scroll">{item[1].round(4).to_html(border=0)}</div></details>' for item in pages)
(OUT/'index.html').write_text("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CellShift · Drug sensitivity under shift</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1050px;padding:4vw;color:#163a33;background:#f6f5ed;font:17px/1.55 system-ui}nav,.switch{display:flex;flex-wrap:wrap;gap:12px}nav{justify-content:space-between;border-bottom:1px solid #b8c7bd;padding-bottom:20px}a{color:#16604e;text-underline-offset:4px}h1,h2{font:normal clamp(40px,6vw,76px)/1.06 Georgia;letter-spacing:-.035em;margin:.4em 0}h2{font-size:34px}p{max-width:75ch}main{background:white;border:1px solid #c4d3c8;padding:clamp(14px,3vw,36px);border-radius:15px;margin:28px 0}button{font:inherit;cursor:pointer;padding:8px 14px;border-radius:28px;border:1px solid #24644d;color:inherit;background:white}button[aria-pressed=true]{background:#165d4c;color:white}label{display:grid;grid-template-columns:6em 1fr 4em;gap:10px;align-items:center;margin:12px 0}meter{width:100%;height:26px}meter::-webkit-meter-optimum-value{background:#236c59}label:last-of-type meter::-webkit-meter-optimum-value{background:#c45c2e}details{border-top:1px solid #b8c7bd;padding:16px 0}summary{cursor:pointer;font-weight:650}.scroll{overflow:auto}table{background:white;font-variant-numeric:tabular-nums;width:100%}td,th{text-align:left;white-space:nowrap;padding:8px}small{color:#496258}</style>
<nav><strong>CellShift / Satvik Saluja</strong><a href="CellShift.pdf">Eight-page report</a><a href="poster.pdf">Poster</a><a href="../research/">Prediction explorer</a></nav>
<h1>What happens when the drug is new?</h1>
<p>On familiar cell lines and drugs, the model cut prediction error by 38% against the training mean. When both were unfamiliar, the improvement fell below 1%.</p>
<main><small>TWO-MINUTE TOUR · 969 CELL LINES · 232 CHEMICAL GROUPS</small>
<p>Switch the information available during training. Each seed keeps the same test pairs. Shorter bars indicate lower prediction error (RMSE) for 1 − viability AUC.</p>
<div class="switch"></div><div id="cards" aria-live="polite">"""+''.join(cards)+"""</div>
<button id="next" hidden>Next comparison →</button>
<p><small>Identity uses line and drug IDs. Annotated adds cancer type, pathway and their interaction. Values average five splits. Wider intervals can maintain coverage even when predictions worsen.</small></p></main>
<h2>How much can expression tell us?</h2><a href="paired/">New experiment · Compare two cell lines on the same drug →</a><p>The direct benchmark uses screening metadata. In a separate analysis of 56 expression predictions matched to GDSC2, the correlation with sensitivity was 0.58. After centering by compound on 43 eligible pairs it was 0.10. The evidence for distinguishing cell lines exposed to the same drug remains weak.</p>
<a href="../research/validation/">Explore the cross-assay analysis</a> · <a href="../research/reliability/">Check missed failures</a>
<h2>Evidence and methods</h2>"""+section+"""
<h2>Download the results</h2><a href="sensitivity.csv">Sensitivity</a> · <a href="intervals.csv">Coverage and width</a> · <a href="detection.csv">Detection by population</a> · <a href="https://github.com/SatvikSaluja/CellShift">Reproduction code</a>
<p>Data credit · Genome Research Limited, <a href="https://cellmodelpassports.sanger.ac.uk/downloads">GDSC2</a>. See <a href="https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/">assay documentation</a> and <a href="https://depmap.sanger.ac.uk/documentation/data-usage-policy/">data terms</a>.</p>
<script>
const cards=[...document.querySelectorAll('article')],next=document.querySelector('#next');let current=0;
const tabs=cards.map((c,i)=>{const b=document.createElement('button');b.textContent=c.querySelector('h2').textContent;b.onclick=()=>show(i);document.querySelector('.switch').append(b);return b});
function show(i){current=i;cards.forEach((c,j)=>{c.hidden=i!==j;tabs[j].setAttribute('aria-pressed',String(i===j))});next.textContent=i===3?'Restart tour':'Next comparison →'}
next.hidden=false;next.onclick=()=>show((current+1)%4);show(0)
</script></html>""")
