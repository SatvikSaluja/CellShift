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
models=['Mean','Identity','Annotated','Kernel']
assert len(d)==164
for table,key,levels in [(s,'model',models),(c,'target',[.8,.9,.95])]:
    expected=pd.MultiIndex.from_product([range(41,51),MODES,levels])
    actual=table.set_index(['seed','mode',key]).index
    assert actual.is_unique and actual.sort_values().equals(expected.sort_values())
assert s.groupby(['seed','mode'])[['train','cal','test']].nunique().eq(1).all().all()
assert s.loc[s.model=='Kernel','setting'].isin([1,2,3]).all()
assert s.groupby('seed').test.nunique().max()==1
assert not s.duplicated(['seed','model','mode']).any()
def summary(rows):
    return rows.groupby(['mode','model']).rmse.mean().unstack().loc[MODES,models]
mean=summary(s)
def gain(rows):
    m=summary(rows)
    return 1-m.Kernel/m.Annotated
original,repeat=gain(s[s.seed<=45]),gain(s[s.seed>45])
delta=gain(s)
headline=f"Relative to annotated ridge, kernel regression reduced RMSE by {delta['Pair']:.1%} for unseen pairs of familiar lines and drugs but raised it by {-delta['Both new']:.1%} when both were new."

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
within=s[s.model=='Kernel'].groupby('mode')[['rho','within']].mean().loc[MODES]
within.columns=['Pooled rank correlation','Within-drug rank correlation']
print(mean,cover,width,within,sep='\n')
interval_text=f"At 90% nominal coverage, mean width rose from {width['Pair']:.3f} for pairs to {width['Both new']:.3f} when both identities were new. Observed coverage was {cover.loc['Pair',.9]:.1%} and {cover.loc['Both new',.9]:.1%}, respectively."
ranking=f"Within-drug rank correlation fell from {within.iloc[0,1]:.3f} for missing pairs to {within.iloc[3,1]:.3f} when both identities were new."

pages=[
('Predicting measured drug sensitivity',mean,'Mean RMSE across ten splits · lower is better',
headline+f" For familiar identities RMSE fell from {mean.loc['Pair','Annotated']:.4f} to {mean.loc['Pair','Kernel']:.4f}. The reduction was {original['Pair']:.1%} on seeds 41–45 and {repeat['Pair']:.1%} on additional seeds 46–50. Splits overlap.",
'We modeled 1 − fitted viability AUC in GDSC2. Of 242,036 curves, 203,728 had a standard InChIKey. We grouped by the first 14 characters to keep the same molecular connectivity together and averaged repeated line–group measurements. This can merge stereoisomers. The analysis covers 969 cell lines and 232 groups.',
'Kernel regression shares information across lines of the same cancer type and drugs with common pathways or target annotations. Each training set contained a separate split of the same design to select one of three regularization and similarity settings by squared error.'),
('What changes with a new compound?',within,'Kernel · average rank correlations',
'For seeds 41–50 we shuffled lines and compounds separately. The intersection of the first fifths formed the calibration set and the next fifths formed the test set. Pair training excludes both rectangles. New-line and new-drug training exclude the corresponding rows or columns. Both-new training excludes both axes.',
'Identity ridge uses one-hot line and drug IDs. Annotated ridge adds cancer type, pathway and their interaction. Both use penalty 10 and ignore unseen categories. Kernel ridge also models interactions between line and drug similarities. All models predict on the same test pairs.',
'Within each drug we ranked predicted and observed responses and centered both ranks. Their pooled correlation emphasizes larger groups. Test sets overlap across seeds. Harder designs also have fewer training rows, so differences combine novelty with reduced training support.'),
('Coverage comes at a cost',cover,'Observed coverage · legend shows nominal target',
'For each design we applied split conformal intervals to the kernel model. For nominal coverage p, the radius is the absolute calibration residual at one-based rank ceil((n + 1)p). We clipped each symmetric interval to the feasible response range.',
interval_text+' Wide intervals can cover outcomes even when predictions rank responses poorly.',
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
fig.text(.055,.785,headline,size=13,color=ink)
for i in range(3):
    x=.055+.306*i
    chart(fig.add_axes([x+.025,.455,.247,.235]),pages[i])
    fig.text(x,.32,['01   /   Matched test pairs','02   /   Ranking cell lines','03   /   Uncertainty'][i],size=16,color=ink,weight='bold')
    fig.text(x,.275,fill(['The kernel combines line and drug identities with cancer type, pathway and shared targets. Model settings were chosen inside each training split.',ranking,interval_text][i],49),va='top',size=12,linespacing=1.5,color=ink)
fig.text(.055,.067,'Genome Research Limited  /  GDSC2     •     969 lines     •     232 chemical groups     •     satviksaluja.github.io/CellShift/evidence/',color=ink,size=14)
fig.savefig(OUT/'poster.pdf',metadata={'CreationDate':None})
plt.close(fig)
cards=[]
for mode,blurb in zip(MODES,[
    'Both identities occur in training. The model can learn how a drug usually performs across familiar lines.',
    'The cell line is absent from training. Cancer type still offers some context, but within-drug ranking weakens.',
    'Training excludes the entire chemical connectivity group. Pathway and target annotations remain available.',
    'Both identities are unfamiliar. The model relies on shared annotations.']):
    bars=''.join(f'<label>{k}<meter min="0" max=".16" value="{val}"></meter><b>{val:.4f}</b></label>' for k,val in mean.loc[mode].items())
    cards.append(f'<article><h2>{mode}</h2><p>{blurb}</p>{bars}<p>RMSE reduction versus annotated ridge on seeds 41–45 and 46–50 respectively &nbsp;<b>{original[mode]:.1%} and {repeat[mode]:.1%}</b></p><p>Kernel · within-drug rank correlation <b>{within.loc[mode].iloc[1]:.3f}</b><br>90% interval coverage <b>{cover.loc[mode,.9]:.1%}</b> · mean width <b>{width.loc[mode]:.3f}</b></p></article>')
transfer=pd.read_csv(OUT/'transfer.csv')
pathways=pd.read_csv(OUT/'pathways.csv')
for table in [transfer,pathways]:
    assert ((table.rmse**2-table.between_mse-table.within_mse).abs()<1e-10).all()
    assert table[['rmse','mae']].notna().all().all()
scores=transfer.pivot(index=['screen','mode','seed'],columns='model',values='rmse')
assert scores.shape==(22,4) and scores.notna().all().all()
summary_scores=scores.groupby(['screen','mode']).mean().loc[
    [(screen,mode) for screen in ['GDSC2','GDSC1'] for mode in MODES[2:]],
    ['Mean','Annotated','Kernel','Shrunk']]
summary_scores.index.names=['Screen','Held out']
summary_scores.columns.name=None
annotated=pathways.query("mode=='New drug' and model=='Shrunk' and drugs>=5").copy()
annotated['Drug mean share']=(annotated.between_mse/annotated.rmse**2).map('{:.1%}'.format)
by_path=annotated.set_index('pathway')[['drugs','rmse','Drug mean share']]
by_path.columns=['Groups','RMSE','Drug mean share']
by_path.index.name='Screen annotation'
def scroll(frame):
    return '<div class="scroll">'+frame.to_html(border=0,float_format=lambda x:f'{x:.4f}')+'</div>'
followup="""
<section id="transfer">
<h2>Exploratory cross-screen comparison</h2>
<p>For unseen drugs, we reduced the weight the kernel gives to shared cancer types and targets and adjusted regularization. The table shows RMSE for predicting 1 − viability AUC. Lower is better. This revision (Shrunk) lowered RMSE against the original kernel on eight of ten GDSC2 splits in each setting. These are repeat analyses of known splits. On new drugs, mean absolute error rose slightly from 0.0910 to 0.0916.</p>
"""+scroll(summary_scores)+"""
<p>We then fit on GDSC2 alone and tested on 181 unseen chemical groups in <a href="https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/">GDSC1</a>. For 145,670 pairs on 961 shared lines, the revised model beat both the original kernel and annotated ridge. For 955 pairs involving nine unseen lines, annotated ridge remained best. The screens share a research program and many lines. This second comparison is exploratory.</p>
<details><summary>Why does the model struggle when both identities are new?</summary>
<p>Without a known line or drug, the kernel relies on cancer type, pathway and target overlap. In GDSC2, errors in each drug’s average response accounted for 54.5% of the original kernel’s squared error on average. After revision the share was 50.5%. For GDSC1 it was 63.8% after revision. The rest reflects errors in how individual lines deviate from the drug average.</p>
<p>For each drug we squared its mean residual and weighted by the number of pairs. Subtracting that mean from each residual gives the remaining component. This diagnostic uses observed test outcomes only after prediction. With few lines per drug, the mean can also reflect sampling noise.</p></details>
<details><summary>Which biological annotations showed the largest errors?</summary>
<p>On shared GDSC1 lines, the revised model had the highest RMSE for compounds annotated with histone acetylation among groups with at least five compounds. About 77% of squared error in this group came from drug means. For mitosis, most error came from differences between lines. A pathway label alone cannot establish that two drugs have similar effects. These are descriptive comparisons, and compound selection or differences between screens may contribute.</p>
"""+scroll(by_path)+"""
<p>Groups with at least five distinct chemical connectivity groups are shown. The full table includes smaller groups and all models. <a href="pathways.csv">Download pathway results</a></p></details>
<p><a href="transfer.csv">Download all transfer comparisons</a> · <a href="https://github.com/SatvikSaluja/CellShift/blob/main/RESEARCH.md">Read the protocol</a></p>
</section>"""

section=''.join(f'<details><summary>{item[0]}</summary>'+''.join(f'<p>{para}</p>' for para in item[3:])+f'<div class="scroll">{item[1].round(4).to_html(border=0)}</div></details>' for item in pages)
(OUT/'index.html').write_text("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CellShift · Drug sensitivity under shift</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1050px;padding:4vw;color:#163a33;background:#f6f5ed;font:17px/1.55 system-ui}nav,.switch{display:flex;flex-wrap:wrap;gap:12px}nav{justify-content:space-between;border-bottom:1px solid #b8c7bd;padding-bottom:20px}a{color:#16604e;text-underline-offset:4px}h1,h2{font:normal clamp(40px,6vw,76px)/1.06 Georgia;letter-spacing:-.035em;margin:.4em 0}h2{font-size:34px}p{max-width:75ch}main{background:white;border:1px solid #c4d3c8;padding:clamp(14px,3vw,36px);border-radius:15px;margin:28px 0}button{font:inherit;cursor:pointer;padding:8px 14px;border-radius:28px;border:1px solid #24644d;color:inherit;background:white}button[aria-pressed=true]{background:#165d4c;color:white}label{display:grid;grid-template-columns:6em 1fr 4em;gap:10px;align-items:center;margin:12px 0}meter{width:100%;height:26px}meter::-webkit-meter-optimum-value{background:#236c59}label:last-of-type meter::-webkit-meter-optimum-value{background:#c45c2e}details{border-top:1px solid #b8c7bd;padding:16px 0}summary{cursor:pointer;font-weight:650}.scroll{overflow:auto}table{background:white;font-variant-numeric:tabular-nums;width:100%}td,th{text-align:left;white-space:nowrap;padding:8px}small{color:#496258}</style>
<nav><strong><a href="../">CellShift</a> / Satvik Saluja</strong><a href="CellShift.pdf">Eight-page report</a><a href="poster.pdf">Poster</a><a href="../study/">Single-cell results</a></nav>
<h1>What happens when the drug is new?</h1>
<p>In an exploratory reanalysis of the same ten GDSC2 splits, RMSE differed from annotated ridge by −2.5% for unfamiliar drugs and −0.4% when both identities were new. On GDSC1, annotated ridge had lower error when both were new.</p>
"""+followup+"""
<h2>How did the original model perform?</h2>
<p>"""+headline+"""</p>
<main><small>ORIGINAL GDSC2 BENCHMARK · 969 CELL LINES · 232 CHEMICAL GROUPS</small>
<p>Switch the information available during training. Each seed keeps the same test pairs. Shorter bars indicate lower prediction error (RMSE) for 1 − viability AUC.</p>
<div class="switch"></div><div id="cards" aria-live="polite">"""+''.join(cards)+"""</div>
<button id="next" hidden>Next comparison →</button>
<p><small>Identity uses line and drug IDs. Annotated adds cancer type, pathway and their interaction. Kernel shares information by cancer type, pathway and target overlap. Values average ten overlapping splits. Coverage and width refer to Kernel. Wider intervals can maintain coverage even when predictions worsen.</small></p></main>
<h2>How much can expression tell us?</h2><a href="paired/">New experiment · Compare two cell lines on the same drug →</a><p>The direct benchmark uses screening metadata. In a separate analysis of 56 expression predictions matched to GDSC2, the correlation with sensitivity was 0.58. After centering by compound on 43 eligible pairs it was 0.10. The evidence for distinguishing cell lines exposed to the same drug remains weak.</p>
<a href="../research/validation/">Explore the cross-assay analysis</a> · <a href="../research/reliability/">Check missed failures</a>
<h2>Evidence and methods</h2>"""+section+"""
<h2>Download the results</h2><a href="sensitivity.csv">Sensitivity</a> · <a href="intervals.csv">Coverage and width</a> · <a href="detection.csv">Detection by population</a> · <a href="https://github.com/SatvikSaluja/CellShift">Reproduction code</a>
<p>Data credit · Genome Research Limited, <a href="https://cellmodelpassports.sanger.ac.uk/downloads">GDSC1 and GDSC2</a>. See <a href="https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/">assay documentation</a> and <a href="https://depmap.sanger.ac.uk/documentation/data-usage-policy/">data terms</a>.</p>
<script>
const cards=[...document.querySelectorAll('article')],next=document.querySelector('#next');let current=0;
const tabs=cards.map((c,i)=>{const b=document.createElement('button');b.textContent=c.querySelector('h2').textContent;b.onclick=()=>show(i);document.querySelector('.switch').append(b);return b});
function show(i){current=i;cards.forEach((c,j)=>{c.hidden=i!==j;tabs[j].setAttribute('aria-pressed',String(i===j))});next.textContent=i===3?'Restart tour':'Next comparison →'}
next.hidden=false;next.onclick=()=>show((current+1)%4);show(0)
</script></html>""")
