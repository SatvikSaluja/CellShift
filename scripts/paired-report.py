"""Render a self-contained comparison. Only aggregate measurements leave the workspace."""
from pathlib import Path
import pandas as pd
import numpy as np

root=Path('docs/evidence/paired')
scores=pd.read_csv(root/'scores.csv')
seeds=pd.read_csv(root/'seeds.csv')
splits=pd.read_csv(root/'splits.csv')
models={'Line average','Source profile','Magnitude','Predicted profile','Measured profile'}
lines={'A549','K562','MCF7'}
expected_seeds=set(range(20261211,20261216))
assert set(seeds.seed)==set(splits.seed)==expected_seeds
assert len(scores)==20 and len(seeds)==25
assert not scores.duplicated(['comparison','model']).any()
assert not seeds.duplicated(['seed','model']).any()
assert all(set(group.model)==models for _,group in scores.groupby('comparison'))
assert all(set(group.model)==models for _,group in seeds.groupby('seed'))
assert not splits.duplicated(['seed','source','context','compound']).any()
assert all(set(group.source)==lines for _,group in splits.groupby('seed'))
matched=set(splits.loc[splits.split=='test','compound'])
assert len(matched)==31
for (_,line),f in splits.groupby(['seed','source']):
    hidden=f[f.split=='test']
    assert set(hidden.compound)==matched
    assert set(hidden.context)==lines-{line}
    assert len(hidden)==62 and not hidden.context.eq(line).any()
    assert hidden.groupby('compound').context.nunique().eq(2).all()
    source=f[(f.split=='train') & f.context.eq(line)]
    assert set(hidden.compound)<=set(source.compound)
overall=scores[scores.comparison=='All'].set_index('model')
for col in ['mae','direction']:
    np.testing.assert_allclose(overall[col],seeds.groupby('model')[col].mean().reindex(overall.index))
baseline=overall.loc['Line average','mae']
def improvement(name):
    return f"{(1-overall.loc[name,'mae']/baseline):.1%}"
source_gain=improvement('Source profile')
pred_gain=improvement('Predicted profile')
diagnostic_gain=improvement('Measured profile')
assert overall.direction.idxmax()=='Line average'
assert overall.loc['Predicted profile','lower']<=0<=overall.loc['Predicted profile','upper']
assert overall.loc[['Source profile','Predicted profile','Measured profile'],'mae'].max()<baseline
options=[]
views=[]
for pair,frame in scores.groupby('comparison',sort=False):
    title='All three comparisons' if pair=='All' else pair
    options.append(f'<option>{title}</option>')
    base=frame[frame.model=='Line average'].iloc[0]
    rows=[]
    for name in ['Line average','Source profile','Magnitude','Predicted profile','Measured profile']:
        row=frame[frame.model==name].iloc[0]
        color='#216554' if row.upper<0 else '#646d7f'
        low,mid,high=[50+val*1450 for val in (row.lower,row.change,row.upper)]
        rows.append(f'''<tr><th>{name}</th><td>{row.mae:.4f}</td><td>{row.direction:.1%}</td>
<td><div class="axis"><span style="left:{low}%;width:{high-low}%;background:{color}"></span><i style="left:{mid}%;background:{color}"></i></div></td>
<td>{row.change:+.4f} [{row.lower:+.4f}, {row.upper:+.4f}]</td></tr>''')
    views.append(f'''<section><h2>{title}</h2><div class="scroll"><table><thead><tr><th>Input</th><th>MAE</th><th>Direction</th>
<th>Lower error ← 0 → Higher</th><th>Change [95% interval]</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>''')
(root/'index.html').write_text("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CellShift · Same drug, two cell lines</title>
<style>
body{background:#f8f7ef;color:#173931;font:17px/1.6 system-ui;margin:auto;max-width:1100px;padding:4vw}a{color:#17614e}
h1,h2{font:normal 34px/1.08 Georgia}h1{font-size:clamp(42px,6vw,72px);max-width:850px;margin:.55em 0}
p{max-width:78ch}select{font:inherit;padding:9px;max-width:100%}section{margin:22px 0;padding:2vw;background:white;border:1px solid #d1ddd5;border-radius:12px}
.scroll{overflow:auto}table{width:100%;font-size:15px;font-variant-numeric:tabular-nums;border-collapse:collapse}td,th{text-align:left;padding:12px 8px;border-bottom:1px solid #eee;white-space:nowrap}
.axis{position:relative;min-width:190px;height:28px;background:linear-gradient(to right,transparent 49.6%,#a9b5ac 49.6% 50.4%,transparent 50.4%)}span,i{position:absolute;top:13px;height:3px}i{width:10px;height:10px;top:9px;border-radius:50%;transform:translateX(-50%)}
small{color:#486259}aside{padding:18px;border-left:4px solid #20624c;background:#e6eee5;margin:24px 0}</style>
<a href="../">← CellShift / Sensitivity study</a>
<h1>Same drug, two cell lines. Which responds more?</h1>
<p>For 31 drugs, we measured how well each approach predicted the sensitivity gap between two cell lines when only a third line’s expression response was available. Each of three lines took a turn as the source.</p>
<aside><b>The source profile reduced average absolute error by """+source_gain+""".</b> The predicted profiles reduced it by """+pred_gain+""", with an interval spanning zero. The simple line average still called the direction most often overall, at """+format(overall.loc['Line average','direction'],'.1%')+""".</aside>
<label hidden>Compare cell lines <select>"""+''.join(options)+"""</select></label>"""+''.join(views)+"""
<small>MAE measures absolute error in the difference in 1 − AUC. Direction is the share of correct signs. Each dot marks the change in MAE relative to the line average. Intervals to the left of zero favor the alternative.</small>
<h2>What each model knew</h2>
<p>The line average predicts the typical difference for that pair using the other 30 drugs. Source profile adds the measured 1,000-gene change in the third line. Magnitude uses the difference in predicted root mean square change. Predicted profile uses the full difference between the two predicted gene vectors.</p>
<p>Measured profile uses both target expression measurements. It provides a retrospective comparison only. Its """+diagnostic_gain+""" reduction in error suggests that useful variation may be lost during transfer. It does not identify the cause.</p>
<h2>Two separate holdouts</h2>
<p>For each source rotation, we withheld both target expression responses for all 31 compounds together. The PCA ensemble learned from the source responses and other compounds, with tuning restricted to other compounds. Controls from each line were available. We repeated the analysis over five training seeds.</p>
<p>For each pair of lines we then left one drug out of the GDSC2 regression at a time. We centered features on the remaining drugs, scaled their average squared norm to one and used linear ridge with penalty 10 and an intercept. The held-out drug was familiar to the expression model through its source line. Its sensitivity measurements were hidden from the regression.</p>
<p>We averaged errors across seeds before resampling whole compounds 5,000 times. The 93 comparisons share 31 drugs and three lines. Percentile intervals describe variation in these fitted comparisons and omit refitting uncertainty. This exploratory follow-up uses the same screens as the earlier analysis. It cannot establish generalization to another screen or patient.</p>
<p>Eligibility required unambiguous name matches, complete curves and all three expression contexts. The <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC7289078/">sci-Plex3</a> transcription assay and <a href="https://depmap.sanger.ac.uk/documentation/datasets/drug-sensitivity/">GDSC2</a> viability assay differ in dose and duration. GDSC2 credit goes to Genome Research Limited.</p>
<a href="scores.csv">Comparison scores</a> · <a href="seeds.csv">Seed results</a> · <a href="splits.csv">Expression splits</a> · <a href="../../research/validation/">Earlier matched analysis</a>
<script>const s=document.querySelector('select');s.parentElement.hidden=false;s.onchange=()=>document.querySelectorAll('section').forEach((v,i)=>v.hidden=i!==s.selectedIndex);s.onchange()</script></html>""")
