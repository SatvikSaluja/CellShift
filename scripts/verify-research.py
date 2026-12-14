"""Verify published research artifacts without raw data, network access or retraining."""
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SITE=ROOT/'docs/research'
KEYS=['context','perturbation']


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=[]
        self.ids=set()
    def handle_starttag(self, tag, attrs):
        for key,value in attrs:
            if key in ('src','href') and value:
                self.links.append(value)
            if key=='id':
                self.ids.add(value)


def check_links():
    count=0
    for file in [*(ROOT/'docs').glob('*.html'), *SITE.rglob('*.html'), *(ROOT/'docs/evidence').rglob('*.html')]:
        page=Links();page.feed(file.read_text())
        for link in page.links:
            url=urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target=(file.parent/unquote(url.path)).resolve() if url.path else file
            if target.is_dir():
                target=target/'index.html'
            require(target.exists(),f'Broken link in {file.relative_to(ROOT)}: {link}')
            if url.fragment and target.suffix=='.html':
                destination=Links();destination.feed(target.read_text())
                require(unquote(url.fragment) in destination.ids,f'Missing anchor: {file} -> {link}')
            count+=1
    return count


def check_run(folder):
    summary=json.loads((folder/'summary.json').read_text())
    split=pd.read_csv(folder/'splits.csv')
    atlas=pd.read_csv(folder/'failure_atlas.csv')
    metrics=pd.read_csv(folder/'pair_metrics.csv')
    require(not split.duplicated(KEYS).any(),f'Duplicate split pairs: {folder}')
    test=split[split.partition=='test'].set_index(KEYS)
    require(set(test.index)==set(atlas.set_index(KEYS).index),f'Test set mismatch: {folder}')
    require(len(atlas)==summary['counts']['test'],f'Test count mismatch: {folder}')
    require(set(test.index.get_level_values('perturbation'))<=set(split[split.partition=='train'].perturbation),f'Missing transfer support: {folder}')
    prefix=summary['parameters'].get('holdout_prefix')
    if prefix:
        require(test.index.get_level_values('context').str.startswith(prefix).all(),f'Incorrect donor test set: {folder}')
        require(not split[split.partition.isin(['train','tune','calibration'])].context.str.startswith(prefix).any(),f'Donor leakage: {folder}')
    require(np.array_equal(atlas.flagged,atlas.risk>summary['flag_cutoff']),f'Flag threshold mismatch: {folder}')
    require(np.array_equal(atlas.large_error,atlas.rmse>summary['large_error_cutoff']),f'Large-error threshold mismatch: {folder}')
    require(int(atlas.flagged.sum())==summary['flagged'],f'Flag count mismatch: {folder}')
    require(not metrics.duplicated(KEYS+['model']).any(),f'Duplicate metrics: {folder}')
    pivot=metrics.pivot(index=KEYS,columns='model',values='rmse')
    require(not pivot.isna().any().any() and set(pivot.index)==set(test.index),f'Model pair coverage mismatch: {folder}')
    np.testing.assert_allclose(pivot['Low-rank ensemble'].reindex(atlas.set_index(KEYS).index),atlas.rmse,rtol=1e-10)
    reported=pd.read_csv(folder/'benchmark.csv').set_index('model').sort_index()
    calculated=metrics.groupby('model')[['rmse','mae','top50_mae','top50_direction']].mean().sort_index()
    require(set(reported.index)==set(calculated.index),f'Benchmark model mismatch: {folder}')
    np.testing.assert_allclose(reported[calculated.columns],calculated,rtol=1e-10,atol=1e-12)
    return atlas


def main():
    sources={name:ROOT/f'docs/study/{name}-pca/site' for name in ['op3','sciplex3']}
    sources.update({f'donor-{i}':SITE/f'donor-{i}' for i in range(1,4)})
    atlases={name:check_run(path) for name,path in sources.items()}
    rows=json.loads((SITE/'walkthrough.json').read_text())
    expected=sum(len(atlases[name]) for name in ['op3','sciplex3'])
    require(len(rows)==expected,'Walkthrough pair count mismatch')
    seen=set()
    for row in rows:
        key=(row['dataset'],row['context'],row['drug'])
        require(key not in seen,'Duplicate walkthrough pair');seen.add(key)
        atlas=atlases[row['dataset']].set_index(KEYS)
        ref=atlas.loc[(row['context'],row['drug'])]
        np.testing.assert_allclose([row['risk'],row['rmse']],[ref.risk,ref.rmse],rtol=1e-10)
        require(row['flagged']==ref.flagged and row['large_error']==ref.large_error,'Walkthrough labels mismatch')
        split=pd.read_csv(sources[row['dataset']]/'splits.csv')
        training=split[(split.partition=='train')&(split.perturbation==row['drug'])]
        require(set(row['source_contexts'])==set(training.context),'Walkthrough source contexts mismatch')
        require(len(row['genes'])==len(row['predicted'])==len(row['observed']),'Walkthrough gene arrays mismatch')
    manifest=json.loads((SITE/'reliability/manifest.json').read_text())
    for collection in ['inputs','outputs']:
        for relative,digest in manifest[collection].items():
            path=(ROOT/relative).resolve()
            require(path.is_relative_to(ROOT),'Manifest path leaves repository')
            require(path.is_file(),f'Manifest file missing: {relative}')
            require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,f'Stale reliability artifact: {relative}')
    links=check_links()
    print(f'PASS: five experiment manifests, paired metrics, fixed thresholds, {len(rows)} walkthrough pairs, reliability hashes and {links} local links')


if __name__=='__main__':
    main()
