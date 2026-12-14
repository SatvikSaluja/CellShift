"""Repeat the frozen two-dataset comparison over five seeds, keeping original results."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import pandas as pd

ROOT=Path('runs/repeated')
ROOT.mkdir(parents=True,exist_ok=True)
config=json.loads(Path('scripts/study.json').read_text())
records=[]
for seed in range(20261211,20261216):
    for dataset in config['datasets']:
        common=[x for x in dataset['args'] if x!='--distributions']
        pos=common.index('--permutations');del common[pos:pos+2]
        expected=None
        for method in config['representations']:
            name=f"{dataset['id']}-{method}"
            flags=[*common,'--representation',method,'--seed',str(seed)]
            path=Path('runs/full')/name if seed==20261211 else ROOT/f'{name}-{seed}'
            if seed!=20261211:
                if path.exists():
                    if json.loads((path/'job.json').read_text())!=flags:
                        raise ValueError(f'Configuration changed: {path}')
                else:
                    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
                        staged=Path(temp)/'result'
                        print(f'RUN {name} seed={seed}',flush=True)
                        subprocess.run([sys.executable,'-m','cellshift.run',*flags,'--out',str(staged)],check=True)
                        (staged/'job.json').write_text(json.dumps(flags))
                        staged.rename(path)
            summary=json.loads((path/'summary.json').read_text())
            identity=tuple(hashlib.sha256((path/file).read_bytes()).hexdigest() for file in ['splits.csv','panel.csv'])
            if expected is not None and identity!=expected:
                raise ValueError('Representations do not share identical splits and panels')
            expected=identity
            if summary['seed']!=seed:
                raise ValueError('Wrong seed')
            scores=pd.read_csv(path/'benchmark.csv').set_index('model')
            records.append(dict(dataset=dataset['id'],representation=method,seed=seed,
                pairs=summary['counts']['test'],ensemble_rmse=scores.loc['Low-rank ensemble','rmse'],
                shrunken_rmse=scores.loc['Shrunken transfer','rmse'],ridge_rmse=scores.loc['Ridge','rmse'],
                risk_spearman=summary['spearman'],flag_precision=summary['flag_precision'],flag_recall=summary['flag_recall'],
                split_sha256=identity[0],panel_sha256=identity[1],run=str(path)))
            pd.DataFrame(records).to_csv(ROOT/'comparison.partial.csv',index=False)
pd.DataFrame(records).to_csv(ROOT/'comparison.csv',index=False)
print(pd.DataFrame(records).to_string(index=False),flush=True)
