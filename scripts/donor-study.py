"""Run all three donor holdouts. Target vehicle cells are available at inference only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import h5py
import pandas as pd
from cellshift.op3 import prepare
from cellshift.data import strings

source = Path('data/op3.h5ad')
with source.open('rb') as file:
    source_hash = hashlib.file_digest(file, 'sha256').hexdigest()
if source_hash != '708acfc97928ef6e3b58db081bb8bbd94264d4e046c833882821ca949768e669':
    raise ValueError('Unexpected OP3 source checksum')
with h5py.File(source) as file:
    donors = sorted(set(strings(file['obs/donor_id'])))
root = Path('runs/donors')
root.mkdir(parents=True, exist_ok=True)
(root/'source.json').write_text(json.dumps({'source':str(source), 'sha256':source_hash, 'donors':donors, 'url':'https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/sc_counts_reannotated_with_counts.h5ad'}, indent=2))
records = []
for donor in donors:
    panel = Path(f'data/op3-{donor}.h5')
    if not panel.exists():
        prepare(source, panel, cache=True, held_out_donor=donor)
    with h5py.File(panel) as file:
        if donor in file.attrs['panel_source_donors'].split(','):
            raise ValueError('Target donor leaked into gene selection')
    out = root / donor
    if not (out / 'benchmark.csv').exists() or 'Same cell type transfer' not in pd.read_csv(out / 'benchmark.csv').model.values:
        subprocess.run([sys.executable, '-m', 'cellshift.run', '--input', str(panel),
            '--context', 'donor_context', '--treatment', 'sm_name', '--control', 'Dimethyl Sulfoxide',
            '--scale', 'processed', '--batch-column', 'batch', '--single-dose-confirmed',
            '--holdout-prefix', donor+'::', '--panel-size', '1000', '--dataset-name', 'OP3 donor holdout '+donor,
            '--feature-note', 'Panel and PCA fit only source-donor vehicle cells. Target vehicle baseline available at inference. Donor and plate effects are confounded.',
            '--out', str(out)], check=True)
    table = pd.read_csv(out / 'benchmark.csv')
    table.insert(0, 'donor', donor)
    records.append(table)
pd.concat(records).to_csv(root / 'comparison.csv', index=False)
print(pd.concat(records).to_string(index=False))
