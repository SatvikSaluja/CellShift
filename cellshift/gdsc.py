"""Shared, release-checked GDSC inputs for the three sensitivity analyses."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import urllib.request

import pandas as pd

SOURCE = 'https://cmp.cog.sanger.ac.uk/download/GDSC2_fitted_dose_response_27Oct23.xlsx'
SHA256 = '0e99120a14a003dcbd3c27c020f1cfd35e38ee091067a2406f66c0d4dbc1c899'
ANNOTATIONS = 'https://cog.sanger.ac.uk/cmp/download/screened_compounds_rel_8.5_inchi.csv'
ANNOTATION_HASH = '16fb779bf55a0171ef388d1764d074db28c12e3e28ddc74516816dfd2568061d'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified(root, url, expected):
    root.mkdir(parents=True, exist_ok=True)
    path = root / url.rsplit('/', 1)[1]
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f'Unexpected release checksum for {path}')
        return path
    with TemporaryDirectory(dir=root) as staging:
        temp = Path(staging) / path.name
        urllib.request.urlretrieve(url, temp)
        if digest(temp) != expected:
            raise ValueError(f'Unexpected download checksum for {path}')
        temp.replace(path)
    return path


def responses(root=Path('data/gdsc')):
    raw = verified(root, SOURCE, SHA256)
    cache, manifest = root/'response.csv', root/'cache.json'
    try:
        info = json.loads(manifest.read_text())
        if isinstance(info, dict) and info.get('source_sha256') == SHA256 and info.get('csv_sha256') == digest(cache):
            return pd.read_csv(cache, float_precision='round_trip')
    except (FileNotFoundError, ValueError):
        pass
    with TemporaryDirectory(dir=root) as staging:
        csv = Path(staging)/cache.name
        meta = Path(staging)/manifest.name
        pd.read_excel(raw).to_csv(csv, index=False)
        meta.write_text(json.dumps(dict(source_sha256=SHA256, csv_sha256=digest(csv))))
        csv.replace(cache)
        meta.replace(manifest)
    return pd.read_csv(cache, float_precision='round_trip')
