from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request,json,hashlib
ROOT=Path('data/tahoe');REV='349e2a55f5538a3e73b32a06c6bdd8e9e87011e8'
BASE=f'https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/{REV}/'
expected={r['path']:r['sha256'] for r in json.loads(Path('docs/research/validation/tahoe-sources.json').read_text())['files']}
paths=[f'metadata/{x}.parquet' for x in ['sample_metadata','gene_metadata','cell_line_metadata']]
paths += [f'data/train-{i:05d}-of-03388.parquet' for i in range(16)]
def fetch(path):
 dest=ROOT/Path(path).name
 if not dest.exists():
  temp=dest.with_suffix('.part')
  for attempt in range(3):
   try:
    urllib.request.urlretrieve(BASE+path,temp);temp.replace(dest);break
   except Exception:
    if attempt==2:raise
 with dest.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 if digest!=expected[path]:raise ValueError(f'Unexpected Tahoe checksum for {path}')
 print('READY',path,dest.stat().st_size,flush=True)
 return {'path':path,'sha256':digest,'bytes':dest.stat().st_size,'url':BASE+path}
with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(fetch,paths))
(ROOT/'sources.json').write_text(json.dumps({'revision':REV,'files':records},indent=2))
