"""Prepare a pinned, bounded Tahoe subset without using treated outcomes to select genes."""
import ast
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,vstack

LINES=['A549','MCF-7','HT-29','DLD-1','BxPC-3','PANC-1']


def token_counts(offsets,tokens,values,mapping,width):
    """Remove the leading CLS marker, preserving every biological count for normalization."""
    offsets=np.asarray(offsets,dtype=np.int64)
    tokens=np.asarray(tokens,dtype=np.int64)
    values=np.asarray(values,dtype=np.float32)
    if offsets[0]!=0 or offsets[-1]!=len(tokens) or len(tokens)!=len(values):
        raise ValueError('Misaligned token arrays')
    if np.any(np.diff(offsets)<2) or not np.all(tokens[offsets[:-1]]==1):
        raise ValueError('Each Tahoe row must start with a CLS marker and contain biological counts')
    keep=tokens!=1
    if (~keep).sum()!=len(offsets)-1:
        raise ValueError('Unexpected repeated CLS marker')
    if not np.isfinite(values[keep]).all() or np.any(values[keep]<0):
        raise ValueError('Biological counts must be finite and nonnegative')
    if np.any(tokens[keep]<0) or np.any(tokens[keep]>=len(mapping)):
        raise ValueError('Token outside gene vocabulary')
    columns=mapping[tokens[keep]]
    if np.any(columns<0):
        raise ValueError('Biological gene missing from vocabulary')
    result=csr_matrix((values[keep],columns,offsets-np.arange(len(offsets))),shape=(len(offsets)-1,width))
    result.sum_duplicates()
    return result


def prepare(root=Path('data/tahoe')):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    source=json.loads((root/'sources.json').read_text())
    meta=pd.read_parquet(root/'cell_line_metadata.parquet')[['cell_name','Cell_ID_Cellosaur']].drop_duplicates()
    chosen=meta[meta.cell_name.isin(LINES)]
    if set(chosen.cell_name)!=set(LINES) or chosen.cell_name.duplicated().any():
        raise ValueError('Predefined cell lines absent or ambiguous')
    names=dict(zip(chosen.Cell_ID_Cellosaur,chosen.cell_name))
    vocabulary=pd.read_parquet(root/'gene_metadata.parquet').sort_values('token_id')
    if vocabulary.token_id.duplicated().any():raise ValueError('Duplicate gene tokens')
    # Token-based gene identifiers are unique; a symbol/Ensembl crosswalk is exported separately.
    genes=np.array(['token_'+str(x) for x in vocabulary.token_id])
    mapping=np.full(vocabulary.token_id.max()+1,-1,dtype=np.int64)
    mapping[vocabulary.token_id]=np.arange(len(vocabulary))
    samplemeta=pd.read_parquet(root/'sample_metadata.parquet').set_index('sample')
    selected_samples={}
    for sample,row in samplemeta[samplemeta.plate=='plate4'].iterrows():
        condition=ast.literal_eval(row.drugname_drugconc)
        if row.drug=='DMSO_TF':selected_samples[sample]='DMSO_TF'
        elif len(condition)==1 and float(condition[0][1])==.05 and condition[0][2]=='uM':
            selected_samples[sample]=row.drug.strip()
    arrays=[];contexts=[];drugs=[];samples=[];barcodes=[]
    count_source=0
    for record in source['files']:
        if not record['path'].startswith('data/'):continue
        path=root/Path(record['path']).name
        with path.open('rb') as file:
            if hashlib.file_digest(file,'sha256').hexdigest()!=record['sha256']:
                raise ValueError(f'Corrupt source {path}')
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=['genes','expressions','drug','sample','plate','cell_line_id','BARCODE_SUB_LIB_ID']):
            count_source+=len(batch)
            mask=pc.and_(pc.is_in(batch.column('cell_line_id'),value_set=pa.array(list(names))),
                         pc.is_in(batch.column('sample'),value_set=pa.array(list(selected_samples))))
            part=batch.filter(mask)
            if not len(part):continue
            if set(part.column('plate').to_pylist())!={'plate4'}:raise ValueError('Unexpected plate')
            gene=part.column('genes');expression=part.column('expressions')
            offsets=gene.offsets.to_numpy();start,end=offsets[0],offsets[-1]
            if not np.array_equal(np.diff(offsets),np.diff(expression.offsets.to_numpy())):
                raise ValueError('Token / expression lengths disagree')
            expr_offsets=expression.offsets.to_numpy()
            arrays.append(token_counts(offsets-start,gene.values.to_numpy()[start:end],
                expression.values.to_numpy()[expr_offsets[0]:expr_offsets[-1]],mapping,len(genes)))
            contexts.extend(names[x] for x in part.column('cell_line_id').to_pylist())
            sample=part.column('sample').to_pylist();samples.extend(sample)
            drug=[x.strip() for x in part.column('drug').to_pylist()]
            if drug!=[selected_samples[x] for x in sample]:raise ValueError('Sample compound mismatch')
            drugs.extend(drug);barcodes.extend(part.column('BARCODE_SUB_LIB_ID').to_pylist())
        print('Prepared',path.name,'selected cells',len(contexts),flush=True)
    if len(set(barcodes))!=len(barcodes):raise ValueError('Duplicate cells across source shards')
    matrix=vstack(arrays,format='csr');arrays.clear()
    if np.any(np.asarray(matrix.sum(axis=1)).ravel()<=0):raise ValueError('Zero cell libraries')
    destination=root/'six-lines.h5';temporary=destination.with_suffix('.part')
    with h5py.File(temporary,'w') as file:
        node=file.create_group('X');node.attrs['encoding-type']='csr_matrix';node.attrs['shape']=matrix.shape
        for key in ['data','indices','indptr']:node.create_dataset(key,data=getattr(matrix,key),compression='gzip')
        for key,values in [('obs/cell_type',contexts),('obs/drug',drugs),('obs/sample',samples),
                           ('obs/plate',['plate4']*len(contexts)),('var/_index',genes)]:
            file.create_dataset(key,data=np.array(values,dtype=object),dtype=h5py.string_dtype())
    temporary.replace(destination)
    vocabulary.assign(gene=genes).to_csv(root/'gene-crosswalk.csv',index=False)
    counts=pd.DataFrame(dict(context=contexts,perturbation=drugs,sample=samples)).groupby(['context','perturbation','sample']).size().reset_index(name='cells')
    counts.to_csv(root/'coverage.csv',index=False)
    with destination.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    (root/'preparation.json').write_text(json.dumps(dict(source_revision=source['revision'],
        source_shards=16,source_cells_scanned=count_source,selected_cells=len(contexts),genes=len(genes),
        candidate_cell_lines=LINES,cell_lines=sorted(set(contexts)),plate='plate4',dose_uM=.05,normalization='Raw counts retained across the full gene vocabulary. CLI normalizes per cell before selecting source-control genes.',
        sha256=digest,selection='First 16 numbered shards; six predeclared candidate cell lines, three observed in these shards; one fixed dose. No outcome-based filtering.',
        limitations='Bounded subset, one plate. Cell lines share treatment wells. No independent-well or new-donor claim.'),indent=2))
    print(counts.groupby('context').cells.sum().to_string())


if __name__=='__main__':prepare()
