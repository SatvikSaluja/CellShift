"""Retrieve verified study inputs from public archives."""
import csv
import hashlib
from pathlib import Path
import subprocess

data = Path("data")
data.mkdir(exist_ok=True)


def retrieve(filename, url, digest):
    path = data / filename
    source = path if path.exists() else path.with_suffix(".part")
    if not source.exists():
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", url, "-o", str(source)], check=True)
    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            if source != path:
                source.unlink()
            raise ValueError(f"Checksum mismatch for {filename}")
    if source != path:
        source.replace(path)
    return path


retrieve("sciplex3-scfate.h5ad",
         "https://huggingface.co/datasets/Angione-Lab/scFATE-datasets/resolve/"
         "7ab32efe87b96222954bc63d4ea4f3cdbb95f5ca/sciplex3/sciplex3.h5ad?download=true",
         "3d28f89add1e0a0feb8f50fcb8516fd374b08680ab265721289f0feb32431ef3")
retrieve("op3.h5ad",
         "https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/"
         "sc_counts_reannotated_with_counts.h5ad", "708acfc97928ef6e3b58db081bb8bbd94264d4e046c833882821ca949768e669")

library = retrieve("hallmark.gmt",
                   "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020",
                   "4275592957a1587652092bb398cf77216fde5b8daa2aedaa0e016f7d10bbdb81")
with (data / "hallmark.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["gene_set", "gene"])
    for line in library.read_text().splitlines():
        name, _, *genes = line.split("\t")
        writer.writerows((name, gene) for gene in genes if gene)
