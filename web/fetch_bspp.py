"""Download the text columns of BrowseSafe++ (no screenshots) at a pinned revision.

  python web/fetch_bspp.py train|test

The test inputs are licensed for evaluation only: they are read by eval jobs and by nothing else.
"""
import os
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REPO = "perplexity-ai/browsesafe-plus-plus"
REV = "7674843074bf3b36c0a0209dfd06e03cf47743dd"

split = sys.argv[1]
fs = HfFileSystem()
root = f"datasets/{REPO}@{REV}/" + ("data" if split == "train" else "test/data")
out = f".gated/bspp/{split}"
os.makedirs(out, exist_ok=True)
for f in sorted(fs.ls(root, detail=False)):
    dst = f"{out}/{os.path.basename(f)}"
    if os.path.exists(dst):
        continue
    with fs.open(f, block_size=4 << 20) as h:
        p = pq.ParquetFile(h, pre_buffer=True)
        cols = [c for c in p.schema_arrow.names if c != "screenshot"]
        w = None
        for g in range(p.num_row_groups):
            t = p.read_row_group(g, columns=cols)
            t = t.replace_schema_metadata(None)
            w = w or pq.ParquetWriter(dst + ".part", t.schema, compression="zstd")
            w.write_table(t)
        w.close()
    os.rename(dst + ".part", dst)
    print(os.path.basename(dst), p.metadata.num_rows, os.path.getsize(dst) >> 20, "MB", flush=True)
