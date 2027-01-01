"""Training rows of the single-pass classifier: the public train split without label sets that overlap with evals_fresh2.
python zeroshot/single_data.py PUBLIC_TRAIN.parquet V3_TRAIN.parquet OUT.parquet   (V3_TRAIN: output of run_sets_v3.sh, where those sets are already gone)"""
import sys
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
keep = set()
for b in pq.ParquetFile(sys.argv[2]).iter_batches(100000, columns=["sid"]): keep.update(b.column(0).to_pylist())
f = pq.ParquetFile(sys.argv[1]); w = pq.ParquetWriter(sys.argv[3], f.schema_arrow, compression="zstd"); n = m = 0; lost = set()
for b in f.iter_batches(20000):
    t = pa.Table.from_batches([b]); k = [x in keep for x in t["label_set_id"].to_pylist()]; lost.update(x for x, y in zip(t["label_set_id"].to_pylist(), k) if not y); t2 = t.filter(pa.array(k)); w.write_table(t2); n += len(t); m += len(t2)
w.close(); print(n, "->", m, "rows;", len(lost), "label sets left out")
