"""Merges the second data round into the training file of train_single.py.
python zeroshot/broad_data.py rows OUT.parquet broad_0.parquet ...        filters: best label >= .4 (.8 for new emotion sets), no sexual topic in the labels (word list of release/label_sets/filter.py), no duplicate (set, text)
python zeroshot/broad_data.py merge CLEAN.parquet SETS.parquet OUT.parquet        after scripts/decontam.py: appends the rows to the label-set data"""
import json, os, re, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
COL = dict(sid="label_set_id", text="text", labels="labels", probs="label_probs", means="label_meanings", template="hypothesis_template", kind="kind", label_lang="label_language")
if sys.argv[1] == "rows":
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release", "label_sets", "filter.py")).read(); SEX = re.compile(re.search(r'^SEX = re\.compile\(r"(.*)", re\.I\)', src, re.M).group(1), re.I)
    d = pd.concat([pd.read_parquet(f) for f in sys.argv[3:]], ignore_index=True); n = d.src.value_counts().to_dict(); mx = d.probs.map(max); S = d.drop_duplicates("sid").set_index("sid").labels; bad = {i for i, L in S.items() if SEX.search(" ".join(L).replace("_", " "))}
    print("best label, quantiles by source", d.assign(mx=mx).groupby("src").mx.quantile([.1, .25, .5]).round(2).unstack().to_dict("index")); lim = d.kind.str.startswith("the emotion or mood").map({True: .8, False: .4})   # a plain request has no mood, the teacher still has to pick one
    d = d[(mx >= lim) & ~d.sid.isin(bad)].drop_duplicates(["sid", "text"]); d.to_parquet(sys.argv[2]); print(n, "->", d.src.value_counts().to_dict(), "| sets left out:", len(bad))
else:
    d = pd.read_parquet(sys.argv[2]).rename(columns=COL); cols = list(COL.values()); f = pq.ParquetFile(sys.argv[3]); sch = pa.schema([f.schema_arrow.field(c) for c in cols]).remove_metadata(); w = pq.ParquetWriter(sys.argv[4], sch, compression="zstd"); n = 0
    for b in f.iter_batches(20000, columns=cols): t = pa.Table.from_batches([b]).select(cols).cast(sch); w.write_table(t); n += len(t)
    w.write_table(pa.Table.from_pandas(d[cols], schema=sch, preserve_index=False)); w.close(); print(n, "+", len(d), "rows")
