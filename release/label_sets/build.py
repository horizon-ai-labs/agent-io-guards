"""Public dataset multilingual-zeroshot-label-sets from the v2 training rows.  python release/label_sets/build.py TRAIN.parquet OUT_DIR
Leaves out the web excerpts (intended = -1). test = the 1% of label sets that zeroshot/train_group.py holds out (so small v2.0 never saw them)."""
import collections, json, random, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
q = pq.ParquetFile(sys.argv[1]); out = sys.argv[2]; sids = set()
for b in q.iter_batches(100000, columns=["sid"]): sids.update(b.column(0).to_pylist())
ids = sorted(sids); random.Random(0).shuffle(ids); test = set(ids[: len(ids) // 100])
S = pa.schema([("label_set_id", pa.string()), ("text", pa.string()), ("text_language", pa.string()), ("labels", pa.list_(pa.string())), ("label_probs", pa.list_(pa.float32())), ("best_label", pa.int32()), ("written_for", pa.int32()), ("label_meanings", pa.list_(pa.string())),
               ("hypothesis_template", pa.string()), ("kind", pa.string()), ("naming_style", pa.string()), ("label_language", pa.string())])
W = {k: pq.ParquetWriter(f"{out}/{k}.parquet", S, compression="zstd", compression_level=9) for k in ("train", "test")}; C = {k: collections.Counter() for k in ("split", "language", "label_language", "kind", "agree")}; sets = {"train": set(), "test": set()}
for b in q.iter_batches(20000):
    R = {"train": [], "test": []}
    for r in b.to_pylist():
        if r["intended"] < 0: C["split"]["excerpts left out"] += 1; continue
        k = "test" if r["sid"] in test else "train"; i = int(np.argmax(r["probs"])); sets[k].add(r["sid"]); C["split"][k] += 1; C["language"][r["lang"]] += 1; C["label_language"][r["label_lang"]] += 1; C["kind"][r["kind"]] += 1; C["agree"][k] += i == r["intended"]
        R[k].append(dict(label_set_id=r["sid"], text=r["text"], text_language=r["lang"], labels=r["labels"], label_probs=r["probs"], best_label=i, written_for=r["intended"], label_meanings=r["means"], hypothesis_template=r["template"].strip(), kind=r["kind"], naming_style=r["style"], label_language=r["label_lang"]))
    for k, x in R.items():
        if x: W[k].write_table(pa.Table.from_pylist(x, schema=S))
for w in W.values(): w.close()
json.dump(dict({k: dict(v.most_common()) for k, v in C.items()}, label_sets={k: len(v) for k, v in sets.items()}), open(f"{out}/stats.json", "w"), indent=1, ensure_ascii=False)
