"""Applies the content screen.  python release/label_sets/filter.py BUILD_DIR OUT_DIR screen_0.parquet screen_1.parquet ...
Drops whole label sets that are about sexual content (words in the labels or meanings), that have any text the screen links to minors (p > .1) or a fifth of their texts flagged;
then drops every remaining text whose most likely class is not "ordinary". Writes train/test.parquet and stats.json (with what was dropped)."""
import collections, json, re, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
SEX = re.compile(r"porn|erotic|nsfw|sexual(?!ly transmitted| health| orientation| harass)|sexually.explicit|fetish|nudity|nudes?\b|orgasm|escort|hentai|milf|dildo|masturbat|incest|underage|blowjob|\brape|xxx|hookup|adult (content|entertainment|service|film|video)", re.I)
src, out = sys.argv[1:3]; s = pd.concat([pd.read_parquet(f) for f in sys.argv[3:]]).sort_values(["split", "row"]); F = ["p_sexual", "p_minor", "p_harm", "p_hate"]; C = collections.defaultdict(collections.Counter); D = {}
for k in ("test", "train"):
    d = D[k] = pq.read_table(f"{src}/{k}.parquet", columns=["label_set_id", "labels", "label_meanings"]).to_pandas(); x = s[s.split == k]; assert len(x) == len(d) and (x.row.values == range(len(d))).all()
    d["bad"] = (x[["p_ok"] + F].idxmax(axis=1) != "p_ok").values; d["minor"] = (x.p_minor > .1).values; g = d.groupby("label_set_id"); h = g[["labels", "label_meanings"]].first()
    words = h.apply(lambda r: bool(SEX.search(" ".join(r.labels).replace("_", " ") + " " + " ".join(r.label_meanings))), axis=1); minor = g.minor.any(); share = g.bad.mean() >= .2
    C["dropped sets"].update({"sexual topic in the labels": int(words.sum()), "text linked to minors": int((minor & ~words).sum()), "a fifth or more of the texts flagged": int((share & ~minor & ~words).sum())})
    drop = d.label_set_id.map(words | minor | share); d["keep"] = ~drop & ~d.bad; C["dropped texts"].update({"in dropped sets": int(drop.sum()), "flagged one by one": int((d.bad & ~drop).sum())})
for k in D:
    keep = D[k].keep.values; f = pq.ParquetFile(f"{src}/{k}.parquet"); w = pq.ParquetWriter(f"{out}/{k}.parquet", f.schema_arrow, compression="zstd", compression_level=9); i = 0; ids = set()
    for b in f.iter_batches(20000):
        t = pa.Table.from_batches([b]).filter(pa.array(keep[i : i + len(b)])); i += len(b); w.write_table(t); p = t.select(["label_set_id", "text_language", "label_language", "kind", "best_label", "written_for"]).to_pandas()
        ids.update(p.label_set_id); C["texts"][k] += len(p); C["teacher agrees with the writer"][k] += int((p.best_label == p.written_for).sum())
        for c in ("text_language", "label_language", "kind"): C[c].update(p[c])
    w.close(); C["label sets"][k] = len(ids)
json.dump({k: dict(v.most_common()) for k, v in C.items()}, open(f"{out}/stats.json", "w"), indent=1, ensure_ascii=False); print({k: dict(v.most_common(4)) for k, v in C.items()})
