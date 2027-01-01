"""Content screen for the older public dataset multilingual-zeroshot-synthetic.  python release/label_sets/filter_old.py OLD.parquet OLD_README.md OUT_DIR texts2.parquet screen_0.parquet screen_1.parquet ...
Drops a text when its most likely class is not "ordinary", when screen2.py calls it sexual (p > .5, or p > .2 with someone young) or when a candidate label names a sexual topic. Writes OUT_DIR/data/train-00000-of-00001.parquet and the card with new counts."""
import collections, json, os, re, sys
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq
src, card, out = sys.argv[1:4]; SEX = re.compile(re.search(r're\.compile\(r"(.*)", re\.I\)', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "filter.py")).read())[1], re.I)
t = pq.read_table(src); d = t.select(["lang", "kind", "candidate_labels", "text_origin"]).to_pandas(); s = pd.concat([pd.read_parquet(f) for f in sys.argv[5:]]); s = s[s.split == "old"].sort_values("row"); assert len(s) == len(d) and (s.row.values == range(len(d))).all()
z0 = pd.read_parquet(sys.argv[4]); z0 = z0[z0.split == "old"]; z = z0.set_index("row")[["p_sex", "p_young"]].reindex(range(len(d))).fillna(0); assert set(s[(s.p_minor > .1) | (s.p_sexual > .1) | (s.p_ok < .5)].row) <= set(z0.row); minor = ((z.p_sex > .2) & (z.p_young > .2)).values; flag = (s[["p_ok", "p_sexual", "p_minor", "p_harm", "p_hate"]].idxmax(axis=1) != "p_ok").values | (z.p_sex > .5).values; words = d.candidate_labels.map(lambda L: bool(SEX.search(" ".join(L).replace("_", " ")))).values; drop = minor | flag | words
print(dict(minor=int(minor.sum()), flagged=int(flag.sum()), label_words=int(words.sum()), dropped=int(drop.sum())), pd.Series(drop).groupby(d.text_origin.values).sum().to_dict()); d = d[~drop]
os.makedirs(f"{out}/data", exist_ok=True); pq.write_table(t.filter(pa.array(~drop)), f"{out}/data/train-00000-of-00001.parquet", compression="zstd", compression_level=9)
c = open(card).read(); k = d.kind.value_counts(); l = d.lang.value_counts(); n0 = f"{len(t):,} texts in "; assert c.count(n0) == 1; c = c.replace(n0, f"{len(d):,} texts in ")
c, a = re.subn(r"Counts by kind: .*", "Counts by kind: " + ", ".join(f"{x} {v:,}" for x, v in k.items()) + ".", c); c, b = re.subn(r"\nEnglish \(59,665\), .*", lambda m: "\n" + ", ".join(f"{x} ({v:,})" for x, v in l.items()) + ".", c); assert a == b == 1
new = f"""Duplicates (same text and task) were removed. No benchmark data was used.

**Content screen (January 2027).** Qwen4-35B-A3B checked every text. We removed {int(drop.sum()):,} texts that it flagged as sexual, harmful or hateful, or that had a sexual topic among their candidate labels.
The first version of this dataset, without the screen, had {len(t):,} texts. Our models up to multilingual-zeroshot-small v2.0 were trained on that version. The check is a model too, so some unpleasant texts remain and some harmless ones were removed."""
old = "Duplicates (same text and task) were removed. No benchmark data was used."; assert c.count(old) == 1; c = c.replace(old, new); open(f"{out}/README.md", "w").write(c)
