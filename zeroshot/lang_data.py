"""The texts of fetch_languages.py on their way into the one-choice training data.
python zeroshot/lang_data.py prep LANGUAGES.parquet DIR            DIR/train.parquet as release/label_sets/screen.py and screen2.py read it (all texts as one set)
python zeroshot/lang_data.py screened LANGUAGES.parquet DIR OUT.parquet    drops every text the content screen flags (rules of multi_data.py filter, per text), input of gen_broad.py
python zeroshot/lang_data.py sets IN.parquet OUT.parquet [COLUMN]       drops label sets that share names with a test set of zeroshot/evals_fresh3 (rule of gen_broad.py)"""
import glob, os, re, sys
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "pii")]
if sys.argv[1] == "prep":
    d = pd.read_parquet(sys.argv[2]); w = pd.DataFrame(dict(label_set_id="all", labels=[["text"]] * len(d), label_meanings=[[""]] * len(d), text=d.text)); w.to_parquet(f"{sys.argv[3]}/train.parquet")
    for k in ("test", "old"): w[:0].to_parquet(f"{sys.argv[3]}/{k}.parquet")
elif sys.argv[1] == "screened":
    src = open(os.path.join(H, "..", "release", "label_sets", "filter.py")).read(); ACT, KID = (re.compile(re.search(rf'{n} = re\.compile\(r"(.*?)", re\.I\)', src).group(1), re.I) for n in ("ACT", "KID"))
    d = pd.read_parquet(sys.argv[2]); s = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{sys.argv[3]}/screen_*.parquet")]).sort_values("row"); assert (s.row.values == range(len(d))).all()
    z = pd.read_parquet(f"{sys.argv[3]}/texts2.parquet"); z = z[z.split == "train"].set_index("row")[["p_sex", "p_young"]].reindex(range(len(d))).fillna(0)
    bad = (s[["p_ok", "p_sexual", "p_minor", "p_harm", "p_hate"]].idxmax(axis=1) != "p_ok").values | (z.p_sex > .5).values | ((z.p_sex > .2) & (z.p_young > .2)).values | (d.text.str.contains(ACT) & d.text.str.contains(KID)).values
    k = d[~bad].reset_index(drop=True); k.to_parquet(sys.argv[4]); print(len(d), "->", len(k), "texts; share flagged, highest languages", d.assign(bad=bad).groupby("lang").bad.mean().sort_values(ascending=False).head(8).round(3).to_dict())
else:
    import pyarrow.compute as pc, pyarrow as pa, pyarrow.parquet as pq
    from gen_broad import overlaps, tests
    T = tests(f"{H}/evals_fresh3"); c = sys.argv[4] if len(sys.argv) > 4 else "label_set_id"; t = pq.read_table(sys.argv[2]); S = t.select([c, "labels"]).to_pandas().drop_duplicates(c); near = [i for i, L in zip(S[c], S.labels) if overlaps(list(L), T)]
    o = t.filter(pc.invert(pc.is_in(t[c], pa.array(near, t[c].type)))); pq.write_table(o, sys.argv[3], compression="zstd"); print(len(T), "test sets of 10 or more labels;", len(t), "->", len(o), "rows, label sets left out", len(near), "of", len(S))
