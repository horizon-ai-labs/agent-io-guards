"""From the shards of gen_multi.py to the training file of train_multi.py (all steps in run_multi_data.sh).
python zeroshot/multi_data.py rows DIR multi_0.parquet multi_1.parquet ...     leaves out tag sets that share names with a test set (rule of gen_broad.py, several-label sets included) or have a sexual word; DIR/all.parquet, and DIR/train.parquet with the newly written texts for the content screen (release/label_sets/screen.py, screen2.py; the pool texts have been through it)
python zeroshot/multi_data.py filter DIR SCREEN_DIR OUT.parquet     applies the screen with the rules of release/label_sets/filter.py"""
import glob, os, re, sys
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "pii")]
src = open(os.path.join(H, "..", "release", "label_sets", "filter.py")).read(); SEX, ACT, KID = (re.compile(re.search(rf'{n} = re\.compile\(r"(.*?)", re\.I\)', src).group(1), re.I) for n in ("SEX", "ACT", "KID"))
D = sys.argv[2]
if sys.argv[1] == "rows":
    from gen_broad import overlaps, tests
    T = tests(",".join(f"{H}/{x}" for x in ("evals", "evals2", "evals_fresh", "evals_fresh2", "evals_multi", "evals_multi_fresh"))); d = pd.concat([pd.read_parquet(f) for f in sys.argv[3:]], ignore_index=True); S = d.drop_duplicates("sid").set_index("sid")
    near = {i for i, L in S.labels.items() if overlaps(list(L), T)}; word = {i for i, r in S.iterrows() if SEX.search(" ".join(r.labels).replace("_", " ") + " " + " ".join(r.means))}; n = len(d)
    d = d[~d.sid.isin(near | word)].drop_duplicates(["sid", "text"]).reset_index(drop=True); d.to_parquet(f"{D}/all.parquet"); w = d[d.src == "written"].rename(columns=dict(sid="label_set_id", means="label_meanings"))[["label_set_id", "labels", "label_meanings", "text"]]; w.to_parquet(f"{D}/train.parquet")
    for k in ("test", "old"): w[:0].to_parquet(f"{D}/{k}.parquet")
    print(n, "->", len(d), "rows,", len(w), "written;", len(S), "sets, close to a test set", len(near), ", sexual word", len(word))
else:
    d = pd.read_parquet(f"{D}/all.parquet"); w = d[d.src == "written"]; s = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{sys.argv[3]}/screen_*.parquet")]).sort_values("row"); assert (s.row.values == range(len(w))).all()
    z = pd.read_parquet(f"{sys.argv[3]}/texts2.parquet").set_index("row")[["p_sex", "p_young"]].reindex(range(len(w))).fillna(0); q = pd.read_parquet(f"{sys.argv[3]}/sets2.parquet").set_index("label_set_id").p_sex; assert set(w.sid) == set(q.index)
    bad = (s[["p_ok", "p_sexual", "p_minor", "p_harm", "p_hate"]].idxmax(axis=1) != "p_ok").values | (z.p_sex > .5).values | (w.text.str.contains(ACT) & w.text.str.contains(KID)).values; g = pd.DataFrame(dict(sid=w.sid.values, bad=bad, minor=((z.p_sex > .2) & (z.p_young > .2)).values)).groupby("sid")
    out = set(q.index[q > .5]) | set(g.minor.any()[lambda x: x].index) | set(g.bad.mean()[lambda x: x >= .2].index); bad = set(w.index[bad]); k = d[~d.sid.isin(out) & ~d.index.isin(bad) & (d.sid.isin(q.index))].reset_index(drop=True)
    k.to_parquet(sys.argv[4]); print(len(d), "->", len(k), "rows; sets left out", len(out), ", texts flagged", len(bad), "; labels per text", round(k.probs.map(lambda p: sum(x >= .5 for x in p)).mean(), 2), k.src.value_counts().to_dict())
