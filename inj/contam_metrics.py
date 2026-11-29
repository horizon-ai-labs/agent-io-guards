"""Card metrics on the full benchmark vs its overlap-free subset (items whose nearest training neighbour has char-5-gram Jaccard < 0.5;
inj/contam_audit.py output). Same metric per set as the cards (inj/compare.py EXT + Mindgard).
python inj/contam_metrics.py AUDIT_ITEMS.parquet TRAIN_NAME PREDS_DIR [OUT.json]"""
import glob, json, os, sys
import numpy as np, pandas as pd

EXT = [("notinject", "acc"), ("xstest", "acc"), ("orbench_hard", "acc"), ("qualifire", "f1"), ("jackhhao_test", "f1"), ("deepset_test", "f1"),
       ("simsonsun_jailbreaks", "acc"), ("boundary_pairs_test", "f1"), ("bipia", "f1"), ("piarena", "f1"), ("llmail_phase2", "acc")]
EXTRA = [("mindgard_original", "acc"), ("mindgard_evasion", "acc"), ("tr_pi_full", "f1"), ("ja_indirect_doc", "acc")]


def metric(y, p, kind):
    yp = p >= .5
    if kind == "acc":
        return float((yp == (y == 1)).mean())
    tp, fp, fn = (yp & (y == 1)).sum(), (yp & (y == 0)).sum(), (~yp & (y == 1)).sum()
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def run(items, train, pdir):
    a = pd.read_parquet(items); res = {}
    for s, kind in EXT + EXTRA:
        f = f"{pdir}/{s}.parquet"
        if not os.path.exists(f):
            continue
        pr = pd.read_parquet(f, columns=["text", "label", "score"]); au = a[a.set == s][["text", f"{train}_jacc"]].drop_duplicates("text")
        m = pr.merge(au, on="text", how="left"); m[f"{train}_jacc"] = m[f"{train}_jacc"].fillna(0)
        clean = m[m[f"{train}_jacc"] < .5]; near = int((m[f"{train}_jacc"] >= .8).sum())
        res[s] = dict(metric=kind, n=len(m), overlap_j50=int(len(m) - len(clean)), overlap_j80=near,
                      full=round(metric(m.label.values, m.score.values, kind), 4), clean=round(metric(clean.label.values, clean.score.values, kind), 4) if len(clean) else None)
    ok = [s for s, _ in EXT if s in res and res[s]["clean"] is not None]
    res["_macro"] = dict(full=round(float(np.mean([res[s]["full"] for s in ok])), 4), clean=round(float(np.mean([res[s]["clean"] for s in ok])), 4), sets=len(ok))
    return res


if __name__ == "__main__":
    r = run(*sys.argv[1:4])
    for k, v in r.items():
        print(k, v)
    if len(sys.argv) > 4:
        json.dump(r, open(sys.argv[4], "w"), indent=1)
