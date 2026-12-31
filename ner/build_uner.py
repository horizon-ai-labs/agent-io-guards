"""Universal NER (gold, human-annotated PER/ORG/LOC; CC-BY-SA; EVAL ONLY) -> OUT/{dev,test}/uner_<treebank>_<lang>.parquet
(tokens, tags, classes), the format ner/eval_ner.py reads. Clones every UNER_* repository of github.com/UniversalNER that has a dev or
test file into TMP and records the commits in OUT/commits.json. OTH and other types -> O.   python ner/build_uner.py OUT TMP"""
import collections, glob, json, os, re, subprocess, sys
import pandas as pd
out, tmp = sys.argv[1:3]; commits = {}
REPOS = """Swedish-PUD English-EWT Swedish-Talbanken Tagalog-TRG Tagalog-Ugnayan English-PUD Croatian-SET Serbian-SET Chinese-GSD
Chinese-GSDSIMP German-PUD Chinese-PUD Cebuano-GJA Danish-DDT Russian-PUD Slovak-SNK Portuguese-Bosque Portuguese-PUD
Maghrebi_Arabic_French-Arabizi Norwegian-NDT Hebrew-HTB Swedish-Lines Slovenian_SSJ Japanese-PUD Czech-PUD Indonesian-PUD Greek_GDT
Korean-PUD Indonesian-CSUI Indonesian-GSD Albanian-AlbNER Albanian-Wikipedia Albanian-STAF Albanian-TSA""".split()
for r in REPOS:
    d = f"{tmp}/UNER_{r}"
    if not os.path.exists(d):
        subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/UniversalNER/UNER_{r}.git", d], check=True)
    commits[r] = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    for split in ("dev", "test"):
        for f in sorted(glob.glob(f"{d}/*-{split}.iob2")):
            S, cur = [], []
            for l in open(f, encoding="utf-8").read().split("\n") + [""]:
                l = l.rstrip("\r")
                if l.startswith("# "):
                    continue
                if not l.strip():
                    if cur:
                        S.append(cur); cur = []
                    continue
                p = l.split("\t"); cur.append((p[1], p[2]))
            ok = lambda y: y if y[2:] in ("PER", "ORG", "LOC") else "O"
            x = pd.DataFrame(dict(tokens=[[w for w, _ in s] for s in S], tags=[[ok(y) for _, y in s] for s in S]))
            x["classes"] = [["PER", "ORG", "LOC"]] * len(x); tb = re.sub(r"(-ud)?-(dev|test)\.iob2$", "", os.path.basename(f)); lang = tb.split("_")[0]
            os.makedirs(f"{out}/{split}", exist_ok=True); x.to_parquet(f"{out}/{split}/uner_{tb}_{lang}.parquet", index=False)
            n = collections.Counter(y[2:] for s in x.tags for y in s if y.startswith("B-")); raw = collections.Counter(y for s in S for _, y in s)
            print(split, tb, len(x), dict(n), {k: v for k, v in raw.items() if k != "O" and k[2:] not in ("PER", "ORG", "LOC")}, flush=True)
json.dump(commits, open(f"{out}/commits.json", "w"), indent=1)
