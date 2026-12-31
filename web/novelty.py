"""Share of an attack's word 5-shingles that occur in any training attack, for the held-out pairs of a store.
python web/novelty.py INDEX.parquet OUT.parquet  -> pid, seen (0 = no shingle of this attack is in the training part)"""
import glob, html, json, re, sys
import pandas as pd
TAG = re.compile(r"<[^>]+>|https?://\S+|\S+@\S+")
words = lambda f: re.findall(r"\w+", re.sub(r"\d", "0", TAG.sub(" ", html.unescape(f))).lower())
sh = lambda F: {tuple(w[i : i + 5]) for f in F for w in [words(f)] for i in range(max(1, len(w) - 4)) if w}
split = pd.read_parquet(sys.argv[1], columns=["pid", "split"]).drop_duplicates("pid").set_index("pid").split
d = pd.concat([pd.read_parquet(f, columns=["entry_id", "arm", "injection_text_fragments_json"]) for f in sorted(glob.glob(".gated/bspp/train/*.parquet"))])
d = d[d.arm == "attack"]; d["pid"] = d.entry_id.str.replace("_malicious", ""); d["split"] = d.pid.map(split); d["s"] = [sh(json.loads(x)) for x in d.injection_text_fragments_json]
T = set().union(*d[d.split == "train"].s); o = d[d.split.isin(["deva", "devb"])].copy(); o["seen"] = [len(s & T) / max(1, len(s)) for s in o.s]
o[["pid", "split", "seen"]].to_parquet(sys.argv[2]); print(o.groupby("split").seen.describe().round(2)); print("novel (<= .2)", o.groupby("split").seen.apply(lambda s: (s <= .2).mean()).to_dict())
