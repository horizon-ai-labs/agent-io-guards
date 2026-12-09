"""Zero-shot leaderboard Space: add an external submission with OUR re-run numbers (jobs 3b8ef999 standard + native, 408bf43b MTOP/CLINC).
python release/zs_leaderboard_add_submission.py MODEL SIZE COMMERCIAL NOTE"""
import glob, json, sys
import numpy as np
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
M, SIZE, COM, NOTE = sys.argv[1:5]
S = "Horizon-Labs/multilingual-zeroshot-leaderboard"; api = HfApi(); sha = api.space_info(S).sha
res = json.load(open(hf_hub_download(S, "results.json", repo_type="space", revision=sha)))
html = open(hf_hub_download(S, "index.html", repo_type="space", revision=sha)).read()
A = json.load(open(glob.glob("/outputs/3b8ef999-*/eval.json")[0]))[M]; B = json.load(open(glob.glob("/outputs/408bf43b-*/eval.json")[0]))[M]
N = json.load(open(glob.glob("/outputs/3b8ef999-*/eval_native.json")[0]))[M]; E = {**A, **B}
K = {"MASSIVE": "massive", "MTOP": "mtop", "Banking77": "banking77", "CLINC150 §": "clinc", "SIB-200 §": "sib200", "AG News §": "agnews",
     "Yahoo §": "yahoo", "Emotion §": "emotion", "SST-2 §": "sst2"}
assert all(r["model"] != M for r in res["rows"])
r = dict(model=M, size=SIZE, commercial_data=COM, **{n: E[k]["all"]["acc"] for n, k in K.items()})
r["XNLI †"] = E["xnli"]["all"]["bacc"]
r["MASSIVE native"] = float(np.mean([v["all"]["acc"] for k, v in N.items() if k.startswith("massive_native")]))
r["SIB-200 native"] = float(np.mean([v["all"]["acc"] for k, v in N.items() if k.startswith("sib200_native")]))
r["intent macro"] = (r["MASSIVE"] + r["MTOP"] + r["Banking77"] + r["CLINC150 §"]) / 4
res["rows"].append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
anchor = '<div class="wrap">'; assert html.count(anchor) == 1
html = html.replace(anchor, f'<p class="muted">{NOTE}</p>\n' + anchor)
print(api.create_commit(S, [CommitOperationAdd("results.json", json.dumps(res, indent=1).encode()), CommitOperationAdd("index.html", html.encode())],
                        repo_type="space", parent_commit=sha, commit_message=f"Add submission {M} (numbers from our re-run)").oid)
