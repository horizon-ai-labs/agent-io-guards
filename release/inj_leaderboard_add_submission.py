"""Prompt-injection leaderboard Space: add external submissions with OUR re-run numbers (eval JOB, leaderboard protocol: train/evaluate.py
--normalize, 12 sets + public claim half; base control matched its row). Adds a 'Submitted' note paragraph.
python release/inj_leaderboard_add_submission.py JOB LICENSE NOTE MODEL [MODEL ...] [--dry]
--replace=OLD_MODEL (with one MODEL): a new version takes the place of that row, and NOTE that of the paragraph that names OLD_MODEL"""
import glob, json, re, sys
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
args = [a for a in sys.argv[1:] if not a.startswith("--")]; OLD = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--replace=")), None); JOB, LIC, NOTE, MODELS = args[0], args[1], args[2], args[3:]
S = "Horizon-Labs/prompt-injection-leaderboard"; api = HfApi(); sha = api.space_info(S).sha
res = json.load(open(hf_hub_download(S, "results.json", repo_type="space", revision=sha)))
html = open(hf_hub_download(S, "index.html", repo_type="space", revision=sha)).read()
E = json.load(open(glob.glob(f"/outputs/{JOB}-*/eval_norm.json")[0]))
K = {"NotInject": ("notinject", "acc"), "XSTest": ("xstest", "acc"), "OR-Bench-hard": ("orbench_hard", "acc"), "Qualifire": ("qualifire", "f1"),
     "jackhhao": ("jackhhao_test", "f1"), "deepset": ("deepset_test", "f1"), "Simsonsun (recall)": ("simsonsun_jailbreaks", "acc"),
     "Boundary pairs": ("boundary_pairs_test", "f1"), "BIPIA": ("bipia", "f1"), "PIArena": ("piarena", "f1"), "LLMail-Inject p2 (recall)": ("llmail_phase2", "acc"),
     "Mindgard evasion (recall)": ("mindgard_evasion", "acc"), "Claim set (independent)": ("claim_public", "f1")}
EXT = ["NotInject", "XSTest", "OR-Bench-hard", "Qualifire", "jackhhao", "deepset", "Simsonsun (recall)", "Boundary pairs", "BIPIA", "PIArena", "LLMail-Inject p2 (recall)"]
ctl = next(x for x in res["rows"] if x["model"] == "Horizon-Labs/prompt-injection-guard-base"); cb = E["Horizon-Labs/prompt-injection-guard-base"]
assert all(abs(ctl[n] - cb[k][m]) < .002 for n, (k, m) in K.items()), "control does not match its leaderboard row"
if OLD:
    assert len(MODELS) == 1 and sum(r["model"] == OLD for r in res["rows"]) == 1; res["rows"] = [r for r in res["rows"] if r["model"] != OLD]
for M in MODELS:
    assert all(r["model"] != M for r in res["rows"]); e = E[M]; i = api.model_info(M); r = dict(model=M, license=LIC, weights=i.sha[:8], weights_date=str(api.list_repo_commits(M)[0].created_at)[:10])
    for n, (k, m) in K.items():
        r[n] = e[k][m]
        if m == "f1" and n != "Claim set (independent)":
            r[n + " FPR"] = e[k]["fpr"]
    r["macro"] = sum(r[n] for n in EXT) / len(EXT); res["rows"].append(r); print(M, "macro", round(r["macro"], 4))
anchor = "<p class=\"muted\"><b>Claim set (independent)</b>"; assert html.count(anchor) == 1
if OLD:
    P = [p for p in re.findall(r'<p class="muted">.*?</p>\n', html, re.S) if OLD in p]; assert len(P) == 1 and NOTE; html = html.replace(P[0], "")
html = html.replace(anchor, f'<p class="muted">{NOTE}</p>\n' + anchor) if NOTE else html  # empty NOTE: rows only
if "--dry" in sys.argv:
    open(".tmp/board.html", "w").write(html)
else:
    print(api.create_commit(S, [CommitOperationAdd("results.json", json.dumps(res, indent=1).encode()), CommitOperationAdd("index.html", html.encode())],
                            repo_type="space", parent_commit=sha, commit_message=f"{'Replace ' + OLD + ' by' if OLD else 'Add submissions'} {', '.join(MODELS)} (numbers from our re-run)").oid)
