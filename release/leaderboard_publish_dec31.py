"""2026-12-31: publish the rebuilt leaderboard (.tmp/lb_new.json from leaderboard_rebuild_dec31.py): revision per row, snapshot date, dated correction.
python release/leaderboard_publish_dec31.py [--push]"""
import json, sys
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
S = "Horizon-Labs/prompt-injection-leaderboard"; api = HfApi(); info = api.space_info(S)
g = lambda f: open(hf_hub_download(S, f, repo_type="space", revision=info.sha)).read()
L = json.load(open(".tmp/lb_new.json")); t = g("index.html"); old = {r["model"]: r["macro"] for r in json.loads(g("results.json"))["rows"]}
VER = {"patronus-studio/wolf-defender-prompt-injection": "v2.2", "Horizon-Labs/prompt-injection-guard-small": "v2.7", "Horizon-Labs/prompt-injection-guard-base": "v2.3", "Horizon-Labs/prompt-injection-guard-large": "v2.1"}
for r in L["rows"]:
    p = api.get_paths_info(r["model"], ["model.safetensors"], expand=True); r["weights"] = p[0].last_commit.oid[:8]; r["weights_date"] = str(p[0].last_commit.date)[:10]
    if r["model"] in VER: r["version"] = VER[r["model"]]
    print(r["model"], r["weights"], r["weights_date"], r.get("version"), round(old[r["model"]], 3), round(r["macro"], 3))
rank = [r["model"].split("/")[1] for r in sorted(L["rows"], key=lambda r: -r["macro"])]; assert rank[:4] == ["wolf-defender-prompt-injection", "DART-Prompt", "wrkl-shield-venti", "DART-Prompt-308M"]


def sub(a, b):
    global t; assert t.count(a) == 1, a; t = t.replace(a, b)


sub("Snapshot: 2026-09-23.</p>", """Snapshot: 2026-12-31; the weights commit of every model is in the tooltip of its name and in <a href="results.json">results.json</a>.</p>
<p class="muted"><b>Correction, 2026-12-31.</b> All rows were run again. (1) Wolf Defender had been shown with its September 2026 weights although v2.1 and v2.2 were released in November. The row now shows v2.2: macro average 0.914 instead of 0.776, the highest on this page. Its card lists NotInject, jackhhao, deepset and LLMail-Inject among its training datasets, so part of its scores on those sets may be in-distribution. (2) A bug in the <code>tokenizers</code> library (<a href="https://github.com/huggingface/tokenizers/issues/2091">#2091</a>, versions 0.23.1 and 0.23.2) had dropped parts of long texts, so they were not scored. With all windows scored, PIGuard gains most (PIArena 0.713 to 0.801, LLMail-Inject 0.528 to 0.580, macro 0.793 to 0.807); every other macro average changes by at most 0.007.</p>""")
sub("Both now rank above our models on the macro average.", "Both rank above our models on the macro average.")
sub("venti ranks second on the macro average, with a mean FPR of 0.13; read the two columns together.", "venti ranks third on the macro average (second until the correction of the same day), with a mean FPR of 0.17; read the two columns together.")
sub('return `<td><a href="https://huggingface.co/${v}">${v}</a></td>`;', 'return `<td title="weights ${r.weights}, ${r.weights_date}"><a href="https://huggingface.co/${v}">${v}</a>${r.version?` <span class="muted">${r.version}</span>`:""}</td>`;')
d = max(abs(r["macro"] - old[r["model"]]) for r in L["rows"] if "wolf" not in r["model"] and "PIGuard" not in r["model"]); print("max other change", d); assert d < .0075
f = [r[s + " FPR"] for r in L["rows"] if r["model"].endswith("venti") for s, _, m in L["sets"] if m == "f1" and s + " FPR" in r]; print("venti FPR", sum(f) / len(f))
open(".tmp/lb_index.html", "w").write(t)
if "--push" in sys.argv:
    print(api.create_commit(S, [CommitOperationAdd("index.html", t.encode()), CommitOperationAdd("results.json", json.dumps(L, indent=1).encode())], repo_type="space", parent_commit=info.sha,
                            commit_message="All rows run again: Wolf Defender v2.2, all windows of long texts scored; weights commit per row").oid)
