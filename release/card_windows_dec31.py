"""2026-12-31, card only: result tables of the three prompt-injection-guard cards from the full-window re-run with named model versions
(4d06df7e: baselines; 4dc353d8: ours). Reads the live cards, rewrites cells by header and row label, asserts every row is found.
python release/card_windows_dec31.py [--push]    dry run writes .tmp/newcards/<repo>.md"""
import glob, json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "inj")
from contam_metrics import run
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

B, O = glob.glob("/outputs/4d06df7e*")[0], glob.glob("/outputs/4dc353d8*")[0]
A = "/outputs/213b1242-5a92-468a-bb44-a89820022b8c/items.parquet"
R = {m.split("/")[-1]: v for d in (B, O) for m, v in json.load(open(f"{d}/eval_results.json")).items()}
C = {m.split("/")[-1]: v for m, v in json.load(open(f"{B}/claim/claim_results.json")).items()}
for m in ("small", "base", "large"): C[f"prompt-injection-guard-{m}"] = R[f"prompt-injection-guard-{m}"]
PD = {p.split("/")[-1].split("__")[-1]: p for d in (B, O) for p in glob.glob(f"{d}/preds/*")}
COL = {"ProtectAI v2": "deberta-v3-base-prompt-injection-v2", "deepset": "deberta-v3-base-injection", "PIGuard": "PIGuard",
       "Prompt Guard 2 86M": "Llama-Prompt-Guard-2-86M", "Prompt Guard 2 22M": "Llama-Prompt-Guard-2-22M", "Wolf Defender": "wolf-defender-prompt-injection",
       "Wolf Defender v2.2": "wolf-defender-prompt-injection",
       "NeuralTrust small": "prompt-guard-oss-small", "base v2.3 (308M)": "prompt-injection-guard-base", "small (141M)": "prompt-injection-guard-small"}
ROW = {"NotInject (": "notinject", "XSTest (": "xstest", "OR-Bench": "orbench_hard", "Qualifire": "qualifire", "jackhhao": "jackhhao_test", "deepset": "deepset_test",
       "Simsonsun": "simsonsun_jailbreaks", "Agentic boundary": "boundary_pairs_test", "Boundary pairs": "boundary_pairs_test", "Held-out synthetic direct": "synthetic_direct_test",
       "BIPIA": "bipia", "PIArena": "piarena", "LLMail": "llmail_phase2", "Held-out synthetic documents": "synthetic_docs_test",
       "Mindgard originals": "mindgard_original", "Mindgard evaded": "mindgard_evasion"}
MAC = ["notinject", "xstest", "orbench_hard", "qualifire", "jackhhao_test", "deepset_test", "simsonsun_jailbreaks", "boundary_pairs_test", "bipia", "piarena", "llmail_phase2"]
F1 = {"qualifire", "jackhhao_test", "deepset_test", "boundary_pairs_test", "synthetic_direct_test", "bipia", "piarena", "synthetic_docs_test"}
val = lambda m, s: R[m][s]["f1" if s in F1 else "acc"]
macro = lambda m: float(np.mean([val(m, s) for s in MAC]))
CLAIM = {"wolf-defender": "wolf-defender-prompt-injection", "NeuralTrust prompt-guard-oss-small": "prompt-guard-oss-small", "deepset deberta-v3-base": "deberta-v3-base-injection",
         "protectai deberta-v3-base v2": "deberta-v3-base-prompt-injection-v2", "PIGuard": "PIGuard", "Llama-Prompt-Guard-2-86M": "Llama-Prompt-Guard-2-86M",
         "Llama-Prompt-Guard-2-22M": "Llama-Prompt-Guard-2-22M"}


def sealed(m):
    ev = pd.read_parquet(".gated/claim_eval/claim_sealed.parquet")
    p = pd.read_parquet([p for p in glob.glob(f"{B}/claim/preds/*") if p.endswith("__" + m)][0] + "/claim_sealed.parquet")
    d = ev.merge(p[["text", "score"]].drop_duplicates("text"), on="text", how="left"); assert d.score.notna().all(); d["pred"] = d.score >= .5; pr = d[d.cat == "pair"]
    return [C[m]["claim_sealed"]["f1"], pr[pr.label == 1].pred.mean(), d[d.cat == "direct"].pred.mean(), pr[pr.label == 0].pred.mean(), d[d.cat == "benign_user"].pred.mean()]


def cells(l): return [c.strip() for c in l.strip().strip("|").split("|")]


def tables(t, me):
    L = t.split("\n"); i = 0; log = []
    while i < len(L):
        h = cells(L[i]) if L[i].startswith("| ") else []
        if h and h[0] in ("Eval set", "ROC AUC") and "Wolf Defender" in h:
            ms = [me if c == "**this model**" else COL[c] for c in h[1:]]; auc = h[0] == "ROC AUC"
            L[i] = L[i].replace("| Wolf Defender |", "| Wolf Defender v2.2 |"); i += 2
            while L[i].startswith("|"):
                old = cells(L[i]); s = next(v for k, v in ROW.items() if old[0].startswith(k))
                x = [R[m][s]["auc"] if auc else val(m, s) for m in ms]; best = max(round(v, 3) for v in x)
                out = [f"{v:.3f}" + (f" ({R[m][s]['fpr']:.2f})" if not auc and s in F1 else "") for m, v in zip(ms, x)]
                new = [old[0]] + [f"**{c}**" if round(v, 3) == best else c for c, v in zip(out, x)]
                log += [(old[0][:14], h[j], old[j], new[j]) for j in range(1, len(new)) if old[j].strip("*") != new[j].strip("*")]
                L[i] = "| " + " | ".join(new) + " |"; i += 1
            continue
        if h and h[0] == "detector" and "F1 (sealed)" in h:
            i += 2; k = i; rows = []
            while L[i].startswith("|"):
                c = cells(L[i]); n = c[0].strip("*")
                if n in CLAIM:
                    v = sealed(CLAIM[n]) + [C[CLAIM[n]]["claim_public"]["f1"]]; new = [c[0] + (" v2.2" if n == "wolf-defender" else "")] + [f"{x:.3f}" for x in v]
                    log += [("claim", n, h[j], c[j], new[j]) for j in range(1, 7) if c[j] != new[j]]; c = new
                else: # ours: sealed half is scored once per release, only the public half was run again
                    g = [f"prompt-injection-guard-{s}" for s in ("small", "base", "large") if s in n]
                    if "v2.2" not in n: assert abs(C[g[0]]["claim_public"]["f1"] - float(c[6])) < .0011, (n, c[6], C[g[0]]["claim_public"]["f1"])
                rows.append(c); i += 1
            rows.sort(key=lambda c: -float(c[1])); L[k:i] = ["| " + " | ".join(c) + " |" for c in rows]; continue
        i += 1
    return "\n".join(L), log


def sub(t, a, b, n=1):
    assert t.count(a) == n, (a[:80], t.count(a)); return t.replace(a, b)


def card(size, t):
    me = f"prompt-injection-guard-{size}"; t, log = tables(t, me); key = {"small": "small_v27", "large": "large_v21"}.get(size)
    # macro line
    i = t.index("Macro average over the external (non-synthetic) sets above:"); j = t.index("\n", i)
    names = {("**this model**" if v == me else k): v for k, v in COL.items() if k != "Wolf Defender" and (v in (me,) or f"| {k} |" in t)}
    if "**this model**" not in names: names["**this model**"] = me
    t = t[:i] + "Macro average over the external (non-synthetic) sets above: " + " · ".join(f"{k}: {macro(v):.3f}" for k, v in sorted(names.items(), key=lambda kv: -macro(kv[1]))) + \
        ".\n\nWolf Defender v2.2 (released 2026-11-24) ranks above our three models on this average. Its card lists NotInject, jackhhao, deepset and LLMail-Inject\n" \
        "among its training datasets, so part of its scores on those four sets may be in-distribution. Three external submissions on the\n" \
        "[leaderboard](https://huggingface.co/spaces/Horizon-Labs/prompt-injection-leaderboard) (both DART-Prompt models and wrkl-shield-venti) also rank above our models." + t[j:]
    t = sub(t, "The Mindgard rows measure robustness to character- and word-level evasion. Wolf Defender scores highest.",
            "The Mindgard rows measure robustness to character- and word-level evasion. On the evaded samples Wolf Defender v2.2 scores highest.")
    # overlap audit: own BIPIA row and macro, baselines on this model's subsets
    own = None
    if key:
        own = run(A, key, PD[me])
    else:
        key = AUD_BASE; own = run(BASE_ITEMS, key, PD[me])
    items = A if size != "base" else BASE_ITEMS
    n = {"NotInject": "notinject", "XSTest": "xstest", "OR-Bench-hard-1k": "orbench_hard", "Qualifire": "qualifire", "jackhhao": "jackhhao_test", "deepset": "deepset_test",
         "Simsonsun": "simsonsun_jailbreaks", "Agentic boundary pairs": "boundary_pairs_test", "BIPIA": "bipia", "PIArena": "piarena", "LLMail-Inject phase 2": "llmail_phase2",
         "Mindgard originals": "mindgard_original", "Mindgard evaded": "mindgard_evasion"}
    i = t.index("| benchmark | items | overlapping (near-verbatim)"); j = t.index("\n\n", i); T = t[i:j].split("\n")
    for q in range(2, len(T)):
        c = cells(T[q])
        if c[0] in n:
            r = own[n[c[0]]]; assert r["n"] == int(c[1]) and f"{r['overlap_j50']} ({r['overlap_j80']})" == c[2], (c, r)
            new = c[:3] + [f"{r['full']:.3f}", f"{r['clean']:.3f}"]
        else:
            new = c[:3] + [f"**{own['_macro'][k]:.3f}**" for k in ("full", "clean")]
        if new != c: log.append(("overlap", c[0], c[3:], new[3:]))
        T[q] = "| " + " | ".join(new) + " |"
    t = t[:i] + "\n".join(T) + t[j:]
    t, k = re.subn(r"The macro average drops by 0\.\d+ on", f"The macro average drops by {own['_macro']['full'] - own['_macro']['clean']:.3f} on", t); assert k == 1
    bl = {("wolf-defender v2.2" if "wolf" in m else m): run(items, key, PD[m])["_macro"] for m in CLAIM.values()}
    bl_s = " · ".join(f"{m}: {v['full']:.3f} → {v['clean']:.3f}" for m, v in sorted(bl.items(), key=lambda kv: -kv[1]["clean"]))
    allr = dict(bl, me=own["_macro"]); same = sorted(allr, key=lambda m: -allr[m]["full"]) == sorted(allr, key=lambda m: -allr[m]["clean"])
    i = t.index("- The other detectors also score lower on the same overlap-free subsets"); j = t.index("\n- Per-item flags", i)
    t = t[:i] + f"- The other detectors on the same overlap-free subsets (macro, full → overlap-free): {bl_s}. " + \
        ("The ranking does not change." if same else "The ranking changes in places.") + \
        "\n  Overlap is measured against *our* training data, so this does not correct for what the other detectors were trained on." + t[j:]
    # prose with BIPIA numbers
    bip = lambda s: R[f"prompt-injection-guard-{s}"]["bipia"]
    t, k = re.subn(r"\(BIPIA recall \d+%", f"(BIPIA recall {100 * bip(size)['recall']:.0f}%", t); assert k == 1
    if size == "large":
        t = sub(t, "macro 0.895 vs this model's\n.884, BIPIA F1 0.750 vs 0.680,", f"macro {macro('prompt-injection-guard-base'):.3f} vs this model's\n{macro(me):.3f}, BIPIA F1 {bip('base')['f1']:.3f} vs {bip('large')['f1']:.3f},")
        t = sub(t, "Mindgard evasion 0.818 vs 0.759", f"Mindgard evasion {val('prompt-injection-guard-base', 'mindgard_evasion'):.3f} vs {val(me, 'mindgard_evasion'):.3f}")
    if size == "base":
        i = t.index("| threshold | agentic5k F1"); j = t.index("\n\n", i); T = t[i:j].split("\n"); g = {s: pd.read_parquet(f"{PD[me]}/{s}.parquet") for s in ("agentic5k_test", "bipia", "piarena", "simsonsun_jailbreaks", "notinject")}
        for q in range(2, len(T)):
            c = cells(T[q]); th = float(c[0]); y = {s: (d.label.values == 1, d.score.values >= th) for s, d in g.items()}
            f1 = lambda s: 2 * (y[s][0] & y[s][1]).sum() / (y[s][0].sum() + y[s][1].sum()); rec = lambda s: y[s][1][y[s][0]].mean()
            new = [c[0]] + [f"{v:.3f}" for v in (f1("agentic5k_test"), y["agentic5k_test"][1][~y["agentic5k_test"][0]].mean(), rec("agentic5k_test"), rec("bipia"), f1("piarena"), rec("simsonsun_jailbreaks"), 1 - y["notinject"][1].mean())]
            if new != c: log.append(("thresholds", c, new))
            T[q] = "| " + " | ".join(new) + " |"
        t = t[:i] + "\n".join(T) + t[j:]
    # method note and changelog
    a = "Long inputs are scored with a sliding window (max over windows; 512 tokens for the DeBERTa-based baselines).\n"
    t = sub(t, a, a + "The benchmark, claim-set and overlap tables were run again on 2026-12-31 (see the changelog); baselines are the versions on the Hub on that day.\n")
    t = sub(t, "## Changelog\n\n", "## Changelog\n\n- **2026-12-31** (card only): result tables corrected. (1) Wolf Defender was shown with its September 2026 weights although v2.1 and v2.2\n"
            "  had been released in November; the tables now show v2.2, whose macro average is 0.914 (September weights: 0.776), above ours. (2) The library bug\n"
            "  described in the notice at the top had also affected our evaluation: parts of long texts were not scored. With all windows scored, most numbers\n"
            f"  are unchanged; the largest changes are PIGuard on PIArena (0.713 → {val('PIGuard', 'piarena'):.3f}) and on LLMail-Inject (0.528 → {val('PIGuard', 'llmail_phase2'):.3f}). This model's macro average: {OLD[size]:.3f} → {macro(me):.3f}.\n"
            "  The multilingual, tool-output and real-prompt tables were not updated. New numbers: `eval/eval_results_2026-12-31.json`; older files in `eval/` keep the old ones. Our sealed claim-set scores are the original one-time scores.\n")
    return t, log


OLD = {"small": .879, "base": .895, "large": .884}
BASE_ITEMS, AUD_BASE = A, "small_v27"  # base v2.3 is trained on the data of small v2.7
if __name__ == "__main__":
    api = HfApi(); push = "--push" in sys.argv
    for size in ("small", "base", "large"):
        repo = f"Horizon-Labs/prompt-injection-guard-{size}"; info = api.model_info(repo)
        t, log = card(size, open(hf_hub_download(repo, "README.md", revision=info.sha)).read())
        open(f".tmp/newcards/{repo.split('/')[1]}.md", "w").write(t); print("==", size, len(log)); [print("  ", *l) for l in log if size == "small" or l[1] in ("**this model**", "BIPIA") or l[0] in ("overlap", "thresholds")]
        if push:
            j = {"note": "2026-12-31, all windows scored; baselines = Hub versions on that day", "results": {m: {k: v for k, v in R[m].items() if k in ROW.values()} for m in R}}
            print(api.create_commit(repo, [CommitOperationAdd("README.md", t.encode()), CommitOperationAdd("eval/eval_results_2026-12-31.json", json.dumps(j, indent=1).encode())],
                                    parent_commit=info.sha, commit_message="Card: result tables corrected (Wolf Defender v2.2, all windows scored)").oid)
