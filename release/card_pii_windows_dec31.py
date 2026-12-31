"""2026-12-31, card only: result tables of the two pii-redactor cards from the full-window re-run (1faa9b56: external and own sets; 9edf24ae: ar, fr, ko, tr).
python release/card_pii_windows_dec31.py [--push]    dry run writes .tmp/newcards/<repo>.md"""
import glob, json, re, sys
import numpy as np
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

N = {}
for f in ("1faa9b56*/pii_eval.json", "1faa9b56*/pii_eval2.json"):
    for m, v in json.load(open(glob.glob("/outputs/" + f)[0])).items(): N.setdefault(m, {}).update(v)
M4 = json.load(open(glob.glob("/outputs/9edf24ae*/pii_eval.json")[0]))
COL = {"base (308M)": "Horizon-Labs/pii-redactor-base", "small (141M)": "Horizon-Labs/pii-redactor-small", "OpenAI Privacy Filter (1.5B)": "openai/privacy-filter",
       "gravitee bert-small": "gravitee-io/bert-small-pii-detection", "OpenMed PII Small 44M": "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"}
ROW = {"RedactionBench": "redactionbench", "TonicAI": "privacy_bench", "TAB": "tab_echr", "Russian": "ru_pii_benchmark", "Secrets": "ours_synthetic_pii", "Card numbers": "ours_synthetic_payment"}
IND = {"OpenPII": "ours_openpii", "Nemotron": "ours_nemotron", "Gretel": "ours_gretel"}
S4 = ["ar_pii_eval", "fr_pii_bench", "ko_kdpii", "tr_kvkk"]; EXT = ["redactionbench", "privacy_bench", "tab_echr", "ru_pii_benchmark"]
cells = lambda l: [c.strip() for c in l.strip().strip("|").split("|")]
mean = lambda m, S, D: float(np.mean([D[m][s]["redact_f1"] for s in S]))


def sub(t, a, b): assert t.count(a) == 1, (a[:90], t.count(a)); return t.replace(a, b)


def card(size, t):
    me = f"Horizon-Labs/pii-redactor-{size}"; L = t.split("\n"); log = []; i = 0; seen = 0
    while i < len(L):
        h = cells(L[i]) if L[i].startswith("| ") else []
        if h and h[0] == "Benchmark":
            ms = [me if c == "**this model**" else COL[c] for c in h[1:]]; f1 = seen == 1; seen += 1; i += 2
            while L[i].startswith("|"):
                c = cells(L[i]); s = next(v for k, v in ROW.items() if c[0].startswith(k)); x = [N[m][s] for m in ms]
                if f1:
                    b = max(round(y["redact_f1"], 3) for y in x); new = [f"**{y['redact_f1']:.3f}**" if round(y["redact_f1"], 3) == b else f"{y['redact_f1']:.3f}" for y in x]
                else: new = [f"{y['redact_recall']:.2f} / {y['redact_precision']:.2f}" for y in x]
                log += [(s, h[j + 1], c[j + 1], new[j]) for j in range(len(new)) if c[j + 1] != new[j]]
                L[i] = "| " + " | ".join([c[0]] + new) + " |"; i += 1
            continue
        if h and h[0] == "model" and h[1] == "mean redaction F1":
            i += 2; k = i; R = []
            while L[i].startswith("|"):
                c = cells(L[i]); m = next(m for m in M4 if m in c[0]); v = mean(m, S4, M4)
                new = [c[0], f"{v:.3f}"] + [f"{M4[m][s]['redact_f1']:.3f} ({M4[m][s]['redact_recall']:.2f} / {M4[m][s]['redact_precision']:.2f})" for s in S4]
                log += [("4lang", m, c[j], new[j]) for j in range(1, 6) if c[j] != new[j]]; R.append((v, new)); i += 1
            assert len(R) == 6; R.sort(key=lambda r: -r[0]); L[k:i] = ["| " + " | ".join(r) + " |" for _, r in R]; rank = [r[0] for _, r in R]; continue
        if h and h[0] == "Held-out set":
            i += 2
            while L[i].startswith("|"):
                c = cells(L[i]); s = next(v for k, v in IND.items() if c[0].startswith(k)); y = N[me][s]; print("   in-distribution", c, round(y["redact_recall"], 3), round(y["redact_precision"], 3)); i += 1
            continue
        i += 1
    t = "\n".join(L); print("   four-language ranking", rank)
    ext = {m: mean(m, EXT, N) for m in COL.values()}; order = sorted(ext, key=lambda m: -ext[m]); print("   external means", {m: round(ext[m], 3) for m in order})
    short = {v: k for k, v in COL.items()}; short[me] = "**this model**"
    a = "\nReading this table:\n"
    t = sub(t, a, "\nMean redaction F1 over the four external benchmarks: " + " · ".join(f"{short[m]}: {ext[m]:.3f}" for m in order) + ".\n" + a)
    i = t.index("- RedactionBench marks a lot as mandatory"); j = t.index("- Privacy-Bench (email threads):", i); best = max(COL.values(), key=lambda m: N[m]["redactionbench"]["redact_f1"])
    t = t[:i] + READ + t[j:]
    return t, log


READ = ("- RedactionBench has the longest documents. Until 2026-12-31 this card showed much lower numbers for every model on it, because most of the text had\n"
        "  not been scored (see the changelog). With all text scored, OpenAI's Privacy Filter is clearly the best model on this benchmark,\n"
        "  and OpenMed's 44M model (highest recall, lower precision) is also ahead of both of ours.\n")
OLDM = {"small": "0.678", "base": "0.694"}
LOG = """- **2026-12-31** (card only): the external, four-language and own-set tables were computed again. A library bug (see the notice at the top) had
  dropped parts of long documents in our evaluation, for every model. RedactionBench changes a lot ({me0} → {me1} for this model, 0.186 → {pf1}
  for OpenAI's Privacy Filter, which now ranks first there; this card had shown our models ahead). TAB changes too (Privacy Filter 0.544 → {tab1}). Other cells move by 0.03 or less, almost all in favour of the other models.
"""
if __name__ == "__main__":
    api = HfApi()
    for size in ("small", "base"):
        repo = f"Horizon-Labs/pii-redactor-{size}"; info = api.model_info(repo); old = open(hf_hub_download(repo, "README.md", revision=info.sha)).read(); print("==", size)
        t, log = card(size, old); [print("  ", *l) for l in log]
        pf = N["openai/privacy-filter"]; assert pf["redactionbench"]["redact_f1"] == max(N[m]["redactionbench"]["redact_f1"] for m in COL.values())
        t = sub(t, "## Changelog\n\n", "## Changelog\n\n" + LOG.format(me0={"small": "0.351", "base": "0.306"}[size], me1=f"{N[repo]['redactionbench']['redact_f1']:.3f}", pf1=f"{pf['redactionbench']['redact_f1']:.3f}", tab1=f"{pf['tab_echr']['redact_f1']:.3f}"))
        if size == "small":
            t = sub(t, "with the external mean redaction F1 unchanged (0.678 vs 0.678).", "with the external mean redaction F1 unchanged (0.678 vs 0.678; the means in this section are from before the evaluation fix of 2026-12-31 and are only comparable with each other).")
        else:
            t = sub(t, "over two seeds vs 0.694), so we kept v1.0.", "over two seeds vs 0.694; these means are from before the evaluation fix of 2026-12-31 and are only comparable with each other), so we kept v1.0.")
        open(f".tmp/newcards/pii-redactor-{size}.md", "w").write(t)
        if "--push" in sys.argv:
            j = {"note": "2026-12-31, all windows scored", "results": N, "ar_fr_ko_tr": M4}
            print(api.create_commit(repo, [CommitOperationAdd("README.md", t.encode()), CommitOperationAdd("eval/eval_results_2026-12-31.json", json.dumps(j, indent=1).encode())],
                                    parent_commit=info.sha, commit_message="Card: result tables corrected (all windows of long documents scored)").oid)
