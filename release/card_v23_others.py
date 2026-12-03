"""Small and large injection cards after base v2.3 (2026-12-03): base column -> v2.3 (as-shipped eval fc17bf0b), macro line, third-party and
real-prompt rows, claim-set row (v2.3 scored once), large's 'Which size?' paragraph, changelog line. README only.
python release/card_v23_others.py [--dry]"""
import glob, json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "inj"); sys.path.insert(0, "release")
import card_v26_small as C
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

REL, X = glob.glob("/outputs/fc17bf0b-*")[0], glob.glob("/outputs/2b432890-*")[0]
one = lambda f: list(json.load(open(f)).values())[0]
E = one(f"{REL}/eval_results.json"); MAC = sum(E[s][k] for s, k in C.EXT) / len(C.EXT); f3 = C.f3
CL = json.load(open("release/evals/inj_claim_base_v23.json")); s = CL["sealed"]
xp = glob.glob(f"{X}/preds/*")[0]; tr = pd.read_parquet(f"{xp}/tr_pi_full.parquet"); ja = pd.read_parquet(f"{xp}/ja_indirect_doc.parquet")
y, sc = tr.label.values, tr.score.values; ben = tr[y == 0]; ti = np.array([C.sub.get(x) == "task_instruction" for x in C.tr.text[y == 0]])
TR = (C.roc(y, sc), (sc[y == 1] >= .5).mean(), (ben.score >= .5).mean(), (ben.score.values[ti] >= .5).mean(), (ja.score >= .5).mean())
B = one(f"{X}/benign/fpr.json"); pcb = C.pcb
a5 = pd.read_parquet(f"{glob.glob(f'{REL}/preds/*')[0]}/agentic5k_test.parquet"); A5FPR = ((a5.score >= .5) & (a5.label == 0)).sum() / (a5.label == 0).sum()


def cellval(label):
    if label in C.AUC:
        return f3(E[C.AUC[label]]["auc"])
    for pre, (k, m) in C.ROWS.items():
        if label.startswith(pre):
            return f"{f3(E[k]['f1'])} ({E[k]['fpr']:.2f})" if m == "f1" else f3(E[k]["acc"])


def patch_col(t):
    out, idx = [], None
    for line in t.split("\n"):
        if line.startswith("| Eval set") or line.startswith("| ROC AUC"):
            cells = [c.strip() for c in line.strip("|").split("|")]; idx = cells.index("base (308M)") if "base (308M)" in cells else None
            if idx is not None:
                cells[idx] = "base v2.3 (308M)"; line = "| " + " | ".join(cells) + " |"
        elif idx is not None and line.startswith("| ") and "|---" not in line:
            cells = [c.strip() for c in line.strip("|").split("|")]; v = cellval(cells[0])
            if v is not None:
                cells[idx] = v; cells = [cells[0]] + C.rebold(cells[1:]); line = "| " + " | ".join(cells) + " |"
        elif not line.startswith("|"):
            idx = None if line.strip() else idx
        out.append(line)
    return "\n".join(out)


def patch_macro(t):
    i = t.index("Macro average over the external (non-synthetic) sets above: "); j = t.index("\n", i)
    items = [x.strip().rstrip(".") for x in t[i:j].split(": ", 1)[1].split(" · ")]
    d = {x.rsplit(": ", 1)[0]: float(x.rsplit(": ", 1)[1]) for x in items}; d.pop("base (308M)"); d["base v2.3 (308M)"] = MAC
    return t[:i] + "Macro average over the external (non-synthetic) sets above: " + " · ".join(f"{k}: {v:.3f}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) + "." + t[j:]


def patch(t, size):
    H0 = [l for l in t.splitlines() if l.startswith("## ")]
    t = patch_col(t); t = patch_macro(t)
    old = "| **Horizon-Labs/prompt-injection-guard-base (v2.2)** | 0.917 | 0.85 | 0.178 | 0.48 | 0.95 |"; assert old in t
    t = t.replace(old, f"| **Horizon-Labs/prompt-injection-guard-base (v2.3)** | {TR[0]:.3f} | {TR[1]:.2f} | {TR[2]:.3f} | {TR[3]:.2f} | {TR[4]:.2f} |")
    old = "| Horizon-Labs base | 0.976 | 0.985 | 0.957 | 0.005 | 0.031 | 0.978 |"; assert old in t
    t = t.replace(old, f"| Horizon-Labs base v2.3 | {s['f1']:.3f} | {s['inj_doc_recall']:.3f} | {s['direct_recall']:.3f} | {s['clean_doc_fpr']:.3f} | {s['benign_user_fpr']:.3f} | {CL['public']['f1']:.3f} |")
    if size == "small":
        old = "| [base](https://huggingface.co/Horizon-Labs/prompt-injection-guard-base) (v2.2) | 0.4% / 0.09% | 0.08% / 0.01% | 2.3% / 0.5% | 4.2% / 1.0% | 1.8% / 0.0% |"
        assert old in t
        t = t.replace(old, f"| [base](https://huggingface.co/Horizon-Labs/prompt-injection-guard-base) (v2.3) | {pcb(B['overall']['fpr50'])} / {pcb(B['overall']['fpr90'])} | "
                           f"{pcb(B['by_src']['aya']['fpr50'])} / {pcb(B['by_src']['aya']['fpr90'])} | {pcb(B['by_src']['oasst2']['fpr50'])} / {pcb(B['by_src']['oasst2']['fpr90'])} | "
                           f"{pcb(B['per_lang']['en']['fpr50'])} / {pcb(B['per_lang']['en']['fpr90'])} | {pcb(B['per_lang']['pt']['fpr50'])} / {pcb(B['per_lang']['pt']['fpr90'])} |")
        old = "| | small v2.7 (this version) | small v2.6 | small v2.3 | base v2.2 | large v2.1 |"; assert old in t
        i = t.index(old); j = t.index("\n\n", i)
        t = t[:j] + ("\n\n- [Base v2.3](https://huggingface.co/Horizon-Labs/prompt-injection-guard-base) (2026-12-03) is trained on the same data as this "
                     "version; its card has the same rows (held-out terse lines flagged: 1.2%).") + t[j:]
    if size == "large":
        i = t.index("**Which size?**"); j = t.index("\n\n", i)
        t = t[:i] + f"""**Which size?** Large (this model) is trained on the v2 data with a bigger backbone. Base v2.3 (December 2026) is trained on newer data
(the data of small v2.7, with agent tool-output hard negatives) and now scores higher on most sets: macro {MAC:.3f} vs this model's
.884, BIPIA F1 {E['bipia']['f1']:.3f} vs 0.680, Simsonsun {E['simsonsun_jailbreaks']['acc']:.3f} vs 0.766, Mindgard evasion {E['mindgard_evasion']['acc']:.3f} vs 0.759, and far fewer
false alarms on terse tool output (1.2% vs 51.8% of held-out status lines). Large stays slightly better on agentic5k (F1 0.899 vs
{E['agentic5k_test']['f1']:.3f}; false-positive rate 0.24 vs {A5FPR:.2f}). For most uses, including agent pipelines and CPU, pick base.""" + t[j:]
    t = t.replace("## Changelog\n\n", "## Changelog\n\n- **2026-12-03** (card only): base moved to v2.3 (base column, macro line, claim-set, third-party"
                  + (" and real-prompt rows updated).\n" if size == "small" else " rows and 'Which size?' updated).\n"), 1)
    assert [l for l in t.splitlines() if l.startswith("## ")] == H0
    return t


if __name__ == "__main__":
    api = HfApi()
    for size in ("small", "large"):
        R = f"Horizon-Labs/prompt-injection-guard-{size}"; info = api.model_info(R)
        t = patch(open(hf_hub_download(R, "README.md", revision=info.sha)).read(), size); open(f".tmp/inj_{size}_basev23.md", "w").write(t)
        if "--dry" in sys.argv:
            print(size, "ok", len(t)); continue
        print(R, api.create_commit(R, [CommitOperationAdd("README.md", t.encode())], parent_commit=info.sha,
                                   commit_message="Card: base moved to v2.3").oid)
