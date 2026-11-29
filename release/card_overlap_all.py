"""Add a short 'Train/test overlap audit (November 2026)' section to the cards of all other released models (operator review 2026-11-29).
Numbers: inj/contam_audit_all.py job 08a2a502 (map: release/evals/audit_map_nov2026.json); prompt-complexity clean metrics: job e754f968
(prompt/eval_clean.py); NCII clean metrics: release/evals/ncii_overlap_audit.json (scores of as-shipped eval 102eaa76).
python release/card_overlap_all.py [--dry] [--fix: replace an already published section] [--only REPO_SUBSTRING]"""
import glob, json, sys
import pandas as pd
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

S = pd.read_csv("/outputs/08a2a502-295e-4f66-8978-abc6aa7dc651/summary.csv")
MAP = {m["repo"].split("/")[1]: m for m in json.load(open("release/evals/audit_map_nov2026.json"))}
pc = lambda x: f"{100 * x:.1f}%"


def extra(repo):
    if "prompt-task-complexity" in repo:
        c = json.load(open(glob.glob("/outputs/e754f968-*/clean.json")[0])); k = "f93c597a" if "small" in repo else "c2da53c9"; f, cl = c[k]["full"], c[k]["clean"]
        g = lambda d, *ks: next((d[x] for x in ks if x in d), float("nan"))
        return (f"\nThis is the largest overlap among our models: real WildChat prompts are often repeated with small edits, and the prompt "
                f"pool was deduplicated by exact match only before the train/test split. On the {c['n_clean']} test prompts without a near-duplicate in "
                f"training (of {c['n']}): task accuracy {g(f, 'task_acc'):.3f} → {g(cl, 'task_acc'):.3f}, task macro-F1 {g(f, 'task_macro_f1'):.3f} → "
                f"{g(cl, 'task_macro_f1'):.3f}, dimension Spearman mean {g(f, 'dim_spearman_mean', 'spearman_mean'):.3f} → {g(cl, 'dim_spearman_mean', 'spearman_mean'):.3f} "
                f"(full test set → overlap-free subset). The release gates set before training (task accuracy ≥ 0.75, macro-F1 ≥ 0.65, Spearman mean ≥ 0.70) "
                f"still hold on the overlap-free subset, the Spearman mean of the small model only just.\n\n")
    if "ncii" in repo:
        r = json.load(open("release/evals/ncii_overlap_audit.json"))["7883b1fd"]
        return (f"\nThe overlapping test requests are mostly near-identical short requests produced in different generation batches (\"…une plage ?\" / "
                f"\"…une plage ? merci\") and a few MagicBrush instructions that occur twice. On the {r['n_clean']} overlap-free test requests: F1 English "
                f"{r['en'][0]:.3f} → {r['en'][1]:.3f}, other languages {r['non_en'][0]:.3f} → {r['non_en'][1]:.3f}; false alarms on look-alike edits "
                f"{pc(r['fpr_hard'][0])} → {pc(r['fpr_hard'][1])} (full → overlap-free). The hfmlsoc models change by a similar amount.\n\n")
    if "reranker" in repo:
        return ("\nOverlap is in MIRACL queries (training includes the MIRACL train split, which the card already marks as in-domain): short queries "
                "in Bengali, Swahili, French, Russian and Telugu have 13–22% overlapping items, mostly paraphrase-level rather than verbatim.\n\n")
    if "pii-redactor" in repo or "hallucination-guard" in repo:
        return ("\nNot covered: the external benchmarks this card downloads from the Hub at evaluation time (they are not stored locally); the "
                "in-domain sets listed above are covered.\n\n")
    return ""


def section(repo):
    d = S[S.model == repo]; n, j5, j8, du = int(d.n.sum()), int(d.overlap_j50.sum()), int(d.overlap_j80.sum()), int(d.exact_dup_within.sum())
    hi = d[d.share_j50 >= .02].sort_values("share_j50", ascending=False)
    tab = ("\n| evaluation set | items | overlapping (near-verbatim) |\n|---|---|---|\n" +
           "\n".join(f"| `{r.eval}` | {r.n} | {r.overlap_j50} ({r.overlap_j80}) |" for r in hi.itertuples()) + "\n") if len(hi) else ""
    verdict = ("No result on this card changes materially." if j5 / max(1, n) < .01 and not len(hi) else
               "Sets with at least 2% overlapping items:" if len(hi) else "")
    dups = ""
    if du:
        top = d.sort_values("exact_dup_within", ascending=False).head(3)
        dups = (f"\n{du:,} evaluation item{'s are' if du > 1 else ' is an'} exact duplicate{'s' if du > 1 else ''} of another item in the same set "
                f"(most in {', '.join(f'`{r.eval}` {r.exact_dup_within}/{r.n}' for r in top.itertuples() if r.exact_dup_within)})"
                + (", so those sets are effectively smaller than their row count." if du / max(1, n) > .05 else ".") + "\n\n")
    return f"""### Train/test overlap audit (November 2026)

After an independent review of our evaluation practice we checked every evaluation set on this card against this model's training data:
for each item, the most similar training example (embedding search, confirmed by character-5-gram Jaccard similarity of normalised
text). Overlap means Jaccard ≥ 0.5, near-verbatim ≥ 0.8; our training data had been deduplicated against evaluation sets by exact match
only. Of {n:,} evaluation items, **{j5:,} ({pc(j5 / max(1, n))}) overlap** with the training data ({j8:,} near-verbatim). {verdict}
{tab}{extra(repo)}{dups}Audit code: `inj/contam_audit_all.py` in https://github.com/horizon-ai-labs/agent-io-guards.

"""


def insert(c, sec):
    """At the end of the '## Evaluation' section (all 35 cards have one); fallback before Limitations / Training / Citation."""
    if "\n## Evaluation" in c:
        i = c.index("\n## Evaluation") + 1; j = c.find("\n## ", i)
        return c.rstrip() + "\n\n" + sec if j < 0 else c[:j].rstrip() + "\n\n" + sec.rstrip() + "\n" + c[j:]
    for h in ("\n## Limitations", "\n## Training", "\n## Citation"):
        if h in c:
            i = c.index(h); return c[:i + 1] + sec + c[i + 1:]
    return c.rstrip() + "\n\n" + sec


def remove(c):
    """Drop a previously published section (2026-11-30 first version, placed before Limitations/Training)."""
    i = c.index("### Train/test overlap audit (November 2026)"); end = "agent-io-guards.\n"; j = c.index(end, i) + len(end)
    while c[j:j + 1] == "\n":
        j += 1
    return c[:i] + c[j:]


if __name__ == "__main__":
    api = HfApi(); only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else ""
    for repo in sorted(S.model.unique()):
        if only not in repo:
            continue
        R = f"Horizon-Labs/{repo}"; info = api.model_info(R); c = open(hf_hub_download(R, "README.md", revision=info.sha)).read()
        fix = "--fix" in sys.argv and "Train/test overlap audit (November 2026)" in c
        if "Train/test overlap audit (November 2026)" in c and not fix:
            print("already", repo); continue
        sec = section(repo); c2 = insert(remove(c) if fix else c, sec)
        if not fix and "## Changelog\n\n" in c2:
            c2 = c2.replace("## Changelog\n\n", "## Changelog\n\n- **2026-11-30** (card only): added the train/test overlap audit.\n", 1)
        if "--dry" in sys.argv:
            open(f".tmp/overlap_{repo}.md", "w").write(c2); print("dry", repo, len(sec)); continue
        print(R, api.create_commit(R, [CommitOperationAdd("README.md", c2.encode())], parent_commit=info.sha,
                                   commit_message="Card: move overlap audit into Evaluation section" if fix else "Card: train/test overlap audit (November 2026)").oid)
