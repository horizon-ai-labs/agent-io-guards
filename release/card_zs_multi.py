"""Adds the seven sets where several labels can apply (gate jobs of the several-labels line: small 686e9164, base 3fdaf602) to the live cards of the two released NLI models.  python release/card_zs_multi.py [--push]"""
import glob, json, sys
from huggingface_hub import HfApi, hf_hub_download
L = lambda j, f: json.load(open(glob.glob(f"/outputs/{j}*/{f}.json")[0])); R = {**L("686e9164", "nli"), **L("3fdaf602", "nli"), **L("3fdaf602", "others")}; api = HfApi()
S, B, G, D = "Horizon-Labs/multilingual-zeroshot-small", "Horizon-Labs/multilingual-zeroshot-base", "knowledgator/gliclass-multilang-mini", "fastino/GLiNER2.5-multi-Decide"; assert set(R) == {S, B, G, D}
NAME = dict(eurlex="EU laws, subject fields (21), 10 languages", litcovid="LitCovid article topics (7), English", goodreads="Book genres (17), English", maltese_news="Maltese news sections (17)", cedr="CEDR emotions (5), Russian", kmhas="K-MHaS hate speech (8), Korean", toxic_pt="Toxic tweets (6), Brazilian Portuguese")
assert all(set(NAME) == {k for k in r if k[0] != "_"} for r in R.values())
for me, sib, sn in ((S, B, "base"), (B, S, "small")):
    cols = [(me, "**this model**"), (sib, sn), (G, "gliclass-multilang-mini"), (D, "GLiNER2.5-multi-Decide")]
    val = lambda m, k, x: R[m][k][x] if k else sum(R[m][q][x] for q in NAME) / len(NAME)
    def cell(k):
        best = [max(round(val(m, k, x), 3) for m, _ in cols) for x in ("f1_50", "ap_label")]
        return " | ".join(" / ".join(f"**{v:.3f}**" if round(v, 3) == b else f"{v:.3f}" for v, b in zip((val(m, k, "f1_50"), val(m, k, "ap_label")), best)) for m, _ in cols)
    T = "\n".join(["| F1 at 0.5 / average precision | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)] + [f"| {n} | {cell(k)} |" for k, n in NAME.items()] + [f"| Mean of the 7 | {cell(None)} |"])
    sec = f"""### Several labels per text (`multi_label=True`)

Added January 2027. Seven sets where a text can have several labels or none, 800 to 1,000 texts each; all models ran with the same labels: ours with a template per set (e.g. "This law is about {{}}."), the other two through their own libraries in their several-label mode.
F1 at 0.5 is micro-F1 when every label scoring 0.5 or more is assigned. Average precision is computed per label and then averaged: it measures the ranking, whatever the threshold.

{T}

**If several labels can apply, try gliclass-multilang-mini first:** it is ahead of this model on average in both columns. The absolute level is low for every model here, lowest on hate speech and toxicity,
so none of them should moderate content on its own. Choose the threshold on your own texts. Book genres and Maltese sections have noisy reference labels. None of the sets was used to develop this model; we did not check its training texts for overlap with them.

"""
    f1, ap = (val(G, None, x) - val(me, None, x) for x in ("f1_50", "ap_label")); assert f1 > 0 and ap > 0
    t = open(hf_hub_download(me, "README.md")).read(); sha = api.model_info(me).sha; assert t.count("\n## Limitations\n") == 1 and "Several labels per text" not in t and "Twelve more sets" in t
    print(me, sha); print(sec); t = t.replace("\n## Limitations\n", "\n" + sec + "## Limitations\n")
    if "--push" in sys.argv: print(api.upload_file(path_or_fileobj=t.encode(), path_in_repo="README.md", repo_id=me, parent_commit=sha, commit_message="Card: several labels per text, where another model is better").oid)
