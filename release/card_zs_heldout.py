"""Adds the 12 held-out sets (gate jobs of the single-pass line: small 3e47b6d7, base 6afd1034) to the live cards of the two released NLI models.  python release/card_zs_heldout.py [--push]"""
import glob, json, sys
from huggingface_hub import HfApi, hf_hub_download
L = lambda j, f: {m: {k: v.get("all", v)["acc"] for k, v in r.items() if k[0] != "_"} for m, r in json.load(open(glob.glob(f"/outputs/{j}*/{f}.json")[0])).items()}
R = {**L("6afd1034", "nli"), **L("3e47b6d7", "nli"), **L("6afd1034", "others")}; api = HfApi()
S, B, G, D = "Horizon-Labs/multilingual-zeroshot-small", "Horizon-Labs/multilingual-zeroshot-base", "knowledgator/gliclass-multilang-mini", "fastino/GLiNER2.5-multi-Decide"; assert set(R) == {S, B, G, D}
NAME = dict(snips="SNIPS voice commands (7), English", bitext="Bitext customer support (27), English", goemotions="GoEmotions (27), English", xed="XED emotions in film subtitles (8), 30+ languages", afrisenti="AfriSenti sentiment (3), African languages", medical="Medical abstracts (5), English", news_africa_swahili="Swahili news (6)", news_southasia_telugu="Telugu news (5)",
            news_southasia_gujarati="Gujarati news (3)", news_southasia_malayalam="Malayalam news (3)", news_southasia_sinhala="Sinhala news (5)", news_africa_kinnews="Kinyarwanda news (14)"); assert set(NAME) == set(R[S])
FAR = {S: ["news_southasia_gujarati", "news_southasia_malayalam", "news_southasia_sinhala", "news_africa_kinnews"]}; FAR[B] = ["news_southasia_telugu"] + FAR[S]   # not in the training data: small v2.0 has 46 languages with Telugu, base 33 without it
for me, sib, sn in ((S, B, "base"), (B, S, "small")):
    cols = [(me, "**this model**"), (sib, sn), (G, "[gliclass-multilang-mini](https://huggingface.co/knowledgator/gliclass-multilang-mini)"), (D, "[GLiNER2.5-multi-Decide](https://huggingface.co/fastino/GLiNER2.5-multi-Decide)")]
    row = lambda n, f: f"| {n} | " + " | ".join(f"**{v:.3f}**" if round(v, 3) == max(round(f(m), 3) for m, _ in cols) else f"{v:.3f}" for v in (f(m) for m, _ in cols)) + " |"
    far = FAR[me]; near = [k for k in NAME if k not in far]; avg = lambda K: lambda m: sum(R[m][k] for k in K) / len(K)
    T = "\n".join(["| Accuracy | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)] + [row(n + " °" * (k in far), lambda m, k=k: R[m][k]) for k, n in NAME.items()] + [row("Mean of the 12", avg(list(NAME))), row("Mean without °", avg(near)), row("Mean of °", avg(far))])
    sec = f"""### Twelve more sets, and where another model is better

Added January 2027. None of these sets was used to develop this model; all models ran with the same labels and templates. ° = a language that is not in our training data.

{T}

**For news topics in Gujarati, Malayalam, Sinhala or Kinyarwanda, use gliclass-multilang-mini instead.** It is ahead of this model in all four, by up to {max(R[G][k] - R[me][k] for k in far):.2f}.{" In Telugu it is slightly ahead." if me == B else ""} News in
other languages outside our training data may behave alike, so compare both on your texts. On the sets without °, this model is ahead on average. Emotion, sentiment and news-section names also occur in our training labels, as explained above (§).

"""
    t = open(hf_hub_download(me, "README.md")).read(); sha = api.model_info(me).sha; assert t.count("\n## Limitations\n") == 1 and "Twelve more sets" not in t; print("\n", me, sha, "46 languages" in t, "§" in t, "news topics work better" in t); print(sec)
    print([h for h in t.split("\n") if h.startswith("#") and not h.startswith("# {'")][:40])
    t = t.replace("\n## Limitations\n", "\n" + sec + "## Limitations\n")
    open(f".tmp/card_{me.split(chr(45))[-1]}.md", "w").write(t)
    if "--push" in sys.argv: print(api.upload_file(path_or_fileobj=t.encode(), path_in_repo="README.md", repo_id=me, parent_commit=sha, commit_message="Card: twelve more evaluation sets, weak languages named").oid)
