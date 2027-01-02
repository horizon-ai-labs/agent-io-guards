"""Held-out test sets where several labels can apply, for the gate of that line (registered in COMPANY_STATE.md; evaluation only, never trained on, scored once per size).  .venv/bin/python zeroshot/build_evals_multi_fresh.py OUTDIR
eurlex (mteb/eurlex-multilingual, CC-BY-SA-4.0: EU laws, 21 EuroVoc fields, 10 languages), cedr (Apache-2.0, Russian, 5 emotions), toxic_pt (CC-BY-SA-4.0, Brazilian tweets, 6 kinds), kmhas (CC-BY-SA-4.0, Korean comments, 8 targets or kinds of hate), maltese_news (CC-BY-NC-SA-4.0, 17 sections),
goodreads (Apache-2.0, 17 genres of book descriptions), litcovid (Apache-2.0 copy, 7 topics). Texts without any label are kept. Format of build_evals_multi.py."""
import json, os, random, sys
import pandas as pd, pyarrow.parquet
from huggingface_hub import HfFileSystem, hf_hub_download
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); rng = random.Random(0); pick = lambda R, n: rng.sample(R, min(n, len(R))); FS = HfFileSystem()
def pq(r): return pd.read_parquet(hf_hub_download(r, next(p for p in (x.split(r + "/")[1] for x in FS.ls(f"datasets/{r}/data", detail=False)) if "/test" in p), repo_type="dataset"))


def save(name, template, labels, items):
    items = [dict(text=" ".join(t.split())[:3000], gold=sorted(int(x) for x in g), lang=l) for t, g, l in items if t.strip()]; assert all(x < len(labels) for i in items for x in i["gold"])
    json.dump(dict(template=template, labels=labels, items=items), open(f"{OUT}/{name}.json", "w"), ensure_ascii=False); print(name, len(labels), "labels", len(items), "texts", len({i["lang"] for i in items}), "languages,", round(sum(len(i["gold"]) for i in items) / len(items), 2), "labels per text")


V = {142: "politics", 143: "international relations", 144: "European Union", 145: "law", 146: "economics", 147: "trade", 148: "finance", 149: "social questions", 150: "education and communications", 151: "science", 152: "business and competition", 153: "employment and working conditions", 154: "transport", 155: "environment",
     156: "agriculture, forestry and fisheries", 157: "agri-foodstuffs", 158: "production, technology and research", 159: "energy", 160: "industry", 161: "geography", 162: "international organisations"}   # EuroVoc domains by concept number (100142 ...)
O, I = [149, 160, 148, 147, 152, 143, 156, 158, 154, 153, 142, 145, 150, 162, 159, 144, 151, 157, 161, 146, 155], []
for l in "en de fr es pl ro hu fi el lt".split():
    f = pyarrow.parquet.ParquetFile(FS.open(next(x for x in FS.ls(f"datasets/mteb/eurlex-multilingual/{l}", detail=False) if "/test" in x))); d = f.read_row_group(1).to_pandas(); I += pick([(t, g, l) for t, g in zip(d.text, d.label)], 80)
save("eurlex", "This law is about {}.", [V[x] for x in O], I)
d = pq("mteb/CEDRClassification"); save("cedr", "This text expresses {}.", ["joy", "sadness", "surprise", "fear", "anger"], pick([(t, g, "ru") for t, g in zip(d.text, d.label)], 1000))
K = dict(homophobia="homophobia", obscene="obscene language", insult="an insult", racism="racism", misogyny="misogyny", xenophobia="xenophobia"); d = pq("mteb/BrazilianToxicTweetsClassification"); save("toxic_pt", "This text contains {}.", list(K.values()), pick([(t, [list(K).index(x) for x in g], "pt") for t, g in zip(d.text, d.label)], 1000))
L = ["hate because of origin", "hate because of looks", "political hate", "profanity", "hate because of age", "hate because of gender", "hate because of race", "hate because of religion"]; d = pq("mteb/KorHateSpeechMLClassification"); save("kmhas", "This comment contains {}.", L, pick([(t, [x for x in g if x < 8], "ko") for t, g in zip(d.text, d.label)], 1000))
L = ["courts and crime", "covid", "culture", "European Union", "economy", "education", "entertainment", "environment", "health", "immigration", "international news", "opinion", "politics", "religion", "social issues", "sports", "transport"]; d = pq("mteb/MalteseNewsClassification"); save("maltese_news", "This news is about {}.", L, pick([(t, g, "mt") for t, g in zip(d.text, d.label)], 800))
L = ["History & Politics", "Health & Medicine", "Mystery & Thriller", "Arts & Design", "Self-Help & Wellness", "Sports & Recreation", "Non-Fiction", "Science Fiction & Fantasy", "Countries & Geography", "Other", "Nature & Environment", "Business & Finance", "Romance", "Philosophy & Religion", "Literature & Fiction", "Science & Technology", "Children & Young Adult", "Food & Cooking"]
d = pq("pszemraj/goodreads-bookgenres"); save("goodreads", "The genre of this book is {}.", [x for x in L if x != "Other"], pick([(f"{b}. {t}", [i - (i > 9) for i, v in enumerate(g) if v and i != 9], "en") for b, t, g in zip(d.Book, d.Description, d.Genres) if t], 900))
d = pq("KushT/LitCovid_BioCreative"); save("litcovid", "This article is about {}.", ["treatment", "diagnosis", "prevention", "disease mechanisms", "transmission", "epidemic forecasting", "a case report"], pick([(f"{t}. {a}", [i for i, v in enumerate(g) if v], "en") for t, a, g in zip(d.title, d.abstract, d.label) if t and a], 800))
