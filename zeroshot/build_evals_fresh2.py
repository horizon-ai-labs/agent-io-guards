"""Fresh zero-shot test sets for the third attempt (v3: more languages); eval only, never trained on, scored once per size.  .venv/bin/python zeroshot/build_evals_fresh2.py OUTDIR
goemotions (Apache-2.0, 27 emotions, texts with exactly one), xed (Helsinki-NLP/XED, CC-BY-4.0: film subtitles in 30+ languages, 8 emotions, texts with exactly one; projected labels, so noisy), afrisenti (CC-BY-4.0, 3 sentiments, African languages),
news_africa_{kinnews,swahili} (MIT / CC-BY-4.0), news_southasia_{telugu,malayalam,gujarati,sinhala} (MIT), snips (Apache-2.0 copy, 7 voice intents), bitext (CDLA-Sharing-1.0, 27 customer-support intents), medical (CC-BY-SA-3.0, 5 groups of conditions)
Files with a common prefix (news_africa_, news_southasia_) count as one set. Label names come from the data cards. Same format as zeroshot/build_evals.py."""
import io, json, os, random, re, sys
import httpx, pandas as pd
from huggingface_hub import HfApi, hf_hub_download
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); rng = random.Random(0); dl = lambda r, f: hf_hub_download(r, f, repo_type="dataset"); T0 = "data/test-00000-of-00001.parquet"; pick = lambda R, n: rng.sample(R, min(n, len(R))); pq = lambda r, f: pd.read_parquet(dl(r, f))


def save(name, template, labels, items):
    items = [dict(text=" ".join(t.split())[:1500], gold=labels.index(l), lang=g) for t, l, g in items if t.strip()]
    json.dump(dict(template=template, labels=labels, items=items), open(f"{OUT}/{name}.json", "w"), ensure_ascii=False); print(name, len(labels), "labels", len(items), "texts", len({i["lang"] for i in items}), "languages")


L = re.findall(r"'\d+': (\w+)", (lambda t: t[t.find("config_name: simplified"):])(open(dl("google-research-datasets/go_emotions", "README.md")).read()))[:27]; d = pq("google-research-datasets/go_emotions", "simplified/test-00000-of-00001.parquet")
save("goemotions", "This text expresses {}.", L, pick([(t, L[l[0]], "en") for t, l in zip(d.text, d.labels) if len(l) == 1 and l[0] < 27], 1000))
E, I = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"], []; U = "https://raw.githubusercontent.com/Helsinki-NLP/XED/master/"
for p in sorted(x["path"] for x in httpx.get("https://api.github.com/repos/Helsinki-NLP/XED/git/trees/master?recursive=1", timeout=60).json()["tree"] if x["path"].endswith("tsv")):
    if p.startswith("Projections/en"): continue
    R = [x.rsplit("\t", 1) for x in httpx.get(U + p, timeout=60).text.splitlines()]; R = [(r[0], E[int(r[1]) - 1], re.split(r"[/-]", p)[1]) for r in R if len(r) == 2 and r[1].strip() in set("12345678") and len(r[0]) > 9]
    if len(R) >= 50: I += pick(R, 60)
save("xed", "This text expresses {}.", E, I)
I = []
for f in HfApi().list_repo_files("mteb/AfriSentiClassification", repo_type="dataset"):
    if "/test-" in f: d = pq("mteb/AfriSentiClassification", f); I += pick([(t, ["positive", "neutral", "negative"][int(l)], f[:3]) for t, l in zip(d.text, d.label)], 100)
save("afrisenti", "The sentiment of this text is {}.", ["positive", "neutral", "negative"], I)
L = "politics sport economy health entertainment history technology tourism culture fashion religion environment education relationships".split(); d = pq("mteb/KinNewsClassification", "kinnews_cleaned/test-00000-of-00001.parquet")
save("news_africa_kinnews", "This news is about {}.", L, pick([(t, L[int(l)], "rw") for t, l in zip(d.text, d.label)], 700))
L = ["economy", "national news", "sports", "international news", "entertainment", "health"]; d = pq("community-datasets/swahili_news", "swahili_news/test-00000-of-00001.parquet"); save("news_africa_swahili", "This news is about {}.", L, pick([(t, L[int(l)], "sw") for t, l in zip(d.text, d.label)], 700))
L = ["business", "editorial opinion", "entertainment", "national news", "sports"]; d = pq("mteb/TeluguAndhraJyotiNewsClassification", T0); save("news_southasia_telugu", "This news is about {}.", L, pick([(t, L[int(l)], "te") for t, l in zip(d.text, d.label)], 500))
for n, g in (("Malayalam", "ml"), ("Gujarati", "gu")): d = pq(f"mteb/{n}NewsClassification", T0); N = {"tech": "technology"}; I = [(t, N.get(l, l), g) for t, l in zip(d.text, d.label)]; save(f"news_southasia_{n.lower()}", "This news is about {}.", sorted({x[1] for x in I}), pick(I, 500))
L = ["politics", "business", "technology", "sports", "entertainment"]; d = pd.read_csv(dl("NLPC-UOM/Sinhala-News-Category-classification", "sinhala-news-categories.csv")).dropna(); save("news_southasia_sinhala", "This news is about {}.", L, pick([(t, L[int(l)], "si") for t, l in zip(d.comments, d.labels)], 500))
N = dict(AddToPlaylist="add a song to a playlist", BookRestaurant="book a restaurant", GetWeather="get the weather", PlayMusic="play music", RateBook="rate a book", SearchCreativeWork="search for a creative work", SearchScreeningEvent="find a movie screening")
d = pq("benayas/snips", T0); save("snips", "The user wants to {}.", list(N.values()), pick([(t, N[l], "en") for t, l in zip(d.text, d.category)], 700))
d = pd.read_csv(dl("bitext/Bitext-customer-support-llm-chatbot-training-dataset", "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"), usecols=["instruction", "intent"]).drop_duplicates("instruction"); I = [(re.sub(r"\{\{(.*?)\}\}", r"\1", t), l.replace("_", " "), "en") for t, l in zip(d.instruction, d.intent)]
save("bitext", "This request is about: {}.", sorted({x[1] for x in I}), pick(I, 1000))
L = pq("TimSchopf/medical_abstracts", "labels/train-00000-of-00001.parquet").sort_values("condition_label").condition_name.tolist(); d = pq("TimSchopf/medical_abstracts", T0)
save("medical", "This abstract is about {}.", L, pick([(t, L[int(l) - 1], "en") for t, l in zip(d.medical_abstract, d.condition_label)], 700))
