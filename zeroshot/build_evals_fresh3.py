"""Held-out test sets for the second one-choice attempt (more languages); eval only, never trained on, scored once per size.  .venv/bin/python zeroshot/build_evals_fresh3.py OUTDIR
Chosen and written down on 2027-01-02, before any model of that attempt was trained. Files with a common prefix (news_asia_, news_africa2_, news_west_, ratings_, hint3_) count as one set: 14 sets.
news_asia: Lao (CC-BY-4.0, labels in Lao), Burmese (GPL-3.0); news_africa2: Tswana (CC-BY-SA-4.0), Hausa VOA headlines (licence unknown), Emakhuwa (CC-BY-4.0); news_west: Nepali (CC-BY-SA-4.0), Armenian ILUR (Apache-2.0), Central Kurdish headlines (CC-BY-4.0);
nusa_topic, nusa_emotion (Apache-2.0, regional languages of Indonesia); indic_sentiment (CC0, 13 languages, two labels); nollysenti (CC-BY-SA-4.0, 5 languages); ratings: Slovak film and Polish shop reviews (CC-BY-SA-4.0);
ynat (Korean headlines, CC-BY-SA-4.0, labels in Korean); tnews (Chinese headlines, 15 topics); rusci (Russian abstracts, 28 fields, MIT, labels in Russian); finance_topics (MIT, 20 topics of tweets); newsgroups (20 groups, licence unknown); hint3 (ODbL, three chat bots; requests outside the bot's intents left out)
Label names come from the data cards or the files; abbreviations are written out. Same format as zeroshot/build_evals.py."""
import glob, gzip, io, json, os, random, re, sys
import httpx, pandas as pd
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); rng = random.Random(0); dl = lambda r, f: hf_hub_download(r, f, repo_type="dataset"); T0 = "data/test-00000-of-00001.parquet"; pick = lambda R, n: rng.sample(R, min(n, len(R))); pq = lambda r, f: pd.read_parquet(dl(r, f)); G = "https://raw.githubusercontent.com/"


def save(name, template, labels, items):
    seen, I = set(), []
    for t, l, g in items:
        t = " ".join(str(t).split())[:1500]
        if t and t not in seen: seen.add(t); I.append(dict(text=t, gold=labels.index(l), lang=g))
    json.dump(dict(template=template, labels=labels, items=I), open(f"{OUT}/{name}.json", "w"), ensure_ascii=False); print(name, len(labels), "labels", len(I), "texts", len({i["lang"] for i in I}), "languages")


N = "This news is about {}."; names = lambda I: sorted({x[1] for x in I})
d = pq("wannaphong/LaoNewsClassification", T0); I = [(f"{a}\n{t}", l, "lo") for a, t, l in zip(d.title, d.text, d.category)]; save("news_asia_lao", N, names(I), pick(I, 700))
L = ["sport", "politics", "business", "entertainment"]; d = pq("ayehninnkhine/myanmar_news", "data/train-00000-of-00001.parquet"); save("news_asia_burmese", N, L, pick([(t, L[int(l)], "my") for t, l in zip(d.text, d.category)], 700))
W = dict(economy_business_and_finance="economy, business and finance", crime_law_and_justice="crime, law and justice", religion_and_belief="religion and belief", arts_culture_entertainment_and_media="arts, culture, entertainment and media", disaster_accident_and_emergency_incident="disasters, accidents and emergencies")
d = pd.read_csv(dl("dsfsi/daily-news-dikgang", "daily-news-dikgang-test.tsv"), sep="\t"); I = [(f"{a}\n{t}", W.get(l, l), "tn") for a, t, l in zip(d.title, d.text, d.orig_label)]; save("news_africa2_tswana", N, names(I), I)
L = ["Africa", "health", "Nigeria", "politics", "world"]; d = pq("UdS-LSV/hausa_voa_topics", T0); save("news_africa2_hausa", N, L, [(t, L[int(l)], "ha") for t, l in zip(d.news_title, d.label)])
W = dict(desporto="sports", cultura="culture", politica="politics", economia="economy", mundo="world", saude="health", sociedade="society"); d = pd.read_json(dl("LIACC/Emakhuwa-News-Topic-Classification", "dataset-final.json")); d = d[d.split == "test"]; save("news_africa2_emakhuwa", N, list(W.values()), [(t, W[l], "vmw") for t, l in zip(d.content, d.category)])
L = ["business", "entertainment", "sports"]; d = pq("mteb/NepaliNewsClassification", T0); save("news_west_nepali", N, L, pick([(t, L[int(l)], "ne") for t, l in zip(d.text, d.label)], 700))
F = [f for f in HfApi().list_repo_files("Karavet/ILUR-news-text-classification-corpus", repo_type="dataset") if "/test/" in f and f.endswith(".txt")]; F = rng.sample(sorted(F), 600); I = []
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(8) as x: I = [(open(p, encoding="utf-8").read(), f.split("/")[-2], "hy") for p, f in zip(x.map(lambda f: dl("Karavet/ILUR-news-text-classification-corpus", f), F), F)]
save("news_west_armenian", N, names(I), I)
d = pq("nazimali/kurdish-news-headlines", "data/train-00015-of-00018.parquet"); I = [(t, l, "ckb") for t, l in zip(d.text, d.label)]; save("news_west_kurdish", N, names(I), pick(I, 700))
for k, t in (("topic", "This text is about {}."), ("emot", "This text expresses {}.")):
    I = []
    for g in "bew btk bug jav mad mak min mui rej sun".split():
        r = httpx.get(f"{G}IndoNLP/nusa-writes/main/data/nusa_alinea-{k}-{g}-test.csv", timeout=60)
        if r.status_code == 200: d = pd.read_csv(io.StringIO(r.text)); I += pick([(t_, {"leisures": "leisure", "disgusted": "disgust", "sad": "sadness", "happy": "happiness", "angry": "anger"}.get(l, l), g) for t_, l in zip(d.text, d.label)], 150)
    save("nusa_" + {"topic": "topic", "emot": "emotion"}[k], t, names(I), I)
I = []
for f in HfApi().list_repo_files("mteb/IndicSentiment", repo_type="dataset"):
    if f.startswith("test/"): R = [json.loads(x) for x in gzip.open(dl("mteb/IndicSentiment", f), "rt")]; I += pick([(r["INDIC REVIEW"], r["LABEL"].lower(), f[5:7]) for r in R if r.get("LABEL") in ("Positive", "Negative") and r.get("INDIC REVIEW")], 120)
save("indic_sentiment", "The sentiment of this review is {}.", ["positive", "negative"], I)
I = []
for g in "en ha ig pcm yo".split(): d = pd.read_csv(dl("Davlan/nollysenti", f"{g}/test.tsv"), sep="\t"); c = [x for x in d.columns if x.endswith("review")][0]; I += pick([(t, l, g) for t, l in zip(d[c], d.sentiment)], 200)
save("nollysenti", "The sentiment of this film review is {}.", ["positive", "negative"], I)
L = ["terrible", "bad", "below average", "average", "good", "excellent"]; d = pq("mteb/CSFDSKMovieReviewSentimentClassification", T0); save("ratings_slovak", "The reviewer thinks the film is {}.", L, pick([(t, L[int(l)], "sk") for t, l in zip(d.text, d.label)], 700))
L = ["very bad", "bad", "average", "good", "very good"]; d = pq("mteb/AllegroReviews", T0); save("ratings_polish", "The customer thinks the product is {}.", L, pick([(t, L[int(float(l)) - 1], "pl") for t, l in zip(d.text, d.label)], 700))
d = pd.read_csv(dl("KimuGenie/YNAT", "test.csv")); I = [(t, l, "ko") for t, l in zip(d.input_text, d.predefined_news_category)]; save("ynat", N, names(I), pick(I, 1000))
W = dict(story="stories", culture="culture", entertainment="entertainment", sports="sports", finance="finance", house="real estate", car="cars", edu="education", tech="technology", military="military", travel="travel", world="world news", stock="stock market", agriculture="agriculture", game="games")
I = [(r["sentence"], W[r["label_desc"][5:]], "zh") for r in map(json.loads, open(dl("fenffef/tnews", "dev.json"))) if r["label_desc"][5:] in W]; save("tnews", N, list(W.values()), pick(I, 1000))
I = [(r["text"], r["label_text"], "ru") for r in map(json.loads, open(dl("ai-forever/ru-scibench-grnti-classification", "test.jsonl")))]; save("rusci", "This text is about {}.", names(I), pick(I, 1000))
L = re.findall(r'"LABEL_\d+": "(.*?)"', open(dl("zeroshot/twitter-financial-news-topic", "README.md")).read())[:20]; L = [x.replace(" | ", " or ") for x in L]; d = pd.read_csv(dl("zeroshot/twitter-financial-news-topic", "topic_valid.csv")); save("finance_topics", "This tweet is about {}.", L, pick([(t, L[int(l)], "en") for t, l in zip(d.text, d.label)], 1000))
W = {"alt.atheism": "atheism", "comp.graphics": "computer graphics", "comp.os.ms-windows.misc": "Microsoft Windows", "comp.sys.ibm.pc.hardware": "PC hardware", "comp.sys.mac.hardware": "Mac hardware", "comp.windows.x": "the X Window System", "misc.forsale": "items for sale", "rec.autos": "cars", "rec.motorcycles": "motorcycles", "rec.sport.baseball": "baseball", "rec.sport.hockey": "hockey",
     "sci.crypt": "cryptography", "sci.electronics": "electronics", "sci.med": "medicine", "sci.space": "space", "soc.religion.christian": "Christianity", "talk.politics.guns": "gun politics", "talk.politics.mideast": "Middle East politics", "talk.politics.misc": "politics in general", "talk.religion.misc": "religion in general"}
I = [(r["text"], W[r["label_text"]], "en") for r in map(json.loads, open(dl("SetFit/20_newsgroups", "test.jsonl"))) if r["text"].strip()]; save("newsgroups", "This post is about {}.", list(W.values()), pick(I, 1000))
for b in ("curekart", "powerplay11", "sofmattress"):
    d = pd.read_csv(io.StringIO(httpx.get(f"{G}hellohaptik/HINT3/master/dataset/v1/test/{b}_test.csv", timeout=60).text)); I = [(t, {"EMI": "pay in monthly instalments", "COD": "cash on delivery", "LEAD_GEN": "interested in buying"}.get(l, l.replace("_", " ").lower()), "en") for t, l in zip(d.sentence, d.label) if l != "NO_NODES_DETECTED"]; save(f"hint3_{b}", "This message is about: {}.", names(I), I)
