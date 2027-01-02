"""Test sets where several labels can apply to one text (development sets; evaluation only, never trained on).  .venv/bin/python zeroshot/build_evals_multi.py OUTDIR
brighter_multi (BRIGHTER, CC-BY-4.0, 28 languages, 6 emotions, 0-6 per text), pubmed_groups (Tellurio/PubMed-MultiLabel-MeSH, CC0: 14 top-level MeSH groups), thai_news (Prachathai-67k, Apache-2.0, 12 topic tags), hotel_aspects (IndoNLU HoASA, Indonesian reviews, 9 aspects; an aspect with any opinion counts)
Format of build_evals.py, but "gold" is a list."""
import ast, glob, json, os, random, sys
import pandas as pd, pyarrow.parquet
from huggingface_hub import HfFileSystem, hf_hub_download
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); rng = random.Random(0); pick = lambda R, n: rng.sample(R, min(n, len(R))); pq = lambda r: pd.read_parquet(hf_hub_download(r, "data/test-00000-of-00001.parquet", repo_type="dataset"))


def save(name, template, labels, items):
    items = [dict(text=" ".join(t.split())[:3000], gold=g, lang=l) for t, g, l in items if t.strip()]
    json.dump(dict(template=template, labels=labels, items=items), open(f"{OUT}/{name}.json", "w"), ensure_ascii=False); print(name, len(labels), "labels", len(items), "texts", len({i["lang"] for i in items}), "languages,", round(sum(len(i["gold"]) for i in items) / len(items), 2), "labels per text")


L, I = ["anger", "disgust", "fear", "joy", "sadness", "surprise"], []
for p in sorted(glob.glob("emo7/evals/brighter_*.parquet")):
    d = pd.read_parquet(p); c = [l for l in L if l in d]   # some languages were annotated without disgust or surprise: leave those out
    if len(c) == 6: I += pick([(r["text"], [i for i, l in enumerate(L) if r[l] > 0], os.path.basename(p)[9:-8]) for r in d.to_dict("records")], 80)
save("brighter_multi", "This text expresses {}.", L, I)
G = dict(A="anatomy", B="organisms", C="diseases", D="chemicals and drugs", E="diagnostic and therapeutic techniques", F="psychiatry and psychology", G="biological phenomena and processes", H="scientific disciplines and occupations", I="social sciences, education and society", J="technology, industry and agriculture", L="information science", M="groups of people", N="health care", Z="geographic places")
d = pq("Tellurio/PubMed-MultiLabel-MeSH"); save("pubmed_groups", "This article is about {}.", list(G.values()), pick([(f"{t}. {a}", [i for i, k in enumerate(G) if m.get(k)], "en") for t, a, m in zip(d.title, d.abstract, d.mesh_roots)], 1000))
L = {"การเมือง": "politics", "สิทธิมนุษยชน": "human rights", "คุณภาพชีวิต": "quality of life", "ต่างประเทศ": "international news", "สังคม": "society", "สิ่งแวดล้อม": "environment", "เศรษฐกิจ": "economy", "วัฒนธรรม": "culture", "แรงงาน": "labour", "ความมั่นคง": "national security", "ไอซีที": "information technology", "การศึกษา": "education"}
f = pyarrow.parquet.ParquetFile(HfFileSystem().open("datasets/kornwtp/prachathai67k-tha-multilabelclassification/data/train-00002-of-00003.parquet")); d = pd.concat(f.read_row_group(i).to_pandas() for i in (0, 11, 22)); R = [(f"{t}. {b}", [i for i, k in enumerate(L) if k in ast.literal_eval(l)], "th") for t, b, l in zip(d.title, d.body_text, d.labels)]
save("thai_news", "This news is about {}.", list(L.values()), pick([r for r in R if r[1]], 700))
L = dict(ac="air conditioning", air_panas="hot water", bau="smell", kebersihan="cleanliness", linen="bed linen", service="service", sunrise_meal="breakfast", tv="television", wifi="wifi"); d = pq("kornwtp/hoasa-ind-multilabelclassification"); save("hotel_aspects", "This review mentions the {}.", list(L.values()), [(r["texts"], [i for i, k in enumerate(L) if r[k] != 1], "id") for r in d.to_dict("records")])
