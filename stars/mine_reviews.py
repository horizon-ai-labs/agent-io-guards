"""Product 29 training text: REAL review-like lines from FineWeb-2 / FineWeb (ODC-BY) in the 37 model languages of tox/mine_fw2.py.
A document qualifies when its URL looks like a review page (review words in many languages, also percent-encoded, or review platforms);
its lines of 40-2000 characters that our language-detection-small assigns to the language become candidates (up to NCAND per language,
at most PER_URL lines per page). The teacher (stars/teacher_stars.py label) decides which are reviews and their star distribution.
GPU job: python stars/mine_reviews.py OUT_DIR   env NCAND=20000 PER_URL=20 [LANGS=deu_Latn,...]  -> OUT_DIR/cand.parquet (text, lang, fw_lang, url)"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import numpy as np, pandas as pd, torch
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoModelForSequenceClassification, AutoTokenizer

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
NCAND, PER_URL = int(os.environ.get("NCAND", 20000)), int(os.environ.get("PER_URL", 20))
L = {"eng_Latn": "en", "amh_Ethi": "am", "arb_Arab": "ar", "hin_Latn": "hin", "cmn_Hani": "zh", "heb_Hebr": "he", "tat_Cyrl": "tt",
     "ukr_Cyrl": "uk", "jpn_Jpan": "ja", "ita_Latn": "it", "deu_Latn": "de", "fra_Latn": "fr", "spa_Latn": "es", "por_Latn": "pt",
     "rus_Cyrl": "ru", "hin_Deva": "hi", "nld_Latn": "nl", "pol_Latn": "pl", "ces_Latn": "cs", "ron_Latn": "ro", "swe_Latn": "sv",
     "dan_Latn": "da", "fin_Latn": "fi", "hun_Latn": "hu", "ell_Grek": "el", "tur_Latn": "tr", "fas_Arab": "fa", "urd_Arab": "ur",
     "ben_Beng": "bn", "kor_Hang": "ko", "vie_Latn": "vi", "tha_Thai": "th", "ind_Latn": "id", "swh_Latn": "sw", "arz_Arab": "arz"}
if os.environ.get("LANGS"):
    L = {k: L[k] for k in os.environ["LANGS"].split(",")}
LATIN = ("review rezension bewertung erfahrung testbericht kundenmeinung avis critique resena opiniones valoracion recensione "
         "opinioni recensie ervaring beoordeling opinie recenzja recenze hodnoceni recenzie pareri recension omdome anmeldelse arvostelu "
         "kokemuksia velemeny ertekeles kritiki yorum degerlendirme sikayet otzyv otzovik irecommend vidguk kuchikomi kakaku pinglun dianping "
         "pingjia hugi ulasan testimoni danh-gia nhan-xet rivyu maoni tathmin taqyim nazar feedback rating tripadvisor trustpilot yelp "
         "booking.com goodreads imdb steamcommunity play.google zomato agoda expedia").split()
NATIVE = "отзыв відгук レビュー 口コミ 评论 評論 评价 評價 点评 후기 리뷰 รีวิว مراجعة تقييم آراء نظرات بررسی ביקורת समीक्षा রিভিউ جائزہ".split()
REV = re.compile("|".join([re.escape(w) for w in LATIN] + [re.escape(quote(w)).lower() for w in NATIVE] + [re.escape(w) for w in NATIVE]), re.I)
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lid", "fw_files.json")))
fs = HfFileSystem()


def retry(fn):
    for k in range(6):
        try:
            return fn()
        except Exception:
            if k == 5:
                raise
            time.sleep(20 * (k + 1))


def lines(lang):
    repo, files = ("HuggingFaceFW/fineweb", F["fineweb_eng"]) if lang == "eng_Latn" else ("HuggingFaceFW/fineweb-2", F["fineweb2"][lang])
    out, seen, ndoc, nrev = [], set(), 0, 0
    for f in files[:8]:
        try:
            pf = retry(lambda: pq.ParquetFile(fs.open(f"datasets/{repo}/{f}")))
            for g in range(pf.num_row_groups):
                t = retry(lambda: pf.read_row_group(g, columns=["text", "url"]))
                for doc, url in zip(t.column("text").to_pylist(), t.column("url").to_pylist()):
                    ndoc += 1
                    if not url or not REV.search(url.lower()):
                        continue
                    nrev += 1; k = 0
                    for ln in (doc or "").split("\n"):
                        ln = ln.strip()
                        if 40 <= len(ln) <= 2000 and ln not in seen and sum(c.isalpha() for c in ln) >= .6 * len(ln):
                            seen.add(ln); out.append((ln, url)); k += 1
                            if k >= PER_URL:
                                break
                if len(out) >= int(NCAND * 1.5):
                    print(lang, "docs", ndoc, "review-url docs", nrev, flush=True); return lang, out
        except Exception as e:
            print(lang, f, "FAILED", repr(e)[:200], flush=True)
    print(lang, "docs", ndoc, "review-url docs", nrev, "(all files read)", flush=True)
    return lang, out


ltok = AutoTokenizer.from_pretrained("Horizon-Labs/language-detection-small")
lmdl = AutoModelForSequenceClassification.from_pretrained("Horizon-Labs/language-detection-small", torch_dtype=torch.bfloat16).cuda().eval()
LID = [lmdl.config.id2label[i] for i in range(lmdl.config.num_labels)]
ACC = {k: {k} for k in L}; ACC.update({"cmn_Hani": {"zho_Hani"}, "arz_Arab": {"arb_Arab", "arz_Arab"}, "fas_Arab": {"fas_Arab", "pes_Arab"}})


@torch.no_grad()
def lid_ok(lang, texts, bs=1024):
    pred = []
    for i in range(0, len(texts), bs):
        enc = ltok(texts[i:i + bs], truncation=True, max_length=64, padding=True, return_tensors="pt").to("cuda")
        pred += [LID[j] for j in lmdl(**enc).logits.argmax(-1).tolist()]
    return np.array([p != "eng_Latn" for p in pred]) if lang == "hin_Latn" else np.array([p in ACC[lang] for p in pred])


rows, t0 = [], time.time()
with ThreadPoolExecutor(6) as ex:
    for lang, cand in ex.map(lines, list(L)):
        if not cand:
            continue
        n0 = len(cand); cand = [c for c, ok in zip(cand, lid_ok(lang, [c[0] for c in cand])) if ok][:NCAND]
        rows += [dict(text=c[0], lang=L[lang], fw_lang=lang, url=c[1]) for c in cand]
        print(f"{lang}: {n0} lines, {len(cand)} kept after LID, {time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows).drop_duplicates("text"); df.to_parquet(f"{OUT}/cand.parquet", index=False)
print(df.groupby("lang").size().to_string(), "\ntotal", len(df), flush=True)
