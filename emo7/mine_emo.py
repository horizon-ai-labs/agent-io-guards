"""Product 30 data: REAL comment-length web lines (FineWeb-2 / FineWeb, ODC-BY) in the 37 model languages (same list and LID filter
as tox/mine_fw2.py). Per language: up to NCAND lines scored with our released multilingual-emotions-base (GoEmotions labels grouped into
the 6 Ekman emotions, max over members); keep the TOP highest-scoring lines for EACH emotion (distinct lines) plus RAND random others
(mostly neutral). The teacher (emo7/teacher_emo7.py label) labels them; the mining score is never a training label.
GPU job: python emo7/mine_emo.py OUT_DIR   env NCAND=100000 TOP=400 RAND=1600 [LANGS=deu_Latn,...]
-> OUT_DIR/mined.parquet (text, lang, fw_lang, url, pick)"""
import json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoModelForSequenceClassification, AutoTokenizer

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
NCAND, TOP, RAND = (int(os.environ.get(k, d)) for k, d in (("NCAND", 100000), ("TOP", 400), ("RAND", 1600)))
# model languages of tox/gen_native.py (WEAK + OTHER) -> FineWeb-2 subsets; English from FineWeb
L = {"eng_Latn": "en", "amh_Ethi": "am", "arb_Arab": "ar", "hin_Latn": "hin", "cmn_Hani": "zh", "heb_Hebr": "he", "tat_Cyrl": "tt",
     "ukr_Cyrl": "uk", "jpn_Jpan": "ja", "ita_Latn": "it", "deu_Latn": "de", "fra_Latn": "fr", "spa_Latn": "es", "por_Latn": "pt",
     "rus_Cyrl": "ru", "hin_Deva": "hi", "nld_Latn": "nl", "pol_Latn": "pl", "ces_Latn": "cs", "ron_Latn": "ro", "swe_Latn": "sv",
     "dan_Latn": "da", "fin_Latn": "fi", "hun_Latn": "hu", "ell_Grek": "el", "tur_Latn": "tr", "fas_Arab": "fa", "urd_Arab": "ur",
     "ben_Beng": "bn", "kor_Hang": "ko", "vie_Latn": "vi", "tha_Thai": "th", "ind_Latn": "id", "swh_Latn": "sw", "arz_Arab": "arz"}
if os.environ.get("LANGS"):
    L = {k: L[k] for k in os.environ["LANGS"].split(",")}
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lid", "fw_files.json")))
fs = HfFileSystem(); URL = re.compile(r"https?://|www\.|\.com\b|@\w+\.\w+")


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
    out, seen = [], set()
    for f in files[:4]:
        try:
            pf = retry(lambda: pq.ParquetFile(fs.open(f"datasets/{repo}/{f}")))
            for g in range(pf.num_row_groups):
                t = retry(lambda: pf.read_row_group(g, columns=["text", "url"]))
                for doc, url in zip(t.column("text").to_pylist(), t.column("url").to_pylist()):
                    for ln in (doc or "").split("\n"):
                        ln = ln.strip()
                        if 25 <= len(ln) <= 600 and ln not in seen and not URL.search(ln) and sum(c.isalpha() for c in ln) >= .6 * len(ln):
                            seen.add(ln); out.append((ln, url))
                if len(out) >= int(NCAND * 1.6):
                    return lang, out
        except Exception as e:
            print(lang, f, "FAILED", repr(e)[:200], flush=True)
    return lang, out


tok = AutoTokenizer.from_pretrained("Horizon-Labs/multilingual-emotions-base")
mdl = AutoModelForSequenceClassification.from_pretrained("Horizon-Labs/multilingual-emotions-base", torch_dtype=torch.bfloat16).cuda().eval()
lab = [mdl.config.id2label[i] for i in range(mdl.config.num_labels)]
GO = {"anger": ["anger", "annoyance", "disapproval"], "disgust": ["disgust"], "fear": ["fear", "nervousness"],
      "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief", "pride", "admiration", "desire", "caring"],
      "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"], "surprise": ["surprise", "realization", "confusion", "curiosity"]}
E6 = list(GO); IDX = [[lab.index(l) for l in GO[e]] for e in E6]
ltok = AutoTokenizer.from_pretrained("Horizon-Labs/language-detection-small")
lmdl = AutoModelForSequenceClassification.from_pretrained("Horizon-Labs/language-detection-small", torch_dtype=torch.bfloat16).cuda().eval()
LID = [lmdl.config.id2label[i] for i in range(lmdl.config.num_labels)]
ACC = {k: {k} for k in L}; ACC.update({"cmn_Hani": {"zho_Hani"}, "arz_Arab": {"arb_Arab", "arz_Arab"}, "fas_Arab": {"fas_Arab", "pes_Arab"}})
missing = [k for k in L if k != "hin_Latn" and not ACC[k] & set(LID)]; assert not missing, f"LID lacks {missing}"


@torch.no_grad()
def lid_ok(lang, texts, bs=1024):
    pred = []
    for i in range(0, len(texts), bs):
        enc = ltok(texts[i:i + bs], truncation=True, max_length=64, padding=True, return_tensors="pt").to("cuda")
        pred += [LID[j] for j in lmdl(**enc).logits.argmax(-1).tolist()]
    return np.array([p != "eng_Latn" for p in pred]) if lang == "hin_Latn" else np.array([p in ACC[lang] for p in pred])


@torch.no_grad()
def score(texts, bs=512):
    s = []
    order = np.argsort([len(t) for t in texts])
    for i in range(0, len(texts), bs):
        b = [texts[j] for j in order[i:i + bs]]
        enc = tok(b, truncation=True, max_length=160, padding=True, return_tensors="pt").to("cuda")
        p = torch.sigmoid(mdl(**enc).logits.float()); s.append(torch.stack([p[:, ix].max(1).values for ix in IDX], 1).cpu().numpy())
    out = np.empty((len(texts), 6)); out[order] = np.concatenate(s) if s else np.empty((0, 6))
    return out


rows, t0 = [], time.time()
with ThreadPoolExecutor(6) as ex:
    for lang, cand in ex.map(lines, list(L)):
        if not cand:
            continue
        n0 = len(cand); cand = [c for c, ok in zip(cand, lid_ok(lang, [c[0] for c in cand])) if ok][:NCAND]
        S = score([c[0] for c in cand])
        taken = set()
        for j, e in enumerate(E6):
            sel = [i for i in np.argsort(-S[:, j])[:TOP * 4] if i not in taken][:TOP]; taken |= set(sel)
            rows += [dict(text=cand[i][0], lang=L[lang], fw_lang=lang, url=cand[i][1], pick=e) for i in sel]
        rest = np.setdiff1d(np.arange(len(cand)), np.array(sorted(taken), dtype=int))
        rows += [dict(text=cand[i][0], lang=L[lang], fw_lang=lang, url=cand[i][1], pick="rand")
                 for i in np.random.default_rng(0).choice(rest, size=min(RAND, len(rest)), replace=False)]
        print(f"{lang}: {n0} lines, {len(cand)} after LID, frac>=.5 " + " ".join(f"{e} {(S[:, j] >= .5).mean():.3f}" for j, e in enumerate(E6)) +
              f", {time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows).drop_duplicates("text"); df.to_parquet(f"{OUT}/mined.parquet", index=False)
print(df.groupby(["lang", "pick"]).size().unstack().to_string(), "\ntotal", len(df), flush=True)
