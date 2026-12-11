"""Toxicity v1.2 data: mine REAL comment-length web text (FineWeb-2 / FineWeb, ODC-BY) in all 37 model languages (equal allocation).
Per language: split documents into lines (25-600 chars), keep lines our language-detection-small assigns to that language (FineWeb-2
subsets contain other-language lines; Hinglish: anything not English), score up to NCAND lines with the released multilingual-toxicity-base,
keep TOP highest-scoring lines - 80% ranked by max(toxicity, insult, threat, identity_attack) x (1 - sexual_explicit), 20% by max(obscene,
sexual_explicit), so web erotica / porn spam cannot fill the quota - (likely toxic, plus look-alikes the teacher will call non-toxic) and RAND random others. The teacher (tox/teacher_tox.py label) labels them afterwards; the mining score is never a training label.
GPU job: python tox/mine_fw2.py OUT_DIR   env NCAND=150000 TOP=3000 RAND=2000 [LANGS=deu_Latn,...]
-> OUT_DIR/mined.parquet (text, lang, fw_lang, url, mine_att, mine_sex, pick)"""
import json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoModelForSequenceClassification, AutoTokenizer

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
NCAND, TOP, RAND = (int(os.environ.get(k, d)) for k, d in (("NCAND", 150000), ("TOP", 3000), ("RAND", 2000)))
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


tok = AutoTokenizer.from_pretrained("Horizon-Labs/multilingual-toxicity-base")
mdl = AutoModelForSequenceClassification.from_pretrained("Horizon-Labs/multilingual-toxicity-base", torch_dtype=torch.bfloat16).cuda().eval()
lab = [mdl.config.id2label[i] for i in range(mdl.config.num_labels)]; print("labels", lab, flush=True)
ATT = [lab.index(l) for l in ("toxicity", "insult", "threat", "identity_attack")]; SEX = [lab.index(l) for l in ("obscene", "sexual_explicit")]; SX = lab.index("sexual_explicit")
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
        p = torch.sigmoid(mdl(**enc).logits.float()); a = p[:, ATT].max(1).values; s.append(torch.stack([a, p[:, SEX].max(1).values, a * (1 - p[:, SX])], 1).cpu().numpy())
    out = np.empty((len(texts), 3)); out[order] = np.concatenate(s) if s else np.empty((0, 3))
    return out


rows, t0 = [], time.time()
with ThreadPoolExecutor(6) as ex:
    for lang, cand in ex.map(lines, list(L)):
        if not cand:
            continue
        n0 = len(cand); cand = [c for c, ok in zip(cand, lid_ok(lang, [c[0] for c in cand])) if ok][:NCAND]
        S = score([c[0] for c in cand])
        ta = list(np.argsort(-S[:, 2])[:int(TOP * .8)]); sa = set(ta); ts = [i for i in np.argsort(-S[:, 1])[:TOP * 2] if i not in sa][:TOP - len(ta)]
        top = np.array(ta + ts, dtype=int); rest = np.setdiff1d(np.arange(len(cand)), top)
        rnd = np.random.default_rng(0).choice(rest, size=min(RAND, len(rest)), replace=False)
        for idx, pick in ((top, "top"), (rnd, "rand")):
            rows += [dict(text=cand[i][0], lang=L[lang], fw_lang=lang, url=cand[i][1], mine_att=float(S[i, 0]), mine_sex=float(S[i, 1]), pick=pick) for i in idx]
        print(f"{lang}: {n0} lines, {len(cand)} after LID, att-top min {S[ta, 2].min():.3f}, frac att>=.5 {(S[:, 0] >= .5).mean():.4f}, "
              f"sex>=.5 {(S[:, 1] >= .5).mean():.4f}, {time.time() - t0:.0f}s", flush=True)
df = pd.DataFrame(rows).drop_duplicates("text"); df.to_parquet(f"{OUT}/mined.parquet", index=False)
print(df.groupby(["lang", "pick"]).size().unstack().to_string(), "\ntotal", len(df), flush=True)
