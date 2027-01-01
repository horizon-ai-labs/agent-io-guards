"""Row names of the zero-shot card tables -> values in release/evals/zs_*.json"""
LANG = dict(English="en", German="de", French="fr", Spanish="es", Portuguese="pt", Russian="ru", Polish="pl", Turkish="tr", Arabic="ar", Hindi="hi", Chinese="zh", Japanese="ja", Korean="ko", Vietnamese="vi", Indonesian="id", Swahili="sw")
KEY = {"MASSIVE intents": "massive", "MTOP": "mtop", "SIB-200 topics": "sib200", "AG News": "agnews", "Yahoo": "yahoo", "Banking77": "banking77", "CLINC150": "clinc", "Emotion": "emotion", "SST-2": "sst2", "MASSIVE (unseen": "massive", "SIB-200 §": "sib200", "XNLI": "xnli"}


def value(c, row):
    if row in LANG: return (c["massive"][LANG[row]]["acc"] + c["sib200"][LANG[row]]["acc"]) / 2
    if row.endswith("English only"): return c[KEY["MASSIVE intents" if row[0] == "M" else "SIB-200 topics"]]["en"]["acc"]
    if ", native labels" in row: return c["native_labels"]["massive" if row[0] == "M" else "sib200"]
    k = next(v for p, v in KEY.items() if row.startswith(p)); return c[k]["all"]["bacc" if k == "xnli" else "acc"]


def line(name, cells):   # bold = best
    x = [None if c.strip("* ") == "–" else float(c.strip("* ")) for c in cells]; b = max(v for v in x if v is not None); return f"| {name} | " + " | ".join("–" if v is None else f"**{v:.3f}**" if v == b else f"{v:.3f}" for v in x) + " |"
