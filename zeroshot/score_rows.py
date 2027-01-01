"""How well do the machine translations of zeroshot/translate_rows.py carry the meaning?  ROWS=tr_0.parquet OUT=dir python zeroshot/score_rows.py      (one GPU)  -> OUT/<name>, the rows with two more columns
MADLAD-400 sometimes writes an unrelated sentence. nll = its negative log-likelihood per token of the English original given the translation (back into English, no generation); nll_other = the same for the translation of another text of the language.
A translation that says what the original says makes the original much more likely than a stranger's does: see zeroshot/filter_rows.py."""
import os, time
import pandas as pd, torch
from transformers import AutoTokenizer, T5ForConditionalGeneration
D = pd.read_parquet(os.environ["ROWS"]); D["other"] = D.groupby("lang").text.transform(lambda s: s.shift(-1, fill_value=s.iloc[0])); M = os.environ.get("MODEL", "google/madlad400-10b-mt"); t0 = time.time()
tok = AutoTokenizer.from_pretrained(M); model = T5ForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16).cuda().eval(); O = D.source.str.len().argsort().to_numpy()


@torch.no_grad()
def nll(texts, src):
    enc = lambda x, m: tok(x, padding=True, truncation=True, max_length=m, pad_to_multiple_of=32, return_tensors="pt").to("cuda"); e, y = enc([f"<2en> {t}" for t in texts], 512), enc(src, 256); lab = y["input_ids"].masked_fill(y["attention_mask"] == 0, -100)
    z = model(**e, labels=lab).logits.float(); l = torch.nn.functional.cross_entropy(z.transpose(1, 2), lab, ignore_index=-100, reduction="none"); return (l.sum(1) / (lab >= 0).sum(1)).tolist()


R = {"nll": [0.] * len(D), "nll_other": [0.] * len(D)}; T = {"nll": D.text.tolist(), "nll_other": D.other.tolist()}; S = D.source.tolist()
for k in range(0, len(O), 48):
    b = O[k : k + 48]
    for c in R:
        for i, v in zip(b, nll([T[c][i] for i in b], [S[i] for i in b])): R[c][i] = v
    if k % 9600 == 0: print(k, len(O), f"{time.time() - t0:.0f}s", flush=True)
D.drop(columns="other").assign(**R).to_parquet(f"{os.environ['OUT']}/{os.path.basename(os.environ['ROWS'])}"); print("done", f"{time.time() - t0:.0f}s", flush=True); os._exit(0)
