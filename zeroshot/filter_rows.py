"""Keep the usable machine translations of zeroshot/translate_rows.py and add them to the v2 training rows.  python zeroshot/filter_rows.py OUT.parquet v2_train.parquet tr_0.parquet[,tr_1.parquet ...]      (CPU; needs fasttext-predict)
A translation is kept if GlotLID v4 (cis-lmu/glotlid) has its language among the first five with probability >= .05 and does not say English, its length is .3 to 3.5 times the source, it is not the source itself and does not repeat itself,
and if it makes the English original much likelier than another translation does: nll_other - nll >= 1.5 nats per token (zeroshot/score_rows.py; limit set by reading samples of a trial before the full translation was done).
A language stays only if at least half of its translations pass."""
import collections, json, sys
import numpy as np, pandas as pd, fasttext
from huggingface_hub import hf_hub_download
out, base, files = sys.argv[1], sys.argv[2], sys.argv[3].split(","); M = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model_v4.bin", revision="239893c93463dda1119e118891efe60ccf0062bf"))
D = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True); D["lang"] = D.lang.replace("uzn_Latn", "uzn_Cyrl"); why = []   # MADLAD writes Uzbek in Cyrillic letters, a FineWeb-2 subset above the limit as well
for t, s, l, gap in zip(D.text, D.source, D.lang, D.nll_other - D.nll):
    one = " ".join(t.split()); w = one.lower().split(); g = [(a.replace("__label__", ""), p) for a, p in zip(*M.predict(one, k=5))] if one else []
    if not one or one == " ".join(s.split()): why.append("copy")
    elif not .3 <= len(t) / len(s) <= 3.5: why.append("length")
    elif len(w) >= 12 and (max(collections.Counter(zip(w, w[1:], w[2:])).values()) >= 4 or len(set(w)) / len(w) < .35): why.append("repeats")
    elif g[0][0] == "eng_Latn" or dict(g).get(l, 0) < .05: why.append("language")
    elif gap < 1.5: why.append("meaning")
    else: why.append("ok")
D["why"] = why; T = pd.crosstab(D.lang, D.why, normalize="index").sort_values("ok"); print(T.round(3).to_string()); keep = set(T.index[T.ok >= .5]); print("languages kept", len(keep), "dropped", sorted(set(T.index) - keep))
B = pd.read_parquet(base); K = D[(D.why == "ok") & D.lang.isin(keep)][B.columns]; K = K[~K.text.isin(set(B.text))]; R = pd.concat([B, K], ignore_index=True); R.to_parquet(out)
json.dump(dict(v2_rows=len(B), added=len(K), languages=sorted(keep), dropped_languages=sorted(set(T.index) - keep), reasons=D.why.value_counts().to_dict()), open(out.replace(".parquet", ".json"), "w"), indent=1); print(len(B), "+", len(K), "=", len(R), "rows")
