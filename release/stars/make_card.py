"""Model cards for Horizon-Labs/multilingual-review-stars-{small,base} (Product 29).
python release/stars/make_card.py SIZE RELEASE_DIR OUT   (numbers from release/evals/stars_*.json)"""
import json, os, sys
import numpy as np

SIZE, rd, out = sys.argv[1:4]
OTHER = "base" if SIZE == "small" else "small"
REPO, OREPO = f"Horizon-Labs/multilingual-review-stars-{SIZE}", f"Horizon-Labs/multilingual-review-stars-{OTHER}"
E = "release/evals"
me, ot = json.load(open(f"{E}/stars_{SIZE}.json")), json.load(open(f"{E}/stars_{OTHER}.json"))
seeds, bl, st = json.load(open(f"{E}/stars_seeds.json")), json.load(open(f"{E}/stars_baselines.json")), json.load(open(f"{E}/stars_data_stats.json"))
qs = json.load(open(f"{rd}/onnx_sweep.json")) if os.path.exists(f"{rd}/onnx_sweep.json") else {}
SETS = ["amazon_en", "amazon_de", "amazon_es", "amazon_fr", "amazon_ja", "amazon_zh", "yelp_en", "allegro_pl", "labr_ar"]
INDOM = ["amazon_en", "amazon_de", "amazon_es", "amazon_fr"]; REST = [s for s in SETS if s not in INDOM]
NAME = {"amazon_en": "Amazon (English)", "amazon_de": "Amazon (German)", "amazon_es": "Amazon (Spanish)", "amazon_fr": "Amazon (French)",
        "amazon_ja": "Amazon (Japanese)", "amazon_zh": "Amazon (Chinese)", "yelp_en": "Yelp (English)", "allegro_pl": "Allegro (Polish)",
        "labr_ar": "LABR book reviews (Arabic)"}
mean = lambda r, k, S: float(np.mean([r[s][k] for s in S]))
f3 = lambda x: f"{x:.3f}"
NL = "nlptown/bert-base-multilingual-uncased-sentiment"
P = {"small": "140M", "base": "307M"}
BL = [(NL, "168M", "MIT"), ("LiYuan/amazon-review-sentiment-analysis", "168M", "Apache-2.0"),
      ("tabularisai/multilingual-sentiment-analysis", "135M", "CC-BY-NC-4.0"), ("Qwen/Qwen3.8-27B (teacher, prompted)", "27B", "Apache-2.0")]
link = lambda m: m if " " in m else f"[{m}](https://huggingface.co/{m})"


def row(name, p, lic, r):
    return (f"| {name} | {p} | {lic} | {f3(mean(r, 'acc', SETS))} | {f3(mean(r, 'acc1', SETS))} | {f3(mean(r, 'mae', SETS))} | "
            f"{f3(mean(r, 'mae', REST))} | {f3(mean(r, 'mae', INDOM))} |")


rows = [row(f"**this model ({SIZE})**", P[SIZE], "Apache-2.0", me), row(f"[{OTHER}](https://huggingface.co/{OREPO})", P[OTHER], "Apache-2.0", ot)]
rows += [row(link(m), p, lic, bl[m]) for m, p, lic in BL if m in bl]
main = "\n".join(["| model | params | licence | exact accuracy | within one star | mean abs. error (stars) ↓ | MAE: 5 sets outside nlptown's likely training data ↓ "
                  "| MAE: Amazon en/de/es/fr (likely in nlptown's training data) ↓ |", "|---|---|---|---|---|---|---|---|"] + rows)
per = "\n".join(["| set | n | this model: exact | within one | MAE | nlptown: exact | within one | MAE |", "|---|---|---|---|---|---|---|---|"] +
                [f"| {NAME[s]} | {me[s]['n']} | {f3(me[s]['acc'])} | {f3(me[s]['acc1'])} | {f3(me[s]['mae'])} | {f3(bl[NL][s]['acc'])} | "
                 f"{f3(bl[NL][s]['acc1'])} | {f3(bl[NL][s]['mae'])} |" for s in SETS])
sd = {k: v for k, v in seeds.items() if k.startswith(SIZE)}
sdm = {k: float(np.mean([v[f"_mean_{k}"] for v in sd.values()])) for k in ("acc", "acc1", "mae")}
gq = qs.get("gather_only", {})
onnx = (f"`onnx/model_quantized.onnx` (int8 embeddings, {gq.get('mb', 0):.0f} MB) gives the same top label as the fp32 ONNX model for "
        f"{100 * gq.get('agree', 0):.1f}% of {qs.get('n', 0)} benchmark reviews." if gq.get("agree", 0) >= .99 else
        "Only the fp32 ONNX model is included (the int8 version changed the top label for more than 1% of our benchmark reviews); "
        "in transformers.js load it with `{ dtype: \"fp32\" }`.")
langs = sorted(st["by_lang"].items(), key=lambda x: -x[1])
LANGS = ["en", "de", "fr", "es", "pt", "it", "nl", "pl", "cs", "ro", "sv", "da", "fi", "hu", "el", "ru", "uk", "tt", "tr", "ar", "fa", "ur", "he",
         "hi", "bn", "am", "sw", "zh", "ja", "ko", "vi", "th", "id"]

card = f"""---
license: apache-2.0
language:
- multilingual
{chr(10).join('- ' + l for l in LANGS)}
library_name: transformers
pipeline_tag: text-classification
base_model: jhu-clsp/mmBERT-{SIZE}
datasets:
- HuggingFaceFW/fineweb-2
- HuggingFaceFW/fineweb
tags:
- sentiment-analysis
- review-rating
- star-rating
- reviews
- multilingual
- modernbert
- mmbert
- onnx
widget:
- text: "Absolutely love it. Arrived quickly, works perfectly, worth every penny."
  example_title: "English, positive"
- text: "Kaputt nach zwei Wochen, der Kundendienst antwortet nicht. Nie wieder."
  example_title: "German, negative"
- text: "El hotel estaba limpio y el personal fue amable, aunque el desayuno era flojo."
  example_title: "Spanish, mixed"
- text: "思っていたより小さかったですが、品質は良いです。"
  example_title: "Japanese"
---

# Multilingual review stars ({SIZE})

Predicts the **star rating (1-5)** of a product, hotel, restaurant, app, book or film review, in about 35 languages. The labels are
`1 star` ... `5 stars`, the same as [{NL}](https://huggingface.co/{NL}), so it can replace that model without code changes.
Apache-2.0, {P[SIZE]} parameters ([mmBERT-{SIZE}](https://huggingface.co/jhu-clsp/mmBERT-{SIZE}) encoder), 8k-token context, ONNX included.
Try it in the browser: [Multilingual Review Stars demo](https://huggingface.co/spaces/Horizon-Labs/multilingual-review-stars).
{"A larger and more accurate version is [multilingual-review-stars-base](https://huggingface.co/" + OREPO + ")." if SIZE == "small" else
 "A smaller, faster version is [multilingual-review-stars-small](https://huggingface.co/" + OREPO + ")."}

## Usage

```python
from transformers import pipeline
clf = pipeline("text-classification", model="{REPO}", top_k=None)
scores = clf("The room was clean and the staff friendly, but breakfast was poor.")[0]
best = max(scores, key=lambda d: d["score"])["label"]                                 # e.g. '3 stars'
expected = sum(int(d["label"][0]) * d["score"] for d in scores)                         # expected rating, e.g. 3.2
```

The expected rating (probability-weighted mean) is usually the better number for averages and dashboards; the top label for
per-review decisions. {onnx}

## Evaluation

Nine public review sets with true star ratings, none of them used for training or for choosing checkpoints. Exact accuracy = predicted
top label equals the true rating; within one star = off by at most one; MAE = mean absolute difference between the expected rating and
the true one (lower is better). All sets are balanced over the five ratings except Allegro.

{main}

nlptown's model was trained on product reviews in English, Dutch, German, French, Spanish and Italian, so the Amazon sets in those
languages are probably close to its training data; the 5-set column (Amazon Japanese and Chinese, Yelp, Allegro, LABR) is the fairer
comparison; on the four Amazon sets nlptown is more accurate than this model (MAE {f3(mean(bl[NL], 'mae', INDOM))} vs
{f3(mean(me, 'mae', INDOM))}). This model's numbers are from the released seed; the 2-seed means ({SIZE}) are exact {sdm['acc']:.3f}, within one
{sdm['acc1']:.3f}, MAE {sdm['mae']:.3f}. The release bar was set before training: mean MAE at least 0.05 below nlptown's and accuracy
not below it.

Per set:

{per}

Sets: [mteb/AmazonReviewsClassification](https://huggingface.co/datasets/mteb/AmazonReviewsClassification) test (Amazon terms, evaluation
only), [Yelp/yelp_review_full](https://huggingface.co/datasets/Yelp/yelp_review_full) test (5,000 stratified; Yelp dataset terms),
[allegro/klej-allegro-reviews](https://huggingface.co/datasets/allegro/klej-allegro-reviews) test, [mohamedadaly/labr](https://huggingface.co/datasets/mohamedadaly/labr) test.
Evaluation code: `code/stars/eval_stars.py`.

## Training

- **Text**: real review-like lines from web pages in [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and
  [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (ODC-BY) whose URL looks like a review page, in 35 languages,
  each line checked with our [language-detection-small](https://huggingface.co/Horizon-Labs/language-detection-small).
  {st['labelled']:,} candidate lines; none of them overlaps an evaluation review (near-duplicate check, character 5-gram Jaccard >= 0.5).
- **Labels**: Qwen3.8-27B (Apache-2.0) decided whether each line is a user review ({100 * st['review_rate']:.0f}% were) and gave a
  probability for each rating; the model is trained on these distributions (soft labels). No human star labels were used.
- **Balance**: web reviews are mostly 5 stars ({st['star_dist_before']['5']:,} of {st['reviews']:,}); per language each rating was
  capped at 3x the rarest one, leaving {st['kept']:,} reviews ({st['train']:,} train, {st['val']:,} validation). Largest languages:
  {", ".join(f"{l} {n:,}" for l, n in langs[:6])}; smallest: {", ".join(f"{l} {n:,}" for l, n in langs[-5:])}.
- **Recipe**: 3 epochs, lr 5e-5, max length 384, cross-entropy against the teacher distribution; checkpoint chosen on validation agreement
  with the teacher; two seeds per size, the one with the better validation agreement released. Code in `code/`.

## Limitations

- Labels come from one LLM teacher, not from the reviewers; the teacher itself scores exact {mean(bl['Qwen/Qwen3.8-27B (teacher, prompted)'], 'acc', SETS):.3f}
  / MAE {mean(bl['Qwen/Qwen3.8-27B (teacher, prompted)'], 'mae', SETS):.3f} on the sets above, so this is roughly the ceiling of the recipe.
- Middle ratings are hard: 2 and 4 stars are often confused with their neighbours, and the same text means different stars on different
  platforms and in different cultures. Use "within one star" or the expected rating rather than exact labels where you can.
- Arabic book reviews are the weakest set (MAE {me['labr_ar']['mae']:.2f}). Tatar ({st['by_lang'].get('tt', 0)} reviews), Bengali,
  Hinglish, Hindi and Swahili had few training reviews; expect lower quality there. Languages outside the list were not trained on.
- Trained on a balanced mix of ratings, so on real streams (mostly 5-star) it predicts the low ratings more often than they occur;
  recalibrate the expected rating on your own data if you need absolute averages.
- It always returns a rating, even for text that is not a review. Use it on reviews.
- Reviews were cut to 384 tokens in training; longer reviews work but were not specifically trained.

## Changelog

- **v1.0** (2026-12-11): first release.
"""
open(out, "w").write(card); print(out, len(card))
