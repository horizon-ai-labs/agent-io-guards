"""Model card for Horizon-Labs/multilingual-basic-emotions-base (Product 30).
python release/emo7/make_card.py RELEASE_DIR OUT   (numbers from release/evals/emo7_*.json)"""
import json, os, sys
import numpy as np

rd, out = sys.argv[1:3]
REPO = "Horizon-Labs/multilingual-basic-emotions-base"; E = "release/evals"
me, seeds, bl, st = (json.load(open(f"{E}/emo7_{k}.json")) for k in ("base", "seeds", "baselines", "data_stats"))
qs = json.load(open(f"{rd}/onnx_sweep.json")) if os.path.exists(f"{rd}/onnx_sweep.json") else {}
f3 = lambda x: "—" if x is None else f"{x:.3f}"
JH, XT, TQ = "j-hartmann/emotion-english-distilroberta-base", "MilaNLProc/xlm-emo-t", "Qwen/Qwen3.8-27B (teacher, prompted)"
BL = [(JH, "82M", "not stated", "English, same 7 labels"), ("j-hartmann/emotion-english-roberta-large", "355M", "not stated", "English, same 7 labels"),
      ("michellejieli/emotion_text_classifier", "82M", "not stated", "English, same 7 labels"),
      (XT, "278M", "not stated", "4 labels only (anger, fear, joy, sadness): easier, not directly comparable"),
      ("Horizon-Labs/multilingual-emotions-base", "307M", "Apache-2.0", "our GoEmotions model, 28 labels grouped into the 6"),
      (TQ, "27B", "Apache-2.0", "our teacher, for reference")]
link = lambda m: m if " " in m else f"[{m}](https://huggingface.co/{m})"
row = lambda name, p, lic, r, note: (f"| {name} | {p} | {lic} | {f3(r['_covered_macro_auc'])} | {f3(r['_covered_emo_auc'])} | {f3(r['_covered_hit'])} | "
                                      f"{f3(r['_all_macro_auc'])} | {f3(r['_other_macro_auc'])} | {note} |")
main = "\n".join(["| model | params | licence | 14 sets in trained languages: emotion AUC | emotion vs neutral AUC | top-emotion hit | all 28 sets: emotion AUC "
                  "| 14 untrained languages: emotion AUC | note |", "|---|---|---|---|---|---|---|---|---|"] +
                 [row("**this model**", "307M", "Apache-2.0", me, "")] + [row(link(m), p, lic, bl[m], n) for m, p, lic, n in BL if m in bl])
COV = ["chn", "deu", "eng", "esp", "hin", "ind", "ptbr", "ptmz", "ron", "rus", "swa", "swe", "tat", "ukr"]
NAME = {"chn": "Chinese", "deu": "German", "eng": "English", "esp": "Spanish", "hin": "Hindi", "ind": "Indonesian", "ptbr": "Portuguese (Brazil)",
        "ptmz": "Portuguese (Mozambique)", "ron": "Romanian", "rus": "Russian", "swa": "Swahili", "swe": "Swedish", "tat": "Tatar", "ukr": "Ukrainian"}
GB = "Horizon-Labs/multilingual-emotions-base"
per = "\n".join(["| language | n | this model: emotion AUC | emotion vs neutral | j-hartmann distilroberta | our GoEmotions base (grouped) |", "|---|---|---|---|---|---|"] +
                [f"| {NAME[c]} | {me['brighter_' + c]['n']} | {f3(me['brighter_' + c]['macro_auc'])} | {f3(me['brighter_' + c]['emo_auc'])} | "
                 f"{f3(bl[JH]['brighter_' + c]['macro_auc'])} | {f3(bl[GB]['brighter_' + c]['macro_auc'])} |" for c in COV])
EMO = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
pe = {e: float(np.mean([me["brighter_" + c]["aucs"][e] for c in COV if e in me["brighter_" + c]["aucs"]])) for e in EMO}
sb = {k: v for k, v in seeds.items() if k.startswith("base")}; ss = {k: v for k, v in seeds.items() if k.startswith("small")}
m2 = lambda S, k: float(np.mean([v[k] for v in S.values()]))
gq = qs.get("gather_only", {})
onnx = (f"`onnx/model_quantized.onnx` (int8 embeddings, {gq.get('mb', 0):.0f} MB) gives the same top label as the fp32 ONNX model for "
        f"{100 * gq.get('agree', 0):.1f}% of {qs.get('n', 0)} benchmark texts." if gq.get("agree", 0) >= .99 else
        "Only the fp32 ONNX model is included (the int8 version changed the top label for more than 1% of benchmark texts).")
LANGS = ["en", "de", "fr", "es", "pt", "it", "nl", "pl", "cs", "ro", "sv", "da", "fi", "hu", "el", "ru", "uk", "tt", "tr", "ar", "fa", "ur", "he",
         "hi", "bn", "am", "sw", "zh", "ja", "ko", "vi", "th", "id"]
ta = st["top_after"]

card = f"""---
license: apache-2.0
language:
- multilingual
{chr(10).join('- ' + l for l in LANGS)}
library_name: transformers
pipeline_tag: text-classification
base_model: jhu-clsp/mmBERT-base
datasets:
- HuggingFaceFW/fineweb-2
- HuggingFaceFW/fineweb
tags:
- emotion
- emotion-classification
- emotion-recognition
- sentiment-analysis
- multilingual
- modernbert
- mmbert
- onnx
widget:
- text: "I can't believe they cancelled the show, I'm so upset right now."
  example_title: "English"
- text: "Ich habe Angst vor der Operation morgen."
  example_title: "German"
- text: "¡Qué alegría verte de nuevo, amigo!"
  example_title: "Spanish"
- text: "这家餐厅的卫生条件太恶心了。"
  example_title: "Chinese"
---

# Multilingual basic emotions (base)

Classifies the emotion a text expresses into Ekman's six basic emotions plus neutral: `anger`, `disgust`, `fear`, `joy`, `neutral`,
`sadness`, `surprise`. These are the same seven labels, in the same order, as
[{JH}](https://huggingface.co/{JH}) and [michellejieli/emotion_text_classifier](https://huggingface.co/michellejieli/emotion_text_classifier),
so it can replace those English models in existing code, now in about 35 languages.
Apache-2.0, 307M parameters ([mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base) encoder), 8k-token context, ONNX included.
Try it in the browser: [Multilingual Basic Emotions demo](https://huggingface.co/spaces/Horizon-Labs/multilingual-basic-emotions).
For the 28 fine-grained GoEmotions labels use [multilingual-emotions-base](https://huggingface.co/Horizon-Labs/multilingual-emotions-base).

## Usage

```python
from transformers import pipeline
clf = pipeline("text-classification", model="{REPO}", top_k=None)
clf("I can't believe they cancelled the show, I'm so upset right now.")
# [[{{'label': 'anger', 'score': 0.92}}, {{'label': 'sadness', 'score': 0.05}}, ...]]
```

The scores are a single distribution over the seven labels (softmax). A text that mixes emotions gets probability on several of them;
use the scores, not only the top label, if you need that. {onnx}

## Evaluation

[BRIGHTER](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories) (SemEval-2025 Task 11, track A; CC-BY-4.0):
human-annotated texts in 28 languages, each marked with any of the six emotions (none = neutral). We use only the test splits, never the
train or development splits, and nothing from BRIGHTER was used to build or select the model. 14 of the languages are among the ones
this model was trained on; the other 14 (mostly African languages, Marathi, Algerian and Moroccan Arabic) were not trained, and are reported
separately. Metrics, per language then averaged: **emotion AUC** = ROC AUC of each emotion's score, averaged over the six; **emotion vs
neutral** = ROC AUC of 1 - P(neutral) for "any emotion"; **hit** = share of emotional texts whose top predicted emotion is one of the
annotated ones.

{main}

The release bar was set before training: on the 14 trained languages, emotion AUC at least 0.836 (the 4-label xlm-emo-t score) and
emotion-vs-neutral AUC at least 0.774, and no loss against our GoEmotions model over all 28. 2-seed means of this size: emotion AUC
{m2(sb, '_covered_macro_auc'):.3f}, emotion vs neutral {m2(sb, '_covered_emo_auc'):.3f}, all 28 {m2(sb, '_all_macro_auc'):.3f}; the released seed is the
one with the better validation agreement. A small version scored {m2(ss, '_covered_macro_auc'):.3f}, below the bar, and was not released.

Per trained language (emotion AUC):

{per}

— = not defined (every text in that set has at least one emotion).

Per emotion (mean AUC over the 14 trained languages): {", ".join(f"{e} {pe[e]:.3f}" for e in EMO)}.
Evaluation code: `code/emo7/eval_emo7.py`.

## Training

- **Text**: real lines from web pages in [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and
  [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (ODC-BY) in 35 languages, each checked with our
  [language-detection-small](https://huggingface.co/Horizon-Labs/language-detection-small). Per language 4,000 lines: the 400 that our
  GoEmotions model ranked highest for each of the six emotions, plus 1,600 random lines. None overlaps a BRIGHTER test text (near-duplicate
  check, character 5-gram Jaccard >= 0.5).
- **Labels**: Qwen3.8-27B (Apache-2.0) gave a probability for each of the seven labels; the model is trained on these distributions.
  No human emotion labels were used. Neutral lines were capped at 40% per language, leaving {st['kept']:,} lines ({st['train']:,} train,
  {st['val']:,} validation; teacher's top label: neutral {ta['neutral']:,}, joy {ta['joy']:,}, sadness {ta['sadness']:,}, anger {ta['anger']:,},
  fear {ta['fear']:,}, disgust {ta['disgust']:,}, surprise {ta['surprise']:,}).
- **Recipe**: 3 epochs, lr 5e-5, max length 256, cross-entropy against the teacher distribution; checkpoint chosen on validation agreement
  with the teacher; two seeds. Code in `code/`.

## Limitations

- Labels come from one LLM teacher, not from people; the teacher scores emotion AUC {f3(bl[TQ]['_covered_macro_auc'])} on the 14 trained
  languages, roughly the ceiling of this recipe.
- One emotion per text: the model gives one distribution, while people often see several emotions in a text (BRIGHTER is multi-label).
- Surprise and disgust had the fewest training examples, and surprise is the weakest emotion; joy and fear are the most reliable (see the
  per-emotion line above).
- Languages it was not trained on are much weaker (emotion AUC {f3(me['_other_macro_auc'])} on the 14 untrained BRIGHTER languages).
- Trained on web text (forums, comments, articles, reviews); very short chat messages, emoji-only text and sarcasm are harder.
- Emotion is subjective and depends on culture and context; do not use the output alone for decisions about individuals.

## Changelog

- **2026-12-12** (card only): michellejieli/emotion_text_classifier (same labels) added to the comparison.
- **v1.0** (2026-12-11): first release.
"""
open(out, "w").write(card); print(out, len(card))
