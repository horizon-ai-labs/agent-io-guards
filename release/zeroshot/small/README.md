---
license: apache-2.0
language:
- multilingual
- en
- de
- fr
- es
- pt
- it
- nl
- pl
- ru
- uk
- cs
- tr
- ar
- fa
- he
- hi
- bn
- zh
- ja
- ko
- vi
- id
- th
- sw
- el
- ro
- hu
- sv
- da
- no
- fi
- sk
- bg
- hr
- sr
- sl
- et
- lt
- ca
- ur
- ta
- te
- mr
- ms
- tl
- yo
library_name: transformers
pipeline_tag: zero-shot-classification
base_model: jhu-clsp/mmBERT-small
tags:
- zero-shot-classification
- zero-shot
- nli
- natural-language-inference
- text-classification
- multilingual
- modernbert
- mmbert
- onnx
- transformers.js
widget:
- text: "Mi pedido llegó roto y quiero que me devuelvan el dinero."
  candidate_labels: "refund request, shipping question, product praise, account problem"
  multi_class: false
- text: "Die Bundesregierung hat ein neues Klimaschutzpaket beschlossen, das den Ausbau der Windenergie beschleunigen soll."
  candidate_labels: "politics, sports, business, science and technology, entertainment"
  multi_class: false
- text: "画面はとてもきれいだけど、バッテリーが半日しか持たないのが残念です。"
  candidate_labels: "screen, battery, price, camera"
  multi_class: true
datasets:
- nyu-mll/multi_nli
- stanfordnlp/snli
- alisawuffles/WANLI
- Horizon-Labs/multilingual-zeroshot-synthetic
---

# Multilingual Zero-Shot Classifier (small, 141M)

Classify text in 40+ languages into **any labels you choose**, with no training. Use it with the transformers
`zero-shot-classification` pipeline, like `facebook/bart-large-mnli`, but multilingual, smaller, and with an 8k-token
context window (fine-tuned at up to 1,024 tokens).

- **Multilingual**: trained on texts in 46 languages. Labels and the template can be in English (as good or better in our tests) or in the language of the text.
- **Commercially clean**: Apache-2.0, trained only on data that allows commercial use (no XNLI, ANLI or other
  non-commercial sets). See Training.
- **Small and fast**: 141M parameters, ModernBERT architecture (mmBERT), ONNX included for CPU and the browser.
- **New in v2.0 (January 2027)**: trained on whole label sets instead of single labels. Clearly better at picking one of many similar labels (intents): +0.06 to +0.11
  accuracy on MASSIVE, Banking77, MTOP and CLINC150. See Versions.
- **Honest numbers**: all models below were run by us with the same script and templates.

Try it in the browser: [Horizon-Labs/multilingual-zeroshot demo](https://huggingface.co/spaces/Horizon-Labs/multilingual-zeroshot).

Part of Horizon Labs' open models ([collection](https://huggingface.co/collections/Horizon-Labs/agent-i-o-guards-6ab403c49494bc2b71ca7669)).
Source code: [github.com/horizon-ai-labs/agent-io-guards](https://github.com/horizon-ai-labs/agent-io-guards).

## Quick start

```python
from transformers import pipeline

clf = pipeline("zero-shot-classification", model="Horizon-Labs/multilingual-zeroshot-small")
clf("Mi pedido llegó roto y quiero que me devuelvan el dinero.",
    candidate_labels=["refund request", "shipping question", "product praise", "account problem"])
# {'labels': ['refund request', ...], 'scores': [...]}

# several labels can apply at once
clf("The camera is great but the battery dies by noon.", ["camera", "battery", "screen", "price"], multi_label=True)

# a task-specific template often helps
clf("¿Me pones una alarma a las siete?", ["set an alarm", "play music", "weather"], hypothesis_template="The user wants to {}.")
```

Labels: `not_entailment` (0) and `entailment` (1). For each candidate label the model scores whether the text entails
"This example is {label}." (or your `hypothesis_template`). Any NLI-style use works too: pass `text` and `text_pair`
to a `text-classification` pipeline.

## On a CPU

| ONNX file | Size | Same yes/no decision as the float file | Top label right (325 texts from four sets) |
|---|---|---|---|
| `onnx/model.onnx` (float) | 563 MB | – | 0.610 |
| `onnx/model_quantized.onnx` (8-bit embedding table) | 268 MB | 99.9% | 0.610 |
| `onnx/model_uint8.onnx` (new: most weights 8-bit) | 171 MB | 99.3% | 0.608 |

`model_uint8.onnx` is the smallest download. On server CPUs with VNNI instructions it is also faster: a model of the same architecture and size took 61 ms instead of 115 ms for
128 tokens on one thread of an AMD EPYC 9654. On older CPUs without VNNI (EPYC 7662) it is as fast as the float file. In transformers.js use `dtype: "uint8"`:
the download is smaller, but the browser runtime (WebAssembly, one thread) was slower with it in our test, 534 ms against 372 ms for a short text with four labels.
Recipe: [sno-lab/multilingual-reranker-small-int8](https://huggingface.co/sno-lab/multilingual-reranker-small-int8).

## Evaluation

Sortable comparison with more models: [multilingual zero-shot classification leaderboard](https://huggingface.co/spaces/Horizon-Labs/multilingual-zeroshot-leaderboard).

Accuracy, single-label (`multi_label=False`: the label with the highest entailment score wins). English templates and
labels for every language; the same template for every model (e.g. "This text is about {}." for SIB-200). No model saw
these datasets' training splits, except where marked. ‡ = trained partly on data with non-commercial licenses (their
`-c` variants are the commercially usable ones). Script: `zeroshot/evaluate_zs.py`.

§ = **label names seen in our synthetic training data**. Since v1.1 our training data includes generic label
taxonomies (topics, news sections, Q&A question topics, emotions, sentiment) whose label names overlap these benchmarks'
label sets; for Yahoo Answers and AG News almost exactly. The label sets invented for v2.0 add more common names. No benchmark
texts were used, but on these rows our models are not zero-shot with respect to the label names, so compare with care. For v2.0 we
counted how many label names of each set occur anywhere among its 189k different training labels: AG News 4 of 4, Emotion 6 of 6, SST-2 2 of 2, SIB-200 and
MasakhaNEWS 7 of 7, BRIGHTER 6 of 6, GNAD10 6 of 9, Injongo 22 of 40, MInDS-14 7 of 14, Yahoo 5 of 10 (the older data has nearly all), CLINC150 60 of 150, DBpedia 5 of 14; few for
MTOP (8 of 88), Banking77 (5 of 77) and MASSIVE (3 of 59), none for TREC. Training label sets that resembled a test set with 10 or more labels (three or more
shared names that make up 30% of the set) were removed, and so were near-duplicates of test texts.

### Multilingual

| | **this model** (141M) | base (308M) | large (568M) | bge-m3-zeroshot-v2.0-c (568M) | mDeBERTa-v3-base-xnli (278M) | xlm-roberta-large-xnli (560M) | bge-m3-zeroshot-v2.0 (568M) ‡ |
|---|---|---|---|---|---|---|---|
| MASSIVE intents (60 labels), 16 languages | 0.479 | 0.505 | 0.535 | 0.411 | 0.351 | 0.404 | **0.611** |
| MTOP intents (88 labels), 6 languages | **0.463** | 0.420 | 0.424 | 0.303 | 0.353 | 0.386 | 0.442 |
| SIB-200 topics (7 labels), 16 languages § | 0.805 | 0.826 | 0.834 | 0.782 | 0.654 | 0.526 | **0.837** |

Per language, mean of MASSIVE and SIB-200:

| | **this model** (141M) | base (308M) | large (568M) | bge-m3-zeroshot-v2.0-c (568M) | mDeBERTa-v3-base-xnli (278M) | xlm-roberta-large-xnli (560M) | bge-m3-zeroshot-v2.0 (568M) ‡ |
|---|---|---|---|---|---|---|---|
| English | 0.710 | 0.713 | 0.716 | 0.596 | 0.537 | 0.504 | **0.752** |
| German | 0.638 | 0.675 | 0.685 | 0.607 | 0.527 | 0.472 | **0.748** |
| French | 0.672 | 0.703 | 0.704 | 0.617 | 0.526 | 0.487 | **0.753** |
| Spanish | 0.644 | 0.645 | 0.658 | 0.561 | 0.488 | 0.456 | **0.742** |
| Portuguese | 0.629 | 0.692 | 0.679 | 0.585 | 0.491 | 0.446 | **0.713** |
| Russian | 0.640 | 0.671 | 0.663 | 0.597 | 0.497 | 0.453 | **0.724** |
| Polish | 0.692 | 0.679 | 0.712 | 0.640 | 0.533 | 0.486 | **0.756** |
| Turkish | 0.635 | 0.671 | 0.680 | 0.605 | 0.491 | 0.455 | **0.713** |
| Arabic | 0.608 | 0.620 | 0.666 | 0.559 | 0.476 | 0.433 | **0.681** |
| Hindi | 0.620 | 0.641 | 0.675 | 0.589 | 0.511 | 0.459 | **0.719** |
| Chinese | 0.678 | 0.687 | 0.709 | 0.627 | 0.514 | 0.481 | **0.760** |
| Japanese | 0.699 | 0.706 | 0.695 | 0.637 | 0.530 | 0.492 | **0.752** |
| Korean | 0.617 | 0.656 | 0.707 | 0.610 | 0.494 | 0.486 | **0.714** |
| Vietnamese | 0.649 | 0.650 | 0.671 | 0.605 | 0.478 | 0.490 | **0.735** |
| Indonesian | 0.651 | 0.687 | 0.733 | 0.625 | 0.520 | 0.483 | **0.749** |
| Swahili | 0.493 | 0.546 | **0.595** | 0.484 | 0.430 | 0.359 | 0.573 |

### English

| | **this model** (141M) | base (308M) | large (568M) | bge-m3-zeroshot-v2.0-c (568M) | mDeBERTa-v3-base-xnli (278M) | xlm-roberta-large-xnli (560M) | bge-m3-zeroshot-v2.0 (568M) ‡ | bart-large-mnli (407M) | deberta-v3-base-zeroshot-v2.0 (184M) ‡ |
|---|---|---|---|---|---|---|---|---|---|
| AG News (4) § | 0.819 | 0.839 | 0.814 | 0.726 | 0.670 | 0.591 | **0.886** | 0.684 | 0.884 |
| Yahoo Answers (10) § | 0.632 | 0.649 | 0.658 | 0.564 | 0.497 | 0.529 | 0.654 | 0.586 | **0.672** |
| Banking77 (77) | 0.619 | 0.568 | 0.623 | 0.430 | 0.287 | 0.166 | 0.695 | 0.480 | **0.714** |
| CLINC150 (150) § | **0.690** | 0.672 | 0.680 | 0.597 | 0.484 | 0.623 | 0.661 | 0.679 | 0.615 |
| Emotion (6) § | 0.441 | 0.488 | 0.511 | 0.476 | 0.483 | 0.345 | 0.677 | 0.463 | **0.737** |
| SST-2 (2) § | 0.866 | 0.891 | 0.880 | 0.865 | 0.844 | 0.820 | 0.905 | 0.922 | **0.947** |
| MASSIVE, English only | 0.597 | 0.573 | 0.583 | 0.413 | 0.397 | 0.443 | 0.680 | 0.530 | **0.710** |
| SIB-200, English only | 0.824 | **0.853** | 0.848 | 0.779 | 0.676 | 0.564 | 0.824 | 0.760 | 0.745 |

### Eight test sets that had no part in building v2.0

v2.0 was developed on the sets above and below. Before training we fixed eight more sets and the limits v2.0 had to meet on them, and scored the final
candidate on them once. Same script; English labels and templates; up to 2,800 texts per set (samples of the test splits).

| | **this model** (141M) | v1.3 of this model | base (308M) | large (568M) | bge-m3-zeroshot-v2.0-c (568M) | mDeBERTa-v3-base-xnli (278M) | xlm-roberta-large-xnli (560M) | bge-m3-zeroshot-v2.0 (568M) ‡ |
|---|---|---|---|---|---|---|---|---|
| [MInDS-14](https://huggingface.co/datasets/PolyAI/minds14): spoken banking requests (14 labels), 14 locales § | **0.837** | 0.724 | 0.806 | 0.813 | 0.744 | 0.657 | 0.697 | 0.827 |
| [Injongo](https://huggingface.co/datasets/masakhane/InjongoIntent): intents (40), 17 languages, 16 of them African § | 0.192 | 0.128 | 0.210 | **0.367** | 0.177 | 0.199 | 0.169 | 0.216 |
| [MasakhaNEWS](https://huggingface.co/datasets/masakhane/masakhanews): news topics (7), 16 languages, mostly African § | 0.703 | 0.678 | 0.716 | **0.792** | 0.763 | 0.746 | 0.503 | 0.780 |
| [GNAD10](https://huggingface.co/datasets/community-datasets/gnad10): German news sections (9) § | 0.659 | 0.660 | 0.657 | **0.691** | 0.560 | 0.534 | 0.390 | 0.660 |
| [BRIGHTER](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories): emotions (6), 28 languages and variants § | 0.408 | 0.388 | 0.484 | **0.522** | 0.430 | 0.380 | 0.298 | 0.515 |
| DBpedia: entity classes (14), English § | 0.850 | 0.820 | **0.870** | 0.869 | 0.786 | 0.701 | 0.860 | 0.823 |
| TREC: question types (6), English | **0.628** | 0.510 | 0.536 | 0.396 | 0.404 | 0.464 | 0.546 | 0.258 |
| [fast-decisions](https://huggingface.co/datasets/fastino/fast-decisions) development files (not the benchmark): mean of 18 tasks, English § | **0.532** | 0.518 | 0.521 | 0.523 | 0.488 | 0.412 | 0.424 | 0.479 |
| Mean of the eight | 0.601 | 0.553 | 0.600 | **0.622** | 0.544 | 0.512 | 0.486 | 0.570 |

Emotions and intents in low-resource languages stay hard for all these models: below .2 for intents in most of the African languages with this one.

### Labels in the text's language

Users often write the candidate labels and the template in the language of the text. Below, the MASSIVE and SIB-200
label sets and templates were translated into each of the 15 non-English languages (by Qwen3.8-27B); accuracy is the mean
over those languages, next to the same languages with English labels.

| | MASSIVE, native labels | MASSIVE, English labels | SIB-200, native labels | SIB-200, English labels |
|---|---|---|---|---|
| **small (141M)** (this model) | 0.474 | 0.471 | 0.769 | 0.804 |
| base (308M) | 0.494 | 0.500 | 0.809 | 0.824 |
| large (568M) | 0.522 | 0.532 | 0.831 | 0.833 |
| bge-m3-zeroshot-v2.0-c | 0.423 | 0.411 | 0.741 | 0.782 |
| mDeBERTa-v3-base-xnli | 0.344 | 0.348 | 0.647 | 0.653 |
| bge-m3-zeroshot-v2.0 ‡ | 0.560 | 0.606 | 0.806 | 0.838 |

### Versions

v1.1 adds data with broad, reusable label taxonomies, so it is better on common categories (topics, emotions, sentiment,
aspects) — the § rows, where the label names are familiar to it. On label sets it has not seen it stays within about
±0.015 of v1.0 (slightly lower on some).

v1.3 adds native-language labels: for half of the non-English training texts, the label set and template were translated
into the text's language (by Qwen3.8-27B). It is clearly better when labels are written in the text's language (see
above); with English labels it is about the same or better on the unseen label sets (MASSIVE, Banking77), and the
table shows the other rows, which move in both directions.

**v2.0 (this version)** is trained on whole label sets: for each text the model sees the candidate labels together and learns the distribution a large
model gives over all of them, which is what the pipeline computes when you use it. It gains on every row below except AG News (-0.013); SIB-200 in English alone falls too (0.858 to 0.824), and
Portuguese is a little lower (0.640 to 0.629, mean of MASSIVE and SIB-200). Labels
and API are unchanged, but scores are not: if you use `multi_label=True` with a threshold, check the threshold again. We tried the same training on the base and
large models. Base did not meet our own limit on one test set (emotions), so base stays at v1.3 and large at v1.1.

(There is no v1.2 of this size: v1.2 was the distilled base model.)

To pin an earlier model, load it with `revision="v1.3"`, `revision="v1.1"` or `revision="v1.0"`.

| | v1.0 | v1.1 | v1.3 | **v2.0 (this version)** |
|---|---|---|---|---|
| MASSIVE (unseen label set) | 0.407 | 0.402 | 0.418 | **0.479** |
| MASSIVE, native labels (15 languages) | – | 0.380 | 0.423 | **0.474** |
| SIB-200, native labels (15 languages) | – | 0.716 | 0.761 | **0.769** |
| Banking77 (unseen label set) | 0.521 | 0.534 | 0.543 | **0.619** |
| MTOP (unseen label set) | – | 0.342 | 0.350 | **0.463** |
| CLINC150 § | – | 0.584 | 0.596 | **0.690** |
| XNLI (balanced acc.) | 0.774 | 0.760 | 0.758 | **0.776** |
| SIB-200 § | 0.773 | 0.789 | 0.797 | **0.805** |
| AG News § | 0.742 | 0.828 | **0.832** | 0.819 |
| Yahoo Answers § | 0.513 | 0.623 | 0.626 | **0.632** |
| Emotion § | 0.398 | **0.442** | 0.413 | 0.441 |
| SST-2 § | 0.818 | 0.837 | 0.841 | **0.866** |

### NLI

| | **this model** (141M) | base (308M) | large (568M) | bge-m3-zeroshot-v2.0-c (568M) | mDeBERTa-v3-base-xnli (278M) | xlm-roberta-large-xnli (560M) | bge-m3-zeroshot-v2.0 (568M) ‡ |
|---|---|---|---|---|---|---|---|
| XNLI test, 12 languages (balanced acc.) † | 0.776 | 0.798 | 0.800 | 0.825 | 0.845 | **0.992** | 0.818 |

† XNLI is included for reference only: xlm-roberta-large-xnli and mDeBERTa-xnli were trained on XNLI data (the
first scores 0.99, which suggests it saw the test sentences). Our models never saw XNLI.

### Train/test overlap audit (November 2026)

This audit covers the training data of v1.3, which v2.0 starts from. The new v2.0 texts were checked against all test sets before training; 8 near-duplicates were removed.

After an independent review of our evaluation practice we checked every evaluation set on this card against this model's training data:
for each item, the most similar training example (embedding search, confirmed by character-5-gram Jaccard similarity of normalised
text). Overlap means Jaccard ≥ 0.5, near-verbatim ≥ 0.8; our training data had been deduplicated against evaluation sets by exact match
only. Of 22,936 evaluation items, **13 (0.1%) overlap** with the training data (0 near-verbatim). No result on this card changes materially.

17 evaluation items are exact duplicates of another item in the same set (most in `massive` 17/4800).

Audit code: `inj/contam_audit_all.py` in https://github.com/horizon-ai-labs/agent-io-guards.

## Limitations

- English-only models trained with more (partly non-commercial) classification data are better on English topic
  and emotion benchmarks (e.g. deberta-v3-base-zeroshot-v2.0 on Emotion and Yahoo). If you only need English, compare
  them on your data.
- bge-m3-zeroshot-v2.0 (568M, trained partly on non-commercial data) scores higher on MASSIVE, SIB-200, Banking77 and Emotion.
- Zero-shot accuracy depends a lot on label wording and the template. Use descriptive labels ("request a refund"
  rather than "refund_req") and try a template that fits your task. The model links explicit wording better than
  implied categories. Example (small v1.1, multi-label, a gym review not like our training domains): "The machines are
  always taken after 5pm and half the treadmills are broken, but the coaches really know their stuff. For 60 euros a
  month I expected cleaner showers." gives equipment 0.99, trainers 0.97, membership cost 0.82, but hygiene only 0.28
  and crowding 0.03 (v1.0: trainers 0.56, membership cost 0.58).
- Broad labels (e.g. "world news", "education") tend to win over specific ones. Emotions close in meaning (joy / love
  / surprise) are often confused.
- With `multi_label=True`, scores are independent; tune the threshold on a few examples of your own.
- Lower-resource languages (e.g. Swahili) score clearly lower than high-resource ones. Languages that are not in the training data (Hausa, Igbo, Zulu, ...) are much
  lower still on intents and emotions; news topics work better.
- Much of the training data is synthetic (Qwen3.8-27B, Qwen4-35B-A3B) or machine-translated.

## Training

- Backbone: [jhu-clsp/mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) (MIT), sequence-pair classification, bf16, max length 1024.
- Data (label = does the text entail the hypothesis):
  - English NLI: [MultiNLI](https://huggingface.co/datasets/nyu-mll/multi_nli) (OANC and CC-BY-SA-3.0 parts),
    [SNLI](https://huggingface.co/datasets/stanfordnlp/snli) (CC-BY-SA-4.0), [WANLI](https://huggingface.co/datasets/alisawuffles/WANLI) (CC-BY-4.0).
  - 120k MultiNLI/WANLI pairs machine-translated by Qwen3.8-27B into 24 languages, with native and English hypotheses.
  - Synthetic zero-shot tasks by Qwen3.8-27B: FineWeb-Edu / FineWeb-2 passages (ODC-BY) labelled by topic, genre,
    audience, tone and purpose with near-miss wrong labels, and ~90k short texts (requests, reviews, tickets, posts,
    headlines) over 26 task types, 32 domains and 33 languages, each with an invented label set and hypothesis template.
  - (v2.0) Whole label sets by Qwen4-35B-A3B (Apache-2.0): 22,547 label sets of 2 to 50 labels (topics, intents, emotions, document types, ...) in 46 languages, each
    with texts written for its labels, and some with a FineWeb / FineWeb-2 passage; 700,828 texts. The model that wrote them also labels each text
    over the whole set (probabilities, mean of two label orders).
  - (v1.3) Native-language labels: label sets and templates of the non-English synthetic items translated by
    Qwen3.8-27B into the item's language; half of those items are trained with the native labels.
  - (v1.1) Generic taxonomies by Qwen3.8-27B: 24k new FineWeb / FineWeb-2 passages labelled for topic, text type,
    sentiment, audience, purpose and news section; ~130k short texts written for fixed label sets (emotion, sentiment,
    Q&A question topic, news section, customer-message topic, urgency, formality, spam) without using the label words;
    ~25k reviews in 8 domains mentioning aspects (e.g. "internet", "food") without naming them.
- The Qwen-generated classification data (short texts, taxonomies, aspects, labelled passages) is published as
  [Horizon-Labs/multilingual-zeroshot-synthetic](https://huggingface.co/datasets/Horizon-Labs/multilingual-zeroshot-synthetic).
- v2.0 recipe: starts from v1.3, two passes over the new texts, learning rate 3e-5; KL loss on the softmax over the candidate labels, plus a loss per text-label pair and the v1.3 training pairs, half of that loss on the probabilities of multilingual-zeroshot-large (so that
  `multi_label=True` and NLI use still work). The released weights are 0.3 x v1.3 + 0.7 x the trained model, chosen on the development sets. Code: `zeroshot/gen_sets.py`, `zeroshot/train_group.py`, `zeroshot/interpolate.py`.
- Not used: XNLI, ANLI, FEVER-NLI, any benchmark above.

## Changelog

- **2027-01-01, v2.0**: new weights trained on whole label sets, `onnx/model_uint8.onnx` added, eight new test sets on this card. The previous model is `revision="v1.3"`.
- **2026-12-31** (weights unchanged): `config.json` now also has the RoPE keys that `transformers` 4.x reads. Before, 4.x loaded the model without an error
  but with a wrong local RoPE base, so some outputs differed from the results on this card. If you use 4.x, download the model again. Outputs on 5.x are the same as before.
