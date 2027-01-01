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
library_name: transformers
pipeline_tag: zero-shot-classification
base_model: BAAI/bge-m3
tags:
- zero-shot-classification
- zero-shot
- nli
- natural-language-inference
- text-classification
- multilingual
- xlm-roberta
- bge-m3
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

# Multilingual Zero-Shot Classifier (large, 568M)

Classify text in 30+ languages into **any labels you choose**, with no training. Use it with the transformers
`zero-shot-classification` pipeline, like `facebook/bart-large-mnli`, but multilingual and with an 8k-token
context window (fine-tuned at up to 1,024 tokens).

- **Multilingual**: the text can be in any of the languages below; labels and the hypothesis template stay in English.
- **Commercially clean**: Apache-2.0, trained only on data that allows commercial use (no XNLI, ANLI or other
  non-commercial sets). See Training.
- **Most accurate of the family**: 568M parameters (bge-m3 / XLM-RoBERTa-large backbone, MIT), 8k context. Use a GPU for throughput; ONNX included for CPU (fp32, and int8 embeddings at 1.5 GB with 99-100% top-label agreement).
- **Honest numbers**: all models below were run by us with the same script and templates.

Try it in the browser: [Horizon-Labs/multilingual-zeroshot demo](https://huggingface.co/spaces/Horizon-Labs/multilingual-zeroshot).

Part of Horizon Labs' open models ([collection](https://huggingface.co/collections/Horizon-Labs/agent-i-o-guards-6ab403c49494bc2b71ca7669)).
Source code: [github.com/horizon-ai-labs/agent-io-guards](https://github.com/horizon-ai-labs/agent-io-guards).

## Quick start

```python
from transformers import pipeline

clf = pipeline("zero-shot-classification", model="Horizon-Labs/multilingual-zeroshot-large")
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

## Evaluation

Sortable comparison with more models: [multilingual zero-shot classification leaderboard](https://huggingface.co/spaces/Horizon-Labs/multilingual-zeroshot-leaderboard).

Accuracy, single-label (`multi_label=False`: the label with the highest entailment score wins). English templates and
labels for every language; the same template for every model (e.g. "This text is about {}." for SIB-200). No model saw
these datasets' training splits, except where marked. ‡ = trained partly on data with non-commercial licenses (their
`-c` variants are the commercially usable ones). Script: `zeroshot/evaluate_zs.py`.

§ = **label names seen in our synthetic training data**. Since v1.1 our training data includes generic label
taxonomies (topics, news sections, Q&A question topics, emotions, sentiment) whose label names overlap these benchmarks'
label sets; for Yahoo Answers and AG News almost exactly. No benchmark texts were used, but on these rows our models are
not zero-shot with respect to the label names, so compare with care. For CLINC150, 31 of the 150 intent names occur in
our training data. The MASSIVE, Banking77, MTOP and XNLI label sets were not used (1-2 names each occur by chance, such
as "play music").

**January 2027:** the small model has a new version, [v2.0](https://huggingface.co/Horizon-Labs/multilingual-zeroshot-small), trained on whole label sets. On fine-grained intents it is close to this model at a quarter of the size (better on MTOP and CLINC150, lower on MASSIVE); this model is better on topics, emotions and low-resource languages.
Its card also compares all three sizes on eight further test sets. The same training did not meet our limits on the base size and was not taken further for this one, so this model is unchanged.

### Multilingual

| | **this model** (568M) | small v2.0 (141M) | base (308M) | bge-m3-zeroshot-v2.0-c (568M) | mDeBERTa-v3-base-xnli (278M) | xlm-roberta-large-xnli (560M) | bge-m3-zeroshot-v2.0 (568M) ‡ |
|---|---|---|---|---|---|---|---|
| MASSIVE intents (60 labels), 16 languages | 0.535 | 0.479 | 0.505 | 0.411 | 0.351 | 0.404 | **0.611** |
| MTOP intents (88 labels), 6 languages | 0.424 | **0.463** | 0.420 | 0.303 | 0.353 | 0.386 | 0.442 |
| SIB-200 topics (7 labels), 16 languages § | 0.834 | 0.805 | 0.826 | 0.782 | 0.654 | 0.526 | **0.837** |

Per language, mean of MASSIVE and SIB-200:

| | **this model** (568M) | small v2.0 (141M) | base (308M) | bge-m3-zeroshot-v2.0-c (568M) | mDeBERTa-v3-base-xnli (278M) | xlm-roberta-large-xnli (560M) | bge-m3-zeroshot-v2.0 (568M) ‡ |
|---|---|---|---|---|---|---|---|
| English | 0.716 | 0.710 | 0.713 | 0.596 | 0.537 | 0.504 | **0.752** |
| German | 0.685 | 0.638 | 0.675 | 0.607 | 0.527 | 0.472 | **0.748** |
| French | 0.704 | 0.672 | 0.703 | 0.617 | 0.526 | 0.487 | **0.753** |
| Spanish | 0.658 | 0.644 | 0.645 | 0.561 | 0.488 | 0.456 | **0.742** |
| Portuguese | 0.679 | 0.629 | 0.692 | 0.585 | 0.491 | 0.446 | **0.713** |
| Russian | 0.663 | 0.640 | 0.671 | 0.597 | 0.497 | 0.453 | **0.724** |
| Polish | 0.712 | 0.692 | 0.679 | 0.640 | 0.533 | 0.486 | **0.756** |
| Turkish | 0.680 | 0.635 | 0.671 | 0.605 | 0.491 | 0.455 | **0.713** |
| Arabic | 0.666 | 0.608 | 0.620 | 0.559 | 0.476 | 0.433 | **0.681** |
| Hindi | 0.675 | 0.620 | 0.641 | 0.589 | 0.511 | 0.459 | **0.719** |
| Chinese | 0.709 | 0.678 | 0.687 | 0.627 | 0.514 | 0.481 | **0.760** |
| Japanese | 0.695 | 0.699 | 0.706 | 0.637 | 0.530 | 0.492 | **0.752** |
| Korean | 0.707 | 0.617 | 0.656 | 0.610 | 0.494 | 0.486 | **0.714** |
| Vietnamese | 0.671 | 0.649 | 0.650 | 0.605 | 0.478 | 0.490 | **0.735** |
| Indonesian | 0.733 | 0.651 | 0.687 | 0.625 | 0.520 | 0.483 | **0.749** |
| Swahili | **0.595** | 0.493 | 0.546 | 0.484 | 0.430 | 0.359 | 0.573 |

### English

| | **this model** (568M) | small v2.0 (141M) | base (308M) | bge-m3-zeroshot-v2.0-c (568M) | mDeBERTa-v3-base-xnli (278M) | xlm-roberta-large-xnli (560M) | bge-m3-zeroshot-v2.0 (568M) ‡ | bart-large-mnli (407M) | deberta-v3-base-zeroshot-v2.0 (184M) ‡ |
|---|---|---|---|---|---|---|---|---|---|
| AG News (4) § | 0.814 | 0.819 | 0.839 | 0.726 | 0.670 | 0.591 | **0.886** | 0.684 | 0.884 |
| Yahoo Answers (10) § | 0.658 | 0.632 | 0.649 | 0.564 | 0.497 | 0.529 | 0.654 | 0.586 | **0.672** |
| Banking77 (77) | 0.623 | 0.619 | 0.568 | 0.430 | 0.287 | 0.166 | 0.695 | 0.480 | **0.714** |
| CLINC150 (150) § | 0.680 | **0.690** | 0.672 | 0.597 | 0.484 | 0.623 | 0.661 | 0.679 | 0.615 |
| Emotion (6) § | 0.511 | 0.441 | 0.488 | 0.476 | 0.483 | 0.345 | 0.677 | 0.463 | **0.737** |
| SST-2 (2) § | 0.880 | 0.866 | 0.891 | 0.865 | 0.844 | 0.820 | 0.905 | 0.922 | **0.947** |
| MASSIVE, English only | 0.583 | 0.597 | 0.573 | 0.413 | 0.397 | 0.443 | 0.680 | 0.530 | **0.710** |
| SIB-200, English only | 0.848 | 0.824 | **0.853** | 0.779 | 0.676 | 0.564 | 0.824 | 0.760 | 0.745 |

### Labels in the text's language

Users often write the candidate labels and the template in the language of the text. Below, the MASSIVE and SIB-200
label sets and templates were translated into each of the 15 non-English languages (by Qwen3.8-27B); accuracy is the mean
over those languages, next to the same languages with English labels.

| | MASSIVE, native labels | MASSIVE, English labels | SIB-200, native labels | SIB-200, English labels |
|---|---|---|---|---|
| small v2.0 (141M) | 0.474 | 0.471 | 0.769 | 0.804 |
| base (308M) | 0.494 | 0.500 | 0.809 | 0.824 |
| **large (568M)** (this model) | 0.522 | 0.532 | 0.831 | 0.833 |
| bge-m3-zeroshot-v2.0-c | 0.423 | 0.411 | 0.741 | 0.782 |
| mDeBERTa-v3-base-xnli | 0.344 | 0.348 | 0.647 | 0.653 |
| bge-m3-zeroshot-v2.0 ‡ | 0.560 | 0.606 | 0.806 | 0.838 |

### NLI

| | **this model** (568M) | small v2.0 (141M) | base (308M) | bge-m3-zeroshot-v2.0-c (568M) | mDeBERTa-v3-base-xnli (278M) | xlm-roberta-large-xnli (560M) | bge-m3-zeroshot-v2.0 (568M) ‡ |
|---|---|---|---|---|---|---|---|
| XNLI test, 12 languages (balanced acc.) † | 0.800 | 0.776 | 0.798 | 0.825 | 0.845 | **0.992** | 0.818 |

† XNLI is included for reference only: xlm-roberta-large-xnli and mDeBERTa-xnli were trained on XNLI data (the
first scores 0.99, which suggests it saw the test sentences). Our models never saw XNLI.

### Community fine-tune

[minimodels-ai/classify-500m](https://huggingface.co/minimodels-ai/classify-500m) (Apache-2.0) is fine-tuned from this model with additional
intent data (MINDS-14, Bitext customer-support sets, MultiNLI/SNLI/WANLI; decontamination against our eval sets is described in its
submission). In our own re-run with the same script and files (December 2026) it scores higher on intents (macro over MASSIVE, MTOP,
Banking77, CLINC150: 0.604 vs 0.565 for this model) and on XNLI (0.842 vs 0.800), and slightly lower on topics (SIB-200 0.817 vs 0.834,
AG News 0.794 vs 0.813). If your labels are intents, try it. Details: [zero-shot leaderboard](https://huggingface.co/spaces/Horizon-Labs/multilingual-zeroshot-leaderboard).

### Train/test overlap audit (November 2026)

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
- bge-m3-zeroshot-v2.0 (568M, trained partly on non-commercial data) scores higher on MASSIVE, SIB-200 and MTOP.
- Zero-shot accuracy depends a lot on label wording and the template. Use descriptive labels ("request a refund"
  rather than "refund_req") and try a template that fits your task. The model links explicit wording better than
  implied categories. Example (small v1.1, multi-label, a gym review not like our training domains): "The machines are
  always taken after 5pm and half the treadmills are broken, but the coaches really know their stuff. For 60 euros a
  month I expected cleaner showers." gives equipment 0.99, trainers 0.97, membership cost 0.82, but hygiene only 0.28
  and crowding 0.03 (v1.0: trainers 0.56, membership cost 0.58).
- Broad labels (e.g. "world news", "education") tend to win over specific ones. Emotions close in meaning (joy / love
  / surprise) are often confused.
- With `multi_label=True`, scores are independent; tune the threshold on a few examples of your own.
- Lower-resource languages (e.g. Swahili) score clearly lower than high-resource ones.
- Much of the training data is synthetic (Qwen3.8-27B) or machine-translated.

## Training

- Backbone: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) (MIT), sequence-pair classification, bf16, max length 1024.
- Data (label = does the text entail the hypothesis):
  - English NLI: [MultiNLI](https://huggingface.co/datasets/nyu-mll/multi_nli) (OANC and CC-BY-SA-3.0 parts),
    [SNLI](https://huggingface.co/datasets/stanfordnlp/snli) (CC-BY-SA-4.0), [WANLI](https://huggingface.co/datasets/alisawuffles/WANLI) (CC-BY-4.0).
  - 120k MultiNLI/WANLI pairs machine-translated by Qwen3.8-27B into 24 languages, with native and English hypotheses.
  - Synthetic zero-shot tasks by Qwen3.8-27B: FineWeb-Edu / FineWeb-2 passages (ODC-BY) labelled by topic, genre,
    audience, tone and purpose with near-miss wrong labels, and ~90k short texts (requests, reviews, tickets, posts,
    headlines) over 26 task types, 32 domains and 33 languages, each with an invented label set and hypothesis template.
  - (v1.1) Generic taxonomies by Qwen3.8-27B: 24k new FineWeb / FineWeb-2 passages labelled for topic, text type,
    sentiment, audience, purpose and news section; ~130k short texts written for fixed label sets (emotion, sentiment,
    Q&A question topic, news section, customer-message topic, urgency, formality, spam) without using the label words;
    ~25k reviews in 8 domains mentioning aspects (e.g. "internet", "food") without naming them.
- The Qwen-generated classification data (short texts, taxonomies, aspects, labelled passages) is published as
  [Horizon-Labs/multilingual-zeroshot-synthetic](https://huggingface.co/datasets/Horizon-Labs/multilingual-zeroshot-synthetic).
- Not used: XNLI, ANLI, FEVER-NLI, any benchmark above.
