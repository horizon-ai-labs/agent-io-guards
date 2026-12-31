---
license: apache-2.0
language: [en, af, ar, az, bg, bn, bs, ca, ceb, cs, da, de, el, es, et, eu, fa, fi, fil, fr, gl, he, hi, hr, hu, hy, id, is, it, ja, ka, kk, ko, lt, lv, mk, ml, mr, ms, nb, nl, nn, pl, pt, ro, ru, sk, sl, sq, sr, sv, sw, ta, te, th, tr, uk, ur, vi, yo, zh]
library_name: transformers
pipeline_tag: token-classification
base_model: jhu-clsp/mmBERT-small
datasets:
- HuggingFaceFW/fineweb-2
- HuggingFaceFW/fineweb
tags: [ner, named-entity-recognition, token-classification, multilingual, modernbert, mmbert, onnx, transformers.js]
widget:
- text: "Angela Merkel met Emmanuel Macron in Paris to discuss the European Union."
- text: "El Real Madrid fichó al delantero brasileño Vinícius Júnior."
- text: "李华在北京大学学习中文。"
---

# Multilingual NER small (141M): people, organizations, locations and other names

Finds **PER, ORG, LOC and MISC** entities in 61 languages. The labels are those of
[bert-base-NER](https://huggingface.co/dslim/bert-base-NER) (`B-PER`, `I-PER`, ...), so it can replace that model without code changes.

- **Apache-2.0**, trained on openly licensed web text with labels from open-weight LLMs. No non-commercial training data.
- **0.809 mean F1 on Universal NER**, 29 human-annotated test sets that neither this model nor the baselines were trained on. The best baseline we
  tested, xlm-roberta-large-ner-hrl (560M), gets 0.799.
- Raw text in, character offsets out. No word segmentation needed for Chinese, Japanese or Thai.
- ONNX files for CPU and the browser. The int8 file (268 MB) gives the same tag as the full model for 99.95% of tokens.

If your text is English newswire, bert-base-NER is better: it scores 0.908 on CoNLL-2003, its own training domain, against 0.812 here.

## Usage

```python
from transformers import pipeline

ner = pipeline("token-classification", model="Horizon-Labs/multilingual-ner-small", aggregation_strategy="simple")
text = "Angela Merkel met Emmanuel Macron in Paris to discuss the European Union."
for e in ner(text):
    print(e["entity_group"], text[e["start"]:e["end"]].strip(), round(float(e["score"]), 2))
```

The start offset of an entity can include the space before it, hence the `strip()`. For long documents, split the text into overlapping passages of up to 512 tokens, the longest windows used in training.

transformers.js:

```js
import { pipeline } from "@huggingface/transformers";
const ner = await pipeline("token-classification", "Horizon-Labs/multilingual-ner-small", { dtype: "q8" });
console.log(await ner("Die Deutsche Bahn eröffnet einen neuen Bahnhof in Stuttgart."));
```

Try it in the browser: [demo](https://huggingface.co/spaces/Horizon-Labs/multilingual-ner).

## Evaluation

Entity-level F1 (exact span and type). All models read the same raw sentences through the same script (`code/ner/eval_ner.py`). Entity types a set does not annotate are ignored.

| Model | Parameters | Licence | Universal NER (29 sets, human) | CoNLL-2003 (English) | WikiNEuRal (9 languages) | WikiANN (31 languages) |
|---|---:|---|---:|---:|---:|---:|
| **this model (small)** | 141M | Apache-2.0 | 0.809 | 0.812 | 0.861 | 0.576 |
| [multilingual-ner-base](https://huggingface.co/Horizon-Labs/multilingual-ner-base) | 308M | Apache-2.0 | 0.821 | 0.817 | 0.867 | 0.595 |
| [xlm-roberta-large-ner-hrl](https://huggingface.co/Davlan/xlm-roberta-large-ner-hrl) | 560M | AFL-3.0 | 0.799 | – | – | – |
| [xlm-roberta-base-ner-hrl](https://huggingface.co/Davlan/xlm-roberta-base-ner-hrl) | 278M | AFL-3.0 | 0.783 | 0.861 | 0.819 | 0.520 |
| [bert-base-multilingual-cased-ner-hrl](https://huggingface.co/Davlan/bert-base-multilingual-cased-ner-hrl) | 178M | AFL-3.0 | 0.775 | 0.854 | 0.836 | 0.552 |
| [distilbert-base-multilingual-cased-ner-hrl](https://huggingface.co/Davlan/distilbert-base-multilingual-cased-ner-hrl) | 135M | AFL-3.0 | 0.732 | – | – | – |
| [wikineural-multilingual-ner](https://huggingface.co/Babelscape/wikineural-multilingual-ner) | 178M | CC-BY-NC-SA-4.0 | 0.717 | 0.713 | 0.962 | 0.586 |
| [bert-base-NER](https://huggingface.co/dslim/bert-base-NER) | 108M | MIT, English only | 0.309 | 0.908 | 0.511 | 0.278 |

- **Universal NER** (people, organizations and locations; human annotation on Universal Dependencies treebanks): mean over the 29 test sets with at least 100 entities. This is the main test. We used its
  *development* splits to choose teachers and settings, and ran the test splits once.
- **CoNLL-2003**: bert-base-NER and the xlm-r and mBERT hrl models were trained on it. We were not.
- **WikiNEuRal** and **WikiANN**: automatic annotation from Wikipedia. wikineural-multilingual-ner was trained on WikiNEuRal, so its 0.962 there is in-domain.
- "–": not measured.
- The table shows the released checkpoint (seed 0). Means over two seeds: 0.808 / 0.813 / 0.861 / 0.578.
- An earlier version (October 2026) missed the release thresholds we had set and was not published. This version was trained with better teachers and judged by thresholds written before it was trained: Universal NER at least
  .793, and no loss on the older sets. It passes those. It still misses one October threshold, a CoNLL-2003 F1 of .82.

### Universal NER by test set

| Language | Treebank | Entities | this model | xlm-roberta-large-ner-hrl | wikineural-multilingual-ner | bert-base-NER |
|---|---|---:|---:|---:|---:|---:|
| Albanian | sq_albner | 411 | 0.862 | 0.852 | 0.809 | 0.291 |
| Albanian | sq_wiki | 434 | 0.860 | 0.847 | 0.799 | 0.296 |
| Chinese | zh_gsd | 767 | 0.769 | 0.712 | 0.709 | 0.008 |
| Chinese | zh_pud | 1139 | 0.805 | 0.800 | 0.755 | 0.065 |
| Croatian | hr_set | 1403 | 0.928 | 0.923 | 0.835 | 0.286 |
| Czech | cs_pud | 1008 | 0.843 | 0.823 | 0.762 | 0.275 |
| Danish | da_ddt | 447 | 0.862 | 0.836 | 0.778 | 0.574 |
| English | en_ewt | 1088 | 0.803 | 0.788 | 0.698 | 0.709 |
| English | en_pud | 1075 | 0.839 | 0.811 | 0.808 | 0.809 |
| German | de_pud | 1039 | 0.843 | 0.831 | 0.775 | 0.322 |
| Greek | el_gdt | 436 | 0.715 | 0.687 | 0.631 | 0.236 |
| Hebrew | he_htb | 439 | 0.613 | 0.652 | 0.531 | 0.014 |
| Indonesian | id_csui | 514 | 0.813 | 0.817 | 0.670 | 0.394 |
| Indonesian | id_gsd | 993 | 0.777 | 0.776 | 0.692 | 0.348 |
| Indonesian | id_pud | 1110 | 0.776 | 0.766 | 0.734 | 0.323 |
| Japanese | ja_pud | 1150 | 0.792 | 0.762 | 0.708 | 0.012 |
| Korean | ko_pud | 1172 | 0.722 | 0.718 | 0.612 | 0.053 |
| Maghrebi Arabic in Latin script | qaf_arabizi | 194 | 0.272 | 0.186 | 0.038 | 0.057 |
| Norwegian Bokmål | nob_norne | 1259 | 0.854 | 0.881 | 0.729 | 0.437 |
| Norwegian Nynorsk | nno_norne | 897 | 0.902 | 0.896 | 0.729 | 0.416 |
| Portuguese | pt_bosque | 1215 | 0.906 | 0.881 | 0.810 | 0.501 |
| Portuguese | pt_pud | 1099 | 0.903 | 0.876 | 0.837 | 0.498 |
| Russian | ru_pud | 1036 | 0.745 | 0.744 | 0.691 | 0.137 |
| Serbian | sr_set | 847 | 0.941 | 0.938 | 0.872 | 0.262 |
| Slovak | sk_snk | 915 | 0.842 | 0.787 | 0.773 | 0.152 |
| Slovenian | sl_ssj | 724 | 0.866 | 0.889 | 0.736 | 0.214 |
| Swedish | sv_lines | 451 | 0.854 | 0.890 | 0.749 | 0.518 |
| Swedish | sv_pud | 1029 | 0.884 | 0.907 | 0.843 | 0.483 |
| Swedish | sv_talbanken | 196 | 0.869 | 0.901 | 0.674 | 0.272 |

xlm-roberta-large-ner-hrl is ahead of this model on 7 of the 29 sets.

## Training

- **Text**: 933,566 web passages from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (ODC-BY), 61 languages. We removed
  1,807 passages that overlap an evaluation sentence.
- **Labels**: majority vote of open-weight LLMs with MIT or Apache-2.0 licences: Qwen4-35B-A3B (three samples with reasoning), Inkling-2-Small and DeepSeek V4.1 Flash. 208,485 passages have labels from all three, 66,802 from two, and the
  rest from one. On samples of the Universal NER development sets, their vote reaches about .82 F1. The models trained on it reach .79 on the full development sets.
- **Augmentation**: each passage is also split into sentences, most of them with the punctuation set off by spaces as in tokenized corpora. 4,144,337 training rows.
- **Model**: mmBERT-small with a token-classification head, 2 epochs.
- The code is in `code/`. The labelled passages are not published.

## Limitations

- Entity boundaries and types follow the teachers' guidelines. They can differ from yours, for example on titles, nationalities (MISC here) or inflected names.
- Weakest test sets: Maghrebi Arabic in Latin script (0.272), Hebrew (0.613) and Greek (0.715). Many training languages, among them Hindi, Swahili and Tamil, have no human-annotated test here.
- MISC is a loose class (nationalities, languages, events, products, works, laws). Universal NER does not test it.
- Four types only. For emails, phone numbers, IDs and other personal data, use [pii-redactor-small](https://huggingface.co/Horizon-Labs/pii-redactor-small).
