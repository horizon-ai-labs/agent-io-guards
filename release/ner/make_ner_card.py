"""Model card for Horizon-Labs/multilingual-ner-{small,base} (v1.0, second NER attempt).   python release/ner/make_ner_card.py SIZE RELEASE_DIR OUT
Numbers come from release/evals/ner_v2_{small,base}.json (both seeds), ner_uner_test_baselines.json, ner_baselines.json and ner_v2_data_stats.json."""
import json, os, sys

size, rd, out = sys.argv[1:4]; other = "base" if size == "small" else "small"
REPO, OTHER = f"Horizon-Labs/multilingual-ner-{size}", f"Horizon-Labs/multilingual-ner-{other}"
P = {"small": "141M", "base": "308M"}; J = lambda f: json.load(open(f"release/evals/{f}.json"))
R, O, U, B, st = J(f"ner_v2_{size}"), J(f"ner_v2_{other}"), J("ner_uner_test_baselines"), J("ner_baselines"), J("ner_v2_data_stats")
me, ot = R["seed0"], O["seed0"]; mean2 = lambda k: (R["seed0"][k] + R["seed1"][k]) / 2; f3 = lambda x: "–" if x is None else f"{x:.3f}"
link = lambda m: f"[{m.split('/')[1]}](https://huggingface.co/{m})"
BL = [("Davlan/xlm-roberta-large-ner-hrl", "560M", "AFL-3.0"), ("Davlan/xlm-roberta-base-ner-hrl", "278M", "AFL-3.0"), ("Davlan/bert-base-multilingual-cased-ner-hrl", "178M", "AFL-3.0"),
      ("Davlan/distilbert-base-multilingual-cased-ner-hrl", "135M", "AFL-3.0"), ("Babelscape/wikineural-multilingual-ner", "178M", "CC-BY-NC-SA-4.0"), ("dslim/bert-base-NER", "108M", "MIT, English only")]
row = lambda n, p, lic, a, b: f"| {n} | {p} | {lic} | {f3(a.get('_uner'))} | {f3(b.get('_conll'))} | {f3(b.get('_wikineural'))} | {f3(b.get('_wikiann'))} |"
rows = [row(f"**this model ({size})**", P[size], "Apache-2.0", me, me), row(link(OTHER), P[other], "Apache-2.0", ot, ot)] + [row(link(m), p, lic, U[m], B.get(m, {})) for m, p, lic in BL]
main = "\n".join(["| Model | Parameters | Licence | Universal NER (29 sets, human) | CoNLL-2003 (English) | WikiNEuRal (9 languages) | WikiANN (31 languages) |", "|---|---:|---|---:|---:|---:|---:|"] + rows)
LN = dict(cs="Czech", da="Danish", de="German", el="Greek", en="English", he="Hebrew", hr="Croatian", id="Indonesian", ja="Japanese", ko="Korean", nno="Norwegian Nynorsk", nob="Norwegian Bokmål", pt="Portuguese",
          qaf="Maghrebi Arabic in Latin script", ru="Russian", sk="Slovak", sl="Slovenian", sq="Albanian", sr="Serbian", sv="Swedish", zh="Chinese")
XL, WN, DS = U["Davlan/xlm-roberta-large-ner-hrl"], U["Babelscape/wikineural-multilingual-ner"], U["dslim/bert-base-NER"]
sets = sorted((k for k, v in me.items() if k.startswith("uner_") and k != "uner_dev" and v["gold"] >= 100 and "gsdsimp" not in k), key=lambda k: (LN[k.split("_")[-1]], k)); assert len(sets) == 29
per = "\n".join(["| Language | Treebank | Entities | this model | xlm-roberta-large-ner-hrl | wikineural-multilingual-ner | bert-base-NER |", "|---|---|---:|---:|---:|---:|---:|"] +
                [f"| {LN[k.split('_')[-1]]} | {'_'.join(k.split('_')[1:-1])} | {me[k]['gold']} | {f3(me[k]['f1'])} | {f3(XL[k]['f1'])} | {f3(WN[k]['f1'])} | {f3(DS[k]['f1'])} |" for k in sets])
lost = [k for k in sets if XL[k]["f1"] > me[k]["f1"]]; e = st["entities"]
oc = json.load(open(f"{rd}/onnx_check.json")); q = oc["model_quantized.onnx"]; en = [k for k in sets if k.endswith("_en")]
GATE = dict(small="CoNLL-2003 F1 of .82", base="CoNLL-2003 F1 of .84")[size]

open(out, "w").write(f"""---
license: apache-2.0
language: [en, af, ar, az, bg, bn, bs, ca, ceb, cs, da, de, el, es, et, eu, fa, fi, fil, fr, gl, he, hi, hr, hu, hy, id, is, it, ja, ka, kk, ko, lt, lv, mk, ml, mr, ms, nb, nl, nn, pl, pt, ro, ru, sk, sl, sq, sr, sv, sw, ta, te, th, tr, uk, ur, vi, yo, zh]
library_name: transformers
pipeline_tag: token-classification
base_model: jhu-clsp/mmBERT-{size}
datasets:
- HuggingFaceFW/fineweb-2
- HuggingFaceFW/fineweb
tags: [ner, named-entity-recognition, token-classification, multilingual, modernbert, mmbert, onnx, transformers.js]
widget:
- text: "Angela Merkel met Emmanuel Macron in Paris to discuss the European Union."
- text: "El Real Madrid fichó al delantero brasileño Vinícius Júnior."
- text: "李华在北京大学学习中文。"
---

# Multilingual NER {size} ({P[size]}): people, organizations, locations and other names

Finds **PER, ORG, LOC and MISC** entities in 61 languages. The labels are those of
[bert-base-NER](https://huggingface.co/dslim/bert-base-NER) (`B-PER`, `I-PER`, ...), so it can replace that model without code changes.

- **Apache-2.0**, trained on openly licensed web text with labels from open-weight LLMs. No non-commercial training data.
- **{f3(me['_uner'])} mean F1 on Universal NER**, 29 human-annotated test sets that neither this model nor the baselines were trained on. The best baseline we
  tested, xlm-roberta-large-ner-hrl (560M), gets {f3(XL['_uner'])}.
- Raw text in, character offsets out. No word segmentation needed for Chinese, Japanese or Thai.
- ONNX files for CPU and the browser. The int8 file ({q['mb']:.0f} MB) gives the same tag as the full model for {100 * q['token_agreement']:.2f}% of tokens.

If your text is English newswire, bert-base-NER is better: it scores {f3(B['dslim/bert-base-NER']['_conll'])} on CoNLL-2003, its own training domain, against {f3(me['_conll'])} here.

## Usage

```python
from transformers import pipeline

ner = pipeline("token-classification", model="{REPO}", aggregation_strategy="simple")
text = "Angela Merkel met Emmanuel Macron in Paris to discuss the European Union."
for e in ner(text):
    print(e["entity_group"], text[e["start"]:e["end"]].strip(), round(float(e["score"]), 2))
```

The start offset of an entity can include the space before it, hence the `strip()`. For long documents, split the text into overlapping passages of up to 512 tokens, the longest windows used in training.

transformers.js:

```js
import {{ pipeline }} from "@huggingface/transformers";
const ner = await pipeline("token-classification", "{REPO}", {{ dtype: "q8" }});
console.log(await ner("Die Deutsche Bahn eröffnet einen neuen Bahnhof in Stuttgart."));
```

Try it in the browser: [demo](https://huggingface.co/spaces/Horizon-Labs/multilingual-ner).

## Evaluation

Entity-level F1 (exact span and type). All models read the same raw sentences through the same script (`code/ner/eval_ner.py`). Entity types a set does not annotate are ignored.

{main}

- **Universal NER** (people, organizations and locations; human annotation on Universal Dependencies treebanks): mean over the 29 test sets with at least 100 entities. This is the main test. We used its
  *development* splits to choose teachers and settings, and ran the test splits once.
- **CoNLL-2003**: bert-base-NER and the xlm-r and mBERT hrl models were trained on it. We were not.
- **WikiNEuRal** and **WikiANN**: automatic annotation from Wikipedia. wikineural-multilingual-ner was trained on WikiNEuRal, so its {f3(B['Babelscape/wikineural-multilingual-ner']['_wikineural'])} there is in-domain.
- "–": not measured.
- The table shows the released checkpoint (seed 0). Means over two seeds: {f3(mean2('_uner'))} / {f3(mean2('_conll'))} / {f3(mean2('_wikineural'))} / {f3(mean2('_wikiann'))}.
- An earlier version (October 2026) missed the release thresholds we had set and was not published. This version was trained with better teachers and judged by thresholds written before it was trained: Universal NER at least
  {'.793' if size == 'small' else '.809'}, and no loss on the older sets. It passes those. It still misses one October threshold, a {GATE}.

### Universal NER by test set

{per}

xlm-roberta-large-ner-hrl is ahead of this model on {len(lost)} of the 29 sets.

## Training

- **Text**: {st['n_in'] - st['removed_eval_overlap']:,} web passages from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (ODC-BY), 61 languages. We removed
  {st['removed_eval_overlap']:,} passages that overlap an evaluation sentence.
- **Labels**: majority vote of open-weight LLMs with MIT or Apache-2.0 licences: Qwen4-35B-A3B (three samples with reasoning), Inkling-2-Small and DeepSeek V4.1 Flash. 208,485 passages have labels from all three, 66,802 from two, and the
  rest from one. On samples of the Universal NER development sets, their vote reaches about .82 F1. The models trained on it reach {'.79' if size == 'small' else '.80–.81'} on the full development sets.
- **Augmentation**: each passage is also split into sentences, most of them with the punctuation set off by spaces as in tokenized corpora. {st['train']:,} training rows.
- **Model**: mmBERT-{size} with a token-classification head, 2 epochs.
- The code is in `code/`. The labelled passages are not published.

## Limitations

- Entity boundaries and types follow the teachers' guidelines. They can differ from yours, for example on titles, nationalities (MISC here) or inflected names.
- Weakest test sets: Maghrebi Arabic in Latin script ({f3(me['uner_qaf_arabizi_qaf']['f1'])}), Hebrew ({f3(me['uner_he_htb_he']['f1'])}) and Greek ({f3(me['uner_el_gdt_el']['f1'])}). Many training languages, among them Hindi, Swahili and Tamil, have no human-annotated test here.
- MISC is a loose class (nationalities, languages, events, products, works, laws). Universal NER does not test it.
- Four types only. For emails, phone numbers, IDs and other personal data, use [pii-redactor-{size}](https://huggingface.co/Horizon-Labs/pii-redactor-{size}).
""")
print("written", out, "lost", lost)
