"""Dataset card from filter.py's stats.json.  python release/label_sets/card.py DIR  -> DIR/README.md"""
import json, sys
d = sys.argv[1]; s = json.load(open(f"{d}/stats.json")); T, S, X, G, A = s["texts"], s["label sets"], s["dropped sets"], s["dropped texts"], s["teacher agrees with the writer"]; n = T["train"] + T["test"]
ISO = dict(English="en", German="de", French="fr", Spanish="es", Portuguese="pt", Italian="it", Dutch="nl", Polish="pl", Russian="ru", Ukrainian="uk", Czech="cs", Turkish="tr", Arabic="ar", Persian="fa", Hebrew="he", Hindi="hi", Bengali="bn", Chinese="zh", Japanese="ja",
           Korean="ko", Vietnamese="vi", Indonesian="id", Thai="th", Swahili="sw", Greek="el", Romanian="ro", Hungarian="hu", Swedish="sv", Danish="da", Norwegian="no", Finnish="fi", Slovak="sk", Bulgarian="bg", Croatian="hr", Serbian="sr", Slovenian="sl", Estonian="et",
           Lithuanian="lt", Catalan="ca", Urdu="ur", Tamil="ta", Telugu="te", Marathi="mr", Malay="ms", Filipino="tl", Yoruba="yo")
langs = [l for l in s["text_language"] if l in ISO]; few = [f"{l} ({v:,})" for l, v in s["text_language"].items() if v < 6500]; en = s["text_language"]["English"]; enl = s["label_language"]["English"]
kinds = "\n".join(f"| {k} | {v:,} |" for k, v in s["kind"].items())
open(f"{d}/README.md", "w").write(f"""---
license: apache-2.0
language:
{chr(10).join('- ' + ISO[l] for l in langs)}
multilinguality:
- multilingual
task_categories:
- zero-shot-classification
- text-classification
task_ids:
- intent-classification
- topic-classification
size_categories:
- 100K<n<1M
tags:
- synthetic
- zero-shot-classification
- label-sets
- soft-labels
- distillation
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: test
    path: data/test.parquet
pretty_name: Multilingual Zero-Shot Label Sets
---

# Multilingual Zero-Shot Label Sets

{n:,} short texts in {len(s['text_language'])} languages, each with its **own set of 2 to 50 candidate labels** and a probability for every label.
There are {S['train'] + S['test']:,} different label sets: intents, departments, topics, emotions, risks and more.

Most classification data has one fixed label set. Zero-shot classifiers, embedding models and routers have to pick the right label from a set they have never seen,
often with several labels that are close to each other. This dataset is made for that: many sets, whole sets, and soft labels over the whole set.

We trained [multilingual-zeroshot-small v2.0](https://huggingface.co/Horizon-Labs/multilingual-zeroshot-small) on an earlier, unscreened version of it. Together with our older data it raised accuracy on public intent
benchmarks (MASSIVE, Banking77, MTOP, CLINC150) by 0.06 to 0.11 over v1.3. The base and large models gained less and we did not release them.

```python
from datasets import load_dataset

d = load_dataset("Horizon-Labs/multilingual-zeroshot-label-sets", split="train")
r = d[0]
print(r["text"], r["labels"], r["labels"][r["best_label"]])
```

## Columns

| Column | Meaning |
|---|---|
| `label_set_id` | Texts with the same id share the label set. **Split by this column**, not by row |
| `text`, `text_language` | The text and its language |
| `labels` | The candidate labels, 2 to 50 |
| `label_probs` | Probability of each label from the teacher, in the order of `labels` |
| `best_label` | Index of the most probable label |
| `written_for` | Index of the label the text was written for |
| `label_meanings` | A short English explanation of each label |
| `hypothesis_template` | A sentence with `{{}}` for the label, for NLI-style models; empty for some sets |
| `kind`, `naming_style`, `label_language` | What the labels say, how they are written (plain words, snake_case, ...) and their language |

## How it was made

All steps used one open-weight model, Qwen4-35B-A3B (Apache-2.0). No text comes from a closed model.

1. **Design.** For a random web excerpt from FineWeb or FineWeb-2, used only as a hint for the field, the model designed a label set of a given kind, size, naming style and language. The excerpts are not in this dataset.
2. **Write.** The model wrote texts, each for one label of the set, in varied languages, lengths and styles.
3. **Score.** The model saw each text with all labels and their meanings as a multiple-choice question, in two label orders. `label_probs` is the average.
4. **Remove overlap.** Label sets that resembled one of our public test sets, and near-duplicates of test texts, were removed.
5. **Screen.** The same model checked every text, asked a second time about doubtful ones, and checked every label set. We removed {X['sexual topic in the labels']:,} label sets that name or are about sexual topics, {X['text linked to minors']:,} more with a text that the check linked to both sexual content and minors, {X['a fifth or more of the texts flagged']:,} more where at least a
   fifth of the texts was flagged (sexual, harmful or hateful), and {G['flagged one by one']:,} single texts from other sets.

The label the teacher found most probable is the label the text was written for in {100 * (A['train'] + A['test']) / n:.0f}% of the texts. Where they differ, the text is often a borderline case, or the writer missed the label.

## Splits

| Split | Texts | Label sets |
|---|---|---|
| train | {T['train']:,} | {S['train']:,} |
| test | {T['test']:,} | {S['test']:,} |

No label set is in both splits. The test sets are the ones we held out when we trained multilingual-zeroshot-small v2.0. Later models of ours may have been trained on them, and we will say so on their cards.

## What is in it

{en:,} texts are in English ({100 * en / n:.0f}%). {'Languages with few texts: ' + ', '.join(few) + '. ' if few else ''}Labels are in English for {100 * enl / n:.0f}% of the texts, also for most texts in other languages.

| What the labels say | Texts |
|---|---|
{kinds}

## Limitations

- **Everything is synthetic**, labels included. No person checked the texts one by one. One model wrote and scored them, so its mistakes and habits are in both the texts and the probabilities.
- **The test split measures agreement with that model**, not with people. Use real benchmarks for claims about quality.
- Texts written for a label are clearer than real messages. The teacher is very sure of itself on most of them, so the probabilities are often close to 0 or 1.
- Quality in languages such as Yoruba and Swahili is likely lower than in English. We have not measured it.
- Names, e-mail addresses and phone numbers in the texts are invented. One may match a real one by accident.
- The screen is a model too. Some unpleasant texts remain, for example complaints, crime reports and insults in moderation label sets, and some harmless ones were removed.

## Code

The generation script is `zeroshot/gen_sets.py`, and the build, screen and filter scripts are in `release/label_sets/`, in [our repository](https://github.com/horizon-ai-labs/agent-io-guards).

## Related

- [Multilingual zero-shot classification leaderboard](https://huggingface.co/spaces/Horizon-Labs/multilingual-zeroshot-leaderboard)
- [multilingual-zeroshot-synthetic](https://huggingface.co/datasets/Horizon-Labs/multilingual-zeroshot-synthetic), our older data with entailment pairs
""")
