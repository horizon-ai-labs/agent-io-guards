"""Model card of a single-pass classifier, all numbers read from result files.
python release/zeroshot/single/card.py SIZE RELEASE_JOB GATE_JOB DEV_A.json BASELINES_DIR OUT.md     RELEASE_JOB: run_build_single_release.sh; GATE_JOB: run_gate_single.sh; BASELINES_DIR: single.json (competitors) and ours.json (our NLI models) on the development sets"""
import json, sys
import numpy as np
size, rel, gate, dev, basel, out = sys.argv[1:7]; J = lambda p: json.load(open(p)); acc = lambda r: {k: v.get("all", v)["acc"] for k, v in r.items() if k[0] != "_" and isinstance(v, dict) and "acc" in v.get("all", v)}
NLI, GD, GC = f"Horizon-Labs/multilingual-zeroshot-{size}", "fastino/GLiNER2.5-multi-Decide", "knowledgator/gliclass-multilang-mini"; repo = f"Horizon-Labs/multilingual-zeroshot-fast-{size}"; M, PB = dict(small=(141, "jhu-clsp/mmBERT-small"), base=(308, "jhu-clsp/mmBERT-base"))[size]
LANG = "en de fr es pt it nl pl ru uk cs tr ar fa he hi bn zh ja ko vi id th sw el ro hu sv da no fi sk bg hr sr sl et lt ca ur ta te mr ms tl yo".split()


def group(s, pre):
    s = dict(s)
    for new, p in pre: x = [v for k, v in s.items() if k.startswith(p)]; s = {k: v for k, v in s.items() if not k.startswith(p)}; s |= {new: float(np.mean(x))} if x else {}
    return s


def table(names, cols, notes=None):
    """rows with the best value in bold, and the mean"""
    K = [k for k in names if all(k in c for c in cols.values())]; assert len(K) == len(names), set(names) - set(K); R = [(names[k], [c[k] for c in cols.values()]) for k in K]; R.append((f"**Mean of {len(K)}**", [float(np.mean([c[k] for k in K])) for c in cols.values()]))
    return "\n".join(["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"] + [f"| {n} | " + " | ".join(f"**{x:.3f}**" if round(x, 3) == round(max(v), 3) else f"{x:.3f}" for x in v) + " |" for n, v in R])


runs = list(J(f"{gate}/runs.json").values()); o = J(f"{gate}/others.json"); n = J(f"{gate}/nli.json"); HEAD = lambda a, b, c, d: {f"**this model** ({M}M)": a, f"[multilingual-zeroshot-{size}](https://huggingface.co/{NLI}) ({M}M), one pass per label": b, f"[GLiNER2.5-multi-Decide](https://huggingface.co/{GD}) (287M)": c, f"[gliclass-multilang-mini](https://huggingface.co/{GC}) (284M)": d}
FRESH = dict(afrisenti="AfriSenti: sentiment (3), 12 African languages", bitext="Bitext: customer-support intents (27), English", goemotions="GoEmotions: emotions (27), English §", medical="Medical abstracts: groups of conditions (5), English", news_africa_kinnews="KINNEWS: news (14), Kinyarwanda §", news_africa_swahili="Swahili news (6) §", news_southasia_gujarati="Gujarati news (3) §", news_southasia_malayalam="Malayalam news (3) §", news_southasia_sinhala="Sinhala news (5) §", news_southasia_telugu="Telugu news (5) §", snips="SNIPS: voice intents (7), English", xed="XED: emotions in film subtitles (8), 38 languages §")
DEV = dict(massive="MASSIVE: intents (59), 16 languages", mtop="MTOP: intents (88), 6 languages", minds14="MInDS-14: banking intents (14), 14 locales", injongo="Injongo: intents (40), 17 mostly African languages", banking77="Banking77: intents (77), English", clinc="CLINC150: intents (150), English", sib200="SIB-200: topics (7), 16 languages", masakhanews="MasakhaNEWS: news (7), 16 mostly African languages", gnad10="GNAD10: news (9), German", agnews="AG News (4), English", yahoo="Yahoo Answers: topics (10), English", dbpedia="DBpedia: entity classes (14), English", brighter="BRIGHTER: emotions (6), 28 languages", emotion="Emotion (6), English", sst2="SST-2: sentiment (2), English", trec="TREC: question types (6), English", fast_decisions="fast-decisions development files (not the benchmark): mean of 18 tasks, English")
A, B = acc(runs[0]), acc(runs[1]); G = HEAD(A, acc(n[NLI]), acc(o[GD]), acc(o[GC])); mean = lambda d, K: float(np.mean([d[k] for k in K])); gm = {k: mean(v, FRESH) for k, v in zip(("a", "nli", "gd", "gc"), G.values())}; bm = mean(B, FRESH); fd = [("fast_decisions", "fd_")]
D = HEAD(*(group(acc(r), fd) for r in (next(iter(J(dev).values())), J(f"{basel}/ours.json")[NLI], J(f"{basel}/single.json")[GD], J(f"{basel}/single.json")[GC])))
s1, s2 = next(iter(J(f"{gate}/speed_single.json").values()))["massive"], J(f"{gate}/speed_nli.json")[NLI]["_meta"]["sets"]["massive"]; O = J(f"{rel}/onnx_check.json"); sec = s1["seconds"]
worse = lambda T, names: [(names[k], [c.split("]")[0].strip("[") for c, v in list(T.items())[1:] if v[k] > list(T.values())[0][k] + .03]) for k in names]
lose = "\n".join(f"  - {k}: {', '.join(w)}" for T, N in ((G, FRESH), (D, DEV)) for k, w in worse(T, N) if w); ox = {k: O[k] for k in ("model.onnx", "model_quantized.onnx", "model_uint8.onnx")}
start = f"[{NLI}](https://huggingface.co/{NLI}) v2.0 (its encoder)" if size == "small" else f"[{PB}](https://huggingface.co/{PB})"; lr = dict(small="5e-5", base="3e-5")[size]
open(out, "w").write(f"""---
license: apache-2.0
language:
- multilingual
{chr(10).join("- '" + l + "'" if l == "no" else "- " + l for l in LANG)}
library_name: transformers
pipeline_tag: zero-shot-classification
base_model: {PB if size == 'base' else NLI}
tags:
- zero-shot-classification
- zero-shot
- text-classification
- intent-classification
- topic-classification
- multilingual
- modernbert
- mmbert
- onnx
datasets:
- Horizon-Labs/multilingual-zeroshot-label-sets
- Horizon-Labs/multilingual-zeroshot-synthetic
---

# Multilingual Zero-Shot Classifier, one pass for all labels ({size}, {M}M)

Classify text in 40+ languages into **any labels you choose**, with no training. This model reads all labels and the text **in one forward pass**, so 60 labels cost about as much as 5.
The usual zero-shot models (NLI) need one pass for every label.

- **Fast**: {s2 / sec:.0f} times the speed of our NLI model of the same size on a set with 59 labels ({s1['n'] / sec:,.0f} against {s1['n'] / s2:,.0f} texts per second on one H100, batches of 32).
- **Picks between many similar labels**: see the intent sets below.
- **No extra library, no remote code**: a stock `ModernBertForTokenClassification`; the helper file `zero_shot.py` in this repository is 50 lines and needs only `torch` and `transformers`.
- **Apache-2.0**, trained only on openly licensed data and on texts and labels made by an Apache-2.0 model.

It picks **one** label. If several labels can apply to a text, or if you want to use the `zero-shot-classification` pipeline, take [multilingual-zeroshot-{size}](https://huggingface.co/{NLI}).

## Quick start

```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download("{repo}", ignore_patterns=["onnx/*"])
sys.path.insert(0, path)
from zero_shot import ZeroShot

clf = ZeroShot(path)
clf("Mi pedido llegó roto y quiero que me devuelvan el dinero.",
    ["refund request", "shipping question", "product praise", "account problem"])
# [('refund request', ...), ...]   best first, the scores sum to 1

# many texts at once, and a few words on what the labels mean
clf(["Weck mich um sieben.", "Play some jazz"], ["set an alarm", "play music", "weather"], question="the intent of the request")
```

`question` is optional free text: "the topic of the news article", or a sentence with a gap such as "The user wants to ...". The tables below use such sentences.

Without the helper, this is the whole input format: `question <unused0> label 1 <unused0> label 2 ... <unused1> text`. The output at each `<unused0>` token is the score of the label after it; a softmax over them gives the probabilities.
The labels come first, so a long text loses its end, never a label. Trained with up to 1,024 tokens, labels included.

The `pipeline("zero-shot-classification")` of transformers does not work with this model: it expects an NLI model.

## Evaluation

All models were run by us on the same texts and labels (`zeroshot/evaluate_single.py`, `zeroshot/evaluate_zs.py`). Accuracy. Our models get a sentence per set as question or template; GLiNER and GLiClass run through their own libraries with the plain label names and, where the library takes one, a one-word task name.

### Twelve test sets that had no part in building this model

Before training we fixed these sets and the limits the model had to meet on them, and scored the final model on them once.

{table(FRESH, G)}

A second model, trained the same way with other random seeds, has a mean of {bm:.3f} (this one {gm['a']:.3f}). The limits were checked on the mean of both.

§ = the training data has other label sets with **similar names** (common emotions, news sections). No test text was used, and training label sets that share three or more names and 30% of their labels with a test set of 10 or more labels were removed, but on these rows the names are familiar to the model.

### Development sets

We chose the settings on these 17 sets, and designed the second part of the training data after seeing where the first version was weak on them. **Read these numbers as optimistic for this model.**

{table(DEV, D)}

### Where another model is better

Sets on which another model in the tables is more than .03 ahead:

{lose or '  - none'}

## ONNX files for the CPU

| File | Size | Same top label as PyTorch ({O['model.onnx']['n']} texts of five development sets) | Accuracy |
|---|---|---|---|
""" + "\n".join(f"| `onnx/{k}`{dict(zip(ox, (' (float)', ' (8-bit embedding table)', ' (most weights 8-bit)')))[k]} | {v['mb']:,.0f} MB | {v['same_top']:.1%} | {v['acc']:.3f} |" for k, v in ox.items()) + f"""

Take `model_quantized.onnx` first. `model_uint8.onnx` is the smallest, but it changes the top label for {1 - O['model_uint8.onnx']['same_top']:.0%} of the texts; test it on your data.

## Limitations

- **One label per text.** The scores compare the labels with each other. They are not independent probabilities, so a threshold per label does not work well. If no label fits, the best of them still gets a high score; add a label such as "other" and test it.
- Emotions, and intents in low-resource languages, stay hard.
- The label wording matters. Use descriptive labels ("request a refund" rather than "refund_req").
- Labels plus text must fit into the token limit; 150 short labels are about 600 tokens.
- The training texts and labels are mostly synthetic (Qwen4-35B-A3B, Qwen3.8-27B) or web passages labelled by these models, so their mistakes and habits are in this model too.

## Training

- Start: {start}. One pass over 1.18 million texts, learning rate {lr}, 32 texts per step. The released weights are the plain average of three runs with different seeds.
- Data, part 1: [multilingual-zeroshot-label-sets](https://huggingface.co/datasets/Horizon-Labs/multilingual-zeroshot-label-sets), 646,434 texts with their own label sets, without the sets that overlap with a test set.
- Data, part 2: 537,458 rows with broad label sets (topics, sections, genres, tone, emotions, sentiment) over texts of part 1, of [multilingual-zeroshot-synthetic](https://huggingface.co/datasets/Horizon-Labs/multilingual-zeroshot-synthetic) and web passages from FineWeb / FineWeb-2 (ODC-BY).
- Qwen4-35B-A3B (Apache-2.0) gave a probability for every label; the loss is the KL divergence to them over the whole label set, plus a smaller loss per label.
- Near-duplicates of test texts were removed (embedding search, then character 5-grams).
- Code: [github.com/horizon-ai-labs/agent-io-guards](https://github.com/horizon-ai-labs/agent-io-guards), folder `zeroshot` (`train_single.py`, `single_pass.py`, `gate_single.py`).

Part of Horizon Labs' open models ([collection](https://huggingface.co/collections/Horizon-Labs/agent-i-o-guards-6ab403c49494bc2b71ca7669)).
""")
print(repo, {k: round(v, 4) for k, v in gm.items()}, "B", round(bm, 4), "speed", round(s2 / sec, 1))
