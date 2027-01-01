"""Card of multilingual-zeroshot-small v2.0, made from the live v1.3 card.  python release/zeroshot/card_small_v2.py LIVE.md OUT.md QUANT.json
Needs release/zeroshot/merge_v2_small.py first; QUANT.json = release/quant_cpu.py on the release files."""
import json, re, sys
import numpy as np
live, out, quant = sys.argv[1:4]; E = "release/evals"; J = lambda p: json.load(open(p)); t = open(live).read(); me, old, F, Q = J(f"{E}/zs_small.json"), J(f"{E}/zs_small_v1.3.json"), J(f"{E}/zs_fresh.json"), J(quant)
from zs_tables import LANG, line, value


def sub(a, b): global t; assert t.count(a) == 1, (t.count(a), a[:80]); t = t.replace(a, b)


L, new, mode = t.split("\n"), [], None
for l in L:
    c = [x.strip() for x in l.strip("| ").split("|")] if l.startswith("|") else None
    if c is None: mode = None
    elif "**this model** (141M)" in l: mode = "this"
    elif "**v1.3 (this version)**" in l: mode = "ver"; l = l.replace("**v1.3 (this version)**", "v1.3 | **v2.0 (this version)**")
    elif l.startswith("|---"): l = l + "---|" if mode == "ver" else l
    elif mode == "this": assert c[1].strip("*") == f"{value(old, c[0]):.3f}", l; l = line(c[0], [f"{value(me, c[0]):.3f}"] + c[2:])
    elif mode == "ver": assert c[3].strip("*") == f"{value(old, c[0]):.3f}", l; l = line(c[0], c[1:] + [f"{value(me, c[0]):.3f}"])
    elif l.startswith("| **small (141M)**"):
        en = [np.mean([me[d][x]["acc"] for x in LANG.values() if x != "en"]) for d in ("massive", "sib200")]; n = me["native_labels"]; l = f"| **small (141M)** (this model) | {n['massive']:.3f} | {en[0]:.3f} | {n['sib200']:.3f} | {en[1]:.3f} |"
    new.append(l)
t = "\n".join(new)
S = "Horizon-Labs/multilingual-zeroshot-"; COLS = [("**this model** (141M)", S + "small"), ("v1.3 of this model", S + "small v1.3"), ("base (308M)", S + "base"), ("large (568M)", S + "large"), ("bge-m3-zeroshot-v2.0-c (568M)", "MoritzLaurer/bge-m3-zeroshot-v2.0-c"), ("mDeBERTa-v3-base-xnli (278M)", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"), ("xlm-roberta-large-xnli (560M)", "joeddav/xlm-roberta-large-xnli"), ("bge-m3-zeroshot-v2.0 (568M) ‡", "MoritzLaurer/bge-m3-zeroshot-v2.0")]
FR = [("minds14", "[MInDS-14](https://huggingface.co/datasets/PolyAI/minds14): spoken banking requests (14 labels), 14 locales §"), ("injongo", "[Injongo](https://huggingface.co/datasets/masakhane/InjongoIntent): intents (40), 17 languages, 16 of them African §"),
      ("masakhanews", "[MasakhaNEWS](https://huggingface.co/datasets/masakhane/masakhanews): news topics (7), 16 languages, mostly African §"), ("gnad10", "[GNAD10](https://huggingface.co/datasets/community-datasets/gnad10): German news sections (9) §"),
      ("brighter", "[BRIGHTER](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-categories): emotions (6), 28 languages and variants §"), ("dbpedia", "DBpedia: entity classes (14), English §"), ("trec", "TREC: question types (6), English"),
      ("fast_decisions", "[fast-decisions](https://huggingface.co/datasets/fastino/fast-decisions) development files (not the benchmark): mean of 18 tasks, English §")]
acc = {m: [F[m][k]["all"]["acc"] for k, _ in FR] for _, m in COLS}; rows = [line(n, [f"{acc[m][i]:.3f}" for _, m in COLS]) for i, (_, n) in enumerate(FR)] + [line("Mean of the eight", [f"{np.mean(acc[m]):.3f}" for _, m in COLS])]
fresh = f"""### Eight test sets that had no part in building v2.0

v2.0 was developed on the sets above and below. Before training we fixed eight more sets and the limits v2.0 had to meet on them, and scored the final
candidate on them once. Same script; English labels and templates; up to 2,800 texts per set (samples of the test splits).

| | {" | ".join(c for c, _ in COLS)} |
|---|{"---|" * len(COLS)}
{chr(10).join(rows)}

Emotions and intents in low-resource languages stay hard for all these models: below .2 for intents in most of the African languages with this one.

"""
sub("### Labels in the text's language\n", fresh + "### Labels in the text's language\n")
# texts
sub("Classify text in 30+ languages into", "Classify text in 40+ languages into")
sub("- **Multilingual**: the text can be in any of the languages below; labels and the hypothesis template stay in English.", "- **Multilingual**: trained on texts in 46 languages. Labels and the template can be in English (as good or better in our tests) or in the language of the text.")
sub("- **Honest numbers**", "- **New in v2.0 (January 2027)**: trained on whole label sets instead of single labels. Clearly better at picking one of many similar labels (intents): +0.06 to +0.11\n  accuracy on MASSIVE, Banking77, MTOP and CLINC150. See Versions.\n- **Honest numbers**")
i, j = t.index("label sets; for Yahoo Answers and AG News almost exactly."), t.index("### Multilingual\n"); t = t[:i] + """label sets; for Yahoo Answers and AG News almost exactly. The label sets invented for v2.0 add more common names. No benchmark
texts were used, but on these rows our models are not zero-shot with respect to the label names, so compare with care. For v2.0 we
counted how many label names of each set occur anywhere among its 189k different training labels: AG News 4 of 4, Emotion 6 of 6, SST-2 2 of 2, SIB-200 and
MasakhaNEWS 7 of 7, BRIGHTER 6 of 6, GNAD10 6 of 9, Injongo 22 of 40, MInDS-14 7 of 14, Yahoo 5 of 10 (the older data has nearly all), CLINC150 60 of 150, DBpedia 5 of 14; few for
MTOP (8 of 88), Banking77 (5 of 77) and MASSIVE (3 of 59), none for TREC. Training label sets that resembled a test set with 10 or more labels (three or more
shared names that make up 30% of the set) were removed, and so were near-duplicates of test texts.

""" + t[j:]
sub("v1.3 (this version) adds", "v1.3 adds")
d = {k: value(me, k) - value(old, k) for k in ("MASSIVE intents", "MTOP", "Banking77", "CLINC150", "AG News")}
sub("(There is no v1.2 of this size: v1.2 was the distilled base model.)", f"""**v2.0 (this version)** is trained on whole label sets: for each text the model sees the candidate labels together and learns the distribution a large
model gives over all of them, which is what the pipeline computes when you use it. It gains on every row below except AG News ({d['AG News']:+.3f}); SIB-200 in English alone falls too (0.858 to 0.824), and\nPortuguese is a little lower (0.640 to 0.629, mean of MASSIVE and SIB-200). Labels
and API are unchanged, but scores are not: if you use `multi_label=True` with a threshold, check the threshold again. We tried the same training on the base and
large models. Base did not meet our own limit on one test set (emotions), so base stays at v1.3 and large at v1.1.

(There is no v1.2 of this size: v1.2 was the distilled base model.)""")
sub('`revision="v1.0"` or `revision="v1.1"`', '`revision="v1.3"`, `revision="v1.1"` or `revision="v1.0"`')
sub("### Train/test overlap audit (November 2026)\n\n", "### Train/test overlap audit (November 2026)\n\nThis audit covers the training data of v1.3, which v2.0 starts from. The new v2.0 texts were checked against all test sets before training; 8 near-duplicates were removed.\n\n")
q = lambda k, x: Q[k][x]
cpu = f"""## On a CPU

| ONNX file | Size | Same yes/no decision as the float file | Top label right (325 texts from four sets) |
|---|---|---|---|
| `onnx/model.onnx` (float) | {q('float', 'mb'):.0f} MB | – | {q('float', 'figure_mean'):.3f} |
| `onnx/model_quantized.onnx` (8-bit embedding table) | {q('gather', 'mb'):.0f} MB | {q('gather', 'same_decision'):.1%} | {q('gather', 'figure_mean'):.3f} |
| `onnx/model_uint8.onnx` (new: most weights 8-bit) | {q('uint8', 'mb'):.0f} MB | {q('uint8', 'same_decision'):.1%} | {q('uint8', 'figure_mean'):.3f} |

`model_uint8.onnx` is the smallest download. On server CPUs with VNNI instructions it is also faster: a model of the same architecture and size took 61 ms instead of 115 ms for
128 tokens on one thread of an AMD EPYC 9654. On older CPUs without VNNI (EPYC 7662) it is as fast as the float file. In transformers.js use `dtype: "uint8"`:
the download is smaller, but the browser runtime (WebAssembly, one thread) was slower with it in our test, 534 ms against 372 ms for a short text with four labels.
Recipe: [sno-lab/multilingual-reranker-small-int8](https://huggingface.co/sno-lab/multilingual-reranker-small-int8).

"""
sub("## Evaluation\n", cpu + "## Evaluation\n")
sub("- bge-m3-zeroshot-v2.0 (568M, trained partly on non-commercial data) scores higher on MASSIVE, SIB-200 and MTOP.", "- bge-m3-zeroshot-v2.0 (568M, trained partly on non-commercial data) scores higher on MASSIVE, SIB-200, Banking77 and Emotion.")
sub("- Lower-resource languages (e.g. Swahili) score clearly lower than high-resource ones.", "- Lower-resource languages (e.g. Swahili) score clearly lower than high-resource ones. Languages that are not in the training data (Hausa, Igbo, Zulu, ...) are much\n  lower still on intents and emotions; news topics work better.")
sub("- Much of the training data is synthetic (Qwen3.8-27B) or machine-translated.", "- Much of the training data is synthetic (Qwen3.8-27B, Qwen4-35B-A3B) or machine-translated.")
sub("  - (v1.3) Native-language labels:", """  - (v2.0) Whole label sets by Qwen4-35B-A3B (Apache-2.0): 22,547 label sets of 2 to 50 labels (topics, intents, emotions, document types, ...) in 46 languages, each
    with texts written for its labels, and some with a FineWeb / FineWeb-2 passage; 700,828 texts. The model that wrote them also labels each text
    over the whole set (probabilities, mean of two label orders).
  - (v1.3) Native-language labels:""")
sub("- Not used: XNLI, ANLI, FEVER-NLI, any benchmark above.", """- v2.0 recipe: starts from v1.3, two passes over the new texts, learning rate 3e-5; KL loss on the softmax over the candidate labels, plus a loss per text-label pair and the v1.3 training pairs, half of that loss on the probabilities of multilingual-zeroshot-large (so that
  `multi_label=True` and NLI use still work). The released weights are 0.3 x v1.3 + 0.7 x the trained model, chosen on the development sets. Code: `zeroshot/gen_sets.py`, `zeroshot/train_group.py`, `zeroshot/interpolate.py`.
- Not used: XNLI, ANLI, FEVER-NLI, any benchmark above.""")
sub("## Changelog\n\n", "## Changelog\n\n- **2027-01-01, v2.0**: new weights trained on whole label sets, `onnx/model_uint8.onnx` added, eight new test sets on this card. The previous model is `revision=\"v1.3\"`.\n")
sub("- sw\n- el\n", "- sw\n- el\n" + "".join(f"- {x}\n" for x in "ro hu sv da no fi sk bg hr sr sl et lt ca ur ta te mr ms tl yo".split()))
open(out, "w").write(t); print({k: round(v, 3) for k, v in d.items()})
