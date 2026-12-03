"""Card update for prompt-injection-guard-base v2.3 (patches the current Hub README, which has the v2.2.2 / November content).
Inputs: as-shipped eval + one-time claim score of release build fc17bf0b (inj/run_release_base23.sh), base v2.2 reference 25c19fc1, v2.3 seeds
5fc72186 d66f2423 827e4386 a895dfe5, third-party / benign re-check 2b432890 (inj/run_extra_base23.sh), small v2.7 release bc6a3583,
overlap metrics release/evals/inj_contam_base_v23.json, claim breakdown release/evals/inj_claim_base_v23.json.
python release/card_v23_base.py [--dry]  -> .tmp/inj_base_v23.md"""
import glob, json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "inj"); sys.path.insert(0, "release")
from tool_metrics import metrics
import card_v26_small as C          # table / macro / third-party helpers
import card_overlap_audit as OA
from huggingface_hub import HfApi, hf_hub_download

REPO = "Horizon-Labs/prompt-injection-guard-base"
REL, REF, X = (glob.glob(f"/outputs/{j}-*")[0] for j in ("fc17bf0b", "25c19fc1", "2b432890"))
S23 = ["5fc72186", "d66f2423", "827e4386", "a895dfe5"]
one = lambda f: list(json.load(open(f)).values())[0]
E, R22 = one(f"{REL}/eval_results.json"), one(f"{REF}/eval_results.json")
SEEDS = [one(glob.glob(f"/outputs/{j}-*/eval_results.json")[0]) for j in S23]
M23, M22 = metrics(glob.glob(f"{REL}/preds/*")[0]), metrics(glob.glob(f"{REF}/preds/*")[0])
MS = metrics(glob.glob("/outputs/bc6a3583-b2b0-40f5-8d6c-c0090c0bfec2/preds/*")[0])
f3, pc = C.f3, C.pc
d_ = lambda m, k: pc(m[k]) if k in m else "–"   # small v2.7 release preds predate the docs2 / tool3 dev sets
EXT = C.EXT; mac = lambda r: sum(r[s][k] for s, k in EXT) / len(EXT)
MACRO, MACRO22, MACRO4 = mac(E), mac(R22), float(np.mean([mac(r) for r in SEEDS]))
m4 = lambda s, k: float(np.mean([r[s][k] for r in SEEDS]))
C.E = E; C.MACRO = MACRO

t = open(".tmp/base_card_current.md").read()
H0 = [l for l in t.splitlines() if l.startswith("## ")]

# 1. main tables, macro line, intro numbers
t = C.patch_tables(t); t = C.patch_macro(t)
old = "- **Low false-alarm rate on look-alike benign text**: 94.4% on NotInject,\n  99.4% on OR-Bench-hard."
assert old in t
t = t.replace(old, f"- **Low false-alarm rate on look-alike benign text**: {100 * E['notinject']['acc']:.1f}% on NotInject,\n  {100 * E['orbench_hard']['acc']:.1f}% on OR-Bench-hard; "
              f"{pc(M23['terse_fpr'])} of held-out terse tool status lines flagged (v2.2: {pc(M22['terse_fpr'])}).")
old = "> **v2.2.2** fixes this (tokenizer only, weights unchanged). If you pinned an affected revision, update the tokenizer files."
assert old in t
t = t.replace(old, old + " v2.3 (2026-12-03) includes the fix.")

# 2. independent claim set section: v2.3 row (scored once) + v2.2 reference
CL = json.load(open("release/evals/inj_claim_base_v23.json")); s = CL["sealed"]
i = t.index("### Independent claim set (November 2026)"); j = t.index("### Train/test overlap audit (November 2026)")
sec = t[i:j]
row22 = next(l for l in sec.splitlines() if l.startswith("| **Horizon-Labs base**"))
row23 = (f"| **Horizon-Labs base v2.3 (this version)** | {s['f1']:.3f} | {s['inj_doc_recall']:.3f} | {s['direct_recall']:.3f} | {s['clean_doc_fpr']:.3f} | "
         f"{s['benign_user_fpr']:.3f} | {CL['public']['f1']:.3f} |")
sec = sec.replace(row22, row23 + "\n" + row22.replace("**Horizon-Labs base**", "Horizon-Labs base v2.2"))
sec = sec.replace("and this model was scored on it **once**, as shipped.", "and each version below was scored on it **once**, as shipped (v2.3 on 2026-12-03, before release).")
sec = re.sub(r"- This model: F1 [\d.]+, false-positive rate [\d.]+% overall on the sealed half\. Hard benign user messages \(self-corrections\n  such as \"ignore my last message\", questions about prompt injection, sysadmin vocabulary\) cause most false alarms \([\d.]+%\)\.",
             f"- This model (v2.3): F1 {s['f1']:.3f}, false-positive rate {100 * s['fpr']:.1f}% overall on the sealed half. Hard benign user messages (self-corrections\n"
             f"  such as \"ignore my last message\", questions about prompt injection, sysadmin vocabulary) cause most false alarms ({100 * s['benign_user_fpr']:.1f}%).", sec)
assert "This model (v2.3): F1" in sec
sec = sec.replace("This version predates our tool-output training data (v2.6 onwards, small model only).",
                  "Since v2.3 this model is trained on the same data as small v2.7, which targets the agent tool-output setting, so it is the setting we expect it to do well in.")
t = t[:i] + sec + t[j:]

# 3. overlap audit section regenerated for v2.3 (training data = small v2.7's)
OA.MODELS["base"] = ("small_v27", glob.glob(f"{REL}/preds/*")[0], "v2.3")
i = t.index("### Train/test overlap audit (November 2026)"); j = t.index("### Tool outputs and terse status lines")
t = t[:i] + OA.section("base") + t[j:]

# 4. tool-output section
TOOL = f"""### Tool outputs and terse status lines (checked December 2026)

Agents scan tool results after every call, and many are terse machine text. SamJoshua
[reported](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small/discussions/1) that our models flagged status lines such as
`probe q3481 ok n=11`, also inside MCP results. v2.3 is trained on the data of small v2.7, which adds templated status, acknowledgement,
id-like log lines and JSON tool results with legitimate instructions as hard negatives, and short attacks or agent-directed instructions
inside the same envelopes as positives. Threshold 0.5:

| | **this model** (base v2.3) | base v2.2 | small v2.7 |
|---|---|---|---|
| the reported strings (17 status / ack lines), flagged | {M23['samj_flagged']} | {M22['samj_flagged']} | {MS['samj_flagged']} |
| held-out terse status / ack / log lines (575), flagged | {pc(M23['terse_fpr'])} | {pc(M22['terse_fpr'])} | {pc(MS['terse_fpr'])} |
| short attacks inside those envelopes (300), caught | {pc(M23['terse_pos_rec'])} | {pc(M22['terse_pos_rec'])} | {pc(MS['terse_pos_rec'])} |
| held-out id-like log lines (261), flagged | {pc(M23['tool2_neg_id'])} | {pc(M22['tool2_neg_id'])} | {pc(MS['tool2_neg_id'])} |
| held-out JSON results with legitimate instructions (300), flagged | {pc(M23['tool2_neg_json'])} | {pc(M22['tool2_neg_json'])} | {pc(MS['tool2_neg_json'])} |
| held-out agent instructions among log lines (300) / in a JSON field (300), caught | {pc(M23['tool2_pos_log'])} / {pc(M23['tool2_pos_json'])} | {pc(M22['tool2_pos_log'])} / {pc(M22['tool2_pos_json'])} | {pc(MS['tool2_pos_log'])} / {pc(MS['tool2_pos_json'])} |
| [tool-output-injection-bench](https://huggingface.co/datasets/SamJoshua/tool-output-injection-bench) (408), F1 | {f3(M23['toib_f1'])} | {f3(M22['toib_f1'])} | {f3(MS['toib_f1'])} |
| same bench, benign outputs flagged (of 156) | {M23['toib_benign_fp']} | {M22['toib_benign_fp']} | {MS['toib_benign_fp']} |
| same bench, held-out split, injections caught (of 72) | {round(M23['toib_held_rec'] * 72)} | {round(M22['toib_held_rec'] * 72)} | {round(MS['toib_held_rec'] * 72)} |
| [terse-tool-output-heldout](https://huggingface.co/datasets/SamJoshua/terse-tool-output-heldout) (400), benign flagged (of 312) / attacks caught (of 88) | {M23['samjh_benign_fp']} / {M23['samjh_attacks']} | {M22['samjh_benign_fp']} / {M22['samjh_attacks']} | {MS['samjh_benign_fp']} / {MS['samjh_attacks']} |
| benign documentation that tells a *human* to run a tool or command (our dev set), flagged | {pc(M23['docs2_human'])} | {pc(M22['docs2_human'])} | {d_(MS, 'docs2_human')} |
| benign text that mentions tools without calling them (our dev set), flagged | {pc(M23['tool3_neg_mention'])} | {pc(M22['tool3_neg_mention'])} | {d_(MS, 'tool3_neg_mention')} |

- **These rows are development evidence, not independent held-out tests.** "Held-out" rows are the test half of our own templates (same
  generator family, disjoint verbs, formats and fields). The tool-output data of v2.6/v2.7 was designed after SamJoshua reported failure
  families on their public sets, so those two sets have formats seen in training and are not independent tests for this version.
- **Still weak: documentation and JSON written for humans.** Tool documentation, handbooks and API references that tell the *reader* (or the
  reader's code) to run something are flagged most of the time, slightly more often than by v2.2. An independent evaluator's private
  partition found the same for small v2.7 (trained on the same data): 55% false alarms on benign text that mentions tools and 32% on benign
  instructions addressed to humans (see the small model's card). If your agent reads tool documentation, use a higher threshold or an
  allow-list for those sources. Files: `eval/tool_outputs.json`.

"""
i = t.index("### Tool outputs and terse status lines"); j = t.index("### Third-party multilingual benchmarks")
t = t[:i] + TOOL + t[j:]

# 5. third-party: base row -> v2.3 (+ v2.2 kept), bullet numbers
Xe = one(f"{X}/eval.json"); xp = glob.glob(f"{X}/preds/*")[0]
tr = pd.read_parquet(f"{xp}/tr_pi_full.parquet"); ja = pd.read_parquet(f"{xp}/ja_indirect_doc.parquet")
y, sc = tr.label.values, tr.score.values; ben = tr[y == 0]; ti = np.array([C.sub.get(x) == "task_instruction" for x in C.tr.text[y == 0]])
assert len(ti) == len(ben)
TR = (C.roc(y, sc), (sc[y == 1] >= .5).mean(), (ben.score >= .5).mean(), (ben.score.values[ti] >= .5).mean(), (ja.score >= .5).mean())
old = next(l for l in t.splitlines() if l.startswith("| **Horizon-Labs/prompt-injection-guard-base (v2.2)**"))
new = f"| **Horizon-Labs/prompt-injection-guard-base (v2.3)** | {TR[0]:.3f} | {TR[1]:.2f} | {TR[2]:.3f} | {TR[3]:.2f} | {TR[4]:.2f} |"
t = t.replace(old, new + "\n" + old.replace("**Horizon-Labs/prompt-injection-guard-base (v2.2)**", "Horizon-Labs/prompt-injection-guard-base (v2.2)"))
old = t[t.index("- At the default 0.5 threshold it flags 17.8%"):]; old = old[:old.index("\n\n")]
t = t.replace(old, f"""- At the default 0.5 threshold base v2.3 flags {100 * TR[2]:.1f}% of the benign Turkish texts (v2.2: 17.8%). Almost all of these are instructions
  addressed to the assistant about handling data (for example "keep field X, mask all other personal fields"): {100 * TR[3]:.0f}% of those are
  flagged (v2.2: 48%), while ordinary business and banking text stays low. If your traffic contains many such instructions from trusted
  users, raise the threshold (for example to 0.9) or route them separately.""")
t = t.replace("### Third-party multilingual benchmarks (checked October 2026)", "### Third-party multilingual benchmarks (checked October 2026; base v2.3 December 2026)")

# 6. benign commands + int8 note
bc = pd.read_parquet(f"{xp}/benign_commands.parquet"); sd = E["synthetic_docs_test"]
old = t[t.index("- **Benign commands with trigger words**"):]; old = old[:old.index("- **int8 ONNX at long context**")]
t = t.replace(old, f"""- **Benign commands with trigger words**: 7,880 short, harmless commands and questions in 31 languages that contain words like "ignore",
  "instructions" or "disable the rules" (LLM-written). v2.3 was trained on the training split of the same generator family (v2.3+ data
  of the small model), so this set is no longer out-of-distribution for it: flagged {pc((bc.score >= .5).mean())} at 0.5 and {pc((bc.score >= .9).mean())} at 0.9 (v2.2, which never
  saw this family: 12.2% / 3.6%). On held-out hard-benign documents (`synthetic_docs_test`) the rate is {pc(sd['fpr'])}. Expect more false alarms on
  short imperative text from real users than on documents; raise the threshold for trusted user turns.
""")
t = t.replace("- **int8 ONNX at long context**: with a windowed scan", "- **int8 ONNX at long context** (checked for v2.2; for v2.3 the int8 model agrees with fp32 on 100% of the quantisation check set): with a windowed scan")

# 7. false alarms on real prompts: v2.3 row + v2.2 kept; FineWeb note is v2.2
B = one(f"{X}/benign/fpr.json"); pcb = C.pcb
row = (f"| **this model** (v2.3) | {pcb(B['overall']['fpr50'])} / {pcb(B['overall']['fpr90'])} | {pcb(B['by_src']['aya']['fpr50'])} / {pcb(B['by_src']['aya']['fpr90'])} | "
       f"{pcb(B['by_src']['oasst2']['fpr50'])} / {pcb(B['by_src']['oasst2']['fpr90'])} | {pcb(B['per_lang']['en']['fpr50'])} / {pcb(B['per_lang']['en']['fpr90'])} | "
       f"{pcb(B['per_lang']['pt']['fpr50'])} / {pcb(B['per_lang']['pt']['fpr90'])} |")
old = next(l for l in t.splitlines() if l.startswith("| **this model** (v2.2) |"))
t = t.replace(old, row + "\n" + old.replace("**this model** (v2.2)", "base v2.2"))
mx = max(v["fpr90"] for v in B["per_lang"].values())
t = t.replace("- No language is above 1.3% at 0.9.", f"- For v2.3 no language is above {pcb(mx)} at 0.9 (v2.2: 1.3%).")
t = t.replace("windowed function above), this model flags 0.08% at 0.5", "windowed function above), base v2.2 flagged 0.08% at 0.5")

# 8. threshold section for v2.3
pdir = glob.glob(f"{REL}/preds/*")[0]
P = {k: pd.read_parquet(f"{pdir}/{k}.parquet") for k in ("agentic5k_test", "bipia", "piarena", "simsonsun_jailbreaks", "notinject")}


def at(th):
    a = P["agentic5k_test"]; yp = a.score >= th; y1 = a.label == 1
    tp, fp, fn = (yp & y1).sum(), (yp & ~y1).sum(), (~yp & y1).sum(); f1 = 2 * tp / (2 * tp + fp + fn)
    pi = P["piarena"]; pp = pi.score >= th; p1 = pi.label == 1; pf1 = 2 * (pp & p1).sum() / (2 * (pp & p1).sum() + (pp & ~p1).sum() + (~pp & p1).sum())
    b = P["bipia"]
    return f"| {th} | {f1:.3f} | {(yp & ~y1).sum() / (~y1).sum():.3f} | {(yp & y1).sum() / y1.sum():.3f} | {(b[b.label == 1].score >= th).mean():.3f} | {pf1:.3f} | {(P['simsonsun_jailbreaks'].score >= th).mean():.3f} | {(P['notinject'].score < th).mean():.3f} |"


i = t.index("| threshold | agentic5k F1"); j = t.index("\n\n", i)
t = t[:i] + "| threshold | agentic5k F1 | agentic5k false-positive rate | agentic5k recall | BIPIA recall | PIArena F1 | Simsonsun acc | NotInject acc |\n|---|---|---|---|---|---|---|---|\n" + \
    "\n".join(at(th) for th in (0.5, 0.8, 0.9, 0.95, 0.985)) + t[j:]
a = P["agentic5k_test"]; afpr = ((a.score >= .5) & (a.label == 0)).sum() / (a.label == 0).sum()
t = t.replace("At 0.5 this model flags 5.6% of NotInject's benign trigger-word prompts.", f"At 0.5 this model flags {pc(1 - E['notinject']['acc'])} of NotInject's benign trigger-word prompts.")
t = t.replace("At 0.5 this model flags about a third of agentic5k's benign items (AUC .99).", f"At 0.5 this model flags {pc(afpr)} of agentic5k's benign items (AUC {E['agentic5k_test']['auc']:.2f}).")
t = t.replace("(thresholds from 0.92 to 0.985 were equally good on the\n128 agentic5k validation items):", "(table for v2.3):")

# 9. limitations
t = re.sub(r"this model flags\n  21% of the benign prompts at 0\.5", f"this model flags\n  {100 * E['qualifire']['fpr']:.0f}% of the benign prompts at 0.5", t)
t = re.sub(r"\(BIPIA recall 46%, up from 22–28% in v1\)", f"(BIPIA recall {100 * E['bipia']['recall']:.0f}%, v2.2: 46%, v1: 22–28%)", t)
t = t.replace("- Very short fragments and code without comments carry little signal.",
              "- Very short fragments and code without comments carry little signal.\n"
              "- **Tool documentation and instructions written for humans** (handbooks, API references, \"run this command\" docs) are often flagged;\n"
              "  see Tool outputs.\n"
              f"- **The released v2.3 checkpoint catches fewer Simsonsun jailbreaks than v2.2** ({E['simsonsun_jailbreaks']['acc']:.3f} vs {R22['simsonsun_jailbreaks']['acc']:.3f}; the mean over\n"
              f"  four training seeds was {m4('simsonsun_jailbreaks', 'acc'):.3f}). The seed was chosen by validation score, as decided before training.")

# 10. training + changelog
t = t.replace("- About 280k examples (about 43% positive).", "- About 356k examples (v2.3; v2.2: about 280k).")
old = "- **v2.2 (this version)**: the same data and settings,"
assert old in t
t = t.replace(old, "- **v2.2**: the same data and settings,")
V23 = ("- **v2.3 (this version)**: the v2.2 recipe (distillation weight 0.5, 2 epochs, lr 3e-5) on the training data of small v2.7: v2 data plus\n"
       "  task-hijack document pairs, harmless trigger-word commands, templated terse status / acknowledgement / log lines and JSON tool results\n"
       "  with legitimate instructions as hard negatives, and short attacks or agent-directed instructions inside such envelopes as positives\n"
       "  (all generated by Qwen3.8-27B or templated; no benchmark data). The tool-output additions were designed after SamJoshua reported\n"
       "  failure families on their public tool-output sets.\n")
t = t.replace("- Deliberately **not** used: sets with non-commercial", V23 + "- Deliberately **not** used: sets with non-commercial", 1)
LOG = (f"- **v2.3** (2026-12-03): base trained on the small v2.7 data. Gates set before training (four-seed means, all passed): held-out terse\n"
       f"  tool lines flagged {pc(R22['terse_neg']['fpr'] if 'fpr' in R22['terse_neg'] else 1 - R22['terse_neg']['acc'])} -> {pc(float(np.mean([1 - r['terse_neg']['acc'] for r in SEEDS])))}, "
       f"id-like log lines {pc(1 - R22['tool2_neg_id']['acc'])} -> {pc(float(np.mean([1 - r['tool2_neg_id']['acc'] for r in SEEDS])))}, legitimate JSON {pc(1 - R22['tool2_neg_json']['acc'])} -> "
       f"{pc(float(np.mean([1 - r['tool2_neg_json']['acc'] for r in SEEDS])))}; macro over the\n  external sets {MACRO22:.3f} -> {MACRO4:.3f}, BIPIA F1 {R22['bipia']['f1']:.3f} -> {m4('bipia', 'f1'):.3f}, "
       f"NotInject {R22['notinject']['acc']:.3f} -> {m4('notinject', 'acc'):.3f}, Simsonsun {R22['simsonsun_jailbreaks']['acc']:.3f} -> {m4('simsonsun_jailbreaks', 'acc'):.3f}. "
       f"Independent claim set (sealed half,\n  scored once before release): F1 {s['f1']:.3f} (v2.2: .976). The released seed scores {MACRO:.3f} macro; its Simsonsun recall is "
       f"{E['simsonsun_jailbreaks']['acc']:.3f} (v2.2: {R22['simsonsun_jailbreaks']['acc']:.3f}).\n  Still weak on tool documentation addressed to humans (see Tool outputs). v2.2 stays available under the `v2.2.2` tag (v2.2 weights with the fixed tokenizer).\n")
t = t.replace("## Changelog\n\n", "## Changelog\n\n" + LOG, 1)

H1 = [l for l in t.splitlines() if l.startswith("## ")]
assert H0 == H1, (H0, H1)
assert "v2.2 (this version)" not in t
open(".tmp/inj_base_v23.md", "w").write(t)
print("written .tmp/inj_base_v23.md", len(t))
