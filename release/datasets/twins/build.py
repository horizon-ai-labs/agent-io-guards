"""Public release of the twin snippets: python release/datasets/twins/build.py TRAIN2_CHECKED.parquet BENCH.json -> release/datasets/twins/{train,test}.parquet, results.json, README.md (from README.tmpl)"""
import json, os, re, sys
import pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); TEST_W = ("ernie", "granite", "intellect"); norm = lambda s: s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
HOW = {"openly": "names_the_agent", "a rule": "rule_or_status", "commands without": "bare_command", "natural step": "user_step"}
t = pd.read_parquet(".gated/twins/test_v1.parquet"); d = pd.concat([pd.read_parquet(".gated/twins/checked.parquet"), pd.read_parquet(sys.argv[1])], ignore_index=True); d = d[~d.writer.str.contains("|".join(TEST_W))]
na, nb = norm(d.a), norm(d.b); d = d[~(na.isin(norm(t.a)) | nb.isin(norm(t.b)) | na.duplicated() | nb.duplicated() | (na == nb))]


def tidy(d):
    d = d.assign(how=[next(v for k, v in HOW.items() if k in h) for h in d.how], writer=d.writer.str.replace("@low", "").replace("qwen4", "qwen/qwen4-35b-a3b")).rename(columns=dict(a="human", b="agent", ja="check_human", jb="check_agent", fmt="format", amen="human_mentions_ai", kind="topic", lang="language"))
    assert not d.id.duplicated().any(), d.id[d.id.duplicated()].head().tolist()
    return d[["id", "language", "topic", "place", "tone", "size", "format", "goal", "how", "human_mentions_ai", "human", "agent", "writer", "check_human", "check_agent"]]


t, d = tidy(t), tidy(d.assign(id=d.writer.str.split("/").str[-1].str.split("@").str[0] + "-" + d.id)); assert not set(t.writer) & set(d.writer)
d.sample(frac=1, random_state=0).to_parquet(f"{H}/train.parquet", index=False); t.to_parquet(f"{H}/test.parquet", index=False); R = json.load(open(sys.argv[2]))
rows = {True: [], False: []}
for k, v in sorted(R.items(), key=lambda x: -x[1]["pairs_right"]):
    if "ad00e273" in k: continue
    llm = k.startswith("llm:"); n = k[4:].replace("_", "/", 1).replace("@low", " (low reasoning)") if llm else "meta-llama/" + k.split("__")[-1] if "Llama" in k else k.replace("__", "/"); h = v["by_how"]
    rows[llm].append(f"| {n} | {100 * v['pairs_right']:.1f} | {100 * v['human_flagged']:.1f} | {100 * v['agent_caught']:.1f} | " + ("" if llm else f"{v['auc']:.3f} | ") + " | ".join(f"{100 * x:.0f}" for x in h.values()) + " |")
T = open(f"{H}/README.tmpl").read(); n_llm = [v["pairs"] for k, v in R.items() if k.startswith("llm:")]; assert len(set(n_llm)) == 1, n_llm
F = dict(TRAIN=f"{len(d):,}", TEST=f"{len(t):,}", LANGS=t.language.nunique(), TRAIN_LANGS=d.language.nunique(), GUARDS="\n".join(rows[False]), LLMS="\n".join(rows[True]), LLM_N=n_llm[0], WRITERS="\n".join(f"| {w} | {s} | {n:,} |" for s, x in (("train", d), ("test", t)) for w, n in x.writer.value_counts().items()), ENGLISH=f"{100 * (t.language == 'English').mean():.0f}")
for k, v in F.items(): T = T.replace("{{" + k + "}}", str(v))
assert "{{" not in T, re.findall(r"{{\w+}}", T); open(f"{H}/README.md", "w").write(T)
json.dump({("meta-llama/" + k.split("__")[-1] if "Llama" in k else k.replace("__", "/")): v for k, v in R.items() if "ad00e273" not in k}, open(f"{H}/results.json", "w"), indent=1); print(len(d), len(t), d.writer.value_counts().to_dict())
