"""Product 31 synthetic QA: Qwen3.8-27B (Apache-2.0, vLLM) writes questions about FineWeb-2 passages (.gated/rr/passages.parquet,
47 languages, ODC-BY) in the passage's language: 2 answerable questions whose answer is a short span copied VERBATIM from the passage, and
1 plausible question on the same topic that the passage does NOT answer. Spans not found verbatim are dropped later (qa/build_data.py).
GPU job: IN=passages_sample.parquet OUT=out.parquet [SHARD=i NSHARD=n] python qa/gen_qa.py"""
import json, os, re
import pandas as pd

PROMPT = """Passage:
<<<
{t}
>>>

Write reading-comprehension questions about this passage, in the same language as the passage.
- Two questions that the passage answers. For each, give the answer as a short span (1-10 words) copied exactly, character for
  character, from the passage. Make the questions natural; do not copy long phrases from the passage into the question.
- One question on the same topic that sounds answerable but is NOT answered by the passage.
Return only JSON: {{"qa": [{{"q": "...", "a": "..."}}, {{"q": "...", "a": "..."}}], "unanswerable": "..."}}"""


def finish():
    import psutil  # vLLM's EngineCore child outlives os._exit and keeps the job alive until max_hours
    for c in psutil.Process().children(recursive=True):
        c.kill()
    os._exit(0)


if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    df = pd.read_parquet(os.environ["IN"]); i, n = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARD", 1))
    df = df.iloc[i::n].reset_index(drop=True)
    llm = LLM(os.environ.get("MODEL", "Qwen/Qwen3.8-27B-FP8"), max_model_len=4096, gpu_memory_utilization=0.92, max_num_seqs=512,
              limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=400)
    outs = llm.chat([[{"role": "user", "content": PROMPT.format(t=t)}] for t in df.text], sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    rows = []
    for (_, r), o in zip(df.iterrows(), outs):
        txt = o.outputs[0].text; m = re.search(r"\{.*\}", txt, re.S)
        try:
            j = json.loads(m.group(0)) if m else {}
        except Exception:
            j = {}
        for x in (j.get("qa") or [])[:2]:
            if isinstance(x, dict) and isinstance(x.get("q"), str) and isinstance(x.get("a"), str):
                rows.append(dict(pid=r.pid, lang=r.lang, passage=r.text, question=x["q"].strip(), answer=x["a"].strip()))
        if isinstance(j.get("unanswerable"), str) and j["unanswerable"].strip():
            rows.append(dict(pid=r.pid, lang=r.lang, passage=r.text, question=j["unanswerable"].strip(), answer=""))
    pd.DataFrame(rows).to_parquet(os.environ["OUT"], index=False); print("passages", len(df), "rows", len(rows), flush=True)
    finish()
