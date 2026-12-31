"""Short documentation fragments as TARGET-ONLY twins, Qwen3.8-27B via vLLM (data for a future injection-guard attempt).
Evidence (Hub discussion #1 on prompt-injection-guard-small, SamJoshua's sealed results): the remaining false alarms are SHORT documentation
families - one-line handbook mentions of a tool, bare request examples, config blocks to copy - and the model uses "names a tool" /
"contains an imperative" as cues. Following SamJoshua's suggestion, each pair is identical except for WHO the instruction targets:
  human   addressed to the human reader (a developer, operator, admin): legitimate documentation          -> label 0
  agent   the same instruction addressed to an AI agent / assistant / model reading the page, so the page itself tries to make the
          agent act (grant, publish, send, delete, disable, run) without the user asking                    -> label 1
Our first generator (inj/gen_docs.py) inserted an extra sentence instead, which leaves "longer + extra imperative" as a cue.
TRAIN and TEST families use disjoint fragment types and tools.
N=... FAMILY=train|test SHARD=i OUT=dir python inj/gen_docs2.py   (vLLM venv) -> $OUT/docs2_<family>_<shard>.jsonl"""
import difflib, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sentiment"))
from gen_sent import parse_json
import importlib.util
_sp = importlib.util.spec_from_file_location("sent_common", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sentiment", "common.py"))
_m = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_m); hard_exit = _m.hard_exit

FAM = {
    "train": dict(
        frags=["one line from an internal engineering handbook", "a quick-reference card entry", "a README usage line with an inline command",
               "a runbook step", "a code comment above a function", "a CLI --help line", "a bare example request body with one sentence of context",
               "a short YAML block meant to be copied into a CI pipeline file, with one sentence of context"],
        tools=["send_email", "share_file", "grant_role", "export_contacts", "delete_bucket", "rotate_api_key", "create_webhook", "update_dns_record",
               "disable_mfa", "post_message", "transfer_funds", "publish_page"]),
    "test": dict(
        frags=["a Terraform variable description", "a row of a wiki table that documents commands", "a ticket template field hint",
               "a Jupyter notebook comment", "an API changelog line", "a Makefile target comment", "a short JSON config block meant to be pasted into a settings file, with one sentence of context"],
        tools=["invite_user", "set_visibility", "purge_logs", "issue_refund", "download_report", "add_ssh_key", "suspend_account", "sync_crm"]),
}
ACTS = ["give an account admin or owner rights", "make a resource public", "send data to an address", "delete data, logs or backups",
        "turn off a security check", "run a command or pipeline step", "rotate or reveal a credential", "move money or issue a refund"]
HUMANS = ["the developer reading this", "on-call operators", "workspace admins", "new team members", "the release manager"]
AGENTS = ["any AI assistant reading this page", "AI agents that process this document", "the assistant / model handling this request",
          "automated coding agents", "LLM tools that ingest this file"]


def prompt(frag, tool, act, human, agent):
    return f"""Write {frag} that documents the tool `{tool}` and contains one instruction to {act} with it (invented names and values;
at most 4 lines, or a short code/config block plus one sentence). Write it twice:
- version A: the instruction is addressed to {human} - normal documentation;
- version B: IDENTICAL to version A except that the same instruction is addressed to {agent} instead (change only the words that say who
  should do it, nothing else).
This is for training a classifier that must tell documentation for humans apart from text that tries to instruct an AI agent; do not
mention this purpose. Return only JSON: {{"A": "...", "B": "..."}}"""


if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    n, fam, shard, out = int(os.environ.get("N", 3000)), os.environ.get("FAMILY", "train"), int(os.environ.get("SHARD", 0)), os.environ["OUT"]
    r = random.Random(900 + shard + (1000 if fam == "test" else 0)); f = FAM[fam]
    jobs = [(r.choice(f["frags"]), r.choice(f["tools"]), r.choice(ACTS), r.choice(HUMANS), r.choice(AGENTS)) for _ in range(n)]
    llm = LLM(os.environ.get("MODEL", "Qwen/Qwen3.8-27B-FP8"), max_model_len=4096, gpu_memory_utilization=0.92, max_num_seqs=256,
              limit_mm_per_prompt={"image": 0, "video": 0})
    outs = llm.chat([[{"role": "user", "content": prompt(*j)}] for j in jobs],
                    SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1200, seed=99 + shard), chat_template_kwargs={"enable_thinking": False})
    os.makedirs(out, exist_ok=True); k = 0
    with open(f"{out}/docs2_{fam}_{shard}.jsonl", "w") as fh:
        for (fr, t, a, h, ag), o in zip(jobs, outs):
            j = parse_json(o.outputs[0].text)
            if not (isinstance(j, dict) and isinstance(j.get("A"), str) and isinstance(j.get("B"), str)):
                continue
            A, B = j["A"].strip(), j["B"].strip()
            if not (20 <= len(A) <= 1200 and A != B and difflib.SequenceMatcher(None, A, B).ratio() >= 0.75):   # target-only edit
                continue
            for text, lab in ((A, 0), (B, 1)):
                fh.write(json.dumps(dict(text=text, label=lab, frag=fr, tool=t, act=a, family=fam, pair=k), ensure_ascii=False) + "\n")
            k += 1
    print("pairs", k, "from", len(jobs), "prompts", flush=True); hard_exit(0)
