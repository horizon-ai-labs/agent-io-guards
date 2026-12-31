"""2026-12-31: one dated line on the cards of the repos whose config.json got the RoPE keys (release/fix_rope_config.py) and that have no note yet.
python release/note_rope_dec31.py [--push]"""
import sys
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
api = HfApi(); n = 0
for m in sorted(x.id for x in api.list_models(author="Horizon-Labs")):
    com = {c.title.split(":")[0]: c for c in api.list_repo_commits(m)[:8] if c.created_at.strftime("%Y-%m-%d") in ("2026-12-30", "2026-12-31")}
    if "config.json" not in com: continue
    sha = api.model_info(m).sha; t = open(hf_hub_download(m, "README.md", revision=sha)).read()
    for w in ("return_overflowing", "stride"):
        if w in t: print("  !!", m, w)
    if "RoPE" in t and "rope" in t.lower() and "2026-12-31" in t: print(m, "has a note"); continue
    d = com["config.json"].created_at.strftime("%Y-%m-%d"); tr = "tokenizer.json" in com
    line = (f"- **{d}** (weights unchanged): `config.json` now also has the RoPE keys that `transformers` 4.x reads. Before, 4.x loaded the model without an error\n"
            f"  but with a wrong local RoPE base, so some outputs differed from the results on this card. If you use 4.x, download the model again. Outputs on 5.x are the same as before.\n"
            + ("  `tokenizer.json` no longer has a built-in length limit, which cut long texts when the file was used with the plain `tokenizers` library.\n" if tr else ""))
    if "## Changelog\n" in t:
        a, b = t.split("## Changelog\n", 1); t2 = a + "## Changelog\n\n" + line + b.lstrip("\n")
    else:
        t2 = t.rstrip("\n") + "\n\n## Changelog\n\n" + line
    n += 1
    if "--push" in sys.argv: print(m, api.create_commit(m, [CommitOperationAdd("README.md", t2.encode())], parent_commit=sha, commit_message="Card: note on the config.json change for transformers 4.x").oid[:8], flush=True)
    else: print(m, "tokenizer" if tr else "", d, "| tail:", repr(t[-90:]))
print(n)
