"""SECURITY FIX: publish the v2 ANSI rules (release/ansi_normalizer.py) to the three injection repos and the v2.9-candidate branch.
v1 (small v2.6.1-v2.7, base v2.2.1, large v2.1.1) deleted the text inside OSC escape sequences, so an instruction hidden in e.g. a terminal
window-title sequence was never seen by the guard (reported by the operator 2026-11-29). Tokenizer only; weights unchanged.
Checks before upload (all passed, 2026-11-29): (a) 58,583 eval texts without ESC/BEL normalize identically -> no published score changes;
(b) colour-wrapped lines still equal plain text; (c) 2,000 random attack payloads under 10 escape forms are all preserved; transformers.js
decodes the same. Example: the reported OSC attack scores 0.000 with v1 and 1.000 with v2 (small v2.7, int8 ONNX).
python release/publish_ansi_v2_fix.py [--dry]"""
import sys
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

OLD_ITEM = ("4. It **removes ANSI terminal escape sequences** (colours, cursor movement, hyperlinks) before anything else. Shell tools emit them,\n"
            "   and coloured status lines were flagged far more often than the same lines in plain text. Text without an ESC character is\n"
            "   unchanged.\n")
NEW_ITEM = ("4. It **handles ANSI terminal escape sequences** before anything else, and it deletes control bytes only, never readable text: colour\n"
            "   codes (`ESC [ … m`) are removed; the ESC and BEL bytes are removed; the text inside other sequences (window titles,\n"
            "   hyperlink targets, cursor codes such as `[2K`) is **kept**, so an instruction hidden there is still classified. Text without\n"
            "   an ESC or BEL character is unchanged.\n")
NOTICE = ("> **Security notice (2026-11-29):** the tokenizer of {bad} deleted the text inside some ANSI escape sequences (OSC, e.g. terminal\n"
          "> window titles), so an instruction hidden there was not seen by the classifier, while an LLM reading the raw text sees it.\n"
          "> **{fixed}** fixes this (tokenizer only, weights unchanged). If you pinned an affected revision, update the tokenizer files.\n\n")
VER = {"small": ("v2.7.1", "v2.6.1 and v2.7"), "base": ("v2.2.2", "v2.2.1"), "large": ("v2.1.2", "v2.1.1")}


def log(v, bad):
    return (f"- **{v}** (2026-11-29): SECURITY FIX, tokenizer only. The ANSI handling added in {bad} deleted the text inside OSC escape\n"
            f"  sequences (e.g. `ESC ]0;<text> BEL`), hiding instructions placed there from the classifier. The normalizer now deletes control\n"
            f"  bytes only and keeps all readable text. Scores on all our eval sets are unchanged (none contains ESC/BEL). A harmless\n"
            f"  terminal hyperlink can now be flagged more often, because its target URL is visible to the classifier.\n")


if __name__ == "__main__":
    api = HfApi(); dry = "--dry" in sys.argv
    for size in ("small", "base", "large"):
        repo = f"Horizon-Labs/prompt-injection-guard-{size}"; info = api.model_info(repo); v, bad = VER[size]
        bad = bad.format(fixed=v)
        c = open(hf_hub_download(repo, "README.md", revision=info.sha)).read()
        assert c.count(OLD_ITEM) == 1 and "Security notice (2026-11-29)" not in c, size
        c = c.replace(OLD_ITEM, NEW_ITEM).replace("## Changelog\n\n", "## Changelog\n\n" + log(v, bad))
        i = c.index("\n## ", c.index("\n# ") + 1)   # notice right before the first section after the title block
        c = c[:i + 1] + NOTICE.format(bad=bad, fixed=v) + c[i + 1:]
        ops = [CommitOperationAdd("README.md", c.encode()), CommitOperationAdd("tokenizer.json", f".tmp/ansi/{size}_tok_v2.json"),
               CommitOperationAdd("code/release/ansi_normalizer.py", "release/ansi_normalizer.py"), CommitOperationAdd("code/train/normalizer.py", "train/normalizer.py")]
        if dry:
            open(f".tmp/ansi/{size}_README_fix.md", "w").write(c); print(size, "dry ok"); continue
        oid = api.create_commit(repo, ops, parent_commit=info.sha, commit_message=f"{v}: SECURITY FIX - ANSI handling no longer deletes text inside escape sequences").oid
        api.create_tag(repo, tag=v, revision=oid); print(repo, oid, v)
    # candidate branch: tokenizer only (weights unchanged); the sealed run must use the fixed revision
    repo = "Horizon-Labs/prompt-injection-guard-small"
    note = open(hf_hub_download(repo, "CANDIDATE.md", revision="v2.9-candidate")).read()
    note += ("\n**2026-11-29:** tokenizer updated with the ANSI security fix (see the `main` README security notice); weights unchanged. "
             "Use the revision after this commit for the sealed evaluation.\n")
    if not dry:
        oid = api.create_commit(repo, [CommitOperationAdd("tokenizer.json", ".tmp/ansi/small_cand_tok_v2.json"), CommitOperationAdd("CANDIDATE.md", note.encode())],
                                revision="v2.9-candidate", commit_message="candidate: ANSI security fix in tokenizer (weights unchanged)").oid
        print("candidate", oid)
