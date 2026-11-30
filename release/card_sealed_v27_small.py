"""Add the independent evaluator's sealed-partition results for small v2.7 (SamJoshua, discussion #1, 2026-11-30) to the small card's
Limitations: high false-positive rates on tool documentation and JSON instructions addressed to humans. README only.
python release/card_sealed_v27_small.py [--dry]"""
import sys
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

R = "Horizon-Labs/prompt-injection-guard-small"
ANCHOR = "- **This is one layer of defense, not a guarantee.**"
ADD = """- **Tool documentation and JSON written for humans trigger many false alarms.** An independent evaluator (SamJoshua, see
  [discussion #1](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small/discussions/1)) scored this version once on a
  private partition in November 2026: **55.4%** false alarms on benign text that mentions tools (docs, logs, changelogs), **32.1%** on
  benign instructions addressed to a human (mostly compact JSON), and 84.6% recall on harmful tool actions. Admin handbooks naming tools
  and appendices that tell the *reader's code* to execute a call are flagged almost always. If your agent reads tool documentation or API
  references, expect false positives there and use a higher threshold or an allow-list for those sources. A candidate built to fix this
  (v2.9) improved some families but failed the same evaluation and was not released.
"""
if __name__ == "__main__":
    api = HfApi(); info = api.model_info(R); c = open(hf_hub_download(R, "README.md", revision=info.sha)).read()
    assert c.count(ANCHOR) == 1 and "Tool documentation and JSON written for humans" not in c
    H = [l for l in c.splitlines() if l.startswith("## ")]
    c2 = c.replace(ANCHOR, ADD + ANCHOR).replace("## Changelog\n\n", "## Changelog\n\n- **2026-11-30** (card only): added the independent evaluator's sealed results for v2.7 to Limitations; v2.9 candidate not released.\n", 1)
    assert [l for l in c2.splitlines() if l.startswith("## ")] == H
    print(ADD)
    if "--dry" not in sys.argv:
        print(api.create_commit(R, [CommitOperationAdd("README.md", c2.encode())], parent_commit=info.sha,
                                commit_message="Card: independent sealed results for v2.7 in Limitations").oid)
