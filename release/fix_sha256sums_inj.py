"""2026-12-09: SHA256SUMS on the three prompt-injection repos was stale (generated once, never regenerated when v2.6/v2.7 (small), the
ANSI fixes (all) and v2.3 (base) changed model files; reported in prompt-injection-guard-base discussion #2). Regenerates the file on
main (same rules as release/add_sha256sums.py), adds a changelog line, and tags the result as a checksum-only patch release whose model
files are identical to the latest model tag.  python release/fix_sha256sums_inj.py [--dry]"""
import hashlib, sys
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
api = HfApi(); SKIP = {"README.md", ".gitattributes", "LICENSE", "NOTICE", "SHA256SUMS"}
# repo size: (latest model tag, new tag, tags whose SHA256SUMS is stale)
V = {"small": ("v2.7.1", "v2.7.2", "v2.6, v2.6.1, v2.7, v2.7.1"), "base": ("v2.3", "v2.3.1", "v2.2.1, v2.2.2, v2.3"),
     "large": ("v2.1.2", "v2.1.3", "v2.1.1, v2.1.2")}
for size, (cur, new, stale) in V.items():
    R = f"Horizon-Labs/prompt-injection-guard-{size}"; i = api.model_info(R, files_metadata=True)
    t0 = {f.path: (f.lfs.sha256 if f.lfs else f.blob_id) for f in api.list_repo_tree(R, revision=cur, recursive=True) if hasattr(f, "size")}
    lines = []
    for s in sorted(i.siblings, key=lambda s: s.rfilename):
        f = s.rfilename
        if f in SKIP or f.split("/")[0] in ("code", "eval", "training"):
            continue
        h = s.lfs.sha256 if s.lfs else hashlib.sha256(open(hf_hub_download(R, f, revision=i.sha), "rb").read()).hexdigest()
        assert t0.get(f) == (s.lfs.sha256 if s.lfs else s.blob_id), f"{R} {f} differs from {cur}"  # model files unchanged since the tag
        lines.append(f"{h}  {f}")
    card = open(hf_hub_download(R, "README.md", revision=i.sha)).read(); assert card.count("## Changelog\n\n") == 1
    card = card.replace("## Changelog\n\n", f"## Changelog\n\n- **2026-12-09 ({new}, checksums only)**: `SHA256SUMS` regenerated. It had not been updated "
                        f"when model files changed, so at tags {stale} it lists hashes of older files (reported in "
                        f"[prompt-injection-guard-base discussion #2](https://huggingface.co/Horizon-Labs/prompt-injection-guard-base/discussions/2)). "
                        f"Model files are identical to {cur}; to verify a download pin `revision=\"{new}\"`.\n", 1)
    print(R, cur, "->", new, len(lines), "files"); print("\n".join(lines))
    if "--dry" in sys.argv:
        continue
    oid = api.create_commit(R, [CommitOperationAdd("SHA256SUMS", ("\n".join(lines) + "\n").encode()), CommitOperationAdd("README.md", card.encode())],
                            parent_commit=i.sha, commit_message=f"{new}: regenerate stale SHA256SUMS (model files unchanged from {cur})").oid
    api.create_tag(R, tag=new, revision=oid); print(R, oid[:8], "tagged", new)
