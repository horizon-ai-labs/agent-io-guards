"""Check that SHA256SUMS on main of every Horizon-Labs model repo matches the files served there (LFS files: Hub sha256; small files:
hashed after download). Exit 1 and list mismatches if any. Run after every publish and in the daily routine.
python release/check_sha256sums.py [--only repo1,repo2]"""
import hashlib, sys
from huggingface_hub import HfApi, hf_hub_download
api = HfApi(); only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[1] == "--only" else None
bad_any = False
for m in api.list_models(author="Horizon-Labs"):
    if only and m.id not in only:
        continue
    i = api.model_info(m.id, files_metadata=True); files = {s.rfilename: s for s in i.siblings}
    if "SHA256SUMS" not in files:
        print(m.id, "no SHA256SUMS"); continue
    decl = {l.split()[1]: l.split()[0] for l in open(hf_hub_download(m.id, "SHA256SUMS", revision=i.sha)).read().splitlines() if l.strip()}
    bad = []
    for p, h in decl.items():
        s = files.get(p)
        act = None if s is None else s.lfs.sha256 if s.lfs else hashlib.sha256(open(hf_hub_download(m.id, p, revision=i.sha), "rb").read()).hexdigest()
        if act != h:
            bad.append(p)
    bad_any |= bool(bad); print(m.id, "STALE " + ",".join(bad) if bad else "ok", flush=True)
sys.exit(1 if bad_any else 0)
