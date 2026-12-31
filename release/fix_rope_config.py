"""ModernBERT configs saved by transformers 5 hold the RoPE settings only in rope_parameters. transformers 4.x ignores that key and uses
local_rope_theta = 10,000 (mmBERT: 160,000), so the model loads without an error and gives different outputs. This adds the 4.x keys
(global_rope_theta, local_rope_theta) next to rope_parameters; transformers 5 gives the same outputs with and without them
(scripts/rope_check.py). Local: python release/fix_rope_config.py DIR...   Hub: python release/fix_rope_config.py --hub [--only a,b] [--push]
Run on every new ModernBERT release directory before upload."""
import hashlib, json, os, sys


def patched(text):
    """-> new config.json text, or None if nothing has to change."""
    c = json.loads(text); rp = c.get("rope_parameters") or {}
    if c.get("model_type") != "modernbert" or "full_attention" not in rp:
        return None
    new = dict(c, global_rope_theta=rp["full_attention"]["rope_theta"], local_rope_theta=rp["sliding_attention"]["rope_theta"])
    return None if new == c else json.dumps(new, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    if "--hub" not in sys.argv:
        for d in sys.argv[1:]:
            f = os.path.join(d, "config.json"); t = patched(open(f).read())
            if t: open(f, "w").write(t)
            print(f, "patched" if t else "nothing to do")
        raise SystemExit
    from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
    api = HfApi(); only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    for m in api.list_models(author="Horizon-Labs"):
        if only and m.id not in only:
            continue
        sha = api.model_info(m.id).sha; get = lambda f: open(hf_hub_download(m.id, f, revision=sha)).read()
        old = get("config.json"); t = patched(old)
        if not t:
            print(m.id, "nothing to do"); continue
        o, n = (hashlib.sha256(x.encode()).hexdigest() for x in (old, t)); s = get("SHA256SUMS"); assert s.count(f"{o}  config.json\n") == 1, m.id
        a, b = json.loads(old), json.loads(t); assert {k: b[k] for k in a} == a and set(b) - set(a) == {"global_rope_theta", "local_rope_theta"}
        if "--push" in sys.argv:
            r = api.create_commit(m.id, [CommitOperationAdd("config.json", t.encode()), CommitOperationAdd("SHA256SUMS", s.replace(o, n).encode())], parent_commit=sha,
                                  commit_message="config.json: add the RoPE keys transformers 4.x reads (outputs on 4.x now match 5.x)")
            print(m.id, "pushed", r.oid[:8], flush=True)
        else: print(m.id, "would add", b["global_rope_theta"], b["local_rope_theta"])
