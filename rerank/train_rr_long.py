"""Teach a released reranker long documents and keep its short-passage quality: each step mixes groups of long pages (8 pages per query, up to --max_len tokens) with groups of the short passages it was
trained on (16 per query, 384 tokens). Same loss as train_rr.py: KL between the teacher's and the student's distribution over a group + bce_w * BCE. Several GPUs with torchrun.
python rerank/train_rr_long.py --base MODEL --long scored.parquet[,..] --long_docs docs.parquet --short scored.parquet[,..] --short_docs passages.parquet --out DIR
Validation: 1% of the queries of each kind; the checkpoint with the lowest mean of the two KL values is kept."""
import argparse, ctypes, json, os, random, time
import numpy as np, pandas as pd, torch
import torch.distributed as dist, torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--long", required=True); ap.add_argument("--long_docs", required=True); ap.add_argument("--short", required=True); ap.add_argument("--short_docs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max_len", type=int, default=8192); ap.add_argument("--long_per_step", type=int, default=4, help="long groups per step and GPU"); ap.add_argument("--short_per_step", type=int, default=8); ap.add_argument("--long_n", type=int, default=0); ap.add_argument("--epochs", type=float, default=1.0, help="over the long queries")
ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--warmup", type=float, default=.05); ap.add_argument("--bce_w", type=float, default=.5); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--budget", type=int, default=32768, help="padded tokens per forward pass"); ap.add_argument("--pad_to", type=int, default=1, help="pad to a multiple of this, for fewer distinct shapes"); ap.add_argument("--trim", type=int, default=0, help="return freed host memory every N steps"); ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing"); a = ap.parse_args()
R, W = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)); torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
if W > 1: dist.init_process_group("nccl")
say = lambda *x: print(*x, flush=True) if R == 0 else None
random.seed(a.seed * 100 + R); torch.manual_seed(a.seed); tok = AutoTokenizer.from_pretrained(a.base); model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=1, dtype=torch.float32).cuda()
if a.ckpt: model.gradient_checkpointing_enable()


def load(files, docs, n=0):
    d = pd.concat([pd.read_parquet(f) for f in files.split(",")], ignore_index=True); val = np.random.RandomState(0).rand(len(d)) < .01; need = {c for x in d.cands for c in x}
    p = pd.read_parquet(docs, columns=["pid", "text"]); p = p[p.pid.isin(need)]; t = d[~val].sample(frac=1, random_state=a.seed)
    return (t.head(n) if n else t).reset_index(drop=True), d[val].head(400).reset_index(drop=True), dict(zip(p.pid, p.text))


LT, LV, LD = load(a.long, a.long_docs, a.long_n); ST, SV, SD = load(a.short, a.short_docs); say("long", len(LT), len(LV), "short", len(ST), len(SV))


def group(r, D, g, train):
    n = len(r.cands); i = [0] + (sorted(random.sample(range(1, n), min(g, n) - 1)) if train else list(range(1, min(g, n)))); return r.query, [D[r.cands[k]] for k in i], [r.scores[k] for k in i]


def forward(G, L):
    """one logit per (query, document) of the groups; passes of similar length, at most --budget padded tokens each"""
    ids = tok([q for q, d, _ in G for _ in d], [x for _, d, _ in G for x in d], truncation="only_second", max_length=L)["input_ids"]; o = sorted(range(len(ids)), key=lambda i: len(ids[i])); out, b = [None] * len(ids), []
    for k, i in enumerate(o):
        b.append(i)
        if k + 1 == len(o) or (len(b) + 1) * len(ids[o[k + 1]]) > a.budget:
            m = min(-(-len(ids[b[-1]]) // a.pad_to) * a.pad_to, L); x = torch.full((len(b), m), tok.pad_token_id); y = torch.zeros((len(b), m), dtype=torch.long)
            for j, z in enumerate(b): x[j, : len(ids[z])] = torch.tensor(ids[z]); y[j, : len(ids[z])] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16): lo = model(input_ids=x.cuda(), attention_mask=y.cuda()).logits.float()[:, 0]
            for j, z in enumerate(b): out[z] = lo[j]
            b = []
    return torch.stack(out), sum(map(len, ids))


def loss_fn(G, L):
    s, n = forward(G, L); k, los, kls = 0, 0, 0
    for _, d, t in G:
        t = torch.tensor(np.asarray(t, np.float32)).cuda(); x = s[k : k + len(d)]; k += len(d); kl = F.kl_div(F.log_softmax(x, -1), F.log_softmax(t, -1), log_target=True, reduction="sum"); kls += kl.item() / len(G)
        los = los + (kl + a.bce_w * F.binary_cross_entropy_with_logits(x, torch.sigmoid(t))) / len(G)
    return los, kls, n


@torch.no_grad()
def evaluate():
    model.eval(); r = {}
    for k, V, D, g, L in (("long", LV, LD, 8, a.max_len), ("short", SV, SD, 16, 384)):
        z = [loss_fn([group(x, D, g, False)], L)[1] for x in V.iloc[R::W].itertuples()]; t = torch.tensor([sum(z), len(z)], dtype=torch.float64).cuda()
        if W > 1: dist.all_reduce(t)
        r[k] = (t[0] / t[1]).item()
    model.train(); r["mean"] = (r["long"] + r["short"]) / 2; return r


def host():
    """resident host memory of this process in GB: anonymous, files, shared"""
    d = dict(l.split(":") for l in open("/proc/self/status")); return " ".join(f"{k[3:].lower()} {int(d[k].split()[0]) / 2 ** 20:.1f}" for k in ("RssAnon", "RssFile", "RssShmem"))


nd = lambda n: any(k in n for k in ("bias", "norm")); total = int(len(LT) * a.epochs / (a.long_per_step * W)); total = min(total, a.max_steps) if a.max_steps else total
opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if not nd(n)], "weight_decay": .01}, {"params": [p for n, p in model.named_parameters() if nd(n)], "weight_decay": 0.}], lr=a.lr, betas=(.9, .98), eps=1e-6, fused=True)
sch = get_cosine_schedule_with_warmup(opt, int(a.warmup * total), total); r = evaluate(); say("EVAL 0", json.dumps(r)); best, log, t0, nt = r["mean"], [dict(step=0, **r)], time.time(), 0; say("steps", total); model.train(); model.save_pretrained(a.out) if R == 0 else None; tok.save_pretrained(a.out) if R == 0 else None
lt = LT.iloc[R::W].reset_index(drop=True); st = ST.iloc[R::W].reset_index(drop=True); P = [p for p in model.parameters() if p.requires_grad]
for step in range(1, total + 1):
    i = (step - 1) * a.long_per_step; j = (step - 1) * a.short_per_step; l = 0
    for q in range(a.long_per_step):   # one long group at a time, to bound the memory
        x, k, n = loss_fn([group(lt.iloc[(i + q) % len(lt)], LD, 8, True)], a.max_len); (x / a.long_per_step).backward(); l += k / a.long_per_step; nt += n
    x, ks, n = loss_fn([group(st.iloc[(j + q) % len(st)], SD, 16, True) for q in range(a.short_per_step)], 384); x.backward(); nt += n
    if W > 1:
        f = torch.cat([p.grad.view(-1) for p in P]); dist.all_reduce(f); f /= W; o = 0
        for p in P: p.grad.copy_(f[o : o + p.numel()].view_as(p)); o += p.numel()
    torch.nn.utils.clip_grad_norm_(P, 1.); opt.step(); sch.step(); opt.zero_grad(set_to_none=False)
    if a.trim and step % a.trim == 0: ctypes.CDLL(None).malloc_trim(0)
    if step % 50 == 0: say(f"step {step}/{total} kl long {l:.4f} short {ks:.4f} {nt * W / (time.time() - t0):.0f} tok/s {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 2 ** 30:.0f} GiB; host GB {host()}")
    if step % a.eval_every == 0 or step == total:
        r = evaluate(); log.append(dict(step=step, **r)); say("EVAL", step, json.dumps(r))
        if r["mean"] < best and R == 0: model.save_pretrained(a.out); tok.save_pretrained(a.out); json.dump(dict(step=step, **r), open(f"{a.out}/val_metrics.json", "w"))
        best = min(best, r["mean"])
if R == 0: json.dump(dict(args=vars(a), log=log), open(f"{a.out}/train_log.json", "w"), indent=1); print("done; best", best)
