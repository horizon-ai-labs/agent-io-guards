"""Single-pass zero-shot classifier (format: single_pass.py), trained on the public label-set dataset.
Loss: KL divergence between the teacher's label distribution and the softmax over all labels, plus --pair_w times the two-class loss per label, so that sigmoid scores are usable too.
With --tags (rows of multi_data.py, where any number of labels applies) every step also reads --tag_texts of those texts, with a two-class loss per label on the teacher's yes/no probabilities, times --tag_w; use --pair_w 0 then, since one-choice probabilities are not yes/no answers.
torchrun ... zeroshot/train_single.py --base jhu-clsp/mmBERT-small --sets train.parquet --out DIR [--lr --epochs --texts --seed]"""
import argparse, ctypes, json, os, random, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, pandas as pd, torch
import torch.distributed as dist, torch.nn.functional as F
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_cosine_schedule_with_warmup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from single_pass import build, label_logits
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--base", required=True); A("--sets", required=True); A("--out", required=True); A("--texts", type=int, default=32, help="texts per step and GPU"); A("--lr", type=float, default=5e-5); A("--epochs", type=float, default=1); A("--pair_w", type=float, default=.3)
A("--max_len", type=int, default=1024); A("--seed", type=int, default=0); A("--eval_every", type=int, default=3000); A("--mix", type=float, default=.15, help="share of texts that get extra labels from other sets"); A("--mix_to", type=int, default=150); A("--means", type=float, default=.1, help="share of texts whose labels carry their description"); A("--label_tokens", type=int, default=600, help="additions (descriptions, extra labels) stop here, so that the text keeps its room")
A("--tags", help="one or more files, comma-separated"); A("--tag_w", type=float, default=1.); A("--tag_texts", type=int, default=32); A("--tag_sub", type=float, default=.3, help="share of these texts that keep only some of the labels, down to one")
a = ap.parse_args(); RK, W = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)); torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0))); say = lambda *x: print(*x, flush=True) if RK == 0 else None
if W > 1: dist.init_process_group("nccl")
rng = random.Random(a.seed * 100 + RK); np.random.seed(a.seed); torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.base); model = AutoModelForTokenClassification.from_pretrained(a.base, num_labels=1, ignore_mismatched_sizes=True).cuda()
D = pd.read_parquet(a.sets, columns=["label_set_id", "text", "labels", "label_probs", "label_meanings", "hypothesis_template", "kind", "label_language"])
n_tok = lambda x: [len(e) + 1 for e in tok(x, add_special_tokens=False)["input_ids"]]; u = sorted({l for L in D.drop_duplicates("label_set_id").labels for l in L}); LT = dict(zip(u, n_tok(u)))   # tokens per label, marker included
size = {i: sum(LT[l] for l in L) for i, L in D.drop_duplicates("label_set_id").set_index("label_set_id").labels.items()}; D = D[D.label_set_id.map(size) <= 1.2 * a.label_tokens].reset_index(drop=True); say(sum(v > 1.2 * a.label_tokens for v in size.values()), "label sets left out: too long")
ids = sorted(D.label_set_id.unique()); random.Random(0).shuffle(ids); vs = set(ids[: len(ids) // 100])
V = D[D.label_set_id.isin(vs)].sample(frac=1, random_state=0)[:3000].to_dict("records"); D = D[~D.label_set_id.isin(vs)].reset_index(drop=True); ln = D.text.str.len().to_numpy(); C = [D[c].to_numpy() for c in ("text", "labels", "label_probs", "label_meanings", "hypothesis_template", "kind", "label_language")]
POOL = {l: sorted({x for L in g.drop_duplicates("label_set_id").labels for x in L}) for l, g in D.groupby("label_language")}; say(len(D), "texts,", len(ids) - len(vs), "label sets, val", len(V), "label pool", sum(map(len, POOL.values())))

TR, TV = [], []
if a.tags:
    X = pd.concat([pd.read_parquet(f, columns=["sid", "text", "labels", "probs", "means", "template", "kind"]) for f in a.tags.split(",")], ignore_index=True); i = sorted(X.sid.unique()); random.Random(0).shuffle(i); i = set(i[: len(i) // 50]); z = X.sid.isin(i); TV, TR = X[z].sample(frac=1, random_state=0)[:2000].to_dict("records"), X[~z].to_dict("records"); say(len(TR), "texts with several labels, val", len(TV))


def sample(text, labels, probs, means, tpl, kind, lang, r, plain=False):
    """-> input string, label names, teacher distribution"""
    L, p = list(labels), np.asarray(probs, float); u = r.random(); o = list(range(len(L)))
    q = tpl.replace("{}", "...") if u < .35 and tpl else kind if u < .75 else "" if u < .9 else kind.split()[-1]
    if not plain:
        used = sum(LT[l] for l in L); long = [f"{l}: {m}" for l, m in zip(L, means)] if len(means) == len(L) and r.random() < a.means else None
        if long and sum(n_tok(long)) <= a.label_tokens: L = long
        elif r.random() < a.mix:
            have = {l.lower() for l in L}; pool = POOL[lang]; x = [l for l in r.sample(pool, min(len(pool), r.randint(5, max(6, a.mix_to - len(L))))) if l.lower() not in have]; x = x[: int(np.searchsorted(np.cumsum([LT[l] for l in x]), a.label_tokens - used, "right"))]; L += x; p = np.concatenate([p, np.zeros(len(x))]); o = list(range(len(L)))
    r.shuffle(o); hum, low = r.random() < .6, r.random() < .3; f = lambda s: (lambda x: x.lower() if low else x)(s.replace("_", " ") if hum else s)
    L = [f(L[i]) for i in o]; p = p[o] / p.sum(); return build(text, L, q), L, p


def sample_tags(v, r, plain=False):
    """-> input string, label names, probability of each label"""
    o = list(range(len(v["labels"]))); r.shuffle(o); u = r.random(); t, k = v["template"], v["kind"].split(" (")[0]
    if not plain and r.random() < a.tag_sub: o = o[: r.randint(1, len(o))]
    L = [v["labels"][i] for i in o]; m = [f"{l}: {v['means'][i]}" if v["means"][i] else l for l, i in zip(L, o)]
    if not plain and r.random() < a.means and sum(n_tok(m)) <= a.label_tokens: L = m
    hum, low = r.random() < .6, r.random() < .3; f = lambda s: (lambda x: x.lower() if low else x)(s.replace("_", " ") if hum else s); L = [f(l) for l in L]
    return build(v["text"], L, t.replace("{}", "...") if u < .35 and t else k if u < .75 else "" if u < .9 else k.split()[-1]), L, np.asarray(v["probs"], float)[o]


def tag_loss(G):
    S = torch.cat(label_logits(model, tok, [g[0] for g in G], [g[1] for g in G], a.max_len, 64)); t = torch.as_tensor(np.concatenate([g[2] for g in G]), dtype=torch.float32, device="cuda")
    return F.binary_cross_entropy_with_logits(S, t), (S > 0) & (t >= .5), (S > 0).sum() + (t >= .5).sum()


def loss(G):
    S = label_logits(model, tok, [g[0] for g in G], [g[1] for g in G], a.max_len, 64); n, m = len(G), max(len(g[1]) for g in G); s = torch.full((n, m), -1e4, device="cuda"); t = torch.zeros((n, m), device="cuda"); k = torch.zeros((n, m), dtype=torch.bool, device="cuda")
    for i, x in enumerate(S): s[i, : len(x)] = x; t[i, : len(x)] = torch.as_tensor(G[i][2], dtype=torch.float32, device="cuda"); k[i, : len(x)] = True
    kl = (torch.xlogy(t, t) - t * F.log_softmax(s, -1)).sum(-1).mean(); pair = F.binary_cross_entropy_with_logits(s[k], t[k]); return kl, pair, (s.argmax(1) == t.argmax(1)).float().mean()


@torch.no_grad()
def evaluate():
    model.eval(); r = random.Random(1); z = [[x.item() for x in loss([sample(*(v[c] for c in ("text", "labels", "label_probs", "label_meanings", "hypothesis_template", "kind", "label_language")), r, True) for v in V[i : i + 32]])] for i in range(0, len(V), 32)]; y = [[float(x.sum()) for x in tag_loss([sample_tags(v, r, True) for v in TV[i : i + 32]])] for i in range(0, len(TV), 32)]; model.train(); d = dict(zip(("kl", "pair", "top1"), np.mean(z, 0).round(4).tolist()))
    return dict(d, tag_bce=round(np.mean([x[0] for x in y]), 4), tag_f1=round(2 * sum(x[1] for x in y) / max(1, sum(x[2] for x in y)), 4)) if y else d


total = int(len(D) / (a.texts * W) * a.epochs); flat = lambda n: any(k in n for k in ("bias", "norm")); opt = torch.optim.AdamW([dict(params=[p for n, p in model.named_parameters() if not flat(n)], weight_decay=.01), dict(params=[p for n, p in model.named_parameters() if flat(n)], weight_decay=0.)], lr=a.lr, betas=(.9, .98), eps=1e-6, fused=True)
sch = get_cosine_schedule_with_warmup(opt, int(.05 * total), total); step, t0, log = 0, time.time(), []; tr, tq, bce = random.Random(a.seed * 100 + RK + 50), [], torch.zeros(()); model.train(); Q = [p for p in model.parameters() if p.requires_grad]; say("steps", total)
if W > 1: [dist.broadcast(p.data, 0) for p in Q]   # the new head is random
host = lambda: round(int(next(l for l in open("/proc/self/status") if l.startswith("RssAnon")).split()[1]) / 2 ** 20, 1)
while step < total:
    P, B = np.random.permutation(len(D)), []
    for k in range(0, len(P), a.texts * 64): z = P[k : k + a.texts * 64]; z = z[np.argsort(ln[z])]; B += [z[i : i + a.texts] for i in range(0, len(z), a.texts)]
    random.Random(a.seed * 1000 + step).shuffle(B); B = [b for b in B if len(b) == a.texts]
    for b in B[RK : len(B) // W * W : W]:
        if step >= total: break
        kl, pair, _ = loss([sample(*(c[i] for c in C), rng) for i in b])
        (kl + a.pair_w * pair).backward()
        if TR:
            if not tq:   # batches of similar length, in random order
                z = tr.sample(range(len(TR)), len(TR)); m = a.tag_texts
                for k in range(0, len(z), m * 64): g = sorted(z[k : k + m * 64], key=lambda i: len(TR[i]["text"])); tq += [g[i : i + m] for i in range(0, len(g), m)]
                tr.shuffle(tq)
            g = tq.pop(); bce = tag_loss([sample_tags(TR[i], tr) for i in g])[0]; (a.tag_w * bce).backward()
        if W > 1:
            f = torch.cat([p.grad.view(-1) for p in Q]); dist.all_reduce(f); f /= W; o = 0
            for p in Q: p.grad.copy_(f[o : o + p.numel()].view_as(p)); o += p.numel()
        torch.nn.utils.clip_grad_norm_(Q, 1.); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 200 == 0: say(f"step {step}/{total} kl {kl.item():.3f} pair {pair.item():.3f} tags {bce.item():.3f} {time.time() - t0:.0f}s host {host()} GB")
        if step % a.eval_every == 0 or step == total:
            log.append(dict(step=step, **evaluate())); say("EVAL", log[-1])
            if RK == 0: model.save_pretrained(a.out); tok.save_pretrained(a.out)
if RK == 0: json.dump(dict(args=vars(a), log=log), open(f"{a.out}/train_log.json", "w"), indent=1)
if W > 1: dist.destroy_process_group()
