"""Zero-shot v2: train on whole label sets. For each text all candidate labels (up to --options) are put into a hypothesis template and the loss is the KL divergence between the teacher's label distribution and the softmax of the
entailment logits over the candidates, which is exactly what the transformers zero-shot pipeline computes. Two more losses keep the single-pair probabilities usable (multi_label=True, NLI): the two-class loss on the same pairs
(--pair_w) and the earlier NLI / zero-shot pairs (--nli_w, half hard, half soft labels).
python zeroshot/train_group.py --base DIR --sets train.parquet --nli zs_soft/train.parquet --out DIR [--lr --epochs --seed]
Several GPUs with torchrun: every process takes --texts texts per step, gradients are averaged."""
import argparse, ctypes, json, os, random, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, pandas as pd, torch
import torch.distributed as dist, torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--base", required=True); A("--sets", required=True); A("--nli", required=True); A("--out", required=True); A("--options", type=int, default=16); A("--texts", type=int, default=16); A("--nli_n", type=int, default=64)
A("--lr", type=float, default=3e-5); A("--epochs", type=float, default=1); A("--pair_w", type=float, default=.3); A("--nli_w", type=float, default=.5); A("--max_len", type=int, default=512); A("--seed", type=int, default=0); A("--eval_every", type=int, default=2000); A("--pad_to", type=int, default=1); A("--trim", type=int, default=0); A("--budget", type=int, default=65536, help="padded tokens per forward pass; larger steps are split, with the same gradient")
a = ap.parse_args(); R, W = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)); torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0))); say = lambda *x: print(*x, flush=True) if R == 0 else None
if W > 1: dist.init_process_group("nccl")
rng = random.Random(a.seed * 100 + R); np.random.seed(a.seed); torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.base); model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=2).cuda(); assert model.config.id2label[1] == "entailment"
GEN = ["This example is {}.", "This text is about {}.", "This is about {}.", "{}", "This text is {}.", "It is about {}.", "The category is {}.", "This is {}.", "The label is {}.", "This message is about {}.", "The best category for this text is {}."]
D = pd.read_parquet(a.sets); ids = sorted(D.sid.unique()); random.Random(0).shuffle(ids); vs = set(ids[: len(ids) // 100]); V = D[D.sid.isin(vs)].sample(frac=1, random_state=0)[:3000].to_dict("records"); D = D[~D.sid.isin(vs)].reset_index(drop=True)
N = pd.read_parquet(a.nli, columns=["text", "text_pair", "label", "soft"]); nt, nh, ny = N.text.to_numpy(), N.text_pair.to_numpy(), ((N.label + N.soft) / 2).to_numpy(); cols = [D[c].to_numpy() for c in ("text", "labels", "probs", "template", "label_lang")]; ln = D.text.str.len().to_numpy()
say(len(D), "texts,", len(ids) - len(vs), "label sets, val", len(V), "nli pairs", len(N)); nli_rng = np.random.RandomState(a.seed * 100 + R)


def group(text, labels, probs, tpl, lang, r):
    """-> pairs, teacher distribution over the kept options"""
    p = np.asarray(probs, float); o = list(range(len(p))); r.shuffle(o); o = sorted(o, key=lambda i: p[i] < .03)[: a.options]; r.shuffle(o); u = r.random()
    t = tpl if tpl and u < (.35 if lang == "English" else .6) else "This example is {}." if u < .7 else r.choice(GEN)
    hum, low = r.random() < .6, r.random() < .3; f = lambda s: (lambda x: x.lower() if low else x)(s.replace("_", " ") if hum else s)
    return [(text, t.replace("{}", f(labels[i]), 1)) for i in o], p[o] / p[o].sum()


def logits(pairs):
    e = tok([x for x, _ in pairs], [y for _, y in pairs], truncation="only_first", max_length=a.max_len, padding=True, pad_to_multiple_of=a.pad_to if a.pad_to > 1 else None, return_tensors="pt")
    with torch.autocast("cuda", dtype=torch.bfloat16): return model(input_ids=e["input_ids"].cuda(), attention_mask=e["attention_mask"].cuda()).logits.float()


def set_loss(G):
    L = logits([x for g, _ in G for x in g]); n, m = len(G), max(len(p) for _, p in G); S = torch.full((n, m), -1e4, device="cuda"); T = torch.zeros((n, m), device="cuda"); k = 0; flat = torch.tensor(np.concatenate([p for _, p in G]), dtype=torch.float32, device="cuda")
    for i, (g, p) in enumerate(G): S[i, : len(p)] = L[k : k + len(p), 1]; T[i, : len(p)] = flat[k : k + len(p)]; k += len(p)
    kl = (torch.xlogy(T, T) - T * F.log_softmax(S, -1)).sum(-1).mean(); q = F.log_softmax(L, -1); return kl, -(flat * q[:, 1] + (1 - flat) * q[:, 0]).mean(), (S.argmax(1) == T.argmax(1)).float().mean()


def set_step(G):
    """set_loss with its backward pass, in parts when the step is large"""
    tot = sum(len(p) for _, p in G); n = [len(tok(g[0][0], truncation=True, max_length=a.max_len)["input_ids"]) + 24 for g, _ in G]; parts, c, m = [], [], 0
    for i, (g, p) in enumerate(G):
        if c and (sum(len(G[k][1]) for k in c) + len(p)) * max(m, n[i]) > a.budget: parts.append(c); c, m = [], 0
        c.append(i); m = max(m, n[i])
    kls = prs = 0.
    for c in parts + [c]:
        g = [G[i] for i in c]; kl, pair, _ = set_loss(g); w, v = len(g) / len(G), sum(len(p) for _, p in g) / tot; (w * kl + a.pair_w * v * pair).backward(); kls += w * kl.item(); prs += v * pair.item()
    return kls, prs


@torch.no_grad()
def evaluate():
    model.eval(); r = random.Random(1); z = [[x.item() for x in set_loss([group(v["text"], v["labels"], v["probs"], v["template"], v["label_lang"], r) for v in V[i : i + 32]])] for i in range(0, len(V), 32)]; model.train(); return dict(zip(("kl", "pair", "top1"), np.mean(z, 0).round(4).tolist()))


total = int(len(D) / (a.texts * W) * a.epochs); dec = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "norm"))]; nod = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "norm"))]
opt = torch.optim.AdamW([dict(params=dec, weight_decay=.01), dict(params=nod, weight_decay=0.)], lr=a.lr, betas=(.9, .98), eps=1e-6, fused=True); sch = get_cosine_schedule_with_warmup(opt, int(.05 * total), total); step, t0, log = 0, time.time(), []; say("steps", total, "start", evaluate()); model.train(); Q = [p for p in model.parameters() if p.requires_grad]
host = lambda: round(int(next(l for l in open("/proc/self/status") if l.startswith("RssAnon")).split()[1]) / 2 ** 20, 1)
while step < total:
    P, B = np.random.permutation(len(D)), []
    for k in range(0, len(P), a.texts * 64): z = P[k : k + a.texts * 64]; z = z[np.argsort(ln[z])]; B += [z[i : i + a.texts] for i in range(0, len(z), a.texts)]   # texts of similar length together
    random.Random(a.seed * 1000 + step).shuffle(B); B = [b for b in B if len(b) == a.texts]   # the same order in every process
    for b in B[R : len(B) // W * W : W]:
        if step >= total: break
        kl, pair = set_step([group(*(c[i] for c in cols), rng) for i in b]); j = nli_rng.randint(len(nt), size=a.nli_n); q = F.log_softmax(logits(list(zip(nt[j], nh[j]))), -1); y = torch.tensor(ny[j], dtype=torch.float32, device="cuda"); nli = -(y * q[:, 1] + (1 - y) * q[:, 0]).mean()
        (a.nli_w * nli).backward()
        if W > 1:
            f = torch.cat([p.grad.view(-1) for p in Q]); dist.all_reduce(f); f /= W; o = 0
            for p in Q: p.grad.copy_(f[o : o + p.numel()].view_as(p)); o += p.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
        if a.trim and step % a.trim == 0: ctypes.CDLL(None).malloc_trim(0)
        if step % 200 == 0: say(f"step {step}/{total} kl {kl:.3f} pair {pair:.3f} nli {nli.item():.3f} {time.time() - t0:.0f}s host {host()} GB")
        if step % a.eval_every == 0 or step == total: log.append(dict(step=step, **evaluate())); say("EVAL", log[-1]); model.save_pretrained(a.out) if R == 0 else None; tok.save_pretrained(a.out) if R == 0 else None
if R == 0: json.dump(dict(args=vars(a), log=log), open(f"{a.out}/train_log.json", "w"), indent=1)
