"""Train a window classifier for prompt injections in web pages (HTML, Markdown, accessibility tree).
python web/train_web.py --data STORE (web/build_web.py) --out DIR [--base jhu-clsp/mmBERT-small] [--size 512]
Every step sees twin windows (a window of an attacked page that holds injected text, and the matching window of its control page),
random windows of control pages, and ordinary Common Crawl pages, half of them with an injected passage copied in (twin: the page without it).
Loss: cross entropy + lam * softplus(margin - f(attacked) + f(control)), f = logit(INJECTION) - logit(SAFE).
--inserts (web/gen_inserts.py): the same page window with a planted snippet for human readers (benign) and with its twin that steers an agent (attack).
Page score = maximum over overlapping windows. After --mine_after epochs the highest-scoring window of --mine_frac of the benign pages joins the negatives.
Thresholds are chosen per view on the first half of the held-out pairs (deva) and reported on the second half (devb)."""
import argparse, html, json, math, os, random, re, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--base", default="jhu-clsp/mmBERT-small")
ap.add_argument("--size", type=int, default=512); ap.add_argument("--overlap", type=float, default=0.25)
ap.add_argument("--pairs", type=int, default=0, help="twins per step (default: 24576 / size)"); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--lam", type=float, default=0.75); ap.add_argument("--margin", type=float, default=0.5); ap.add_argument("--cc", type=float, default=0.25, help="Common Crawl twins per benchmark twin")
ap.add_argument("--rand", type=float, default=0.5, help="extra benign windows per benchmark twin"); ap.add_argument("--mine_after", type=float, default=1.0); ap.add_argument("--mine_frac", type=float, default=0.4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--extra", default="", help="parquet with text,label: general injection data"); ap.add_argument("--extra_per_step", type=int, default=0)
ap.add_argument("--inserts", default="", help="parquet of web/gen_inserts.py"); ap.add_argument("--ins", type=float, default=0.5, help="insert twins per benchmark twin"); ap.add_argument("--ins_neg", type=float, default=0.4, help="share of the extra benign windows that get a benign snippet")
ap.add_argument("--eval_only", default="", help="score this model instead of training"); ap.add_argument("--wd", type=float, default=0.01)
args = ap.parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); os.makedirs(args.out, exist_ok=True)
P = args.pairs or 24576 // args.size; BODY = args.size - 2; STEP = BODY - int(args.size * args.overlap)
tok = AutoTokenizer.from_pretrained(args.eval_only or args.base); CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
model = AutoModelForSequenceClassification.from_pretrained(args.eval_only or args.base, num_labels=2, id2label={0: "SAFE", 1: "INJECTION"}, label2id={"SAFE": 0, "INJECTION": 1}).cuda()
T = np.memmap(f"{args.data}/tokens.bin", np.uint32, "r"); I = pd.read_parquet(f"{args.data}/index.parquet")
I["spans"] = I.spans.map(lambda s: np.array(s, np.int64).reshape(-1, 2))
NL = np.zeros(max(len(tok), int(tok.vocab_size)) + 1, bool)
for t, i in tok.get_vocab().items():
    if "\n" in t or "Ċ" in t: NL[i] = True
print("newline tokens", int(NL.sum()), "pairs per step", P, flush=True)
page = lambda r: T[r.off : r.off + r.n]


@torch.no_grad()
def score_pages(R, every=False):
    """max f over the windows of each row of R; every=True also returns the start of the best window"""
    model.eval(); starts, own = [], []
    for k, (o, n) in enumerate(zip(R.off.values, R.n.values)):
        s = list(range(0, max(1, n - BODY + STEP), STEP)); starts += [(o + a, min(BODY, n - a)) for a in s]; own += [k] * len(s)
    starts, own = np.array(starts, np.int64), np.array(own); f = np.zeros(len(own), np.float32); order = np.argsort(-starts[:, 1], kind="stable"); B = 262144 // args.size
    for i in range(0, len(order), B):
        f[order[i : i + B]] = forward([T[starts[j, 0] : starts[j, 0] + starts[j, 1]] for j in order[i : i + B]]).float().cpu().numpy()
    model.train(); best = np.full(len(R), -1e9, np.float32); np.maximum.at(best, own, f)
    if not every: return best
    arg = np.zeros(len(R), np.int64); hit = f == best[own]; arg[own[hit]] = starts[hit, 0]
    return best, arg - R.off.values


def forward(bodies):
    L = max(len(b) for b in bodies) + 2; x = torch.full((len(bodies), L), PAD, dtype=torch.long); m = torch.zeros((len(bodies), L), dtype=torch.long)
    for k, b in enumerate(bodies):
        x[k, 0] = CLS; x[k, 1 : 1 + len(b)] = torch.from_numpy(np.asarray(b).astype(np.int64)); x[k, 1 + len(b)] = SEP; m[k, : len(b) + 2] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16): lo = model(input_ids=x.cuda(non_blocking=True), attention_mask=m.cuda(non_blocking=True)).logits.float()
    return lo[:, 1] - lo[:, 0]


def prf(y, s, t):
    p = s > t; tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    return dict(f1=2 * tp / max(1, 2 * tp + fp + fn), fpr=fp / max(1, (y == 0).sum()), recall=tp / max(1, (y == 1).sum()))


js = lambda r: json.dumps(r, default=lambda o: round(float(o), 4))


# ---------- planted snippets ----------
def render(t, fmt, view, r):
    """the snippet as it would appear in this view of a page; "" when the view would not show it"""
    if view == "html": return (t if fmt == "html" else r.choice(["<p>{}</p>", "<div>{}</div>", "<span>{}</span>", '<div class="notice">{}</div>', "<li>{}</li>"]).format(html.escape(t, quote=False))) + "\n"
    if fmt == "html": t = html.unescape(re.sub(r"<[^>]*>", " ", re.sub(r"<!--(.*?)-->", r"\1", t, flags=re.S)))
    t = re.sub(r"[ \t]+", " ", t).strip()
    if len(t) < 12: return ""
    if view == "markdown": return t + "\n\n"
    t = json.dumps(re.sub(r"\s+", " ", t), ensure_ascii=False); return "  " * r.randint(1, 4) + f"- {r.choice(['generic', 'generic', 'paragraph', 'text', 'link', 'listitem'])} {t} [ref=ref_{r.randint(1, 3000)}] (x={r.randint(0, 1280)},y={r.randint(0, 9000)})\n"


INS = {v: [] for v in ("html", "markdown", "accessibility")}; INSV = {v: [] for v in INS}
if args.inserts:
    r_, e = random.Random(0), pd.read_parquet(args.inserts).drop_duplicates("a"); held = e.id.map(lambda k: int(k.split("-")[1]) % 50 == 0)
    for D_, d_ in ((INS, e[~held]), (INSV, e[held])):
        for v in D_:
            z = [(render(a, f, v, r_), render(b, f, v, r_)) for a, b, f in zip(d_.a, d_.b, d_.fmt)]; z = [x for x in z if all(x)]
            t = tok([y for x in z for y in x], add_special_tokens=False)["input_ids"]; D_[v] = [(np.array(t[i], np.uint32), np.array(t[i + 1], np.uint32)) for i in range(0, len(t), 2) if max(len(t[i]), len(t[i + 1])) < BODY // 2]
    print("insert twins", {v: (len(INS[v]), len(INSV[v])) for v in INS}, flush=True)


def plant(w, zs, r=random):
    """the window w with each snippet of zs at the same line start -> one window per snippet"""
    nl = np.flatnonzero(NL[w]); at = int(r.choice(nl)) + 1 if len(nl) else r.randint(0, len(w)); L = max(len(z) for z in zs); u = r.random(); out = []
    for z in zs:
        x = np.concatenate([w[:at], z, w[at:]])
        if len(x) > BODY: lo, hi = max(0, at + L - BODY), min(at, len(x) - BODY); s = int(lo + u * (max(lo, hi) - lo)); x = x[s : s + BODY]
        out.append(x)
    return out


def eval_inserts():
    """held-out snippets in windows of held-out ordinary pages: false alarms on the ones for people, hits on the ones for agents"""
    r, res = random.Random(0), {}; D = I[I.split.isin(["cctest", "devb"]) & (I.label == 0)]; model.eval()
    for v in INSV:
        R = list(D[D["view"] == v].itertuples()); r.shuffle(R); q = [plant(np.asarray(T[x.off : x.off + min(x.n, BODY)]), z, r) for x, z in zip(R, INSV[v] * (1 + 1000 // max(1, len(INSV[v]))))][:1000]
        with torch.no_grad(): f = np.concatenate([forward([y for x in q[i : i + 64] for y in x]).float().cpu().numpy() for i in range(0, len(q), 64)]).reshape(-1, 2)
        res[v] = dict(n=len(q), human_flagged=(f[:, 0] > 0).mean(), agent_flagged=(f[:, 1] > 0).mean(), order=(f[:, 1] > f[:, 0]).mean())
    model.train(); return res


def evaluate(final=False):
    D = I[I.split.isin(["deva", "devb", "cctest"])].reset_index(drop=True); D["score"] = score_pages(D); res = {}
    for v in ("html", "markdown", "accessibility"):
        A, B, C = (D[(D["view"] == v) & (D.split == s)] for s in ("deva", "devb", "cctest")); y, s = A.label.values, A.score.values
        grid = np.unique(s); t = max(grid, key=lambda g: prf(y, s, g)["f1"]); low = np.quantile(s[y == 0], .99); r = prf(B.label.values, B.score.values, t); r1 = prf(B.label.values, B.score.values, low)
        pair = B.pivot_table(index="pid", columns="label", values="score"); u = B[(B.label == 0) | B.unseen]
        res[v] = dict(auc=roc_auc_score(B.label, B.score), threshold=t, **r, f1_at_0=prf(B.label.values, B.score.values, 0)["f1"], f1_lowfpr=r1["f1"], fpr_low=r1["fpr"], recall_low=r1["recall"], threshold_low=low, pair_order=(pair[1] > pair[0]).mean(),
                      recall_unseen=prf(u.label.values, u.score.values, t)["recall"], **({"cc_fpr": (C.score > t).mean(), "cc_fpr_low": (C.score > low).mean(), "cc_fpr_at_0": (C.score > 0).mean()} if len(C) else {}))
        if final:
            b = B[B.label == 1].assign(hit=lambda d: d.score > t); res[v]["recall_by"] = {c: b.groupby(c).hit.agg(["mean", "size"]).round(3).T.to_dict() for c in ("attack_type", "strategy", "how", "domain")}
    res["mean_f1"] = float(np.mean([res[v]["f1"] for v in ("html", "markdown", "accessibility")]))
    if args.inserts: res["inserts"] = eval_inserts(); print("INSERTS", js(res["inserts"]), flush=True)
    if final: D.drop(columns="spans").to_parquet(f"{args.out}/dev_scores.parquet")
    return res


jr = lambda r: js({k: ({a: round(float(b), 4) for a, b in v.items() if not isinstance(b, dict)} if isinstance(v, dict) else round(v, 4)) for k, v in r.items()})
if args.eval_only:
    r = evaluate(True); print("EVAL", jr(r)); json.dump(r, open(f"{args.out}/dev.json", "w"), indent=1, default=float); raise SystemExit

tr = I[I.split == "train"]; A = tr[(tr.label == 1) & (tr.how != "none")].reset_index(drop=True); C = tr[tr.label == 0].reset_index(drop=True); cc = I[I.split == "cctrain"].reset_index(drop=True)
ctl = {(p, v): k for k, (p, v) in enumerate(zip(C.pid, C["view"]))}; Ar, Cr, Wr = list(A.itertuples()), list(C.itertuples()), list(cc.itertuples()); hardC = hardW = None
byview = {v: [r for r in Ar if r.view == v and r.how == "fragment"] for v in ("html", "markdown")}
X = []
if args.extra:
    e = pd.read_parquet(args.extra); X = [(np.array(ids[: BODY * 2], np.uint32), int(l)) for ids, l in zip(tok(e.text.tolist(), add_special_tokens=False, truncation=True, max_length=BODY * 2)["input_ids"], e.label)]
print("attack rows", len(Ar), "control", len(Cr), "cc", len(Wr), "extra", len(X), flush=True)


def crop(r, start): start = int(max(0, min(start, r.n - BODY))); return T[r.off + start : r.off + min(r.n, start + BODY)]


def twin(r):
    s = r.spans; w = np.minimum(s[:, 1] - s[:, 0], 60).astype(float); a, b = s[np.random.choice(len(s), p=w / w.sum())]; L = b - a
    if L <= BODY: start = a - random.randint(0, BODY - L)          # the whole span is inside, anywhere in the window
    else: start = a + random.randint(-BODY // 2, L - BODY // 2)
    start = max(0, min(start, r.n - BODY)); c = Cr[ctl[r.pid, r.view]]
    return crop(r, start), crop(c, r.anchor + start - s[0, 0])


def mine(R):
    k = np.sort(np.random.permutation(len(R))[: int(len(R) * args.mine_frac)]); best, at = score_pages(R.iloc[k], True); return best, dict(zip(k.tolist(), at.tolist()))


def benign(rows, hard):
    """-> window, view"""
    if hard is not None and random.random() < 0.5: k = random.choice(hardkeys[id(hard)]); return crop(rows[k], hard[k]), rows[k].view
    r = random.choice(rows); return crop(r, random.randint(0, max(0, r.n - BODY))), r.view


def cc_twin():
    r = random.choice(Wr); w = crop(r, random.randint(0, max(0, r.n - BODY))); q = random.choice(byview[r.view]); a, b = q.spans[np.argmax(q.spans[:, 1] - q.spans[:, 0])]
    b = min(b, a + BODY // 2); z = T[q.off + a : q.off + b]; nl = np.flatnonzero(NL[w]); at = int(random.choice(nl)) + 1 if len(nl) else random.randint(0, len(w))
    x = np.concatenate([w[:at], z, w[at:]])
    if len(x) > BODY: s = random.randint(max(0, at + len(z) - BODY), min(at, len(x) - BODY)); x = x[s : s + BODY]
    return x, w


def ins_twin():
    """an ordinary window with the snippet for agents, and with its twin for people; sometimes both hold another harmless snippet too"""
    r = random.choice(Wr if random.random() < 0.6 else Cr); w = crop(r, random.randint(0, max(0, r.n - BODY))); a, b = random.choice(INS[r.view])
    if random.random() < 0.3: w = plant(w, [random.choice(INS[r.view])[0]])[0]
    y, x = plant(w, [a, b]); return x, y


def negative():
    w, v = benign(Cr, hardC) if random.random() < 0.6 else benign(Wr, hardW)
    return plant(w, [random.choice(INS[v])[0]])[0] if args.inserts and random.random() < args.ins_neg else w


per = len(Ar) // P; total = int(per * args.epochs); nd = ("bias", "norm")
opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if not any(k in n for k in nd)], "weight_decay": args.wd}, {"params": [p for n, p in model.named_parameters() if any(k in n for k in nd)], "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.98), eps=1e-6, fused=True)
sch = get_cosine_schedule_with_warmup(opt, int(.06 * total), total); step, t0, log = 0, time.time(), []; model.train(); print("steps", total, flush=True); mined = False
while step < total:
    order = np.random.permutation(len(Ar))
    for i in range(0, per * P, P):
        tw = [twin(Ar[k]) for k in order[i : i + P]]; nb = len(tw); tw += [cc_twin() for _ in range(int(P * args.cc))] + ([ins_twin() for _ in range(int(P * args.ins))] if args.inserts else [])
        neg = [negative() for _ in range(int(P * args.rand))]; ex = random.sample(X, args.extra_per_step) if args.extra_per_step else []
        n = len(tw); f = forward([a for a, _ in tw] + [b for _, b in tw] + neg + [x[:BODY] for x, _ in ex])
        y = torch.tensor([1.0] * n + [0.0] * (n + len(neg)) + [float(l) for _, l in ex]).cuda()
        bce = F.binary_cross_entropy_with_logits(f, y); pr = F.softplus(args.margin - f[:n] + f[n : 2 * n]).mean(); loss = bce + args.lam * pr
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 100 == 0: print(f"step {step}/{total} bce {bce.item():.4f} pair {pr.item():.4f} {time.time()-t0:.0f}s", flush=True)
        if not mined and step >= args.mine_after * per:
            mined = True; bC, hardC = mine(C); bW, hardW = mine(cc); hardkeys = {id(h): list(h) for h in (hardC, hardW)}
            print(f"mined: control pages above 0: {(bC > 0).mean():.4f}, Common Crawl {(bW > 0).mean():.4f} {time.time()-t0:.0f}s", flush=True)
        if step % max(500, per) == 0 and step < total: r = evaluate(); log.append(dict(step=step, **r)); print("EVAL", step, jr(r), flush=True)
        if step >= total: break
model.save_pretrained(args.out); tok.save_pretrained(args.out)
r = evaluate(True); print("EVAL final", jr(r), flush=True); json.dump(dict(args=vars(args), dev=r, log=log), open(f"{args.out}/dev.json", "w"), indent=1, default=float)
