"""Fine-tune an encoder for extractive QA with 'no answer' (SQuAD-v2 style) on qa/build_data.py output.
python qa/train_qa.py --base jhu-clsp/mmBERT-small --data DIR --out OUT [--max_len 384 --stride 128 --bs 32 --lr 5e-5 --epochs 2 --seed 0]
Windows over long contexts; a window without the answer (or an unanswerable question) is labelled with the CLS token. Checkpoint
selection: F1 on the validation split (held-out synthetic passages, never the evaluation sets), evaluated EVAL_EVERY steps."""
import argparse, json, os, random, sys, time
import numpy as np, pandas as pd, torch
import tokenizers; assert tokenizers.__version__ not in ("0.23.1", "0.23.2"), "this tokenizers version drops overflow windows (train/windows.py)"
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_qa import cap_q, predict, score

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="jhu-clsp/mmBERT-small"); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max_len", type=int, default=384); ap.add_argument("--stride", type=int, default=128); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--warmup", type=float, default=0.06)
ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval_every", type=int, default=2000)
args = ap.parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); os.makedirs(args.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.base); model = AutoModelForQuestionAnswering.from_pretrained(args.base).cuda()
tr, va = pd.read_parquet(f"{args.data}/train.parquet"), pd.read_parquet(f"{args.data}/val.parquet").sample(n=3000, random_state=0)
print("train", len(tr), "val", len(va), flush=True)


def features(df):
    ids, st, en = [], [], []
    for s in range(0, len(df), 2000):
        x = df.iloc[s:s + 2000]
        enc = tok(cap_q(tok, x.question.tolist()), x.context.tolist(), truncation="only_second", max_length=args.max_len, stride=args.stride,
                  return_overflowing_tokens=True, return_offsets_mapping=True)
        for w, i in enumerate(enc["overflow_to_sample_mapping"]):
            a0 = int(x.answer_start.iloc[i]); a1 = a0 + len(x.answer.iloc[i]); seq = enc.sequence_ids(w); off = enc["offset_mapping"][w]; sp = ep = 0
            if a0 >= 0:
                ctx = [k for k, sid in enumerate(seq) if sid == 1]
                if ctx and off[ctx[0]][0] <= a0 and off[ctx[-1]][1] >= a1:
                    sp = next(k for k in ctx if off[k][1] > a0); ep = next(k for k in reversed(ctx) if off[k][0] < a1)
            ids.append(enc["input_ids"][w]); st.append(sp); en.append(ep)
    return ids, np.array(st), np.array(en)


ids, S, E = features(tr); print("windows", len(ids), "with answer", int((S > 0).sum()), flush=True)
order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
batches = [order[i:i + args.bs] for i in range(0, len(order), args.bs)]
total = int(len(batches) * args.epochs)
nd = ["bias", "norm", "LayerNorm"]
opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if not any(k in n for k in nd)], "weight_decay": args.wd},
                         {"params": [p for n, p in model.named_parameters() if any(k in n for k in nd)], "weight_decay": 0.0}], lr=args.lr, fused=True)
sch = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)


def val_f1():
    model.eval(); P = []
    for s in range(0, len(va), 256):
        P += predict(model, tok, va.question.iloc[s:s + 256].tolist(), va.context.iloc[s:s + 256].tolist(), args.max_len)[0]
    model.train(); sc = [score(p, [g] if g else []) for p, g in zip(P, va.answer)]
    return float(np.mean([b for _, b in sc])), float(np.mean([a for a, _ in sc]))


step, best, log, t0 = 0, -1, [], time.time(); model.train(); print("total steps", total, flush=True)
while step < total:
    random.shuffle(batches)
    for b in batches:
        L = max(len(ids[i]) for i in b); x = torch.full((len(b), L), tok.pad_token_id); a = torch.zeros((len(b), L), dtype=torch.long)
        for j, i in enumerate(b):
            x[j, :len(ids[i])] = torch.tensor(ids[i]); a[j, :len(ids[i])] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x.cuda(), attention_mask=a.cuda(), start_positions=torch.tensor(S[b]).cuda(), end_positions=torch.tensor(E[b]).cuda())
        out.loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 200 == 0:
            print(f"step {step}/{total} loss {out.loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == total:
            f, em = val_f1(); log.append(dict(step=step, f1=f, em=em)); print("EVAL", step, f"f1 {f:.4f} em {em:.4f}", flush=True)
            if f > best:
                best = f; model.save_pretrained(args.out); tok.save_pretrained(args.out); json.dump(log[-1], open(f"{args.out}/val_metrics.json", "w"))
        if step >= total:
            break
json.dump(dict(args=vars(args), log=log), open(f"{args.out}/train_log.json", "w"), indent=1); print("done; best val F1", best)
