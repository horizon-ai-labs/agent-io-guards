"""Input format and scoring for the single-pass classifier: one forward pass reads the question, all labels and the text.

    question <unused0> label 1 <unused0> label 2 ... <unused1> text

The model is a stock ModernBertForTokenClassification with one output. The logit at the marker in front of a label is that label's score:
softmax over the labels for one choice, sigmoid for independent yes/no answers."""
import torch

LABEL, TEXT = "<unused0>", "<unused1>"


def build(text, labels, question=""):
    return question + "".join(LABEL + l for l in labels) + TEXT + text


def label_logits(model, tok, texts, label_lists, max_len=1024, pad_to=None):
    """-> list of 1-D tensors, one logit per label. Long texts lose their end, never a label."""
    e = tok(texts, truncation=True, max_length=max_len, padding=True, pad_to_multiple_of=pad_to, return_tensors="pt").to(model.device)
    with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
        s = model(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).logits.float().squeeze(-1)
    m = e["input_ids"] == tok.convert_tokens_to_ids(LABEL); out = []
    for i, L in enumerate(label_lists):
        p = m[i].nonzero().squeeze(-1)[: len(L)]   # a marker inside the text itself comes later and is not used
        if len(p) < len(L): raise ValueError(f"{len(L)} labels do not fit into {max_len} tokens")
        out.append(s[i, p])
    return out
