"""Zero-shot classification in one forward pass. Needs only torch and transformers.

    from zero_shot import ZeroShot
    clf = ZeroShot("MODEL_ID")
    clf("My card was charged twice.", ["billing", "delivery", "login problem"])
"""
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

LABEL, TEXT = "<unused0>", "<unused1>"


class ZeroShot:
    def __init__(self, model, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForTokenClassification.from_pretrained(model).to(self.device).eval()
        self.marker = self.tok.convert_tokens_to_ids(LABEL)

    @torch.inference_mode()
    def __call__(self, texts, labels, question="", multi_label=False, batch_size=32, max_length=1024):
        """-> one list of (label, score) per text, best first. One text in, one list out.
        multi_label=False: the scores sum to 1. multi_label=True: an independent probability for each label.
        Texts beyond max_length tokens (question and labels included, at most 8192) lose their end."""
        one = isinstance(texts, str)
        texts = [texts] if one else list(texts)
        clean = lambda s: s.replace(LABEL, " ").replace(TEXT, " ")
        head = clean(question) + "".join(LABEL + clean(l) for l in labels) + TEXT
        out = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for k in range(0, len(order), batch_size):
            ids = order[k : k + batch_size]
            e = self.tok([head + clean(texts[i]) for i in ids], truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(self.device)
            logits = self.model(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).logits.squeeze(-1).float()
            at = e["input_ids"] == self.marker
            if (at.sum(1) != len(labels)).any():
                raise ValueError(f"the labels do not fit into {max_length} tokens")
            s = logits[at].view(len(ids), len(labels))
            s = s.sigmoid() if multi_label else s.softmax(-1)
            for i, row in zip(ids, s.tolist()):
                out[i] = sorted(zip(labels, row), key=lambda x: -x[1])
        return out[0] if one else out
