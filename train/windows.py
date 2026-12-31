"""Overlapping token windows that cover the whole text with every tokenizers version.

tokenizers 0.23.1 and 0.23.2 return at most one short overflow window from return_overflowing_tokens=True
(https://github.com/huggingface/tokenizers/issues/2091), so everything after the first window is lost without a warning.
We tokenize without truncation and cut the windows ourselves, in the same places as tokenizers 0.22.
"""


def windows(tok, text, size=2048, overlap=512, max_windows=None):
    """-> list of (input_ids, offsets); special tokens are repeated in each window and have offset (0, 0)."""
    e = tok(text, truncation=False, return_offsets_mapping=True, return_special_tokens_mask=True, verbose=False)
    ids, offs, sp = list(e["input_ids"]), [tuple(o) for o in e["offset_mapping"]], list(e["special_tokens_mask"])
    n = len(ids); a = 0
    while a < n and sp[a]: a += 1
    b = n
    while b > a and sp[b - 1]: b -= 1
    pre, post, body, boff = ids[:a], ids[b:], ids[a:b], offs[a:b]
    room = size - len(pre) - len(post); step = room - overlap
    assert step > 0, "overlap must be smaller than the window"
    out = []; i = 0
    while True:
        out.append((pre + body[i : i + room] + post, [(0, 0)] * len(pre) + boff[i : i + room] + [(0, 0)] * len(post)))
        if i + room >= len(body) or (max_windows and len(out) >= max_windows): return out
        i += step
