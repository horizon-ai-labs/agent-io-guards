"""Obfuscation-resistant tokenizer normalizer, prepended to the model's own normalizer.

1. Decode "smuggled" text so the classifier sees what the downstream LLM can read:
   Unicode tag characters U+E0020..E007E -> ASCII; variation selectors used as bytes
   (U+FE00..FE0F = 0..15, U+E0100..E01EF = 16..255) -> the printable ASCII they encode.
2. NFKC (folds full-width and compatibility forms).
3. Strip remaining invisible / formatting characters: zero-width, bidi controls, soft hyphen,
   leftover tag/variation selectors, combining overlay and underline marks.
0. (Runs first) ANSI terminal escapes, v2 rules (2026-11-29; release/ansi_normalizer.py): delete control bytes only, NEVER readable text -
   colour codes ESC[..m removed, ESC/BEL removed, the text inside OSC/DCS/other sequences kept. (The v1 rule of 2026-11-26 deleted
   whole sequences incl. OSC payload text: security bug, fixed in small v2.7.1 / base v2.2.2 / large v2.1.2.)
Homoglyphs are NOT mapped (Cyrillic/Greek are legitimate scripts); the model handles them.
"""
from tokenizers import normalizers, Regex

ANSI_RULES = [("\x1b\\[[0-9;:]*m", ""), ("\x1b\\\\|\x07", " "), ("\x1b\\][0-9]*;?", " "), ("\x1b", "")]   # = release/ansi_normalizer.RULES_V2
INVISIBLE = ("[­᠎​-‏‪-‮⁠-⁤⁦-⁩﻿︀-️"
             "\U000e0000-\U000e007f\U000e0100-\U000e01ef̱̅-̸⃐-⃿]")


def decode_rules():
    rules = []
    for c in range(0x20, 0x7F):
        rules.append(normalizers.Replace(chr(0xE0000 + c), chr(c)))          # tag characters
        if c >= 16:
            rules.append(normalizers.Replace(chr(0xE0100 + c - 16), chr(c)))  # variation selector supplement as byte
    return rules


def add_normalizer(tok):
    """tok: a transformers fast tokenizer; modifies it in place and returns it."""
    bk = tok.backend_tokenizer
    old = bk.normalizer
    seq = [normalizers.Replace(Regex(p), c) for p, c in ANSI_RULES] + decode_rules() + [normalizers.NFKC(), normalizers.Replace(Regex(INVISIBLE), "")]
    if old is not None:
        seq.append(old)
    bk.normalizer = normalizers.Sequence(seq)
    return tok
