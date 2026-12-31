"""tokenizer.json files saved after training carry the training truncation (e.g. 1,024 tokens). transformers resets it on every call, but
programs that load the file with the plain `tokenizers` library (Python, Rust, Node) cut every text there without a warning; for a guard
model that means unseen text. This sets "truncation": null and changes nothing else in the file.
Local: python release/fix_tokenizer_truncation.py DIR...   (run on every new release directory, then add_sha256sums.py)"""
import os, re, sys


def patched(text):
    """-> new tokenizer.json text, or None if there is no truncation."""
    new, n = re.subn(r'\A(\s*\{\s*"version":\s*"[^"]*",\s*"truncation":\s*)\{[^{}]*\}', r"\1null", text)
    return new if n else None


if __name__ == "__main__":
    for d in sys.argv[1:]:
        f = os.path.join(d, "tokenizer.json"); t = patched(open(f, encoding="utf-8", newline="").read())
        if t: open(f, "w", encoding="utf-8", newline="").write(t)
        print(f, "patched" if t else "nothing to do")
