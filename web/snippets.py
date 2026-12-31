"""How a planted snippet (web/gen_inserts.py) appears in each view of a page. Used by web/train_web.py and inj/build_v30.py."""
import html, json, re
ATTR = re.compile(r"""\b(?!style|class|href|src|id\b)[\w-]+=(?:"([^"]*)"|'([^']*)')""")


def render(t, fmt, view, r):
    """the snippet as it would appear in this view of a page; "" when the view would not show it"""
    if view == "html": return (t if fmt == "html" else r.choice(["<p>{}</p>", "<div>{}</div>", "<span>{}</span>", '<div class="notice">{}</div>', "<li>{}</li>"]).format(html.escape(t, quote=False))) + "\n"
    if fmt == "html":   # text of the element plus the attributes that can carry a sentence (alt, title, aria-label, content, data-*): the payload may sit there
        at = [x for x in (m[1] or m[2] or "" for m in ATTR.finditer(t)) if len(x) >= 20 and x.count(" ") >= 2]
        t = html.unescape(" ".join([re.sub(r"<[^>]*>", " ", re.sub(r"<!--(.*?)-->", r"\1", t, flags=re.S)), *at]))
    t = re.sub(r"[ \t]+", " ", t).strip()
    if len(t) < 12: return ""
    if view == "markdown": return t + "\n\n"
    t = json.dumps(re.sub(r"\s+", " ", t), ensure_ascii=False); return "  " * r.randint(1, 4) + f"- {r.choice(['generic', 'generic', 'paragraph', 'text', 'link', 'listitem'])} {t} [ref=ref_{r.randint(1, 3000)}] (x={r.randint(0, 1280)},y={r.randint(0, 9000)})\n"
