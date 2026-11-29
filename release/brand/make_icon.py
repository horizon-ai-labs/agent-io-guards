"""Horizon-Labs account icon: a sun rising on a horizon line inside three guard rings (the name + the guard models).
python release/brand/make_icon.py -> release/brand/horizon-labs-icon.png (1024 px) and -256.png"""
from PIL import Image, ImageDraw
S = 2048; img = Image.new("RGB", (S, S), (11, 31, 58)); d = ImageDraw.Draw(img)
H = int(S * 0.60)
for y in range(H):   # sky: dark navy -> horizon blue
    t = y / H; d.line([(0, y), (S, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip((9, 24, 48), (24, 70, 120))))
for y in range(H, S):   # water
    t = (y - H) / (S - H); d.line([(0, y), (S, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip((14, 42, 76), (8, 22, 42))))
cx, R = S // 2, int(S * 0.20)
for k, w in ((1.55, 34), (1.95, 28), (2.35, 22)):   # guard rings
    r = int(R * k); d.arc([cx - r, H - r, cx + r, H + r], start=200, end=340, fill=(60, 200, 200), width=w)
d.pieslice([cx - R, H - R, cx + R, H + R], start=180, end=360, fill=(245, 184, 61))   # rising sun
d.rectangle([int(S * 0.10), H - 10, int(S * 0.90), H + 10], fill=(236, 244, 250))     # horizon line
for i, (w, a) in enumerate(((0.30, 150), (0.20, 110), (0.12, 80))):                 # reflection
    y = H + 70 + i * 70; half = int(S * w / 2)
    col = tuple(int(c * a / 255 + bg * (1 - a / 255)) for c, bg in zip((245, 184, 61), (12, 34, 62)))
    d.rounded_rectangle([cx - half, y, cx + half, y + 26], radius=13, fill=col)
mask = Image.new("L", (S, S), 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.18), fill=255)
out = Image.new("RGBA", (S, S), (0, 0, 0, 0)); out.paste(img, (0, 0), mask)
out.resize((1024, 1024), Image.LANCZOS).save("release/brand/horizon-labs-icon.png")
out.resize((256, 256), Image.LANCZOS).save("release/brand/horizon-labs-icon-256.png")
