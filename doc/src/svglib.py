"""Tiny SVG helper for the WiFormer v6 figures (same style for every figure)."""
import math

PAL = {
    "in": ("#e8f1fb", "#5b8bc9", "#2c5a96"),      # fill, stroke, title
    "norm": ("#eef2f7", "#7d8ea6", "#3d4f69"),
    "b1": ("#e9f6ea", "#4f9a57", "#2e6b34"),
    "merge": ("#fdf0e0", "#d9822b", "#a75c10"),
    "b2": ("#f1ebfa", "#7b5cc4", "#5b3fa6"),
    "speed": ("#e4f4f7", "#2f8fa6", "#1d6476"),
    "fuse": ("#fff4e5", "#e08a1e", "#9a5a0a"),
    "b3": ("#fbe9ef", "#c2507a", "#8d2f53"),
    "cls": ("#e3f5f4", "#2b8c85", "#1f6b65"),
    "note": ("#fafafa", "#9a9a9a", "#444"),
}


def shade(hex_color, amount):
    """Lighten (amount > 0) or darken (amount < 0) a #rrggbb colour."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    if amount >= 0:
        r, g, b = (int(c + (255 - c) * amount) for c in (r, g, b))
    else:
        r, g, b = (int(c * (1 + amount)) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


class Fig:
    def __init__(self, width, title, subtitle=None):
        self.W = width
        self.o = []
        self.title, self.subtitle = title, subtitle

    # ---------- primitives ----------
    def raw(self, s):
        self.o.append(s)

    def text(self, x, y, s, size=13, anchor="start", weight="normal", fill="#222", italic=False, rotate=None):
        st = ' font-style="italic"' if italic else ""
        rt = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
                      f'font-weight="{weight}" fill="{fill}"{st}{rt}>{s}</text>')

    def rect(self, x, y, w, h, fill, stroke="#555", rx=8, sw=1.2, shadow=False, dash=None):
        f = ' filter="url(#sh)"' if shadow else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                      f'stroke="{stroke}" stroke-width="{sw}"{d}{f}/>')

    def block(self, x, y, w, h, kind, title=None, title_size=15):
        fill, stroke, tcol = PAL[kind]
        self.rect(x, y, w, h, fill, stroke, rx=10, sw=1.4, shadow=True)
        if title:
            self.text(x + 18, y + 25, title, title_size, "start", "bold", tcol)
        return tcol

    def arrow(self, x1, y1, x2, y2, color="#444", sw=1.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                      f'stroke-width="{sw}"{d} marker-end="url(#ah)"/>')

    def curve(self, x1, y1, x2, y2, color="#444", sw=1.6, arrow=True):
        my = (y1 + y2) / 2
        m = ' marker-end="url(#ah)"' if arrow else ""
        self.o.append(f'<path d="M{x1:.1f},{y1:.1f} C{x1:.1f},{my:.1f} {x2:.1f},{my:.1f} {x2:.1f},{y2:.1f}" '
                      f'fill="none" stroke="{color}" stroke-width="{sw}"{m}/>')

    def line(self, x1, y1, x2, y2, color="#999", sw=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>')

    def poly(self, pts, color="#333", sw=1.2, fill="none", dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.o.append(f'<polyline points="{p}" fill="{fill}" stroke="{color}" stroke-width="{sw}"{d}/>')

    def pill(self, cx, cy, w, h, s, kind, size=13):
        fill, stroke, tcol = PAL[kind]
        self.rect(cx - w / 2, cy - h / 2, w, h, fill, stroke, rx=h / 2, sw=1.4, shadow=True)
        self.text(cx, cy + size * 0.36, s, size, "middle", "bold", tcol)

    def tokens(self, cx, y, labels, fill, w=34, h=24, gap=8, special=None, size=11, text_fill="#222"):
        """Row of token boxes centred on cx; '…' is drawn as text. Returns list of centre x."""
        special = special or {}
        n = len(labels)
        x0 = cx - (n * (w + gap) - gap) / 2
        xs = []
        for i, lab in enumerate(labels):
            x = x0 + i * (w + gap)
            xs.append(x + w / 2)
            if lab == "…":
                self.text(x + w / 2, y + h / 2 + 5, "…", 15, "middle")
                continue
            f, tc = special.get(lab, (fill, text_fill))
            self.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="4" fill="{f}" '
                          f'stroke="#555" stroke-width="0.8"/>')
            self.text(x + w / 2, y + h / 2 + size * 0.36, lab, size, "middle",
                      "bold" if lab in special else "normal", tc)
        return xs

    def table(self, x, y, w, rows, colx, rh=26):
        self.rect(x, y, w, rh * len(rows) + 8, "#fafafa", "#999", rx=8, sw=1)
        for i, r in enumerate(rows):
            yy = y + 22 + i * rh
            if i > 0:
                self.line(x + 10, yy - 17, x + w - 10, yy - 17, "#ddd")
            for j, s in enumerate(r):
                self.text(colx[j], yy, s, 12.5 if i else 13, "start", "bold" if i == 0 or j == 0 else "normal")
        return y + rh * len(rows) + 8

    def wave(self, x, y, w, h, seed=0, n=60, freq=0.35, color="#2c5a96", sw=1.2, env=None):
        pts = []
        for j in range(n + 1):
            t = j / n
            v = math.sin(j * freq + seed) * (0.6 + 0.4 * math.cos(j * 0.11 + seed * 1.7))
            v += 0.25 * math.sin(j * freq * 2.7 + seed * 0.5)
            if env is not None:
                v *= env(t)
            pts.append((x + t * w, y + h / 2 - v * h / 2.6))
        self.poly(pts, color, sw)

    def bars(self, x, y, w, h, vals, color, drop_first=False, gap=1.5):
        n = len(vals)
        bw = w / n
        vmax = max(vals)
        for i, v in enumerate(vals):
            bh = h * v / vmax
            c = "#cccccc" if (drop_first and i == 0) else color
            self.o.append(f'<rect x="{x + i * bw + gap / 2:.1f}" y="{y + h - bh:.1f}" width="{bw - gap:.1f}" '
                          f'height="{bh:.1f}" fill="{c}"/>')
        self.line(x, y + h, x + w, y + h, "#666", 1)
        if drop_first:
            bx = x + bw / 2
            self.line(bx - 6, y + h - 10, bx + 6, y + h + 2, "#c0392b", 1.6)
            self.line(bx - 6, y + h + 2, bx + 6, y + h - 10, "#c0392b", 1.6)

    # ---------- paper-style primitives (3D tensor blocks, panels, icons) ----------
    def cuboid(self, x, y, w, h, d, color, label=None, label_size=11, label_dy=16, sw=0.8):
        """Tensor block: front face (x, y, w, h), depth d drawn up-right. Returns the front-face centre."""
        dx, dy = d * 0.6, -d * 0.5
        top, side = shade(color, 0.35), shade(color, -0.25)
        self.o.append(f'<polygon points="{x:.1f},{y:.1f} {x + dx:.1f},{y + dy:.1f} {x + w + dx:.1f},{y + dy:.1f} '
                      f'{x + w:.1f},{y:.1f}" fill="{top}" stroke="#444" stroke-width="{sw}"/>')
        self.o.append(f'<polygon points="{x + w:.1f},{y:.1f} {x + w + dx:.1f},{y + dy:.1f} {x + w + dx:.1f},{y + h + dy:.1f} '
                      f'{x + w:.1f},{y + h:.1f}" fill="{side}" stroke="#444" stroke-width="{sw}"/>')
        self.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}" '
                      f'stroke="#444" stroke-width="{sw}"/>')
        if label:
            for i, s in enumerate(label.split("\n")):
                self.text(x + w / 2 + dx / 2, y + h + label_dy + i * (label_size + 3), s, label_size, "middle", fill="#333")
        return x + w / 2, y + h / 2

    def fat_arrow(self, x1, y, x2, color, h=12, hollow=False):
        """Thick horizontal arrow from x1 to x2 at height y (hollow = outline only)."""
        head = min(14, (x2 - x1) * 0.45)
        pts = [(x1, y - h / 4), (x2 - head, y - h / 4), (x2 - head, y - h / 2), (x2, y),
               (x2 - head, y + h / 2), (x2 - head, y + h / 4), (x1, y + h / 4)]
        p = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
        if hollow:
            self.o.append(f'<polygon points="{p}" fill="#fff" stroke="{color}" stroke-width="2"/>')
        else:
            self.o.append(f'<polygon points="{p}" fill="{color}"/>')

    def panel(self, x, y, w, h, fill, stroke, title=None, title_size=15, dash="7,5"):
        self.rect(x, y, w, h, fill, stroke, rx=12, sw=1.6, dash=dash)
        if title:
            self.text(x + w / 2, y - 10, title, title_size, "middle", "normal", "#333")

    def router(self, cx, cy, s=1.0, color="#444"):
        w, h = 40 * s, 12 * s
        self.rect(cx - w / 2, cy, w, h, "#fff", color, rx=2, sw=1.6)
        for k in (-0.3, 0.0, 0.3):
            self.line(cx + k * w, cy, cx + k * w, cy - 18 * s, color, 1.6)
        self.line(cx - w / 2 + 5, cy + h / 2, cx + w / 2 - 5, cy + h / 2, color, 1.2)

    def person(self, cx, cy, s=1.0, color="#333"):
        self.o.append(f'<circle cx="{cx:.1f}" cy="{cy - 26 * s:.1f}" r="{6 * s:.1f}" fill="none" stroke="{color}" stroke-width="2"/>')
        self.poly([(cx, cy - 20 * s), (cx - 2 * s, cy)], color, 2.4)
        self.poly([(cx - 12 * s, cy - 10 * s), (cx - 1 * s, cy - 15 * s), (cx + 11 * s, cy - 6 * s)], color, 2.2)
        self.poly([(cx - 2 * s, cy), (cx - 10 * s, cy + 16 * s)], color, 2.4)
        self.poly([(cx - 2 * s, cy), (cx + 9 * s, cy + 9 * s), (cx + 9 * s, cy + 18 * s)], color, 2.4)
        for r in (14, 20, 26):
            self.o.append(f'<path d="M{cx - 18 * s - r * 0.3:.1f},{cy - 22 * s:.1f} '
                          f'q{-r * 0.45 * s:.1f},{12 * s:.1f} 0,{24 * s:.1f}" fill="none" stroke="{color}" stroke-width="1.6"/>')

    # ---------- output ----------
    def save(self, path, height):
        head = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.W}" height="{height}" '
            f'viewBox="0 0 {self.W} {height}" font-family="Arial, Helvetica, sans-serif">',
            '<defs>'
            '<marker id="ah" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto">'
            '<path d="M0,0 L10,4 L0,8 z" fill="#444"/></marker>'
            '<filter id="sh" x="-5%" y="-5%" width="110%" height="120%">'
            '<feDropShadow dx="0" dy="1.5" stdDeviation="1.6" flood-color="#000" flood-opacity="0.16"/></filter>'
            '</defs>',
            f'<rect width="{self.W}" height="{height}" fill="#ffffff"/>',
        ]
        if self.title:
            head.append(f'<text x="{self.W / 2}" y="36" font-size="21" text-anchor="middle" font-weight="bold" '
                        f'fill="#222">{self.title}</text>')
        if self.subtitle:
            head.append(f'<text x="{self.W / 2}" y="60" font-size="13" text-anchor="middle" fill="#555">{self.subtitle}</text>')
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(head + self.o + ["</svg>"]))
