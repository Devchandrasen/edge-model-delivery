"""Rebuild the two README illustrations with the Python standard library."""

import csv
import html
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
assets = ROOT / "assets"
assets.mkdir(exist_ok=True)


def label(x, y, s, size, ink, weight=500, extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{ink}" {extra}>{html.escape(str(s))}</text>'


def bar(x, y, w, h, color, corner=5):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{corner}" fill="{color}"/>'
    )


def canvas(h):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {h}" width="1200" height="{h}" font-family="Arial, Helvetica, sans-serif">'


def line(x, y, u, v, col, w=1, dash=""):
    return f'<path d="M{x} {y} L{u} {v}" fill="none" stroke="{col}" stroke-width="{w}" {dash}/>'


white = "#ffffff"
pale = "#c2dbf3"
blue = "#7eafff"
mint = "#63e5bc"
ink = "#10243b"
s = (
    canvas(362)
    + """<defs>
<linearGradient id="sky" x1="0%" y1="0%" x2="100%" y2="35%"><stop stop-color="#0b1a32"/><stop offset="1" stop-color="#133955"/></linearGradient>
<pattern id="dots" width="20" height="20" patternUnits="userSpaceOnUse"><circle cx="3" cy="3" r="1.3" fill="#52859e" opacity=".23"/></pattern></defs>"""
)
s += bar(0, 0, 1200, 362, "url(#sky)", 21) + bar(571, 0, 629, 362, "url(#dots)", 21)
for i, hh in enumerate([12, 20, 29]):
    s += bar(49 + 11 * i, 66 - hh, 7, hh, mint, 2)
s += label(102, 65, "SYSTEMS  /  RESEARCH CODE", 16, mint, 700, 'letter-spacing="3"')
s += label(45, 148, "Edge Model", 65, white, 700, 'letter-spacing="-2"') + label(
    45, 215, "Delivery", 65, white, 700, 'letter-spacing="-2"'
)
s += label(49, 272, "One stored file. A changing link.", 25, pale) + label(
    49, 307, "Which requests can finish on time?", 25, pale
)
s += bar(571, 37, 588, 289, "#0d243c", 15)
s += label(601, 79, "PLAN 110", 18, pale, 700, 'letter-spacing="2"')


def x_coord(t):
    return 604 + t * 0.96


s += label(x_coord(400), 79, "Deadline 400", 17, "#ffca94", 700, 'text-anchor="middle"')
for i, t in enumerate([0, 100, 200, 300, 400, 500]):
    s += line(x_coord(t), 97, x_coord(t), 269, "#25435b") + label(
        x_coord(t), 299, t, 15, pale, 500, 'text-anchor="middle"'
    )
for i, (name, done, col) in enumerate(
    [("No cache", 466, blue), ("7 bytes cached", 396, mint)]
):
    y = 134 + i * 84
    s += label(604, y, name, 20, white, 600)
    s += bar(x_coord(0), y + 13, x_coord(done) - x_coord(0), 23, col, 5)
    s += label(x_coord(done) + 13, y + 32, done, 21, col, 700)
s += line(x_coord(400), 88, x_coord(400), 270, "#ffc58d", 2, 'stroke-dasharray="6 6"')
(assets / "cover.svg").write_text(s + "</svg>\n", encoding="utf8")
s = canvas(394) + bar(1, 1, 1198, 392, "#eff5f9", 18)
navy = "#162f49"
muted = "#47627e"
green = "#007760"
cobalt = "#245bc1"
s += label(40, 53, "Time to first prediction", 32, navy, 700)
s += label(
    40,
    89,
    "Samsung Galaxy S24 Ultra   /   100 Mbit/s local pacing   /   10 rounds per policy",
    20,
    muted,
)
for i, (lbl, c) in enumerate([("No cache", cobalt), ("1 MiB cached", green)]):
    x = 823 + i * 146
    s += bar(x, 37, 15, 15, c, 3) + label(x + 24, 51, lbl, 18, navy)
for tick in range(0, 351, 50):
    x = 211 + tick * 2.4
    s += line(x, 121, x, 337, "#cedce7") + label(
        x, 368, tick, 18, muted, 500, 'text-anchor="middle"'
    )
s += label(1127, 368, "ms", 18, muted)
for i, n in enumerate(["10", "100"]):
    with (ROOT / f"study/mobile/raw/mobile{n}.csv").open() as f:
        obs = list(csv.DictReader(f))
    y = 137 + i * 112
    s += label(40, y + 48, "CIFAR-" + n, 23, navy, 700)
    for j, (pol, c) in enumerate([("Bytes", cobalt), ("Prefix1MiB", green)]):
        vals = [
            float(x["total_ms"])
            for x in obs
            if x["policy"] == pol and x["rate"] == "100"
        ]
        assert len(vals) == 10
        med = median(vals)
        s += bar(211, y + j * 42, med * 2.4, 31, c, 4) + label(
            round(227 + med * 2.4), y + 23 + j * 42, f"{med:.2f}", 21, navy, 700
        )
(assets / "phone.svg").write_text(s + "</svg>\n", encoding="utf8")
