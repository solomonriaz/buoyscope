"""Generate the README's benchmark and station-selection frequency map."""

import json
from collections import Counter
from pathlib import Path

MINT = "#72efd0"
GRAY = "#adc2d1"
FROST = "#f5fafc"
RULE = "#314653"
IVORY = "#ffbf7e"


def figure():
    report = json.loads(Path("results/benchmark.json").read_text())
    seeds = json.loads(Path("results/seeds.json").read_text())
    coast = Path("docs/land.txt").read_text().strip()
    sites = Counter(tuple(pt) for run in seeds for pt in run["sites"])
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 412" role="img" aria-labelledby="title desc">',
        '<title id="title">Sensor layout performance and reproducibility</title>',
        '<desc id="desc">The optimized layout beats random placement at every tested budget. Five independently trained models select different sets of 16 stations. Coastlines from Natural Earth.</desc>',
        '<rect width="1160" height="412" fill="#0d1d2a" rx="18"/>',
        '<path d="M563 30V382" stroke="#314653"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, label, size=16, color=GRAY, anchor="start", weight=400):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{label}</text>'
        )

    def dot(x, y, r, color):
        out.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="#0a1c2b" stroke-width="1.5"/>'
        )

    def line(x1, y1, x2, y2, c=RULE, width=1):
        out.append(
            f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{c}" stroke-width="{width}"/>'
        )

    text(30, 46, "How much does placement help?", 24, FROST, weight=700)
    text(30, 75, "RMSE in °C over 417 weeks. Lower is better.", 17)
    text(594, 46, "Would a second model pick the same sites?", 23, FROST, weight=700)
    text(594, 75, f"Five runs chose {len(sites)} distinct locations for 16 buoys.", 17)

    def px(n):
        return 85 + (n - 4) / 44 * 438

    def py(value):
        return 321 - (value - 0.35) / 0.38 * 206

    for score in (0.4, 0.5, 0.6, 0.7):
        y = py(score)
        text(65, y + 6, f"{score:.1f}", 15, GRAY, "end")
        line(79, y, 525, y)
    budgets = report["budgets"]
    for n in budgets:
        text(px(int(n)), 344, n, 16, GRAY, "middle")
    text(30, 345, "Buoys", 14)
    for name, label, color, lx in [
        ("random", "Random", "#90aed8", 381),
        ("even", "Even", IVORY, 236),
        ("integrated", "Optimized", MINT, 39),
    ]:
        points = [(px(int(n)), py(s["layout_rmse"][name])) for n, s in budgets.items()]
        for a, b in zip(points, points[1:], strict=False):
            line(*a, *b, color, 3)
        for x, y in points:
            dot(x, y, 5, color)
        line(lx, 378, lx + 24, 378, color, 3)
        dot(lx + 12, 378, 4.5, color)
        text(lx + 34, 384, label, 17, FROST)
    out.append(
        '<defs><clipPath id="frame"><rect x="594" y="113" width="533" height="219.5" rx="10"/></clipPath></defs><g clip-path="url(#frame)">'
    )
    out.append('<rect x="594" y="113" width="533" height="220" fill="#203a4a"/>')
    for i in range(5):
        line(594 + 106.6 * (i + 1), 113, 594 + 106.6 * (i + 1), 333, "#385260")
    for i in range(1, 4):
        line(594, 113 + 54.875 * i, 1127, 113 + 54.875 * i, "#385260")
    out.append(
        f'<path d="{coast}" transform="translate(594 113) scale({533 / 1700})" fill="#071521" stroke="#5a7484" stroke-width="2.5" fill-rule="evenodd"/>'
    )
    for (x, y), freq in sorted(sites.items(), key=lambda pair: pair[1]):
        color = [None, "#aec4d1", "#76c6e5", IVORY, MINT, FROST][freq]
        dot(594 + (x - 115) * 533 / 170, 113 + (35 - y) * 533 / 170, 2.5 + freq, color)
    out.append("</g>")
    for n, c, x in [
        (1, "#aec4d1", 608),
        (2, "#76c6e5", 733),
        (3, IVORY, 856),
        (4, MINT, 986),
    ]:
        dot(x, 378, 2.5 + n, c)
        text(x + 14, 384, f"{n} run" + ("s" if n > 1 else ""), 16, FROST)
    return "\n".join(out + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    Path("results/placement.svg").write_text(figure())
