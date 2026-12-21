"""Generate the README illustration from the second round of the example."""

import argparse
from base64 import b64decode
from html import escape
import json
from pathlib import Path

import numpy as np


INK = "#102942"
TEAL = "#006c68"
ORANGE = "#ad4813"
GRAY = "#4d647a"


def shape_path(code, shape):
    """Make compact horizontal runs of solid pixels without smoothing the mask."""
    mask = np.unpackbits(np.frombuffer(b64decode(code), dtype=np.uint8))
    mask = mask[:np.prod(shape)].reshape(shape)
    path = []
    for y, row in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.r_[0, row, 0]))
        for x, end in edges.reshape(-1, 2):
            path.append(f"M{x} {y}h{end-x}v1H{x}z")
    return "".join(path)


def figure(run):
    labels = {"uncertain": ("Disagreement", TEAL), "high_ra": ("High RA", ORANGE),
              "screened": ("Screened out", GRAY)}
    batch = next(b for b in run["rounds"] if {c["reason"] for c in b["candidates"]} == set(labels))
    rows = batch["candidates"]
    selected = sum(c["label"] is not None for c in rows)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1152" height="404" viewBox="0 0 1152 404">',
        '<title>Three example channel geometries and their selection decisions</title>',
        '<rect width="1152" height="404" fill="#f3f7fa"/>',
        '<g font-family="Liberation Sans, Arial, sans-serif">',
    ]

    def text(x, y, msg, size, color=INK, bold=False, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{color}">{escape(msg)}</text>')

    text(32, 38, "FLOW CHANNEL DESIGN     /     SYNTHETIC EXAMPLE", 15, TEAL, True)
    text(1120, 38, f'Round {batch["round"]} of {len(run["rounds"])}', 16, GRAY, True, "end")
    text(32, 82, f"{selected} of {len(rows)} channels selected for evaluation", 33, INK, True)
    text(32, 112, "Each panel shows one candidate. Dark cells are solid walls. Light cells are fluid.", 18, GRAY)
    for i, (reason, (title, color)) in enumerate(labels.items()):
        group = [c for c in rows if c["reason"] == reason]
        if reason == "uncertain":
            c = max(group, key=lambda a: a["score"])
        elif reason == "high_ra":
            c = max(group, key=lambda a: a["ra"])
        else:
            c = min(group, key=lambda a: a["score"])
        x = 32 + 372 * i
        text(x, 158, title, 22, color, True)
        text(x + 344, 158, c["id"].upper(), 15, GRAY, False, "end")
        path = shape_path(c["mask"], run["shape"])
        svg.append(f'<g transform="translate({x} 176) scale(2.6875)" shape-rendering="crispEdges">'
                   f'<rect width="128" height="32" fill="#a5e1da"/><path d="{path}" fill="{INK}"/></g>')
        text(x, 297, "Disagreement", 17, GRAY)
        text(x + 344, 297, f'{c["score"]:.3%}', 18, INK, True, "end")
        text(x, 326, "Predicted RA", 17, GRAY)
        text(x + 344, 326, f'{c["ra"]:.4f}', 18, INK, True, "end")
        svg.append(f'<path d="M{x} 345h344" stroke="#bfd0dc"/>')
        text(x, 377, "Request label" if c["label"] else "Use prediction", 18, color, True)
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="run.json for the default example")
    args = parser.parse_args()
    print(figure(json.loads(args.data.read_text(encoding="utf-8"))))
