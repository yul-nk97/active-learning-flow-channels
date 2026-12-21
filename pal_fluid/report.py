"""Write a self-contained HTML explorer, a flat decision log and raw data."""

import csv
from importlib.resources import files
import json
from pathlib import Path


def write_report(run: dict, output: Path) -> None:
    """Create a new run directory. Refuse to replace an existing run."""
    payload = json.dumps(run, allow_nan=False, separators=(",", ":"))
    template = files("pal_fluid").joinpath("viewer.html").read_text(encoding="utf-8")
    if template.count("__PAL_DATA__") != 1:
        raise ValueError("Missing or repeated data placeholder in the viewer")
    html = template.replace("__PAL_DATA__", payload.replace("<", r"\u003c"))
    output.mkdir(parents=True, exist_ok=False)
    (output / "index.html").write_text(html, encoding="utf-8")
    (output / "run.json").write_text(payload + "\n", encoding="utf-8")
    with (output / "decisions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow([
            "round", "model_version", "candidate", "reason", "disagreement",
            "threshold", "predicted_ra", "predicted_cf", "predicted_st",
            "synthetic_cf", "synthetic_st",
        ])
        for batch in run["rounds"]:
            for c in batch["candidates"]:
                writer.writerow([
                    batch["round"], batch["model_version"], c["id"], c["reason"],
                    c["score"], batch["thresholds"][c["generator"] - 1],
                    c["ra"], *c["mean"], *(c["label"] or ("", "")),
                ])
