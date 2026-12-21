"""Read a completed flow-channel case from its CfStvalues.txt summary.

The two layouts follow readLog.py. The NS columns and score follow runOF.py
and oracle.py. This adapter only reads text and never starts a solver.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence


@dataclass(frozen=True)
class CaseResult:
    """NS labels, their derived score, and the original reporting context."""

    cf_ns: float
    st_ns: float
    ra: float
    reported_ra_ns: float
    re: float
    ub_eff: float
    h_eff: float
    tb_eff: Optional[float]
    sample_size: int


_NUMBER = r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"


def _values(line: str, pattern: str, field: str) -> tuple[float, ...]:
    match = re.fullmatch(pattern, line)
    if not match:
        raise ValueError(f"Missing or malformed {field} in the case summary")
    values = tuple(float(token) for token in match.groups())
    if not all(map(math.isfinite, values)):
        raise ValueError(f"Non-finite value in {field}")
    return values


def _row(line: str, *names: str) -> tuple[float, ...]:
    keys = r"\s*,\s*".join(names)
    numbers = r"\s*,\s*".join([_NUMBER] * len(names))
    pattern = rf"\(\s*{keys}\s*\)\s*=\s*\(\s*{numbers}\s*\)"
    return _values(line, pattern, names[0])


def parse_summary(text: str, *, completed: bool = False) -> CaseResult:
    """Parse one summary after the caller has verified the run separately.

    Raise ValueError on an unconfirmed run, incomplete record, or invalid
    labels. A postprocessor can write plausible values after a timeout.
    """
    if completed is not True:
        raise ValueError("Confirm successful solver and postprocessing completion first")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 9:
        raise ValueError("Expected one complete nine-line CfStvalues.txt summary")

    # readLog writes the operating conditions in one of two positions.
    with_temperature = bool(re.match(r"\(\s*Re\b", lines[0]))
    if with_temperature:
        reynolds, ub, tb, height = _row(lines.pop(0), "Re", "Ub_eff", "Tb_eff", "H_eff")
    else:
        reynolds, ub, height = _row(lines.pop(6), "Re", "Ub_eff", "H_eff")
        tb = None

    cf, _ = _row(lines[0], "Cf_NS", "Cf_ibm")
    _row(lines[1], "Nu_NS", "Nu_ibm")
    st, _ = _row(lines[2], "St_NS", "St_ibm")
    (reported,) = _values(lines[3], rf"RA_NS\s*=\s*{_NUMBER}", "RA_NS")
    sample = re.fullmatch(
        r"Sample size:\s*([1-9][0-9]*) is used for averaging the Cf and St values",
        lines[4],
    )
    if not sample or not re.fullmatch(r"-+ Deviation from FC -+", lines[5]):
        raise ValueError("Incomplete averaging or deviation section")

    # Check the tail too. A partial write may already contain both NS labels.
    if with_temperature:
        suffix = rf"values:\s*{_NUMBER}\s*% and {_NUMBER}\s*%"
    else:
        suffix = rf"value:\s*{_NUMBER}\s*%"
    for name, line in zip(("Cf", "St"), lines[6:]):
        _values(line, f"{name} {suffix}", f"{name} deviation")

    # The research training-set filter in model.py uses these inclusive maxima.
    if not (0 < cf <= 3.0 and 0 < st <= 0.5):
        raise ValueError("Expected 0 < Cf_NS <= 3 and 0 < St_NS <= 0.5")
    score = 2 * st / cf
    if not math.isfinite(score):
        raise ValueError("Non-finite score from NS labels")
    return CaseResult(
        cf_ns=cf,
        st_ns=st,
        ra=score,
        reported_ra_ns=reported,
        re=reynolds,
        ub_eff=ub,
        h_eff=height,
        tb_eff=tb,
        sample_size=int(sample.group(1)),
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Write one JSON record to stdout or exit with a diagnostic on stderr."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("summary", type=Path, help="Local CfStvalues.txt file")
    parser.add_argument(
        "--confirm-completed",
        action="store_true",
        required=True,
        help="I verified successful solver and postprocessing completion for this file",
    )
    args = parser.parse_args(argv)
    try:
        text = args.summary.read_text(encoding="utf-8")
        result = parse_summary(text, completed=args.confirm_completed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(result), allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
