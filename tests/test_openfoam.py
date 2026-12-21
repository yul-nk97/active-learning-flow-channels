"""Synthetic format examples only. No CFD software or case directories needed."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pal_fluid.openfoam import main, parse_summary


SUMMARY = """\
(Cf_NS, Cf_ibm) = (0.0800, 0.0810)
(Nu_NS, Nu_ibm) = (2.9200, 2.9350)
(St_NS, St_ibm) = (0.0200, 0.0201)
 RA_NS = 0.5004
Sample size: 100 is used for averaging the Cf and St values
 ------------- Deviation from FC -------------
(Re, Ub_eff, H_eff) = (200.00, 0.003124, 1.000000)
Cf value: -33.33 %
St value: 2.67 %
"""

WITH_TEMPERATURE = """\
(Re, Ub_eff, Tb_eff, H_eff) = (2e2, 0.003124, 273.0, 1.000000)
(Cf_NS, Cf_ibm) = (8E-2, 0.0810)
(Nu_NS, Nu_ibm) = (2.9200, 2.9350)
(St_NS, St_ibm) = (0.0200, 0.0201)
 RA_NS = 0.5004
Sample size: 100 is used for averaging the Cf and St values
 ------------- Deviation from FC -------------
Cf values: -33.33% and -35.00%
St values: 2.67% and 2.18%
"""


class SummaryTests(unittest.TestCase):
    def test_selects_ns_and_recalculates_score(self):
        case = parse_summary(SUMMARY, completed=True)
        self.assertEqual((case.cf_ns, case.st_ns), (0.08, 0.02))
        self.assertEqual(case.ra, 0.5)
        self.assertEqual(case.reported_ra_ns, 0.5004)
        self.assertEqual((case.re, case.ub_eff, case.h_eff), (200, 0.003124, 1))
        self.assertIsNone(case.tb_eff)
        self.assertEqual(case.sample_size, 100)

    def test_temperature_layout(self):
        case = parse_summary(WITH_TEMPERATURE.replace("\n", "\r\n"), completed=True)
        self.assertEqual(case.tb_eff, 273)
        self.assertEqual(case.ra, 0.5)

    def test_requires_explicit_completion(self):
        with self.assertRaisesRegex(ValueError, "Confirm"):
            parse_summary(SUMMARY)
        for state in (False, 1, "false", "timed out"):
            with self.subTest(state=state), self.assertRaises(ValueError):
                parse_summary(SUMMARY, completed=state)

    def test_rejects_truncation_duplicates_and_corrupt_rows(self):
        for text in (
            SUMMARY.rsplit("%", 1)[0],
            SUMMARY.split("Sample size")[0],
            SUMMARY + SUMMARY,
            SUMMARY.replace("St_NS", "Cf_NS"),
            SUMMARY.replace("0.0810", "nan"),
            SUMMARY.replace("200.00", "1e500"),
            SUMMARY.replace("0.5004", "timeout"),
            SUMMARY.replace("size: 100", "size: 0"),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_summary(text, completed=True)

    def test_label_filter(self):
        upper = SUMMARY.replace("0.0800", "3").replace("0.0200", "0.5")
        self.assertAlmostEqual(parse_summary(upper, completed=True).ra, 1 / 3)
        for old, new in (
            ("0.0800", "0"), ("0.0800", "3.0001"), ("0.0800", "NaN"),
            ("0.0200", "-0.1"), ("0.0200", "0.5001"), ("0.0200", "inf"),
        ):
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                parse_summary(SUMMARY.replace(old, new), completed=True)

    def test_cli_requires_confirmation_before_reading(self):
        with patch.object(Path, "read_text") as read, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as failure:
                main(["CfStvalues.txt"])
            self.assertEqual(failure.exception.code, 2)
            read.assert_not_called()

    def test_cli_emits_one_json_object(self):
        output = io.StringIO()
        with patch.object(Path, "read_text", return_value=SUMMARY), redirect_stdout(output):
            main(["CfStvalues.txt", "--confirm-completed"])
        self.assertEqual(json.loads(output.getvalue())["ra"], 0.5)

    def test_cli_errors_never_emit_a_record(self):
        output = io.StringIO()
        with patch.object(Path, "read_text", return_value="partial"), redirect_stdout(output):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["CfStvalues.txt", "--confirm-completed"])
        self.assertEqual(output.getvalue(), "")
