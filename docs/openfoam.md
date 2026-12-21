# Import a completed flow-channel case

The optional reader converts one existing `CfStvalues.txt` summary into a JSON
record. It uses only Python's standard library. The offline demo runs independently
and never adds this record to a training set.

## Confirm the run before importing

Check the solver log and the job record for the same geometry and run. Verify
that the solver reached its intended stopping condition, the job finished without
a timeout or failure, and postprocessing completed for that run. A failed job
can leave a plausible summary behind. If the run status is unknown, skip it.

From the project root, pass the local file and your confirmation explicitly.

```console
python -m pal_fluid.openfoam CfStvalues.txt --confirm-completed
```

The command prints one JSON object. A missing confirmation, unreadable file or
invalid summary produces a diagnostic on standard error and a nonzero exit
status. The confirmation records the caller's decision. The reader cannot
establish convergence, solver accuracy or the provenance of a file.

## Synthetic example

These illustrative numbers exercise the text format. They are not simulation
results.

```text
(Cf_NS, Cf_ibm) = (0.0800, 0.0810)
(Nu_NS, Nu_ibm) = (2.9200, 2.9350)
(St_NS, St_ibm) = (0.0200, 0.0201)
 RA_NS = 0.5004
Sample size: 100 is used for averaging the Cf and St values
 ------------- Deviation from FC -------------
(Re, Ub_eff, H_eff) = (200.00, 0.003124, 1.000000)
Cf value: -33.33 %
St value: 2.67 %
```

The reader takes the first value in each of the two label pairs. Here
`cf_ns = 0.08` and `st_ns = 0.02`, so `ra = 2 * st_ns / cf_ns = 0.5`.
The postprocessor computes its own score before rounding the labels for
display. The reader preserves that value separately as `reported_ra_ns = 0.5004`.

## Format and checks

- Both nine-line layouts emitted by the project's `readLog.py` are supported.
  The second layout starts with `(Re, Ub_eff, Tb_eff, H_eff)` and ends with
  two percentage deviations per label. See [the fixtures](../tests/test_openfoam.py).
- The reader validates the complete record, including the final deviation lines.
  It rejects partial summaries, duplicate blocks, additional diagnostics and
  non-finite numbers. Use the original summary before any optional plots or
  surface diagnostics append extra lines.
- The label ranges follow the project's training-data filter in `model.py` —
  `0 < Cf_NS <= 3` and `0 < St_NS <= 0.5`. These are project-specific filters.
  The NS selection follows `runOF.py` and the score follows `oracle.py`.
- The Python API is `pal_fluid.openfoam.parse_summary(text, completed=True)`.
  It returns a frozen `CaseResult` or raises `ValueError`. No case setup,
  solver, postprocessing script or cleanup command is executed.
