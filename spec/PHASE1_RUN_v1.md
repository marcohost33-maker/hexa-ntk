# PHASE1_RUN_v1 — the program that runs Phase 1

**Version:** 1.4 (2026-12-31: coverage per test set in the report, section 7d; 1.3 of 2026-12-30: approval read strictly and asked at the source of the T1 data, latency names its inputs; 1.2: restarts, status, verification, second bound, free disk; 1.1: loss on the shifted sets, latency drift, deviations, power, storable decisions; 1.0 of the same day)
**Status:** PROPOSED. Execution code only. It changes no rule, threshold, set or number of
`spec/PREREGISTRATION_PHASE1_v1.md`, and it refuses the registered run while that text is a DRAFT.
**Implementation:** `src/toolkit/phase1_run_hex_v3.py`, `src/toolkit/phase1_verify_hex_v3.py`, command line `scripts/run_phase1.py`.
**Tests:** `src/toolkit/test_gino_phase1_run_hex_v3.py`; 47 mutants in `scripts/mutation_probe.py`
(another for the grade of section 7, seven for its status line, three for `ood_loss`, two for the second bound); CI runs them on Linux and, in `phase1-windows.yml`, on Windows with the
versions of the D5 table.
**Depends on:** `spec/PHASE1_PROTOCOL_v1.md` (timing, curves, rules, manifest),
`spec/GINO_TRAINING_PHASE1_v1.md` (training), `spec/HEAT_OPERATOR_TASK_v1.md` (data, metrics),
`spec/SPECTRAL_AUDIT_v1.md` (audit).

## 1. Why

Every part of Phase 1 existed and was tested, but no program connected them. The order of the
steps, "each test set is evaluated exactly once per seed", the budget, the treatment of a failed
run and the continuation after a crash were left to whoever starts about 50 hours of training by hand.

## 2. Commands

```
python scripts/run_phase1.py --check                                       # what blocks the registered run
python scripts/run_phase1.py --mode rehearsal                              # every stage, small, minutes (temporary directory)
python scripts/run_phase1.py --mode rehearsal --max-n 128 --output DIR     # the same on every test lattice
python scripts/run_phase1.py --mode rehearsal --scale full --output DIR    # registered shapes of the measurement stage
python scripts/run_phase1.py --mode registered --output DIR --restarts 20  # after the approval only
python scripts/run_phase1.py --status DIR                                  # progress; no lock, changes nothing
python scripts/run_phase1.py --verify DIR                                  # section 7a
```

The same command with the same directory continues. Exit codes: 0 complete, 1 refused, 3 incomplete
(budget), 4 no decision (failed runs), 5 died of an unexpected error, 6 ended but section 7a found problems. The steps for the
owner are in `docs/PHASE1_D5_ANLEITUNG.md`.

**Registered** admits one plan, `registered_plan()`; a changed field raises. The tests read its numbers
from the preregistration text. The run is refused, before any file is written, unless
- the status line reads `APPROVED <date>` (section 7 says exactly how) and the last SOURCES.md row pins these bytes;
- the work tree is clean;
- CPU, logical cores, Windows build, Python, torch, numpy, neuraloperator, thread count and CUDA are those of the D5
  table;
- the machine does not run on battery (a machine that does not say is accepted; the source is logged at every start);
- 5 GB are free on the disk of the run directory (a run writes well under 1 GB);
- `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` are 4 (section 6);
- the backend's float32 and float64 neighbour graphs agree, without ties, for latent 16 and 24 on all
  five test sets. This is the survey the preregistration requires before the first fit, computed at every start.

The first condition is asked again where the T1 data are made: every call of `T1Data.fields` refuses without it, whatever the
mode and whoever calls. `generate_dataset` has no such lock; studies of the solver alone use it, and no model sees their fields.

Not read: the RAM of the D5 table. While it works, the program keeps Windows from idle sleep, because the budget is calendar
time. A closed lid, the power button and an update restart are not covered; switch those off before a run of three days.

**Rehearsal** runs the same code on synthetic tensors (preregistration lines 14-15): inputs and targets are
independent standard-normal fields, so there is nothing of T1 to learn. One step uses T1 functions: the
solver curve from the exact initial condition needs mode coefficients. It takes pilot ids from 900000 on,
outside every registered range, and no model sees them. Every step file carries `"mode": "rehearsal"`, and
no verdict is written, because a rehearsal that looks like a result is a known way to a false one. The bytes a
registered run would store are still built, so a value that cannot be stored fails in the rehearsal.

## 3. Order

1. `data`: train pool and all test sets are generated, `verify_dataset` must confirm each, the digests are
   stored. Before anything is trained.
2. `train/G1` ... `train/G8` with seed 0, then `selection`: lowest mean validation `rel_l2` after the last
   epoch. Equal values: the first in grid order (the text does not name a tie rule).
3. `train/final_seed0` ... `4`. Seed 0 is trained again, as the text says; the report states whether its weights
   equal those of the selection run bit for bit.
4. `test/<set>_n<N>_seed<s>`: only now is a model applied to a test set.
5. `latency`, `baseline`, `comparator`, `latency_after` per set, then `manifest`, then `decision` per set, then `ood_loss`.
   - `latency_after` times GINO's first 10 inputs again after the baseline. The baseline takes minutes to hours, and
     execution order alone can shift results (Duplyakin et al., USENIX ATC 2023: thermal throttling is one cause). The decision
     file reports the ratio and what both rules would claim with it. No rule reads it; the registered latency is the first one.
   - The torus decision stands next to 0.543 and 0.341, as section 2 of the preregistration asks.
   - `ood_loss` answers the secondary question of its section 1 (`spec/PHASE1_PROTOCOL_v1.md` section 4a).
6. Secondary: `throughput`, spectral audit of the baseline (every registered step count, base point 0; the
   solver is linear) and of every seed, and last the upper bound of the solver (`upper_bound`).

What a decision needs comes before what it does not, so an exhausted budget costs secondary numbers first.

## 4. State

`plan.json` is frozen at the first start: plan, git sha, versions, machine, preregistration digest. A later
start that differs in any of them is refused. Every step writes one file, once, atomically, with a digest
over its result; a finished step is loaded, never computed again. `ledger.jsonl` records every start.
One process at a time holds the directory.

- **Exactly once.** A test evaluation that a crash ended left no number, so nobody saw one; it is repeated and
  `evaluation_starts` says so.
- **Training** continues from the last epoch checkpoint and ends with the bits of an uninterrupted run (test).
  `training_s` adds the cut attempt up to its last checkpoint.
- **Digest of the resolution axis.** `decide_preregistered` asks for one digest under the name of a test set;
  `resolution_ood` has three lattices. Its digest is the SHA-256 of the canonical JSON of its members
  (`resolution_ood/n=16`, ...), which stand in the manifest too. The same rule holds for the other sets.

## 4a. Crashes while nobody watches

The budget is calendar time, so a crash at night costs the hours until somebody looks.
- `--restarts N` runs the program as a child process and starts it again after 30 s, up to N times, when it ends without a result
  (also when the interpreter itself dies). A refusal, an exhausted budget or failed runs are results and are not started again.
  Checked on 2026-12-30 with `kill -9` in a training and in a measurement: three starts, complete, no problem found.
- Windows refuses to replace a file that another program holds open, for instance a virus scanner for a moment (WinError 5, 32, 33). Checkpoints, steps
  and the ledger try again for about 5 s (`retry_sharing_violation`). The engine's own `os.replace` (failure signatures) does not; there the
  restart helps.
- A reboot is not covered: start the same command by hand.

## 5. Failure and budget

- **Non-finite loss:** the run is stopped and failed. `HexTrainingRunner` alone would skip the step and go on.
  Non-finite weights and `ConsecutiveSkipsError` count the same. A step skipped for a non-finite *gradient* with
  a finite loss does not fail the run; `failure_signatures` counts them.
- A failed configuration cannot be selected. With a failed final seed, or a non-finite test prediction, there is
  no decision; every number that exists is reported.
- **Budget:** calendar time since the first training step (72 h) and the first test evaluation (24 h), downtime
  included. This is the strict reading of "wall-clock"; the owner may choose active time before the approval
  (section 9). The training budget is checked before every batch, the measurement budget before every step, so
  a measurement step can overrun by its own length. An exhausted budget stays exhausted.

## 5a. Changed code

A defect found after days of training must not cost the training, and must not be repaired silently either. Another git
revision is refused, unless the start gives `--deviation "reason"`. Then plan, data, machine and preregistration must still be
the same, finished steps stay as they are, and the ledger, the report and the manifest name the reason, both revisions and the
steps that existed. Every step file names the revision that computed it. Whether the change could have altered an earlier step
is not something the program can judge: section 7 of the preregistration asks for the entry in `results/` with a reason
before the numbers are reported.

## 6. Latency and threads

- GINO's timed call takes one `u0` as a float64 NumPy row and returns a NumPy row: conversion to float32,
  neighbour search and forward pass. The node and latent coordinates are built before, as the baseline's lattice is.
  The search runs in every call (the backend's default); it is 3 to 8 % of the call (N = 16 to 128, both ends of
  the grid, measured 2026-12-30), so a precomputed graph would change little. The model is the first final seed. `predict_gino_median_s` gives the same weights through the checking
  adapter call, for context.
- `torch.set_num_threads` does not reach NumPy's OpenBLAS (measured 2026-12-30: torch 3, OpenBLAS stays at 4).
  The baseline is NumPy. Without the variables above it would run with OpenBLAS's own default on the D5 machine
  while GINO runs with 4 threads, against "the same thread policy". The script sets them before NumPy is imported.

## 6a. Bitwise repetition

Section 4 promises that a continued training ends with the bits of an uninterrupted one. On Linux it did; the first run on Windows
(2026-12-30, CI) trained the same configuration twice and got different weights. Cause: GINO gathers neighbours by
indexing, and torch 2.6.0 computes the gradient of that for float32 with atomic additions from several threads, in the order they
arrive (`aten/src/ATen/native/cpu/IndexKernel.cpp`, which calls it nondeterministic). It can happen on every system with more
than one thread. A test on the operation alone gave 40 different results in 40 calls, relative differences up to 3e-7.

Training therefore runs under `torch.use_deterministic_algorithms(True)`, which adds serially. One training step cost the same
(G1 135.1 against 135.6 ms, G7 598 against 594 ms, medians of 20). The setting ends with the training: latency and test predictions run with
torch's defaults, and a forward pass has no such addition. The report's `selection_seed_repeats_bitwise` tests it in every run;
`scripts/oracles/gino_repeatability_oracle.py` names the operation where it fails.

## 7. Grade of a decision record

`decide_preregistered` compared the digest of the preregistration but not its status and wrote
`"grade": "preregistered"` under a DRAFT. Since 2026-12-30 the record carries `preregistration_status`, and the
grade is `"preregistered"` only for `APPROVED <date>`, else `"draft"` (`spec/PHASE1_PROTOCOL_v1.md` section 5a).

The status is the third line of the file, between two empty lines under the title: `**Status:** APPROVED <YYYY-MM-DD>`, a date of the
calendar in the digits 0-9 and nothing after it. The remark "NOT binding" goes with the DRAFT. `**Status:**` stands nowhere else in the
file. Every other form counts as not approved: a remark after the date, a line that goes on below, a code block, a comment.

## 7a. Checking a directory afterwards

`verify_run` reads the files of a run and trains, predicts and writes nothing. It reports every step file that is missing, edited or from another plan, mode or
revision; a manifest that names other files; weights that training did not write; a test set evaluated before the selection and all training
had ended, or finished twice; a step started after its budget; a clock that was set back; a selection, a decision or an `ood_loss` that does
not follow from the raw numbers; a GINO latency that does not name the first timed inputs of the test set (`sample_ids`). A registered directory also needs the registered plan, T1 data, committed code and the approval. Every run ends
with it. It cannot detect a directory that was fabricated as a whole.

The registered branch itself had only been tested in parts. A test now runs mode `registered` from the data to the report on synthetic fields
and recomputes its decisions.

## 7b. Second bound

Beside every record the decision file has `seed_sensitivity`: the five seed means, `seed_t_upper` (protocol section 4b) and what both rules would
claim with it. No rule reads it.

## 7c. What the design can find

Both rules reduce to one comparison: GINO's upper bound against the baseline error at GINO's latency. That bar is known before any
training (`scripts/oracles/phase1_design_oracle.py --part reach`, four runs on 2026-12-30, Linux container): 0.23 to 0.24 % for `id`, 0.06 to
0.07 % for N = 64, 0.02 % for N = 128, 0.19 to 0.20 % for the torus and 0.9 % for N = 16. Beyond the slowest point of the baseline's front no
rule makes a claim, so H0 is certain there and says nothing about GINO's error. N = 16 and `id` are edge cases: at N = 16 GINO took 17 to 50 ms and
the front ended at 16 to 17 ms (0, 0, 2 and 1 of the eight configurations inside, in four runs); on `id` 32 to 65 ms against 49 to 70 ms (8, 7,
8 and 3 inside). A few per cent of latency decide which. Steps 128 and 256 would move the end of the front beyond every measured GINO
latency (`--part front`); that changes the preregistered grid and is the owner's decision (section 9). Measure all of it on the D5 machine (section 8).
These counts are pilot data and no probability of success (`spec/PHASE1_PROTOCOL_v1.md` section 5, amendment 2026-12-31).

## 7d. "Not evaluable" is not "no advantage measured"

`H0` stands both after a failed comparison and where no rule could compare (protocol section 5, amendment 2026-12-31). The report
therefore has `coverage`, one entry per test set and lattice of the plan, also for those without a decision:

| `basis` | Meaning | Beside it |
|---|---|---|
| `compared` | at least one rule was evaluable | `verdict` and, per rule, `evaluable`, `claim`, `reason` |
| `not_evaluable` | no rule was evaluable; the `H0` is no measured "no advantage" and may hide a disadvantage (slower and less accurate than the whole curve) | the same |
| `no_decision` | the run ended before this decision | `reason` |
| `rehearsal` | synthetic data, no verdict | `reason` |

It copies the records, decides nothing and has no total over the test sets. In a decision file a claim of `false` or a missing number has the
same two sources, so the whole rule stands beside each: `rules_with_seed_t_upper`, `rules_with_latency_after`, and `break_even_rule` (the
equal-accuracy rule: not evaluable, or GINO is not faster) for a `break_even_queries` of `null`.
The decision record itself is unchanged; it always carried `evaluable` and `reason`.

## 8. Before the approval, on the D5 machine

```
python scripts/run_phase1.py --check
python scripts/oracles/phase1_design_oracle.py --part reach
python scripts/oracles/phase1_design_oracle.py --part front
python scripts/run_phase1.py --mode rehearsal --output <DIR1>
python scripts/run_phase1.py --mode rehearsal --scale full --output <DIR2>
```

The last one measures what the 24 h budget has to hold; `step_seconds` of the report has it per step. It is
needed: the baseline has never been timed on the D5 machine. Estimate for the Linux container of 2026-12-30: 3.1 h
for the five registered curves (pilot times of 2026-12-10), about 6.2 h for the upper bound (its two exact-start
curves and the Richardson pairs cost about twice a registered curve), about 1 h for everything of GINO, together
10 to 11 h. The budget holds up to a machine about 2.3 times slower; in training the D5 machine was 2.3 to 5 times
slower than such a container (18 s against 7.6 s and 6.5 s against 1.3 s per 100 samples, batch 20, G7 and G1). What a
decision needs takes about 3.5 h of it. The rehearsal overstates the registered curves by about 1.5: white noise needs
more CG iterations than the smooth fields of T1. `--max-n 32` leaves the two expensive lattices out (67 minutes here). The
training cost is measured by `scripts/oracles/gino_epoch_cost_synthetic.py --threads 4 --batch-size 10`, not here.

## 9. Open for the owner

1. Budget: calendar time (implemented) or active time only.
2. The 24 h of the measurement budget on the D5 machine: measure first (section 8). If they do not hold, the
   upper bound of the solver is what is lost; the owner can raise the budget before the approval, not after.
3. `ood_loss` is a difference of IQMs. The preregistration asks for the loss but names no formula; approve this one or name another.
4. POD-ridge exists on the training lattice only. For N = 16, 64, 128 and the torus the report says so and
   names the exact map alone.

5. Whether to run at all, and with which stop: section 7c, options A to C in `docs/PHASE1_D5_ANLEITUNG.md` section 1. Not implemented: a stop
   for futility after the grid (recommended there).
6. Baseline steps 128 and 256 on N = 16 and 32, so that the only in-distribution comparison is decidable (section 7c; recommended).
7. Whether a report may call an advantage robust when only the registered bound supports it (section 7b).

## 10. Claim boundary

- The program guards one directory. A second registered run in another directory is possible and would be a
  deviation; nothing here detects it.
- Files can be fabricated together with their digests (`authenticity: unattested`, protocol section 5a).
- `latency_after` compares two moments. It does not show what happened between them, and it does not time the baseline twice.
- A rehearsal shows that the path runs and what it costs, nothing about GINO's accuracy.
