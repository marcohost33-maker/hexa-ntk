# Phase 1 evaluation protocol v1 — instruments for sections 4-7 of the preregistration

**Version:** 1.0
**Status:** PROPOSED — an instrument for the Phase 1 preregistration
(`spec/PREREGISTRATION_PHASE1_v1.md`, DRAFT). This file fixes HOW the
cost-accuracy curve, the latency, the aggregation statistic, its confidence
interval, the decision rules, the break-even count and the run manifest are
computed. It changes no decision rule, no metric and no owner decision
D1-D8. It trains no model and scores no model on T1 data.
**Implementation:** `src/toolkit/phase1_protocol_hex_v3.py` (numpy, plus the
T1 task, FV solver and linear-baseline modules of this repository).
**Tests:** `src/toolkit/test_phase1_protocol_hex_v3.py` (closed-form oracles,
negative controls, metamorphic relations, fail-closed paths).

## 0. Purpose

The preregistration says WHAT is decided (section 6) and WHICH numbers enter
the decision (sections 4, 5 and 7). Before any run exists, the computation of
those numbers must be fixed in code that is tested against closed-form
oracles, so that a later result cannot be shaped by an ad-hoc choice of
interpolation, trimming or resampling. This file is that fixation. Every
quantity below is a measurement of the instruments; none is a result.

## 1. Timing protocol (preregistration section 4)

`TimingProtocol(warmup=3, repeats=10, bootstrap_resamples=10000, seed=0,
confidence=0.95)`:

- `measure_latency(fn, protocol)` calls `fn` `warmup` times untimed, then
  `repeats` times timed with `time.perf_counter` (injectable for tests);
- the latency is the **median** of the timed calls;
- its interval is the percentile bootstrap of the median: `bootstrap_resamples`
  resamples of the timed calls with replacement, drawn from
  `numpy.random.default_rng(SeedSequence(seed))`, interval at the
  `(1 - confidence) / 2` and `1 - (1 - confidence) / 2` quantiles
  (`numpy.quantile`, linear method);
- a timed call with a negative or non-finite duration raises `ValueError`
  (a clock that went backwards is not a measurement).

Single process, batch size 1. The thread policy, the machine and the dtype
are not measured here; they go into the run manifest (section 7).
CUDA synchronisation, when a GPU is ever timed, is the caller's duty around
`fn` (preregistration section 4) and is not part of this instrument.

## 2. Mechanistic cost-accuracy curve (preregistration section 4)

`baseline_cost_accuracy_curve(config, u0, truth, lattice, steps_grid,
protocol, timed_samples, rtol)` runs `mechanistic_baseline`
(`spec/HEAT_OPERATOR_TASK_v1.md` section 6: Crank-Nicolson, warm-started CG,
`dt = T / steps`) on every input of the given set for every `steps` in
`steps_grid` (default `1, 2, 4, 8, 16, 32, 64`) and records per point:

| Field | Definition |
|---|---|
| `n`, `steps`, `dt` | the lattice and the time step |
| `sample_count`, `timed_samples` | the number of inputs solved and the number of them timed |
| `mean_rel_l2`, `median_rel_l2` | over the samples, `relative_l2` of the task spec |
| `mean_rel_h1`, `mean_rel_max` | the secondary metrics, mean over the samples |
| `median_wall_time_s` | median over ALL timed calls (`timed_samples` samples x `repeats`) |
| `mean_wall_time_s` | arithmetic mean over the same timed calls; added 2026-12-05 (ADR-003 E1d decision A, follow-up: mean times beside the medians), no default; no decision rule reads it and the decision record does not carry it |
| `wall_time_ci_s` | cluster bootstrap of that median: samples are resampled with replacement, each drawn sample contributes all its timed calls |
| `cg_iterations_mean` | mean total CG iterations per sample |
| `domain` | `lattice.domain` (`triangle_dirichlet`, `torus_periodic`); added 2026-10-21 (Equalita R4-F1), no default |
| `kappa`, `t_final` | the diffusivity and the horizon `T` of the `config` the solver ran with (`dt = t_final / steps`); added 2026-10-21 (Equalita R5-F1), no default |
| `task_config_sha256` | `config.digest()`, the whole task configuration (`lambda_cutoff`, spectral decay and domain included) |
| `rtol` | the CG tolerance the solver ran with |
| `warmup`, `repeats` | of the `protocol` the timed samples ran with |
| `timing_protocol_sha256` | `protocol.digest()` (`TimingProtocol.digest`: SHA-256 of `canonical()`, bootstrap resamples, seed and confidence of `wall_time_ci_s` included) |
| `clock` | `"time.perf_counter"` when the timed calls were read with the default wall clock, else `"custom:<qualname>"` (tests pass a fake clock) |

The first `timed_samples` inputs are timed with the protocol of section 1;
the others are solved once (the solver is deterministic, the prediction does
not depend on timing). The default times every sample. The solver runs on
the input lattice: the preregistration's evaluation lattices `N = 16, 32,
64, 128` are four separate curves. (Since 2026-11-05 the point also carries
`n_solve`, the lattice the solver ran on; without a refinement `n_solve = n`.
Section 2a.)

## 2a. Spatial refinement of the baseline solve (amendment 2026-11-05, D-T1-2)

**Why.** On the evaluation lattice alone the curve varies only the time step.
Its error then stops at the spatial error of `N`, whatever the `steps`
(committed R4 values, `N = 32`, ids `100000..100049`: the best point is
`mean rel_l2 = 3.46e-3` at `steps = 8`; more steps make it worse, because the
time and space errors cancel there). The efficient numerical method chooses
its resolution (McGreivy & Hakim, Nat. Mach. Intell. 6:1256 (2024), rule 2).
Finding D-T1-2 (Gesamtbericht 2026-10-28, again 2026-11-05) asks for
`N_solve in {N, 2N, 4N}` with restriction onto the evaluation nodes.

**What.** `baseline_cost_accuracy_curve(..., refinements=(1, 2, 4),
prolongation=..., coefficients=..., richardson=...)` runs, for every
refinement `k` and every `steps`:

1. the solve lattice `k N` of the same domain (`triangle_hex_lattice` /
   `torus_hex_lattice`), `k` a power of two;
2. the initial condition on it, by `prolongation`:
   - `"linear"` (default, **the fair baseline**): the piecewise-linear
     prolongation of `u0` from `N` (`prolongate_linear`,
     `spec/HEX_FV_SOLVER_v1.md` section 2: the P1 interpolant on the coarse
     triangulation), computed **inside the timed call**. This is what a
     practitioner who has `u0` on `N` alone can do; it knows no basis of the
     task. Needs no `coefficients`.
   - `"exact"` (**an oracle upper bound**): the task's exact field of the
     sample's mode coefficients (`evaluate_sample`, `coefficients` of shape
     `[S, K]` required), built **outside the timed call** per sample, and
     checked to reproduce `u0` on the evaluation nodes within
     `64 eps max|u0|` (measured 2026-11-05: bitwise equal on both domains;
     negative controls in the tests: the coefficients of another sample and a
     relative change of `1e-9` in one coefficient are refused). The model
     never sees this field: a point with `"exact"` cannot be registered.
3. `mechanistic_baseline` on `k N` (same `dt = T / steps`, same `rtol`);
4. the injection of the fine solution onto the evaluation nodes,
   `u_fine[nested_node_index(lattice, fine)]` (section 2 of the solver spec,
   nesting: node `(i, j)` of `N` is node `(k i, k j)` of `k N`, at bitwise
   the same coordinates);
5. the metrics against `truth` on the evaluation lattice, as for `k = 1`.

Steps 3 and 4 are always timed; step 2 is timed for `"linear"` and not for
`"exact"`. `k = 1` uses `u0` as given, carries `prolongation = "none"`, and is
bitwise the unrefined curve under either mode (test). Points come in the
order `for k in refinements: for steps in steps_grid` for the plain scheme.
`refinements` must be a non-empty sequence of distinct powers of two (an
invalid one is refused before anything is solved or timed).

**Richardson extrapolation in `h`** (`richardson=True`, `scheme =
"cn_richardson_h"`): for every `k` whose double is in `refinements`, one more
point at `n_solve = 2 k N` whose timed call runs both solves at the same
`steps` (hence the same `dt`) and combines `(4 u_{2k} - u_k) / 3` on the
evaluation nodes; `cg_iterations_mean` sums both solves. For the second-order
scheme on nested regular lattices this cancels the `h^2` term of the spatial
error (Roache, Verification and Validation in Computational Science and
Engineering, 1998; measured fourth order for second-order schemes on uniform
grids). Under `"linear"` both levels start from the same interpolant (linear
interpolation of a linear function changes nothing: the fine start is the
coarse start prolongated, test), so the extrapolation converges to the
semigroup of the interpolant, not of `u0`. Reported only; never registered.

**What the measurement shows (2026-11-05, `N = 16` in the tests, `N = 32` in
`results/2026-11-05_t1-baseline-refinement-pilot_r2_{triangle_dirichlet,torus_periodic}.json`).** The fair
refinement gains little: the interpolation error of the initial condition is
`O(h_N^2)` whatever the solve lattice, so it replaces the `O(h_N^2)`
discretisation error instead of removing it; one level still helps, the
second does not, and Richardson leaves exactly that interpolation error. The
oracle gains a factor of about 4 per level and Richardson far more. The
difference between the two is the information in the initial condition that
the model does not have; a higher-order generic prolongation (spectral
zero-padding in the lattice eigenbasis, standard on the torus; a Lamé-mode
sine transform on the triangle) would narrow it for band-limited inputs and is
an open instrument, not built here. The tests pin the mechanism, not the
numbers.

**Decision.** `decide_preregistered` accepts only the registered refinements
`_REGISTERED_REFINEMENTS`, scheme `"cn"` (`_REGISTERED_SCHEME`) and, for a
refined point, the prolongation `_REGISTERED_PROLONGATION = "linear"`; the
`k = 1` block carries `"none"`. Owner decision 2026-11-08 (ADR-003 E1 = A,
`docs/ADR/ADR-003-Phase1-baseline-refinement-and-linear-comparator.md`): the
DRAFT preregistration runs the curve for `k` in `1, 2` (:134-137), so
`_REGISTERED_REFINEMENTS = (1, 2)` and the decision requires 14 points, one
block of the seven `steps` per `k` in that order, the `k = 2` block with
`n_solve = 2 n` and prolongation `"linear"`. A point on another `n_solve`
(the former 7-point curve on `n` alone, `k = 4`, swapped blocks), with scheme
`"cn_richardson_h"` or with prolongation `"exact"` raises `DecisionInputError`
(section 5a). `PROPOSED_REFINEMENTS = (1, 2, 4)` stays the set the pilot
measures; `k = 4` gains nothing on the fair path and is not registered.
Which refinements and which prolongation form the curve is registered, never
chosen per run (a free choice would be a forking path).

**Cost.** The solve on `k N` has about `k^2` times the nodes and more CG
iterations per step; a Richardson pair costs the sum of its two solves. For
`N_eval = 128` and `k = 4` (`N_solve = 512`) that is a large run on the D5
machine; the owner's amendment fixes the refinements per evaluation lattice.
Measured cost on `N = 32`: the pilot results above.

## 2b. Linear comparator beside the curve (amendment 2026-11-05, D-T1-1)

**Why.** T1 is exactly linear: `u(T) = E u0` with `E` of rank `K` on the
span of the task modes. Any learner that represents a linear map of rank `K`
recovers `E` from `K` generic training pairs. A GINO "advantage" over the
Crank-Nicolson curve therefore says little about neural operators unless it
is reported next to the linear map learned from the same training split
(finding D-T1-1, Gesamtbericht 2026-10-28 / 2026-11-05). Section 5 of the
preregistration already names the POD-ridge baseline as an additional
baseline; this section gives it a latency and an accuracy under the same
protocol, so it can stand in the same cost-accuracy plane.

**What.**
- `exact_linear_map(config, lattice)` returns factors `(L, R)` with
  `u(T) = L (R u0)`: `R = pinv(Phi)`, `L = Phi diag(exp(-kappa lambda_k T))`,
  `Phi` the `(M, K)` matrix of the task's exact eigenfunctions at the nodes.
  An oracle from the basis, fitted to no data. A lattice on which the modes
  have numerical rank below `K` (`numpy.linalg.matrix_rank` rule) is refused.
- `PODRidgeBaseline.factors()` (`spec/SPECTRAL_AUDIT_v1.md` section 6) gives
  the learned map in the same form, `G = L @ R` (bitwise `matrix()`).
- `linear_comparator_point(config, u0, truth, lattice, comparator=...,
  sample_ids=..., protocol, timed_samples, clock)` times `L @ (R @ u0[i])`
  at batch size 1 with the protocol of section 1 and takes the metrics of the
  task spec from the outputs of that timed call. `comparator` is
  `"exact_linear_map"` or a fitted `PODRidgeBaseline`; a fitted one needs
  `sample_ids` and runs its leakage guard (`predict`, `LeakageError` on a
  trained id or a training row under a new id) before anything is timed.

`LinearComparatorPoint` carries `kind`, `role` (section 2c), `n`, `domain`, `sample_count`,
`timed_samples`, the four error statistics, `median_wall_time_s`,
`wall_time_ci_s`, `rank` (inner dimension of the factors), `num_train`,
`operator_sha256` (SHA-256 of the canonical bytes of both factors),
`train_ids_sha256` (canonical JSON of the sorted training ids; `None` for the
oracle) and the settings `kappa`, `t_final`, `task_config_sha256`, `warmup`,
`repeats`, `timing_protocol_sha256`, `clock`.

**Not a decision rule.** No rule of section 5 reads this point; whether a
claim against CN must also beat the learned linear map is the owner's
amendment (ADR-003). Until approval the POD-ridge comparator is fitted on no
T1 data (preregistration: no model on T1 before approval); its tests use
synthetic linear data. The oracle is not a fit and may run on T1 inputs.

## 2c. End-to-end split probe of the fitted comparator (amendment 2026-11-10, HNTK-98-01)

**Why.** The cross-family review of 2026-11-06 (Drive, `007acc2/02_ANTWORTEN`,
finding HNTK-98-01 on draft PR #98) accepted the decision binding of
sections 2a/5a but left two points open: the exact map must never be
reported as a learnable, fair competitor, and the train/test separation of
the fitted comparator must be confirmed end to end with a metamorphic
identity probe, not only by the unit test of its guard.

**Role label.** `LinearComparatorPoint.role` is fixed by `kind`
(`COMPARATOR_ROLES`): `"oracle_upper_bound"` for `exact_linear_map` (it
reads the task basis, which no learner sees) and
`"learned_from_train_split"` for `pod_ridge`. A report that puts both next
to the curve carries the label with each point.

**Probe.** `comparator_split_probe(config, lattice, train_u0, train_ut,
train_ids, test_u0, test_truth, test_ids, linear_config=None,
reference=None, recovery_tolerance=None, order_tolerance=1e-10)` fits a
`PODRidgeBaseline` (weights: the cell area) on the training pairs and runs
the scored path of section 2b (`linear_comparator_point`; the probe reads
the predictions of its timed call through the internal
`_linear_comparator_run`, not a re-implementation). Relations, in order:

| Relation | Must hold because |
|---|---|
| `split_disjoint` | precondition: no id and no input row (canonical bytes, `-0.0 -> 0.0`) in both sets; otherwise `LeakageError` **before any fit** |
| `id_leak_refused` | a test input under a training id raises `LeakageError` in the scored path |
| `row_leak_refused` | a training input under a fresh id raises `LeakageError` in the scored path |
| `ids_do_not_enter_the_fit` | relabelled training ids give bitwise the same operator (ids feed the guard only) |
| `refit_bitwise` | a second fit on the same pairs gives the same operator bytes |
| `training_order` | the reversed training order gives the operator within `order_tolerance` (relative Frobenius; SVD summation order differs), computed from the factors `(L, R)`, never from two dense `(M, M)` operators |
| `targets_do_not_enter_the_prediction` | other finite test targets leave `operator_sha256` and the timed predictions bitwise equal, and the reported error changes exactly when an independent evaluation of those predictions against the two target sets changes |
| `samples_are_independent` | reversing the test set, and overwriting every other input with content disjoint from the training rows, leaves each prediction bitwise equal |
| `point_is_bound` | the point's `operator_sha256`, `num_train`, `train_ids_sha256`, `kind` and `role` match the probe's own fit |
| `recovers_reference` | only with `reference` (an `(M, M)` matrix or factors `(L, R)`): every learned prediction within `recovery_tolerance` (relative L2) of the reference's |

**Amendment 2026-11-29 (Codex review of #114, three P2).** (1) `training_order`
materialised two dense operators and their difference, at least 6 GiB on
`torus_hex_lattice(128)`; it is now `||[La, -Lb] [Ra; Rb]||_F / ||Lb Rb||_F`
through thin QR of the stacked factors (orthonormal columns keep the Frobenius
norm), O(M r) memory, rounding of the order of the dense evaluation; the Gram
form is not used because it cancels catastrophically when the two operators
agree, the case the relation measures. (2) The overwrite `2 u + 0.5` could
reproduce a training row, and the scored path then rightly raised
`LeakageError`; the shift is advanced until no overwritten row hashes like a
training row. (3) "The reported error changes" failed for target-independent
predictions (inputs in the fitted map's null space predict 0, relative L2 is 1
for every nonzero target); the error now has to move exactly when an
independent evaluation says it must, so a path that scores against stale
targets still turns the relation red.
(4) A second Codex P2 on `7e83ba2`: the substituted targets were
`y[::-1] + 1.0`, so a target row of -1 became a zero target, which the
metrics refuse, and the probe of a valid split raised `ValueError`. They are
now `-y[::-1]`: reversal and negation are exact and keep every metric
denominator of the given targets (nonzero row, L2, H1 seminorm, max norm), so
the swapped run is defined wherever the base run is. Where negation gives the
targets back (`y_j = -y_(n-1-j)` for every j) the rows are only reversed, so the
swap stays visible to the metric; both at once would need zero rows, which the
base run already refuses. Tests: `test_substituted_targets_stay_inside_the_metrics_domain`
(Codex's example, red at `7e83ba2`) and `test_antisymmetric_targets_still_get_other_targets`
(red without the reversal fallback: a stale-target path then passes).

(5) Review 2026-11-30 at `294625d`: the sentence "the swapped run is defined
wherever the base run is" in item (4) held for the denominators only. The
numerators `p - y'` are new, and the H1 energy is formed unscaled: on
`triangle_hex_lattice(3)` with targets `[[s], [0.9 s]]`, `s = 1.2e153`, the
base run is defined, the energy of `p + y` overflowed and the probe raised
`ValueError`. Likewise the replacement inputs `2 x + 0.5` of a finite input
above `2^1023` were `inf` (the scored path refused the probe's own input), and
the replaced rows' errors can leave the metrics' domain. Now: the substitute
targets are the first of `-y[::-1]`, `y[::-1]`, `-y`, `y / 2`, `2 y` that differ
from `y` and that the metrics accept against the base predictions (ordinary
targets keep `-y[::-1]`, so earlier results are unchanged); replacement inputs
fall back to `x / 2 + shift` where `2 x` overflows; and where the scored path or
the metrics still refuse (no in-domain substitute, a refused substitute or
replaced test set), the relation is reported as not holding with the reason --
the probe reports its relations instead of raising, never as holding. Tests:
`test_substituted_targets_keep_the_numerators_finite` (replaced 2026-12-29, see the end of this item),
`test_replacement_inputs_stay_finite`,
`test_a_replaced_test_set_outside_the_metrics_domain_is_reported`,
`test_targets_relation_reports_instead_of_raising`, and the control
`test_substitute_targets_prefer_the_exact_swap`.
Note 2026-12-29: `rel_h1` is scaled like the other two metrics now, so the H1
example above is an ordinary swap (`test_the_former_h1_overflow_is_an_ordinary_swap`).
The order of the substitutes stays: a ratio can still leave binary64
(`test_substituted_targets_stay_in_the_range_of_the_metrics`).
(6) Codex P2 on `7dbaa5f`: `training_order` formed the Frobenius norms of
the QR products unscaled, so a nonzero, representable operator near `1e-200`
squared to zero in both norms (`0/0`, NaN; train `[[1e200]] -> [[1.0]]` on
`triangle_hex_lattice(3)`) and one near `1e200` to `inf/inf`, and the relation
failed although the reversed fit was identical. Each triangular factor is now
scaled by a power of two before the products and norms and the exponents are
put back at the end: exact, so every result that did not under- or overflow is
bitwise unchanged, and the quotient no longer depends on the operator's units.
A zero `B` still fails closed. Test:
`test_training_order_does_not_depend_on_the_operators_units` (Codex's example,
and power-of-two units from `2^-1000` to `2^1000` split between the factors give
the bitwise same distance), red at `7dbaa5f`.
(7) Codex P2 on `7dbaa5f`, second finding: the replacement inputs shifted by
`0.5 + k`, which rounds away on a row near `1e307`. A halved test row equal to a
training row (train `[[5e307]]`, test `[[1e308], [8e307]]`) stayed equal under
every shift, and after 64 attempts the probe raised `RuntimeError`. The shift of
row j is now `(0.5 + k) * u_j` with `u_j = max(1, 2^(e_j - 20))` (`e_j` the binary
exponent of the row's largest entry): ordinary rows (`|x| < 2^20`) keep the unit
shift, so earlier results are unchanged; every step moves a row by at least
`2^33` of its ulps, and the halved branch stays finite. A row meets a given
training row at most once per branch, so `2 * rows * train + 1` steps always
find a free shift (counting, not a fixed number of attempts); exhaustion would
be a `ValueError`, reported by the relation as not holding. Test:
`test_replacement_shifts_move_every_row_and_always_find_a_free_one` (Codex's
example; 100 training rows blocking the first 100 shifts), red at `d902897`.
(8) Independent review 2026-11-30 of items (6) and (7), each finding reproduced
first. (a) Item (6) scaled each triangular QR factor by its own largest entry;
entries far below it flushed to zero and the cross terms that carry `A - B` with
them, so the distance was 0.0 (passing any tolerance) for operators that differ
(`La = 2^1000 e1`, `Ra = 2^-1000 e1^T`, `Lb = 2^-100 e2`, `Rb = 2^100 e2^T`: 0.0
instead of `sqrt(2)`), and "bitwise unchanged" did not hold. Now the factors and
their products are unscaled, as at `7dbaa5f`, and only the Frobenius norm of each
product is taken with an exact power-of-two scaling (`_frobenius_norm`): bitwise
the plain norm wherever its squares neither under- nor overflow, and item (6)'s
`1e-200` example still passes; the quotient is a numpy division, so a zero `B`
gives inf/NaN (fail closed) instead of `ZeroDivisionError`. The probe could not
reach the flush (the POD factors are balanced), the helper could. (b) Item (7)'s
unit `2^(e_j - 20)` let the halved branch overflow from step `2^20` on; those
steps gave no candidate and `2^20` crafted training rows exhausted the "always"
bound (a `ValueError`, reported as not holding: a false negative, never a false
pass). The unit is now `max(1, 2^(e_j - 2 - L))` with `L` the bit length of the
number of steps (`_replacement_shift_unit`): the whole shift stays below
`2^(e_j - 2)`, so every step yields a finite candidate and the counting argument
holds; sized for fewer than `2^48` steps. Tests:
`test_training_order_keeps_the_cross_terms_of_unbalanced_factors` (red at
`9d9cdb9`) and `test_replacement_shift_unit_keeps_every_step_finite_and_distinct`
(red with the `2^(e_j - 20)` unit); 3 mutants retargeted, 3 new.
Limit (same review): the QR works on the factors as given, so factors near the
subnormal range (around `2^-1020`) lose precision inside the QR itself (relative
about `1e-7` on the distance); this matters only at the tolerance edge and is not
claimed away. Full probe 335/335 at `a974783`
(`results/2026-11-30_full-probe-review-114.log`).

`ComparatorSplitProbe` carries `passed` (AND of all relations), the
relations with a measured detail each, `num_train`, `num_test`, the SHA-256
of the sorted train and test ids, `operator_sha256`, `order_max_rel` and
`recovery_max_rel`.

**Negative controls (tests).** Each relation is shown to discriminate: a
bypassed guard turns exactly `id_leak_refused` and `row_leak_refused` red,
a fit that reads its ids turns `ids_do_not_enter_the_fit` red, predictions
nudged by `1e-12` times the targets turn
`targets_do_not_enter_the_prediction` red, and a batch mean added to every
row turns `samples_are_independent` red; a shared id, a shared row and a
shared row that differs only in the sign of a zero are refused with no call
to `fit`.

**Limits.** The probe certifies the separation of this code path on the
arrays it was given, not the accuracy of a model and not the provenance of
the arrays (a test set that is a near duplicate of the training set, e.g.
one ulp apart, passes `split_disjoint`; the id ranges of the
preregistration are the guard there). It fits a model: before the owner
approves the preregistration it runs on synthetic data only (section 2b),
never on T1 data. A GINO adapter is not covered; the same relations are the
template for it once a model may be trained.

## 3. Pareto-efficient frontier and log-log interpolation (section 6)

`pareto_frontier(times, errors)` returns the indices of the points that no
other point dominates (`t' <= t` and `e' <= e` with at least one strict),
sorted by time. On the frontier the error is strictly decreasing in the
time. Equal times keep the lower error; equal errors keep the faster point.
Times and errors must be finite and > 0 (they are logged).

`error_at_time(times, errors, t)` and `time_at_error(times, errors, e)`
interpolate **linearly in log-log** between neighbouring frontier points.
Both return `None` outside the frontier's measured range: **no
extrapolation** (preregistration section 6). A frontier of one point answers
only its own time or error. Since 2026-12-29 (owner decision, preregistration
section 8) an interpolated value is clamped to the interval of its two
neighbouring points: `exp(interp(log))` could land one ulp outside, and a
baseline point as fast as GINO and one ulp more accurate than its bound then
read as `advantage` (test:
`test_rounding_gives_no_advantage_over_a_measured_point`).

## 4. Aggregation (preregistration section 5)

**IQM.** `interquartile_mean(values, proportion=0.25)` sorts the values,
drops `int(proportion * n)` from each end and averages the rest. This is the
trimmed mean of Agarwal et al. (NeurIPS 2021, `rliable`): for the five
seed-level means of the preregistration it is the mean of the middle three.
`proportion` must lie in `[0, 0.5)`; the values must be finite.

**Two-stage paired bootstrap.** `paired_bootstrap_iqm(errors, n_resamples=
10000, seed, confidence=0.95, proportion=0.25)` takes one `(S x M)` error
matrix per test set (seeds x sample ids; every matrix the same shape, the
sample-id axis shared), and:

1. draws, once, `n_resamples` index sets: `S` training seeds with replacement,
   then `M` sample ids with replacement, from
   `numpy.random.default_rng(SeedSequence(seed))`;
2. applies the SAME index sets to every matrix (the pairing across the
   resolution axis `N = 16, 32, 64, 128` and across test sets);
3. for each resample and matrix: mean over the resampled sample ids per
   resampled seed, then the IQM over the seeds;
4. reports the point estimate (IQM of the seed-level means of the original
   matrix) and the percentile interval of the resampled statistic.

**Pairing is by sample id, not by shape (amendment 2026-10-21, GPT-6 R2).**
`paired_bootstrap_iqm(..., sample_ids=...)` names the `sample_id` of every
column: one sequence for a single matrix, a mapping test set -> sequence for
several. Several matrices share one index draw only if every matrix holds the
same ids in the same column order; with no ids, different ids or a different
column order the call raises `PairingError` (a `ValueError`) before any
resample. The triangle sets (ID test and resolution OOD, `N = 16, 32, 64, 128`)
share ids `100000..100499` and are paired; the torus OOD set uses
`200000..200499` and is bootstrapped on its own. The check changes no number:
with equal ids the result is bit-identical to the unchecked computation.
**API change:** a mapping of two or more matrices without `sample_ids`, accepted
before, is now refused.

Every matrix is copied to C order first (amendment 2026-10-21): numpy sums a
row pairwise only over contiguous memory, and at 3b041db a Fortran-ordered or
column-indexed copy of the same values moved the point estimate by one ulp.

The index sets depend only on `(seed, n_resamples, S, M)`; the evaluation is
chunked for memory and the chunk size does not change the result.

**Section 4a. Loss on a shifted set (`ood_loss`, added 2026-12-30).** Preregistration section 1 asks how much accuracy is lost
on each OOD axis, whatever the sign; section 5 asks for a joint draw on the resolution axis. The loss is the IQM of the shifted set
minus the IQM of the ID test, with the percentile interval of that difference over the same 10 000 resamples. One draw of the training seeds
serves both sets, because they were evaluated with the same models. Equal sample ids (resolution axis) also share the id draw; disjoint ids
(torus) are drawn independently; anything between raises `PairingError`. Two separate intervals would overstate the uncertainty of a paired
difference. No decision rule reads the loss, and the preregistration names no formula: this one is for the owner to approve.

**Section 4b. A second upper bound (`seed_t_upper`, added 2026-12-30).** Both rules read the upper bound alone, and only a bound that is too low can
give a false "advantage". Simulated with a known truth (`scripts/oracles/phase1_design_oracle.py --part interval`, 2000 tables per row, 1000 resamples;
nominal 2.5 %):

| spread between seeds | registered bound too low | `seed_t_upper` too low |
|---|---|---|
| 2 % / 5 % / 10 % | 2.1 % / 2.8 % / 3.6 % | 0.2 % / 0.5 % / 1.2 % |
| 30 % | 5.7 % | 2.5 % |
| 5 %, every tenth seed twice as bad | 12.7 % | 5.5 % |

`seed_t_upper` is `exp(mean + t(0.975, 4) * se)` of the logarithms of the five seed means; the variance of the sample draw is added to the one between
seeds. Hesterberg (2015, arXiv 1411.5279) names the reason: percentile intervals are less accurate than t intervals for small samples. It is a second
opinion: no rule reads it, and with rare bad seeds no bound from five seeds is right.

*Design and citation (corrected 2026-10-30, issue #82).* Seeds and sample ids
are **crossed**, not nested: every sample id is evaluated under every seed, and
one sample-id draw is applied to all drawn seeds. Resampling the rows (seeds)
and the columns (sample ids) independently with replacement is Owen's
*pigeonhole bootstrap* for crossed random-effects data (A. B. Owen, Ann. Appl.
Stat. 1(2):386-411, 2007, doi:10.1214/07-AOAS122; extended to more factors by Owen and
Eckles 2012, doi:10.1214/12-AOAS547). It is mildly conservative: its variance estimate
is biased upward (Owen 2007); no bootstrap is exact for crossed designs
(McCullagh, "Resampling and exchangeable arrays", Bernoulli 6(2), 2000). The earlier text cited the two-stage bootstrap
of Davison and Hinkley (1997, section 3.8), which resamples sample ids *within*
each drawn cluster (nested design) -- that is not what the code does, and the
code is not changed: the preregistration's wording "resample training seeds,
then sample ids" with "the same resampled sample ids ... jointly" describes the
crossed scheme. Percentile intervals carry no coverage guarantee for five
seeds; the preregistration reports every seed and every test set next to them.

## 5. Decision rules (preregistration section 6)

`decide_test_set(test_set, n, gino, gino_latency_s, baseline_times_s,
baseline_errors)` evaluates both rules for one test set and one lattice:

| Rule | Evaluable | Claim |
|---|---|---|
| equal runtime | `gino_latency_s` inside the frontier's time range | `gino.high < error_at_time(gino_latency_s)` |
| equal accuracy | `gino.high` inside the frontier's error range | `gino_latency_s < time_at_error(gino.high)` |

`gino` is the bootstrap summary of GINO's IQM `rel_l2` on that test set;
`gino.high` is its upper interval bound. `gino_latency_s` is GINO's median
latency per sample at batch size 1 (section 1).

**Binding to the preregistered statistic (amendment 2026-10-20, review
finding F-E1).** The rules are defined on the upper **95 %** bound of the IQM
from the **10 000**-resample two-stage bootstrap (preregistration sections 5
and 6). `decide_test_set` therefore accepts `gino` only with
`confidence == 0.95`, `n_resamples == 10000` and `proportion == 0.25`
(module constants `PREREGISTERED_CONFIDENCE`,
`PREREGISTERED_BOOTSTRAP_RESAMPLES`, `PREREGISTERED_IQM_PROPORTION`, which are
also the defaults of sections 1 and 4), over all `n_seeds == 5` seeds and
`n_samples == 500` samples of the test set (`PREREGISTERED_SEEDS`,
`PREREGISTERED_TEST_SAMPLES`; preregistration [D2], [D3]), with finite
`0 <= low <= point <= high`; the values are compared as Python numbers (so
`np.float32(0.95)` is not 0.95) and the rule uses the validated upper bound,
not a second read. Anything else raises `DecisionInputError` (a `ValueError`)
before a rule is evaluated. **Amendment 2026-10-20 (second review, Equalita
R2):** with honest labels, a summary over 3 of 5 seeds or 20 of 40 samples had
turned `H0` into `advantage`; the seed and sample counts are now bound. Not
bound by `decide_test_set`: provenance — a summary computed at another level and
relabelled is still accepted (issue #82). **Amendment 2026-10-21 (GPT-6
HEX-P1-01):** validated labels do not replace measured provenance:
`dataclasses.replace(summary, low=0.001, point=0.001, high=0.001)` keeps every
label and turned `H0` into `advantage` at 3b041db. `decide_test_set` is
therefore a **diagnostic low-level helper**; its `to_dict()` carries
`"grade": "diagnostic"` and is never a preregistered decision. The
decision-grade entry is `decide_preregistered` (section 5a). A percentile interval is not guaranteed to contain
the point estimate; a run where it does not is refused rather than decided
(fail-closed; the review searched 6 800 designs and found no case). Before
this amendment a summary at confidence 0.5 or with one
resample was evaluated and could turn `H0` into `advantage` on the same data.
`DecisionSummary.to_dict()` carries the summary under `gino`, so the
confidence level, the resample count and the trimming proportion stand next to
the verdict.

Not evaluable, with the reason recorded and **no claim**:
- the latency lies outside the frontier's time range (no extrapolation);
- the error lies below the frontier's smallest error: **baseline floor**, no
  speed claim;
- the error lies above the frontier's largest error: no extrapolation.

**Which range counts (amendment 2026-10-20, review finding E3).** The
preregistration's "measured range" (section 6) is read as the range of the
**Pareto-efficient part** of the measured curve, in time for the
equal-runtime rule and in error for the equal-accuracy rule. A dominated point
can lie outside that range (a slow point with a large error); it does not
widen the range in which a rule is evaluable. This is the narrower and
therefore conservative reading; the behaviour is unchanged. The reasons name
the frontier range and, next to it, the range of all measured points.

The verdict is `advantage` if at least one rule claims, otherwise `H0` (no
advantage). Each rule's verdict, reason and the numbers it used are returned.
A verdict names its test set and its `N` and extends to nothing else.

**Coverage, and an H0 without a comparison (amendment 2026-12-31, external
review of the Phase 1 coverage).** A clarification: no rule, threshold, test
set or verdict changes, and the preregistration stays a DRAFT.

- *Two kinds of H0.* `H0` says that no rule made a claim. If at least one rule
  was evaluable, it is an H0 after a comparison: no advantage was measured. If
  no rule was evaluable, no rule compared anything, and the H0 does not measure
  the absence of an advantage. It can still hide a disadvantage: an operator
  slower and less accurate than every point of the baseline curve also lands
  here. Read its error and latency next to the curve. Neither kind shows that GINO and the baseline are equivalent; the rules
  test for an advantage only. The record keeps the two apart by `evaluable` and
  `reason` of each rule; the run report repeats them per test set
  (`spec/PHASE1_RUN_v1.md` section 7d). Whoever reports an `H0` names its kind.
- *Per rule.* A latency beyond the slowest point of the front makes the
  equal-runtime rule not evaluable. The equal-accuracy rule remains evaluable
  if the bound lies in the front's error range; it then compares and cannot
  claim, because every time of the front is below the latency. "Outside the
  time range" is therefore not the same as "nothing compared".
- *Known values are pilot data.* `results/2026-12-30_phase1-design_reach.json`
  (source 7cece8b) holds, for five lattices and the eight configurations
  G1-G8 of the D4 grid, the baseline error at GINO's latency. It was measured
  with random weights, on pilot ids, on a Linux container that is not the D5
  machine. It serves planning only: none of its values enters a decision or
  stands in for a value missing in a run.
- *Coverage is no probability of success.* In that file the latency lies inside
  the front's time range for 3 of 8 configurations on `id` (G4, G5, G6), 1 of 8
  on `resolution_ood` `N = 16` (G2) and 8 of 8 on each of `N = 64`, `N = 128`
  and `composite_ood` `N = 32`: 28 of 40. This counts where the equal-runtime
  rule can compare, not how often GINO wins. It is one of four runs; the others
  had 8, 7 and 8 on `id` and 0, 0 and 2 on `N = 16`
  (`results/2026-12-30_phase1-run_r3_local-gate.log`, part E). G1-G8 are model
  configurations, not groups of observations, and not independent: G1/G2,
  G3/G4, G5/G6 and G7/G8 differ in the learning rate only, on which no latency
  depends. Yet G4 is inside on `id` and G3 is not, G2 on `N = 16` and G1 is not:
  at the end of the front the scatter of the timing decides.
- *Missing values stay missing*, with the reason. They are not set to zero, not
  extrapolated, and not taken from another lattice, test set, configuration or
  pilot run. `id` and `composite_ood` are two test sets although both have
  `N = 32`.
- *Every test set is reported on its own.* A registered run selects one
  configuration by its validation error and decides for that one alone, once
  per test set and lattice; there is no pooled verdict. A statement over all
  eight configurations is not among its results. Whoever makes one, for
  planning or from an additional measurement, needs eight evaluable comparisons
  on the lattice in question, and otherwise names the missing ones.

## 5a. Decision-grade entry from raw errors (amendment 2026-10-21, GPT-6 HEX-P1-01)

`decide_preregistered(test_set, n, errors, sample_ids, seeds, run_manifest,
gino_latency_times_s, baseline_curve)` is the only entry
whose result is a preregistered decision. No parameter accepts a summary of
GINO's errors. The baseline curve does enter as summaries, one
`CostAccuracyPoint` per `steps` (section 2). Each point carries its own
measurement coordinates, which are checked below; its values are not
recomputed (claim boundary).

- `test_set` is one of the registered sets of preregistration section 2
  (`PREREGISTERED_TEST_SETS`): `id` (triangle, `N = 32`, ids
  `100000..100499`), `resolution_ood` (triangle, `N = 16, 64, 128`, same ids),
  `composite_ood` (torus, `N = 32`, ids `200000..200499`); `n` must be one of
  its lattices.
- `errors` is GINO's raw `rel_l2` table `[5, 500]` of that set and lattice,
  finite and `>= 0`; row `i` belongs to `seeds[i]`, column `j` to
  `sample_ids[j]`. `seeds` must be the registered training seeds `0..4`, the
  ids exactly the registered ids of the set.
- `run_manifest` is the output of `build_run_manifest` (section 7); it is
  rebuilt from its own fields and must match its `manifest_sha256`, and its
  seed set must equal `seeds`. Its content must hold what the preregistration
  fixes (Equalita R3 F2, amendment 2026-10-21), else `DecisionProvenanceError`:
  every `split_ids` id in the train pool `0..1999` (preregistration section 2,
  which keeps the test ids out of the split); a `datasets` digest under the
  name of the decided test set (section 2 "Recording", section 7); the
  preregistration `sha256` equal to `file_sha256` of
  `spec/PREREGISTRATION_PHASE1_v1.md` in the repository (section 7); hardware
  `cuda` = `False` and `dtype` = `"float32"` (section 4 same CPU machine,
  section 3 float32, D5 CPU without GPU); hardware `amp` present and `False`,
  and `autocast`, where present, `False` (Equalita R4-F3, amendment
  2026-10-21: preregistration :103 float32 for training, :122 and :228
  dtype/AMP go into the manifest; other spellings of mixed precision are not
  recognised, owner decision R4-F5); backend `neuraloperator` = `"2.0.0"`
  (D7). Not checked, because the preregistration does not fix it: the machine
  name (D5 open), the file behind `metric_spec_sha256` (preregistration "the
  instrument spec" vs. section 7 here), the exact 1800/200 split, the torch
  version.
- `baseline_curve` is the tuple (or list) of `CostAccuracyPoint` returned by
  `baseline_cost_accuracy_curve`; anything else, including the former two
  float lists, a subclass of the point or its `to_dict`, raises `TypeError`.
  Every field of every point is read once into a plain `int`, `float` or
  `str` (Equalita R5-F3: a coordinate read twice let an `int()` that changes
  between the reads be checked as 32 and recorded as 64); the checks and the
  record use only this copy. Types and plausibility first, else
  `DecisionInputError` (R5-F4): every number finite; `dt`, `kappa`,
  `t_final`, `rtol`, mean `rel_l2` and median time `> 0`; median `rel_l2`,
  `rel_h1`, `rel_max` and `cg_iterations_mean` `>= 0`; `wall_time_ci_s` a pair
  with `0 <= low <= high` (whether it contains the median is not required:
  the percentile bootstrap does not guarantee it). Then every point is checked
  by its own coordinates, in this order, else
  `DecisionInputError` naming the first deviating coordinate (Equalita R4-F1):
  the `steps` of the points, in order, are exactly `1, 2, 4, 8, 16, 32, 64`
  (preregistration :134-137; a subset, another grid or another order is
  another frontier: R3 F1 found the genuine points for steps `{1, 64}`, R4-F1
  the genuine curve on steps `(1, 8, 16, 24, 32, 48, 64)` reaching
  `advantage`); every point's `n` is the decided lattice (:134-135; R4-F1: the
  genuine `n = 64` curve under `n = 32` reached `advantage`); its `n_solve` is
  `k n` for the registered refinements `_REGISTERED_REFINEMENTS`, one block of
  the seven `steps` per `k` in that order (amendment 2026-11-05, D-T1-2,
  section 2a; owner decision 2026-11-08, ADR-003 E1 = A: `k` in `1, 2`, so 14
  points, `n_solve = n` then `n_solve = 2 n`); its `scheme` is `"cn"` (a Richardson point is
  reported, never decided) and its `prolongation` is `"none"` for `k = 1`, else
  the registered `"linear"` (an `"exact"` oracle initial condition is refused:
  the model never sees it); its `domain` is
  the test set's domain in the lattice's spelling; the settings it was
  computed with are the registered ones (Equalita R5-F1: the genuine curve
  solved with `kappa = 2` or `T = 0.02` against the registered truth reached
  `advantage`, and for `kappa` its record was indistinguishable from a
  registered run): `kappa = 1` and `t_final = 0.01` ([D1], preregistration
  :51-55), `dt == t_final / steps` exactly (the producer's own division),
  `task_config_sha256` the digest of `HeatOperatorTaskConfig(domain=...)` of
  the test set's domain (the whole [D1] configuration), `rtol = 1e-12` (the
  tolerance of `mechanistic_baseline` as verified; the preregistration names
  the method at :128-133 but writes out no tolerance, owner question),
  `warmup = 3` and `repeats = 10` (:145), `timing_protocol_sha256` the
  digest of `TimingProtocol()` and `clock = "time.perf_counter"` (the wall
  clock of section 1; a slow fake clock would make the baseline look slow);
  its `sample_count` is 500
  (:62-68 [D3], :136 "on the same test inputs") and its `timed_samples` 50
  (since 2026-12-29; before, any number from 1 to 500). No time and no error may repeat: the same two points
  copied to seven would keep the chord. This catches only the literal
  repetition; copies shifted by one ulp or `1e-12` and chord points pass
  (Equalita R4-F2, see the claim boundary). `provenance` is written from the
  checked points, never from the registered grid or the `n` argument:
  `baseline_points` (every point with all its fields), and derived from them
  `baseline_times_s`, `baseline_errors`, `baseline_steps` and `baseline_n`
  (the sorted list of the points' lattices), `baseline_n_solve`,
  `baseline_prolongation` and `baseline_scheme` (per point, in order;
  amendment 2026-11-05).
- `gino_latency_times_s` are the timed calls, shape `(50, 10)`: the first 50
  test inputs, the ones the baseline is timed on (owner decision 2026-12-29;
  before, `(10,)` and any number of samples passed), with the preregistered 10
  measured repeats each (`TimingProtocol().repeats`, section 1, HEXA-TIM-01).
  Any other shape raises `DecisionInputError`. The
  latency is their median, as for `median_wall_time_s` of the baseline.
  Limit: the 3 warm-up runs are untimed and leave no trace in these numbers, so
  they are not checked here; binding them needs a pipeline attestation of the
  timing run (open, see `provenance["authenticity"]`).

Rows and columns are sorted by seed and sample id (C order), the bootstrap and
the IQM are computed with the preregistered settings of section 4, and both
rules of section 5 are applied. A violation of any check listed in this
section raises `DecisionInputError` (registration) or
`DecisionProvenanceError` (manifest) before a rule runs. Only these checks
are made: what the list names as not checked, the latency's sample ids and
batch size, the baseline curve's input identity, its machine and thread
policy, which `timed_samples` inputs were timed (claim boundary below), and
the authenticity of all numbers are not. The baseline's horizon and timing
protocol are checked since R5-F1 (list above).

The result `PreregisteredDecision` serialises (`to_dict`) to a record with
`"grade": "preregistered"` (only under an approved text, see the end of this section), the verdict, both rules, the summary, and
`provenance`: SHA-256 of the canonical raw bytes (little-endian float64, C
order, `-0.0` as `0.0`, shape header), of the sample ids and of the latency
calls; the baseline curve values; the seed list; the run manifest digest with
the git SHA, preregistration, dataset digests, backend and hardware. The
record carries `record_sha256` over its canonical JSON; `to_dict` recomputes it
and refuses a decision whose fields were replaced afterwards.
`verify_preregistered_decision(record, **raw)` checks the self-digest, then
recomputes the record from the raw data and refuses any difference.

**Claim boundary.** The self-digest protects against drift and against an
edited summary, verdict or digest. It does not protect against a forger who
fabricates the raw table itself: such a record is consistent with the
fabricated bytes and only its `raw_errors_sha256` differs. `provenance`
therefore states `"authenticity": "unattested: ..."`. An independent review
needs, in addition, a signature over the raw bytes or an authentic pipeline
attestation (GPT-6 fix step 4; not implemented, owner decision). The same
holds for the baseline curve: its points enter as values with coordinates and
are bound in the record, but `verify_preregistered_decision` does not rerun
`baseline_cost_accuracy_curve`; a reviewer reproduces the errors from the
datasets named in the manifest (the solver is deterministic) and the times
only on the recorded machine. In particular (Equalita R4, self-check of the
R4-F1 fix):
- The coordinates are those the producer wrote. A caller who builds
  `CostAccuracyPoint`s by hand can put the registered coordinates on values
  measured elsewhere (a foreign-grid curve relabelled with the registered
  steps reaches `advantage`); this is a fabrication and falls under
  `authenticity`, like a fabricated raw table.
- Which 500 inputs the curve ran on is not bound: a point carries their
  count, not their sample ids or a dataset digest, so a curve on 500 other
  inputs of the same domain and lattice passes. Binding it needs an input
  digest in the point compared with the manifest's dataset digest per
  `(test_set, n)` (R4-F4, owner).
- Corrected 2026-10-21 (Equalita R5-F2): this list said that `dt`, the
  solver tolerance and the baseline's warm-ups and repeats were "recorded,
  not checked". `dt` was recorded but not compared with the preregistration;
  the tolerance, the warm-ups, the repeats and `kappa` were not in the record
  at all. Since R5-F1 they are carried, checked and recorded (see the list of
  checks above).
- The machine and thread policy are not checked. The preregistration requires
  GINO and the baseline on the **same CPU machine and thread policy** (:141)
  with the thread counts in the manifest (:144). Neither side carries a
  machine identity the function could compare: the baseline point has none,
  the GINO latency calls are bare numbers, and the manifest's `hardware`
  block is the GINO run's, of which only `cuda`, `dtype` and `amp` are fixed
  (D5 open). A stamp written by the caller would be self-declared, i.e. the
  `authenticity` class. Equalita R5 saw the baseline times of two curves in
  one process differ by a factor 2 to 4 under load, enough to flip a verdict:
  the time axis holds only for the recorded run conditions (owner question).
- `timed_samples` decides which inputs are timed (the first k, :69) and so
  `median_wall_time_s`. Equalita R6-F2 (a caller may time a cheaper subset)
  is closed for the baseline since 2026-12-29: the preregistration fixes 50 and any other
  number is refused. That the first 50 were timed is the producer's
  statement. The same number and the same limit hold for GINO's latency since
  the addendum of 2026-12-29: 50 rows are required, which inputs they are is
  the caller's statement.
- Copies shifted by one ulp or `1e-12` and chord points pass the repeat check
  (R4-F2); only a recomputation of the errors or an attestation of the times
  closes that.

**Format change (2026-12-30):** `provenance` gains `preregistration_status`, the status line of the
preregistration file (`preregistration_status()`: `DRAFT` or `APPROVED <YYYY-MM-DD>`; a missing, second or
otherwise worded line raises `DecisionProvenanceError`). The grade is `"preregistered"` only for `APPROVED`,
else `"draft"`; `spec/PHASE1_RUN_v1.md` section 7 gives the exact form of an approval. Before, a DRAFT with a matching digest gave the grade `"preregistered"`. Verdicts and rules are
unchanged; no Phase 1 record exists yet.

**API change (2026-10-21):** callers that took `decide_test_set(...).to_dict()`
as the decision must call `decide_preregistered` with the raw table instead;
`decide_test_set` keeps its signature and verdicts, and its record gains
`"grade": "diagnostic"`.

**API change (2026-10-21, Equalita R4-F1, breaking):** `decide_preregistered`
and `verify_preregistered_decision` take `baseline_curve` (the
`CostAccuracyPoint` tuple) instead of `baseline_times_s` and
`baseline_errors`; the old keywords raise `TypeError` (unexpected keyword),
bare lists raise `TypeError`. `CostAccuracyPoint` gains the required last
field `domain`. Run manifests for a preregistered decision need hardware
`amp = False` (R4-F3). The record gains `provenance["baseline_points"]`;
`baseline_n` is now a list (the points' lattices). `decide_test_set` (the
diagnostic helper) keeps the float lists. Whether the API stays so is an
owner decision (Equalita R4 owner question 2); this form fails closed.

**API and format change (2026-10-21, Equalita R5-F1/F3/F4, breaking):**
`CostAccuracyPoint` gains eight required fields after `domain`: `kappa`,
`t_final`, `task_config_sha256`, `rtol`, `warmup`, `repeats`,
`timing_protocol_sha256`, `clock` (a construction without them raises `TypeError`);
`TimingProtocol` gains `digest()`. `baseline_cost_accuracy_curve` keeps its
signature and writes them. `decide_preregistered` refuses curves computed
with other settings than the registered ones (other `kappa`/`T`/task
configuration, `rtol != 1e-12`, a timing protocol other than
`TimingProtocol()`, a clock other than `time.perf_counter`), a `dt` that is
not `t_final / steps`, negative record fields and an inverted interval. The
record's `baseline_points` entries gain the eight fields, so a record written before this change does not verify
against the new code. `decide_test_set` is unchanged.

**API and format change (2026-11-05, D-T1-2, breaking):** `CostAccuracyPoint`
has the new fields `n_solve`, `prolongation` and `scheme` (no defaults, so a
construction from before fails loudly); its `to_dict`, the decision record's
`baseline_points` and the new `provenance["baseline_n_solve"]`,
`["baseline_prolongation"]`, `["baseline_scheme"]` carry them, so a record
computed before this change does not verify against the new code (no Phase 1
record exists yet). `baseline_cost_accuracy_curve` takes `refinements`
(default `(1,)`, the former behaviour), `prolongation` (default `"linear"`),
`coefficients` (only read for `"exact"`) and `richardson` (default `False`);
for the defaults the values of every former field are unchanged (test: `k = 1`
is the unrefined curve bitwise).

**Registered producer (2026-12-03, follow-up of ADR-003 E1):**
`registered_baseline_curve(config, u0, truth, lattice, timed_samples=50)`
(default 50 since 2026-12-29, before `None` = all)
calls `baseline_cost_accuracy_curve` with every setting the preregistration
fixes (steps grid, refinements `(1, 2)`, `"linear"` prolongation, plain
Crank-Nicolson, `rtol = 1e-12`, `TimingProtocol()`, `time.perf_counter`) and
exposes none of them. The general producer keeps `refinements=(1,)` as its
default; a default call yields the seven evaluation-lattice points, which the
decision refuses since E1. No behaviour of an existing function changes.

## 5b. Refinement sensitivity of a decision (amendment 2026-12-03, ADR-003 E1d; DIAGNOSTIC)

**Why.** Between two measured points the baseline is the straight log-log
line (section 3). A refined point that no measured point dominates, but that
lies above the chord of the `k = 1` points, joins the front and raises it
there. More baseline points can then turn `H0` into `advantage` inside the
range the `k = 1` block already decided (review of PR #116, finding F3;
reproduced in `results/2026-12-02_e1-chord-lift.log`). ADR-003 E1d asks, as
long as the owner has not decided otherwise, that every such lift is reported
with both verdicts (option A). This section is that report. **It changes no
rule:** the verdict of `decide_preregistered` stays the only registered one.

**What.** `refinement_sensitivity(**raw)` takes the keyword arguments of
`decide_preregistered`, runs the decision first (every check of section 5a
applies) and reads the decision's checked points. The result
(`RefinementSensitivity`, `to_dict()` marked `"grade": "diagnostic"`, bound to
the decision by `decision_record_sha256`) holds:

1. **Fronts.** Both rules on the Pareto front of each registered block alone
   (`"k=1"`, `"k=2"`) and on the front of all blocks (`"all"`). The last one is
   the registered decision. An internal tripwire compares it with the decision
   record (`DecisionProvenanceError`); no input reaches that refusal, it guards
   against a later change of one of the two code paths.
2. **Guarded readings** (strictest). Each rule on the smallest baseline value
   that is defined among several fronts, **and only where the registered rule
   is evaluable**. A guarded rule claims exactly when the registered rule and
   every other front on which the rule is evaluable claim. A guarded reading
   can therefore remove an `advantage`, never add one.
   - `"reference_or_all"`: the `k = 1` front and the front of all blocks. This
     is option B of E1d as the ADR words it (B1).
   - `"every_front"`: all three fronts. Same guard, without singling out
     `k = 1` (B2).
   `extended_domain` marks a value that exists although the `k = 1` front has
   none (what E1 is for: decidable where the evaluation lattice alone is not).
   `basis` names the front that gave the value; a tie names `k = 1`.
   *Correction 2026-12-03 (independent review, finding 1):* the first version
   evaluated a guard wherever any of its fronts was evaluable. The front of all
   blocks is not evaluable exactly where the baseline is strong (latency behind
   the end of the front; bound above the error of the fastest point), so a
   dominated block alone made the guard claim what the registered rule refuses.
   Measured on the first version: 14 of 1600 guarded rules in the seeded sample.
3. **Context readings** (another reading of "between two measured points";
   only where the registered rule is evaluable; `attained_points` is never
   stricter than the registered value, `block_envelope` lies on either side).
   - `"block_envelope"`: log-log interpolation inside one block only, the
     smallest value over the blocks. The in-block chord joins two runs of the
     same solver on the same lattice; where an integer step count lies between
     them it is a candidate for a run, **not a measured one** (the registered
     grid 1, 2, 4, ... has none between 1 and 2; the pilot errors are not
     log-linear in the step count, and F3 is itself a point 1.53 times above a
     chord). A chord between a `k = 1` and a `k = 2` point has no such
     candidate. Behind a block's slowest
     front point its floor stays reached; above its coarsest error its fastest
     point suffices.
   - `"attained_points"`: measured points alone, no interpolation (the
     attainment surface of Fonseca and Fleming 1996: the best measured point
     that is no slower, or no worse, than GINO). The only reading without an
     assumption about unmeasured runs.
   Per rule: `every_front <= block_envelope <= attained_points` and
   `every_front <= registered <= attained_points`, **up to the rounding of
   `exp(interp(log))`**: two chords through the same point can differ by an ulp
   or two there (review round 2, F1; largest relative excess found 4.4e-16).
   Beyond an adjacent knot no interpolated value lands since the clamp of
   2026-12-29 (section 3), which closes the owner note of ADR-003 E1d. `block_envelope` lies on
   either side of the registered value: below it where a block lifts the front
   (F3 and its mirror), above it where the front of all blocks is a chord
   between two blocks.
4. **Chord lifts** (`chord_lifts`, one `ChordLift` per registered block;
   `chord_lift` is the one over `k = 1`): the largest `e_all(t) / e_k(t)` over
   the common time range and the largest `t_all(e) / t_k(e)` over the common
   error range, with the abscissa of each, and both ratios at GINO's operating
   point. Both fronts are piecewise linear in log-log coordinates, so the
   maximum of the ratio is attained at a knot of one of them or at an end of
   the common range: the function evaluates those and returns the exact
   maximum, not a sampled one. `lifted` is true when a ratio exceeds
   `1 + 1e-12` (rounding floor of `exp(interp(log))`, a few ulps; the ratios
   themselves are reported as computed, capped at the largest float so the
   record stays strict JSON). `None` when the fronts share no range.
5. `guards_agree`: false as soon as a guarded reading differs from the
   registered verdict. `interpolation_robust`: false as soon as any guarded or
   context reading does. Such a decision is reported with all readings. The
   verdict of one block alone is context, not a criterion: a block that is
   weaker everywhere grants `advantage` on its own while the front of all
   blocks ignores it (test: the dominated block).

**Measured (tests, synthetic curves; no T1 data, no trained model).**
- F3: `k = 1` errors `0.4 / t`, GINO at 3.92 s with upper bound 0.153, refined
  point (3.92 s, 0.156). Registered verdict `advantage`, `k = 1` alone `H0`,
  both guarded readings `H0`, error ratio 1.53 at 3.92 s.
- Mirror case: a `k = 1` point above a chord of the `k = 2` block. `k = 1`
  errors `0.68 / t`, `k = 2` points at `1.5 t` with `0.561 / t'`, GINO at 4 s.
  The front of all blocks reads 0.17 at 4 s (the `k = 1` point), the `k = 2`
  front alone 0.140. Registered verdict `advantage`, `"reference_or_all"` also
  `advantage`, `"every_front"` and `"block_envelope"` `H0`; the lift over
  `k = 1` is not raised, the lift over `k = 2` is (1.21). Option B as worded
  in the ADR does not cover this direction; `"every_front"` does.
- Guard where the registered rule is not evaluable (the two counterexamples of
  the review): both guarded readings refuse, the dominated block's value stays
  visible in `values`.
- Chord between two blocks: `k = 1` saturates at (4 s, 0.1), `k = 2` is
  dominated up to 5 s and reaches 0.02 at 17 s. At 12 s the registered value
  is 0.029 (on the chord), the block envelope 0.043, the best measured point
  0.1. A GINO with bound 0.038 is `H0` under the registered rule and under
  both guards, `advantage` under both context readings;
  `interpolation_robust` is false.
- Controls: dominated block (every ratio exactly 1.0), point below the chord
  (ratio below 1, `basis` = `"all"`), GINO beyond the `k = 1` range (guarded
  rule evaluable, `extended_domain`), all-zero error table, overflowing ratio.
- 400 seeded curves each: a guard never adds a claim and is never weaker than
  the registered value (directions counted separately); the ordering of item 3
  holds and `block_envelope` occurs on both sides. 60 seeded curves: the
  reported maximum bounds 4000 log-spaced samples per axis.
- Pilot r2 (`N = 32`, committed points, baseline only): no lift over either
  block. The front of all blocks is `k = 1, k = 1, k = 1, k = 1, k = 2, k = 2,
  k = 2`; the one chord between the blocks spans 43.9 % (triangle) and 47.6 %
  (torus) of the front's log-time range, and the registered value there is up
  to 1.36 (triangle) and 1.06 (torus) times stricter than the block envelope
  (largest of 2000 log-spaced abscissae on the chord, not an exact maximum)
  (`results/2026-12-03_e1d-sensitivity-r2_local-gate.log`).
- Pilot on eight lattices, five of them registered (2026-12-04,
  `scripts/oracles/e1d_refinement_sensitivity_pilot.py`, every run source
  bound): per domain and `N` in 16, 32, 64, 128, 50 pilot samples (10 timed)
  through `registered_baseline_curve`. Five of these eight (domain, `N`) pairs
  are registered (triangle 16, 32, 64, 128, torus 32). Dataset seed 1 on all
  eight (`results/2026-12-04_e1d-refinement-sensitivity-pilot.json`, re-read
  with the corrected oracle in `..._reread.json`), a repeat of seed 1 and
  seeds 2 and 3 for `N` = 16, 32, 64 (`results/2026-12-04_e1d-pilot_*.json`).
  Each curve is read by the reading core of this report
  (`_sensitivity_readings`), also over a grid of 2346 hypothetical GINO
  outcomes (51 latencies 1e-4..10 s x 46 bounds 1e-5..10^-0.5).
  - No lift over either block in any of the 26 curves. Errors are
    deterministic, times are not: a repeat moves a median by a factor
    0.81-1.10 (at most 1.24 = 1 / 0.81) and two points of one lattice against
    each other by at most 1.34; the 95 % bootstrap interval of one median
    reaches from -29 % to +36 %. Computed on the stored points, a lift needs
    the whole `k = 2` block to get cheaper against `k = 1` by a factor
    2.6-6.6 (1.60-2.57 per point, spread both ways); a dearer `k = 2` gives
    none up to a factor 40; no corner of the box `[1/1.5, 1.5]^14` lifts.
    With every time multiplied by an independent log-uniform factor in
    `[1/f, f]` (seeded, 2000 draws per step of 1.1, 1.25, 1.5, 2, 4) no draw
    lifts up to `f = 1.5`, 0-47 draws lift at `f = 2`, 53-411 at `f = 4`.
    These margins hold for this machine's cost ratio between `k = 2` and
    `k = 1`; they say nothing about another machine or solver.
  - The guarded readings remove no claim in any cell (they cannot add one, by
    construction). That follows from "no lift" and is no second finding: on these data the registered rule and both guards cannot
    be told apart.
  - The front is always one `k = 1` block followed by one `k = 2` block. The
    chord between them spans 31.7-57.1 % of the front's log-time range; the
    measured points lie up to `e0 / e1` = 1.29-1.47 (triangle) and
    1.004-1.08 (torus) above the registered value there, depending on the
    seed.
  - `interpolation_robust` is false in 14-38 cells of the eight maps of the
    first run (12-48 over all 26 maps; 1.1-2.1 % of the cells of the first
    run where the registered rule is evaluable), each
    time because a context reading turns a registered `H0` into `advantage`.
    Only 0-9 of them sit on the chord between the blocks (`"block_envelope"`
    itself turns 0-9); the others sit on a chord inside one block, where only
    `"attained_points"` disagrees. The context readings read only where the
    registered rule is evaluable, so this does not count what a block
    envelope with its own domain would turn.
  - Cell counts depend on the grid (step 1.259 against a band 1.00-1.08 thick
    on the torus: a grid row hits it or misses it) and move with the timing
    (repeat of seed 1: 14 -> 23 cells on torus 16 at bitwise equal errors).
    The grid-free form is the log-log area between the registered front and a
    reading, in square decades: 0.17-0.40 for the measured points, 0.0005-0.075
    for the block envelope; the repeat moves the first by at most 4 % and
    the second by at most 11 %. Neither is a probability, and the areas move
    with the dataset seed (block envelope on torus 16: 0.0094, 0.0082,
    0.0005 for seeds 1, 2, 3).
  - The `N = 32` errors and the dataset digest equal the committed pilot r2
    bitwise. Pilot ids, 50 samples, this machine's times, hypothetical GINO
    side: not a Phase 1 result.
  - Three more readings of the same stored points (oracle v3, 2026-12-05,
    `results/2026-12-05_e1d-pilot-v3_*.json`, source bound to 69f392a,
    nothing measured anew; an independent review reproduced every stored
    number from the points and corrected the first wording):
    (1) the margin of "no lift" is computed by the oracle itself (`lift_margin`)
    and tested against a closed form, with this machine's cost ratio beside it
    (`k = 2` costs 1.9-10.6 times `k = 1` at equal step count);
    (2) the mixture line: using one of two measured configurations on a part of
    the samples and the other on the rest attains, in mean error and mean time,
    the straight line between their points. The registered log-log chord lies
    below it. Computed between neighbouring front points, 37-47 % of the area
    between the registered front and the measured points lies below the
    mixture line too (a registered `H0` there rests on a value neither a point
    nor a mixture of the two neighbours attains), 53-63 % above it. In 3 of
    the 26 curves the front is not convex in linear coordinates and a mixture
    of two points further apart reaches below the registered front (one-off
    computation in the gate log, not in the oracle). On the chord between the
    blocks the mixture line is at most 7-12 % (triangle) and 0.1-2 % (torus)
    above the registered value, and 55-78 % of the band a block envelope would
    turn lies above the line if mean times equal the stored medians; with
    every mean time 5 % above its median that share is 49-71 %, with 10 %
    43-65 %, with 25 % 30-50 % (on the triangle below one half in 3, 9 and 13
    of 13 curves). The line holds for means. Under the registered statistic
    (median time, mean error) a mixture is no meaningful comparison at all: a
    little more than half of the samples on the faster configuration gives
    its median time and about the mean error of both. The registered family
    holds single configurations. This is context, not a rule;
    (3) a block envelope read with its own domain (floor held behind the
    slowest front point, fastest point above the coarsest error) adds 96-873
    cells per map outside the registered domain against 0-9 inside and removes
    none. Both regions are unbounded: the count measures the window of the
    map, and the domain would have to be decided with the reading.
    Amendment 2026-12-05 (ADR-003 E1d decided: A; oracle v4, nothing measured
    anew, no rule changed): every baseline point now carries
    `mean_wall_time_s` beside its median (section 2), the oracle stores it per
    point and gives per case the range of mean over median, so the next run
    measures the factor reading (2) had to assume. A v4 measurement without a
    finite positive mean in every point fails its checks; reports of v1 to v3
    are re-read without that check. B3 is re-assessed on such a run, by the
    owner, not by the oracle.
    Amendment 2026-12-10 (ADR-003 E1d, follow-up of decision A; oracle v5;
    no rule, threshold or registered value changed): the four runs of
    2026-12-04 were measured again with the same arguments and mean times
    (`results/2026-12-10_e1d-pilot-v4_*.json`, oracle v4 bound to b447e39,
    26 curves; dataset digests and every error bit for bit those of
    2026-12-04, fronts equal; a first attempt of run (a) was stopped by a
    job time limit and measured again in full, its log kept) and read with
    oracle v5 at one commit (`results/2026-12-10_e1d-pilot-v5_*.json`).
    Mean over median per point 0.926-1.160 (triangle) and 0.968-1.118
    (torus); at the two front points of a chord between the blocks
    0.956-1.089 and 0.974-1.054. v5 adds two readings: (4) the mixture line
    through the two neighbouring front points at their measured mean times,
    read as a time budget (the best mixture with mean time at most t;
    nothing counted before the first mean); with every mean f times its
    median it equals reading (2) at f; (5) the lower convex hull of all 14
    points at their mean times (every mixture of any measured configurations
    lies on or above it). Each gives the part of the block-envelope band
    above the mixture, clipped at the registered chord, and apart the area
    where the mixture lies below the registered chord (the registered rule
    already says `advantage` there). Of the band a block envelope would turn
    between the blocks, 49.4-61.8 % (triangle, below one half in 1 of 13
    curves) and 59.9-75.0 % (torus, 0 of 13) lie above the line at the
    measured means, against 55.3-61.7 % and 60.5-78.0 % if mean equals
    median on the same runs; the hull gives the same except where the front
    is not convex (torus 16 with seed 3: 100 % of a band of 0.0005 square
    decades). Seed 1 measured twice on 2026-12-10 (6 curves): the share at
    the measured means moves by up to 11.3 points between the two runs, at
    mean = median by up to 2.2, because mean over median wanders between
    runs. Only the mixture is read at mean times; the envelope and the
    registered chord stay at median times. The comparison holds only if mean
    time is accepted as cost; the registered statistic is a median. v5 also
    decides which stored reports may lack mean times by a closed set, the
    four measurements of 2026-12-04 (sha256 of their LF bytes), and a
    `reread_of` chain verified link by link against the files of this
    repository, no longer by the report's schema label or its own
    `mean_wall_times_required` (cross-family review 1e3fa243, part 3). B3 is
    re-assessed by the owner; these numbers are context, not a rule.

**Limits.** The report shows whether a verdict depends on the reading between
measured points; it does not say which reading is right. The registered rule
stays the log-log front of all 14 points. The context readings can favour
GINO (the chord between two blocks is the stricter baseline), so they are
never a reason to upgrade a registered `H0`; they say that this `H0` rests on
a baseline value no measured point reaches and no in-block chord predicts
(an unmeasured step count could still reach it). Exact ties (GINO equal to a
measured time or error) are pinned by a test: every reading keeps the strict
inequality of the rule. Whether a
guard or another reading becomes the rule (E1d) is an owner decision and a
preregistration amendment dated before unseen data; a reading chosen after
these observations is not confirmatory evidence for it. Pilot numbers are
from `N = 32` only; `N = 16, 64, 128` are not measured.

## 6. Break-even (preregistration section 4)

`break_even_queries(training_time_s, data_generation_time_s, gino_latency_s,
baseline_latency_s)` is the smallest integer `q` with
`q * (baseline_latency_s - gino_latency_s) >= training + data`, i.e.
`ceil((training + data) / (baseline - gino))`; `None` when GINO is not faster
per query (the fixed cost is never amortised). The quotient is evaluated in
binary64 as written; only where that evaluation overflows on finite inputs (sum
or quotient beyond the float range; `ceil(inf)` raised a raw `OverflowError`)
is the count computed exactly on the given binary64 values, as an unbounded int
(HNT-R86-04, issue #82, cross-family GPT-6 R86). Wherever the float evaluation
is finite its result is unchanged. The baseline latency is the
`time_at_error` of the equal-accuracy rule, so a break-even count exists only
where that rule is evaluable. `break_even_queries` itself takes any baseline
latency (unchanged); `break_even_at_equal_accuracy(training_time_s,
data_generation_time_s, gino_upper_rel_l2, gino_latency_s, baseline_times_s,
baseline_errors)` (added 2026-10-30, issue #82) recomputes that latency from the
baseline frontier at the GINO upper error bound instead of accepting it, and
returns `None` where the equal-accuracy rule is not evaluable -- including an
upper bound of 0 (an all-zero error table, which the decision path accepts and
which lies below the positive baseline floor; Codex review of #93).

## 7. Run manifest (preregistration section 7)

`build_run_manifest(fields)` validates and digests the record of a run.
Required, each non-empty and typed:

| Key | Content |
|---|---|
| `git_sha` | 40-hex commit of the code that ran |
| `preregistration` | `{"version": str, "sha256": 64-hex}` of the preregistration file (`file_sha256`, LF-normalised) |
| `datasets` | set name -> `dataset_sha256` (64-hex) from `dataset_manifest` |
| `split_ids` | `{"train": [...], "val": [...]}`, disjoint non-negative ints |
| `backend` | name -> version string (torch, numpy, neuraloperator, python) |
| `config_digest` | 64-hex; for a Phase 1 run `phase1_config_digest(recipes, gino_config)` (`gino_training_hex_v3`, since 2026-12-29; before: `GinoPhase1Config.digest()`, which leaves the training settings out). Only the form is checked here |
| `seeds` | distinct non-negative training seeds |
| `hardware` | at least `machine`, `threads`, `dtype`, `cuda` |
| `reference_spec_ids` | the Phase 0 ReferenceSpec ids |
| `metric_spec_sha256` | `file_sha256` of `spec/HEAT_OPERATOR_TASK_v1.md` |
| `result_digests` | name -> SHA-256 (64 lowercase hex) of every result file (may be empty before results exist; each value is checked, Codex #80 2026-10-23) |
| `worktree_dirty` (optional) | bool from `source_revision()`; recorded as given (added 2026-10-30, issue #82 F-E3: `{**fields, **source_revision()}` raised "unknown manifest keys", so a dirty tree had no slot) |
| `extra` (optional) | free-form mapping |

Any other key, a missing key, a wrong type, a NaN or an empty required value
raises `RunManifestError`. Every hex digest must be the whole string: the
patterns end in `\Z`, not `$`, which also matched before a final newline
(HNT-R86-03, issue #82). The manifest carries `schema`
`hexantk_phase1_run_manifest_v1`, `protocol` `PHASE1_PROTOCOL_v1` and
`manifest_sha256` over the canonical JSON (sorted keys, no NaN) of
everything else. `source_revision()` reads the git HEAD and whether the work
tree is dirty; a dirty tree is recorded, not hidden.

## 8. Fail-closed

- every argument is type- and range-checked; invalid input raises
  `TypeError` or `ValueError` before any computation;
- non-finite inputs are rejected everywhere; a non-finite derived statistic
  cannot occur for finite inputs (means, medians, quantiles of finite data);
- no function returns `inf` or `NaN`; "not evaluable" is `None` with a
  reason. Means, medians and quantiles of finite data near the float limit
  overflowed in their intermediate sums (issue #82 F-E5: `IQM([1e308] * 3)` was
  `inf`, the median of two durations of 1.5e308 s too); since 2026-10-30 such a
  statistic is recomputed on a copy scaled by an exact power of two and scaled
  back, and only the entries whose plain evaluation was non-finite are replaced
  (per row for a row-wise statistic: rescaling every row underflowed a row of
  5e-324 to 0 next to one overflowing row, Codex review of #93), so every finite
  result is unchanged bit for bit;
- all randomness comes from an explicit seed; two calls with the same
  arguments return identical numbers.

## 9. Measured accuracy of the instruments (2026-10-19, Linux container)

- IQM equals the closed form (`[1, 2, 3, 4, 100] -> 3`, middle three);
- paired bootstrap: a degenerate design (all errors equal) gives an interval
  of zero width; a second matrix equal to twice the first gives exactly twice
  its bounds (pairing);
- log-log interpolation on `e = C t^-p` reproduces `e(t)` and `t(e)` to
  binary64 rounding at every interior point; outside the range both return
  `None`;
- the cost-accuracy sweep on a 3-sample triangle `N = 12` set reproduces
  second-order convergence in `dt` of the Crank-Nicolson baseline against
  the exact semidiscrete solution.

## 10. Limits and claim boundary

- Latency is a property of the machine, the thread policy and the dtype
  recorded in the manifest, never of the method.
- The frontier interpolation is a convention (log-log linear); the
  preregistration fixes it before any run so it cannot be chosen after.
- The percentile bootstrap is a description of the five seeds' variability,
  not a frequentist guarantee.
- Nothing here is fitted to, tuned on, or scored against T1 data; the tests
  use synthetic numbers and the verified mechanistic baseline.

## 11. D4 decision support: float-order stability of a radius graph (amendment 2026-10-21, GPT-6 HEX-P2-02)

Two instruments for the owner's D4 choice; they decide nothing and change no
preregistered threshold and not the adapter's tie band (`1e-6 r`).

- `cdist_rounding_margin(radius, *, max_point_norm, unit_roundoff=2**-24,
  input_abs_error=0)` returns the relative margin `m` such that every pair with
  `|d - r| > m r` is decided `d <= r` as in exact arithmetic by the matmul path
  of `torch.cdist` (`s = [-2x, |x|^2, 1] . [y, 1, |y|^2]`, then `sqrt`), for
  every summation order: `|s_hat - s| <= gamma_6 (2R)^2` (Higham 2002, eq. 3.5
  and lemma 3.3), a relative `u` for the square root and for the radius cast
  to the working dtype, and `input_abs_error` for the rounded coordinates.
- `radius_graph_stability(min_relative_margin, *, budget_relative,
  frozen_order_flips=None)` returns `stable` only if the margin strictly
  exceeds the budget and no flip was measured on the frozen order (flips > 0
  contradict the budget: `refused`, Equalita R3 F4), `frozen_order_required` if
  not but the candidate was
  measured flip-free (`frozen_order_flips == 0`) on the one frozen
  hardware/kernel order the run manifest must then pin, and `refused`
  otherwise. Equality is not stable; NaN or inf raise `ValueError`.

The budget is fixed before candidates are compared; choosing it after seeing
the margins would be the post-hoc widening the review excludes. Tests: closed
forms, an emulation of 48 summation orders as an independent oracle (positive
and negative control), and the committed survey
`results/2026-10-20_gino_radius_tie_survey_float32-graphs.json` (measured errors
below the bound; no tie-free candidate clears it, `spec/GINO_ADAPTER_PHASE1_v2.md`
amendment 2026-10-21).

References: McGreivy and Hakim, Nat. Mach. Intell. 6:1256 (2024), rules 1-2
(equal accuracy, equal runtime, no weak baseline); Agarwal, Schwarzer,
Castro, Courville and Bellemare, NeurIPS 2021 (IQM, stratified bootstrap);
Owen, The pigeonhole bootstrap, Ann. Appl. Stat. 1(2):386-411 (2007)
(crossed designs; replaces the earlier citation of Davison and Hinkley 1997,
section 3.8, nested two-stage resampling -- issue #82); Efron and Tibshirani 1993,
chapter 13 (percentile interval).
