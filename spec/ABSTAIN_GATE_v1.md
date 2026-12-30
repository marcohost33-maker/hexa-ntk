# Conformal ABSTAIN Gate v1

**Version:** 1.0  
**Status:** PROPOSED instrument, active after merge. Not part of
`PREREGISTRATION_PHASE1_v1.md`: whether T1 or a later phase uses it is an owner
decision (section 12), and no registered rule, threshold or value changes with it.  
**Scope:** deciding per query whether a learned operator may answer or must hand
the case to the numerical reference solver, with a stated statistical guarantee.
No trained model, no physics result.  
**Implementation:** `src/toolkit/abstain_gate_hex_v3.py` (numpy only), tests in
`src/toolkit/test_abstain_gate_hex_v3.py`, input check in
`scripts/oracles/abstain_gate_input_check_oracle.py`.

## 1. Purpose

A surrogate (GINO, GAOT, any neural operator) is only useful in a building or
simulation workflow if it says when it does not know. The gate turns a novelty
score into ACCEPT / ABSTAIN with a guarantee on false abstention for
in-distribution cases, and the evaluation reports what the gate costs and buys,
per stratum. Origin: the input "Technische Gesamtpruefung NIGIN / HEXA-GENPIX"
of 2026-12-21 proposed a PhysicsNeMo-2.3-based gate for this repository (its
section 3.5, Stufe 2). Section 9 lists what of that proposal holds; this
contract is the corrected form.

## 2. Terms

- **Group:** the unit of exchangeability, e.g. all variants of one building, one
  geometry or one case family. Group labels are int (not bool) or non-empty str
  and are compared as str (7 and "7" are the same group, fail-closed): an int
  label is its value (an IntEnum member is its int), a str label its characters,
  so a str Enum member equal to "geb1" is the group "geb1" whatever its `__str__`
  prints (2026-12-23, Equalita N3). Stratum labels and the keys of a Mondrian
  mapping follow the same rule.
- **Splits:** reference (fits the scorer and the component scales), calibration
  (fits the threshold), test (evaluation or deployment). The three MUST be
  group-disjoint.
- **Component score:** one novelty number per sample and component, larger =
  more novel (k-NN distance, a balance residual, a density score).
- **Combined score:** `s = max_j c_j / scale_j`, with `scale_j > 0` fitted on
  the reference split (`component_scales_from_reference`: per-component median).
  One component needs no scale (scale 1).
- **Group score:** the maximum combined score of a group's samples.
- **Rank:** `k = ceil((n + 1)(1 - alpha))` for n calibration groups, computed
  exactly (`fractions.Fraction`). alpha given as str ("0.05", "1/20") is the
  decimal value; a float is read as its shortest round-trip decimal (`repr`:
  0.3 is 3/10), so the rank is the one of the decimal written in a config or
  JSON file and agrees with Q-Forge. Taken at its binary value
  (0.29999999999999998889...), 0.3 would give k = 8 instead of 7 for n = 9: on
  alpha = 1 %..99 %, n = 1..200 that happens in 256 of 19 800 cases, always one
  rank higher. The record stores alpha as numerator/denominator.
- **Threshold:** `tau` = the k-th smallest calibration group score.

## 3. Guarantee

**Statement.** If (C1) the calibration groups and a new group are exchangeable
as whole groups (including their number of samples), (C2) the scorer and the
scales were fitted only on reference groups, and (C3) k <= n, then

    P(every sample of the new group is accepted) >= k / (n + 1) >= 1 - alpha,

and for continuous, tie-free group scores the left side equals k / (n + 1) <=
1 - alpha + 1 / (n + 1).

**Proof sketch.** Under C1 and C2 the n + 1 group scores are exchangeable, so
the new group's score is equally likely to take each rank among them; it is at
most the k-th smallest of the other n in at least k of the n + 1 rank positions
(ties only add acceptances). Accepting at equality (`s <= tau`) is part of the
statement. A sample is accepted whenever its whole group is, so the per-sample
acceptance probability has the same lower bound.

**Calibration-conditional view.** For IID continuous group scores (given the
scorer; exchangeability alone gives only the marginal statement above) the
acceptance rate of new groups given one calibration draw is
Beta(k, n + 1 - k) distributed (Vovk 2012), so
`P(rate < 1 - alpha - epsilon) = P(Binomial(n, 1 - alpha - epsilon) >= k)`
(`conditional_miscoverage_probability`). The probability is a sawtooth in n;
`calibration_groups_for_conditional_validity` returns the n from which on every
larger n (up to a horizon) meets delta, not a fragile single hit (section 7).

**k > n.** No finite threshold has the guarantee; calibration MUST be refused
(`InsufficientCalibrationError`), never fall back to the maximum. Minimum:
`n_min = ceil((1 - alpha) / alpha)`, 19 groups for alpha = 1/20, 9 for 1/10.

**Not guaranteed.** Detection power on shifted queries (a scorer can be blind to
a shift, section 10); the prediction error of accepted queries; anything for a
new group that is not exchangeable with the calibration groups (a building type
absent from calibration is exactly such a case, which is why Mondrian strata
exist, section 6); abstentions for other reasons (section 5).

## 4. Calibration protocol (MUST)

1. Split by group into reference, calibration and test; `check_disjoint_groups`
   or `calibrate_abstain_gate(..., reference_groups=...)` and
   `AbstainGate.check_test_groups` enforce disjointness and raise
   `GroupLeakageError`.
2. Fit the scorer and the component scales on reference groups only. Calibration
   scores are computed against the reference fit (for k-NN:
   `knn_novelty_scores(reference, calibration)`), never leave-one-out: a
   leave-one-out score uses N - 1 references and is not exchangeable with a test
   score that uses N.
3. Calibration scores MUST be finite; a non-finite calibration score is an error,
   not a silently dropped sample. A masked array entry is an error everywhere
   (`np.asarray` would score the value under the mask), also when an object's
   `__array__` hands over the masked array or it sits in a nested sequence; pass
   NaN for a missing value. Inputs become base `np.ndarray`s before any
   comparison, so no subclass operator decides (2026-12-23, Equalita N1, Gemini
   HX138-F3).
4. The threshold is the k-th smallest group score; the gate stores all n sorted
   group scores (`calibration_maxima`), so the threshold, the p-values and
   `at_alpha` are reproducible from the record.
5. Choose the guarantee before calibrating. Group maxima (default) bound the
   probability that ANY sample of a new group abstains. For a per-sample
   guarantee (a randomly drawn sample of a new group is accepted with
   probability >= 1 - alpha) calibrate on `one_sample_per_group(groups, seed)`
   instead (single subsampling, Dunn, Wasserman and Ramdas 2023): fewer
   abstentions per sample, more per group (section 9, D4). Calibrating on all
   samples of a group with a sample-level quantile has neither guarantee.
6. State the scorer: `scorer=` is a required argument of the calibration, a
   `KnnScorer` or a mapping with every setting that changes a score (for several
   components: of all of them). `decide`, `decide_mondrian` and
   `from_split_record` refuse other settings and a missing scorer. An explicit
   `scorer=None` calibrates an unbound gate, for which nothing notices that the
   queries were scored differently (measured: calibrated with `normalize=False`
   and queried with the default, 500 of 500 shifted queries were accepted).

## 5. Decision

Reasons, first match wins: `non_finite` (a component is NaN or infinite),
`hard_reject` (the caller's admissibility check), `unknown_stratum` (Mondrian
only), `novelty` (not `s <= tau`), else `accept`. Acceptance needs a true
`s <= tau`; a NaN on either side abstains. Each row is decided alone: one bad
row never fails the batch.

- **p-value:** `p = (1 + #{group scores >= s}) / (n + 1)`. p and the reported
  threshold are NaN for every row without a statistical statement (`non_finite`,
  `hard_reject`, `unknown_stratum`), so for each row of a decision
  `not abstain` <=> `reason == "accept"` <=> `combined_scores <= thresholds` <=>
  `p_values > alpha` (tested). The float p is rounded to keep the last one, for
  the exact alpha of the deciding gate and for `float(alpha)`: the plain quotient
  0.05 is above Fraction(1, 20). It moves by at most two float steps and only
  near alpha. This needs `0 < float(alpha) < 1`: an alpha that rounds to 0 or 1
  as a float (e.g. 1 - 1e-17) is refused (2026-12-23, Gemini HX138-F4). The
  decision itself is `abstain`; the p-values serve reports and multiple testing. For any other level the float p can be wrong at equality; use
  `at_alpha(level).decide(...)`. Write a policy on p as "accept if p > level",
  never as "else accept" after `p <= level`: NaN fails both comparisons.
- **Many queries at once:** the guarantee is per group (and so per sample), not
  for a list of flagged groups. To report novelties among many test groups with a
  false discovery rate, take the group p-value (the p of the group maximum, which
  is the smallest p of its samples; a group with a NaN p abstains as a whole and
  is reported apart) and apply Benjamini-Hochberg across groups:
  conformal p-values of independent test points that share one calibration set
  are positively dependent (PRDS), so BH keeps its FDR level (Bates et al. 2023).
  The samples of one group are not independent test points; do not run BH or
  Fisher's combination over them.
- **hard_reject** is outside the guarantee. It is for fixed physical
  admissibility (a parameter outside the solver contract, a negative
  conductivity), not for a hull of the reference data: an empirical box of 50
  reference rows in 6 independent parameters rejects 21 % of in-distribution
  rows by itself (section 9, D5). Its abstentions are reported under their own
  reason, never folded into alpha. For T1 the natural candidates are the
  physical invariants of the heat semigroup: maximum principle
  (`sup|u(T)| <= sup|u0|` under zero Dirichlet data and no source term; on grid
  values only with a tolerance fixed in advance, since node maxima under-read
  the supremum), and on the torus without source the preserved mean; they
  reject only physically impossible answers. Their abstentions on
  in-distribution calibration groups are reported.
- A cheap physics component for the combined score is a residual of the
  verified FV operator evaluated on the surrogate's answer, scaled on the
  reference split like any other component (section 2).
- Multiple components MUST be combined into one score before calibration
  (section 2), not tested separately and united: a union of tests has no alpha.
- **Warn level (optional):** a second level `alpha_warn > alpha` needs no new
  calibration. With the same scores, `hard_reject` and scorer, take
  `base = gate.decide(...)` and `strict = gate.at_alpha(alpha_warn).decide(...)`:
  accept if `not strict.abstain`, else warn if `not base.abstain`, else abstain
  (Mondrian: `at_alpha` on every stratum gate). Both decisions carry the
  non-statistical abstentions, so none of them becomes a warning or an
  acceptance. Conformal p-values are valid at every level
  (`P(p <= t) <= t`), so on in-distribution groups abstain and warn together
  stay at most `alpha_warn`. Percentile cut-offs of a density score
  (PhysicsNeMo `DensityScorer.percentiles`, "not a false-positive
  probability" in its own documentation) united with a k-NN threshold do not
  have this property (section 9).
- **Feature contract (caller, before scoring):** the gate sees scores, not
  features. The caller MUST check that a query's features follow the schema the
  scorer was fitted on (names, order, units, version; e.g. PhysicsNeMo
  `FeatureSchema.hash`) and refuse a mismatch as a contract error or
  `hard_reject`, never let it through as a novelty score. Put that schema digest
  into the scorer settings, then the record binds it. The columns of a score
  matrix are taken in the order of `component_names`; the gate cannot see a swap.

## 6. Mondrian strata

`calibrate_mondrian` fits one gate per stratum (geometry kind, building type,
shift axis); each needs `n_min` groups of its own, every group lies in exactly
one stratum, all strata share one combined-score definition. Then
`P(accept | stratum) >= 1 - alpha` for each stratum (Vovk et al. 2005), instead
of only on average over strata. `decide_mondrian` abstains with
`unknown_stratum` for a stratum without a gate. The gates of one decision MUST
share alpha, reference, component names and scales and scorer; every gate MUST
name its stratum (`calibrate_mondrian` does, else
`dataclasses.replace(gate, stratum=key)`) and is refused under another key or
without a name, two keys that are one stratum (7 and "7") are refused, and a
calibration group in two strata is refused when the labels are present.
`AbstainGate.decide(..., stratum=s)` takes rows of one stratum only: a gate that
names its stratum refuses `s` of another one or none, a gate without a stratum
refuses any `s` (2026-12-23, Equalita N2: unnamed gates under swapped keys and a
named gate on rows of another stratum decided before).

## 7. Planning the number of calibration groups

| alpha | epsilon | delta | n (every larger n holds, horizon 5000) | k |
|---|---|---|---|---|
| 1/20 | 0.02 | 0.10 | 201 | 192 |
| 1/20 | 0.02 | 0.05 | 360 | 343 |
| 1/20 | 0.05 | 0.10 | 22 | 22 |
| 1/20 | 0.05 | 0.05 | 61 | 59 |
| 1/10 | 0.02 | 0.10 | 380 | 343 |
| 1/10 | 0.02 | 0.05 | 650 | 586 |
| 1/10 | 0.05 | 0.10 | 60 | 55 |
| 1/10 | 0.05 | 0.05 | 110 | 100 |

At `n_min` the realised rate falls below 1 - alpha with probability 0.377
(alpha = 1/20, n = 19) and 0.387 (alpha = 1/10, n = 9): the marginal guarantee
holds, a single calibration draw is often below it.

## 8. Evaluation (MUST report per stratum)

- **Risk-coverage curve** (`risk_coverage_curve`): achievable operating points,
  samples of equal novelty enter together (order-invariant).
- **AURC** (`aurc`): `(1/n) sum_k E[r_k]` with r_k the selective risk of the k
  least novel samples (Geifman et al. 2019); within a tie block E is the mean
  over all orders of the block. It equals the usual AURC without ties, does not
  depend on input order, and is never below the oracle. **E-AURC** =
  `aurc - optimal_aurc >= 0`. (A first draft closed tie blocks at their end and
  scored the oracle that way: for losses (0, 1, 1) and a perfect ranking it gave
  E-AURC = -1/18; the regression test pins the fix.)
- **Selective report** (`selective_report`): per stratum n, accepted count,
  coverage, selective risk, full risk, AURC, E-AURC and abstentions by reason;
  with `test_groups` also the number of groups, of groups accepted as a whole and
  their share (`group_coverage`, the quantity of section 3).
  Coverage MUST stand beside risk: a model that abstains often can show a low
  selective risk (HEXA-GENPIX recommendation, "Ein Modell kann sonst durch
  haeufige Ablehnung besonders gut aussehen"). Strata MUST NOT be pooled into one
  verdict (`STRESS_SHIFT_CONTRACT_v1.md`); detection power is measured per shift
  axis there, never claimed by the gate.

## 9. Input check (2026-12-21, section 3.5 of the input)

Measured with `scripts/oracles/abstain_gate_input_check_oracle.py`, log
`results/2026-12-21_abstain-gate-input-check.json`.

| # | Input element | Finding | Evidence |
|---|---|---|---|
| D1 | `KNNScorer` per sample, `non_finite` mask -> ABSTAIN | PhysicsNeMo 2.3.0 `KNNScorer.score` raises `ValueError` for the whole batch on one non-finite row; the mask is never reached | executed (A) |
| D2 | `torch.quantile(scores, k/n, interpolation="higher")` | reads the (k+1)-th smallest score when k < n: one rank too high in 538 of 800 grid points | executed with torch 2.6.0 (B) |
| D3 | `min(1.0, ceil((n+1)(1-alpha))/n)` | when k > n it silently uses the maximum: P(accept) = n/(n+1) < 1 - alpha (127 grid points, worst shortfall 0.49) | (B); the gate refuses |
| D4 | calibration on samples, groups only in a comment | buildings with 5 correlated variants, alpha = 0.10: 19.8 % of ID buildings get an abstention (per sample 9.8 %); group maxima 9.25 % per building (exact 4/41 = 9.76 %); one sample per group 9.97 % per sample, 20.0 % per building | Monte Carlo (C) |
| D5 | union with a box of reference parameters | the box alone abstains on 21.3 % of ID rows (6 parameters, 50 reference rows; exact 1 - (49/51)^6); on top of a gate only its share among the accepted rows counts | (D) |
| D6 | union with a PDE-residual test | a second test without its own calibration breaks alpha the same way; as a scaled component of the combined score it keeps the guarantee and adds physics-based power | design (section 5) |
| D7 | `normalize=True` default | a pure magnitude shift is invisible: 88.5 % of 10x scaled queries accepted, 0.5 % with `normalize=False` | (E) |
| D8 | 0.7282 K -> 0.0319 K, 100 % OOD, 96 % ID, AURC 0.1996 | no code, data or seed in the input; not reproducible here; 24/40 = 60 % coverage is arithmetic only | not measured |
| D9 | "in hexa-ntk einbauen" with PhysicsNeMo 2.3 | PhysicsNeMo 2.3.0 requires torch >= 2.13.0, this repository pins torch 2.6.0; the gate needs numpy only and matches `KNNScorer` to 1.8e-15 | wheel metadata, (A) |

Variant in "Systemaudit Hausatelier und HEXA-GENPIX" (2026-12-21 20:29,
`SurrogateAbstentionGate`). Its PhysicsNeMo names exist in 2.3.0 (`KNNScorer`,
`DensityScorer(method="pce", pce_components)`, `calibrate`, `percentiles`,
`FeatureSchema.names/version/hash`; source read), the wheel still needs torch
>= 2.13.0 (D9). Measured in part F of the oracle (grouped synthetic data,
normalize=True as in the audit):

- V1 the k-NN threshold `quantile(reference_scores(), 0.99) * 1.5` uses the
  fitted reference itself, leave-one-out, where a building's siblings stay
  neighbours: the unscaled 0.99 quantile is exceeded by 4.54 % of fresh
  in-distribution samples (nominal 1 %; 1.52 % with the whole building left
  out). With the factor 1.5: 0.62 % per sample, 1.62 % per building. The level
  comes from the factor and the data, not from a stated alpha.
- V2 `DensityScorer.percentiles` with warn 90 / reject 97: in PhysicsNeMo's own
  words "not a false-positive probability" (resolution 100/N); united with V1
  and the residual test there is no alpha (D5, D6). The warn level of section 5
  gives the same two-level policy with a bound.
- V3 `geom_vec` is not checked for finiteness: `DensityScorer.score` raises
  `ValueError` for the whole batch (source read, not run), as D1.
- V4 one decision per call (`.max()` over its rows), compared with a
  per-sample threshold: abstains more often per building than per sample
  (1.62 % against 0.62 %).
- Kept: schema and unit identity before scoring (section 5, feature contract),
  the conservation residual as `hard_reject` with a tolerance fixed in advance
  (`mass_tol = 1e-4` needs a unit and a scale), the two-level policy.
- Under the shift of part F the gate at alpha 1/10 abstains on 14.1 % of
  out-of-distribution buildings, the variant on 2.4 %. That is no power
  comparison: the false levels differ (9.3 % against 1.6 % per building), and
  both suffer from normalize=True (D7).

Strengths of the input that this contract keeps: a gate that abstains instead
of answering, PhysicsNeMo's exact k-NN semantics, a physics-residual signal, a
split by building, AURC as the evaluation metric, preregistering the gate before
T1 numbers exist.

## 10. k-NN scorer

`knn_novelty_scores` is the mean Euclidean distance to the k nearest reference
rows, the definition of PhysicsNeMo 2.3.0 `KNNScorer` (k capped at N, rows
divided by `||x|| + 1e-8` when `normalize`, leave-one-out excludes only the row
itself and caps k at N - 1), computed exactly from coordinate differences in
blocks of at most 2^16 query x reference distances (about 1 MiB). Non-finite rows
or norms score +inf.

**Fixed order of summation (2026-12-23).** Squared differences and squared norms
are added feature by feature in column order with elementwise IEEE operations, and
the k nearest distances are added exactly (`math.fsum`, then one division). No
reduction of numpy decides the order of a sum, so a score has the same bits for
every block size, numpy version, SIMD width and for any order in which
`np.partition` returns the k nearest (numpy leaves that order undefined). Tested
bit for bit against plain Python floats in that order. Before, the distances used
numpy's pairwise sum over the features and `mean` over the k nearest; the change
moved scores by at most a few ulp: the input-check oracle (section 9) reproduces
parts B-F bit for bit, and the largest difference to PhysicsNeMo `KNNScorer`
stayed 1.78e-15 (five of the 16 parity values became smaller, none larger;
`results/2026-12-23_abstain-gate-input-check.json` beside the file of 2026-12-21).

**Cost** (`scripts/bench_abstain_gate.py --reps 15`,
`results/2026-12-23_abstain-gate-benchmark.json`; Linux container, 4 cores, Python
3.12.3, numpy 2.5.3, torch 2.6.0 with 4 threads; median in ms, 1000 queries, k = 10,
normalize=True; machine dependent, the JSON carries the interquartile ranges):

| N x dim | this kernel (numpy) | PhysicsNeMo kernel (exact `cdist` + `topk`) | `cdist` matrix product | largest difference |
|---|---|---|---|---|
| 2000 x 8 | 36.0 | 5.3 | 3.4 | 2.2e-16 |
| 2000 x 64 | 189.1 | 20.8 | 5.7 | 4.4e-16 |
| 20000 x 8 | 212.9 | 74.8 | 60.0 | 1.7e-16 |
| 20000 x 64 | 992.8 | 229.6 | 64.2 | 4.4e-16 |

The numpy kernel needed at most 20 MiB beyond its inputs in these runs, mostly the
normalised copy of the reference (N x dim x 8 bytes; `tracemalloc`; 34-45 MiB
with the former blocks of 2^22 elements, which were also 1.2-6.2 times slower). It
stays 3-9 times slower than the PhysicsNeMo kernel (multi-threaded torch); a caller
with large N who can depend on torch may score with that kernel, bind its
settings with `scorer=` and accept differences of a few 1e-16. `KnnScorer` prepares
its reference once (31 ms for 20000 x 64, SHA-256 included), so one query costs 1.2
ms and ten 9.5 ms there. The gate itself is cheap: `calibrate_abstain_gate` on
10 000 rows in 2000 groups 11 ms, `decide` on 100 000 rows 21 ms, `decide_mondrian`
with 4 strata 56 ms, `to_dict` + `from_dict` 3.4 ms. The stricter intake of
2026-12-23 (masks behind `__array__`, base arrays, canonical stratum keys) costs
nothing measurable: in an interleaved comparison of both versions in one process
`decide_mondrian` took 0.81 and `decide` on a list of floats 0.40 times as long as
before, every other step 0.96-1.08 times (noise).
`normalize=True` keeps only the direction of a feature vector; for physical
inputs whose magnitude matters use standardized features with
`normalize=False`, or add the magnitude as its own component.

`KnnScorer(reference, k, normalize=...)` keeps its own copy of the reference,
prepared once (normalised, as feature columns); its `score` (the same bits as
`knn_novelty_scores` on that reference) and its `settings` (definition, effective
k, normalize and offset, shape and SHA-256 of the reference rows in order) come
from one object. Leave-one-out scores are not reachable through it (section 4,
step 2).

## 11. Record

`AbstainGate.to_dict()` writes schema `hexantk-abstain-gate/v1`: alpha as an exact
fraction string, n_groups, rank, threshold and sorted calibration maxima as
float hex, component names and scales, scorer settings and stratum (null if not
bound), SHA-256 digests of the calibration and reference labels, the group size
range and `record_digest`. Labels are written only with
`include_group_labels=True`. The key set is closed. `from_dict` recomputes rank and
threshold and checks every redundant field; a mismatch is a `GateContractError`.
The same contract is checked on every construction of an `AbstainGate`
(`dataclasses.replace` included), after the fields are copied into immutable plain
values: tuples of float, int and str, frozensets of str, a `Fraction`. A list or set
passed in and changed afterwards does not change the gate (2026-12-23, GPT HX-01:
`replace(gate, component_scales=scales)`, then `scales[0] = 10`, made the
threshold 8 accept the score 9). The arrays of a `GateDecision` are read-only, so
no field can be edited out of step with the others. Loading a record of 2000
groups costs about 1 ms more for the copies.

- **`record_digest`** is the SHA-256 of the canonical JSON (sorted keys) of all
  fields except itself and the two label lists, which their own digests bind. It
  detects accidental change (an edited scale, a mixed-up field), **not deliberate
  forgery**: whoever edits a record can recompute it. Against that, keep the
  digest apart from the record (experiment manifest) and read the record with
  `from_dict(record, expected_record_digest=kept)` or
  `from_split_record(..., expected_record_digest=kept)`: a record with another
  digest, a resealed one included, is refused (tested; constant-time comparison).
  The canonical JSON is Python's `json.dumps(core, sort_keys=True,
  ensure_ascii=True, allow_nan=False)` with its default separators and Python's
  shortest float repr. It is not RFC 8785 (JCS): a verifier in another language
  must reproduce Python's form (`1e-08`, where JCS writes `1e-8`; the k-NN settings
  carry `norm_eps = 1e-08`).
- **Labels:** both lists or none. A record without labels scores, but
  `check_test_groups` refuses it. Where the splits are at hand, read the record
  with `from_split_record(record, expected_calibration=..., expected_reference=...,
  expected_scorer=...)` and take the expectations from the manifest, not from the
  record: only that notices a record whose reference was removed as a whole.
- **Not seen by the record:** whether the scores passed to `decide` were really
  computed by the stated scorer (`KnnScorer` keeps both together), the order of the
  score columns, whether the labels describe the rows that were scored, whether the
  rows declared as stratum `s` really belong to it, and edits of a gate in memory
  by code. Scoring never checks the test groups: a record without labels decides,
  `check_test_groups` (or `from_split_record` with the manifest) is the caller's
  step of section 4.

## 12. Open owner decisions

1. *(Decided for Phase 1 v1 on 2026-12-29: not used; open for a later phase.)* Adopt the gate for T1 / a later phase (would need a preregistration
   amendment before any T1 number exists), and with which alpha.
2. Group definition for the hexa-ntk cases (geometry family, boundary-condition
   family) and the strata for Mondrian calibration.
3. Feature source: k-NN on input parameters / geometry descriptors now, operator
   latents later (needs a trained operator).
4. Whether a PhysicsNeMo environment (torch >= 2.13) is ever wanted beside this
   repository's torch 2.6.0 pin.

## 13. References

- Vovk, Gammerman, Shafer (2005), Algorithmic Learning in a Random World (Mondrian conformal).
- Vovk (2012), Conditional validity of inductive conformal predictors, PMLR 25.
- Lei, G'Sell, Rinaldo, Tibshirani, Wasserman (2018), JASA, arXiv:1604.04173.
- Angelopoulos, Bates (2021), A Gentle Introduction to Conformal Prediction, arXiv:2107.07511.
- Bates, Candes, Lei, Romano, Sesia (2023), Testing for outliers with conformal p-values, Ann. Statist. 51(1).
- Dunn, Wasserman, Ramdas (2023), Distribution-free prediction sets for two-layer hierarchical models, JASA, arXiv:1809.07441.
- Geifman, El-Yaniv (2017), arXiv:1705.08500; Geifman, Uziel, El-Yaniv (2019), ICLR, arXiv:1805.08206.
- Jaeger et al. (2023), ICLR, arXiv:2211.15259 (tie handling in failure detection).
- Traub et al. (2024), NeurIPS, arXiv:2407.01032 (AUGRC, limits of AURC).
- Sun, Ming, Zhu, Li (2022), Out-of-distribution detection with deep nearest neighbors, ICML, arXiv:2204.06507.
- NVIDIA PhysicsNeMo v2.3.0 CHANGELOG (guardrails removed, `KNNScorer`), `physicsnemo/experimental/uq/ood/distance.py`.
  2.3.0 is still the newest release on PyPI (`nvidia-physicsnemo`, checked 2026-12-23).
- Benjamini, Hochberg (1995), Controlling the false discovery rate, J. R. Statist. Soc. B 57(1) (section 5, many queries).
- Rundgren, Jordan, Erdtman (2020), RFC 8785, JSON Canonicalization Scheme (JCS); the record's canonical form is not JCS (section 11).
- Goldberg (1991), What every computer scientist should know about floating-point arithmetic, ACM Comput. Surv. 23(1);
  Shewchuk (1997), adaptive precision floating-point arithmetic (exact sums, the method behind `math.fsum`), section 10.
