#!/usr/bin/env python3
"""mutation_probe.py - reproducible mutation probe for the 2026-09-27 review fixes.

Each mutant reverts one fix (issues #40, #42, #59, the #60 reference cases,
solver layer and Phase 1 instruments, and the review findings) in place in a
toolkit module (or, for a path with a "/", a repo-relative file such as an
oracle under scripts/), runs the named test class, and restores the file. A
mutant must turn its test class red ("KILLED"); a surviving mutant means the
tests do not pin that fix.

Why this script exists: earlier ROADMAP entries cited "11/11 mutants" and
"600/600 differential" from scripts that never entered the repo (issue #40
P3-4). This probe is the in-repo evidence for its own claim.

Validity (Codex review on #46): a nonzero exit alone is not a kill. Every
target test class must first pass on the unmutated tree (baseline); otherwise
missing dependencies or import errors would make every mutant look killed. A
mutant counts as KILLED only if its run executed tests ("Ran N tests", N > 0)
and ended in "FAILED (...)".

Static validity (2026-11-09, PR #102): a red run is no kill when the mutant
itself is broken. A mutant that calls ``self.<name>`` which the module never
defines (a helper removed after the mutant was written: 40ff255 removed
``_scaler_active`` and a mutant calling it was "killed" by an AttributeError,
not by a test) or that leaves the module unparsable is INVALID before any test
runs (``static_invalid``). ``test_hex_timestep_contract`` checks the whole
catalogue the same way in the fast unit gate.

Which test killed it (2026-11-10, internal NR "Handdiskriminierung als
Sammelzahl verdeckte blinde Falsifier", Digi #21): a red test class says
nothing about WHICH test saw the mutant; a test named after a guard can stay
green while another test of the class happens to fail. Every run therefore
records the failing test methods (``killed_by``, as the Stryker
mutation-testing report schema does), and a mutant may name the tests that
must fail (``expect``). If one of them stays green the verdict is
KILLED_ELSEWHERE: the mutant died, but not of the test meant to pin it, and
that counts as not killed.

Skipped expected tests (2026-12-10, E1d v5 probe): a skipped test passes. The
baseline therefore also records which tests of a target class were skipped as a
whole and is red when one a mutant names in ``expect`` is among them, or when
every test was skipped (``baseline_red``). Before, a probe without the optional
neuraloperator backend ran for 84 minutes and then reported M418 SURVIVED,
because its expected test ``TestRealBackend.test_every_built_gino_refuses_data_parallel``
never ran; the same mutant was KILLED by that test once the backend was installed.

Stale bytecode (2026-12-23, #138): CPython reuses a cached .pyc when the source's
size and its mtime in whole seconds match the header. Two mutants of one file that
change its size by the same number of bytes, written within one second (fast test
classes), therefore ran the FIRST mutant's code for the second: M495 of the ABSTAIN
gate reported KILLED_ELSEWHERE with the failures of M494. 23 consecutive pairs of the
catalogue shared module and size change, 12 of them with the same class and the same
expectation, where a borrowed kill would have looked like a true one. The cached
bytecode of the mutated file is now removed before and after every run, and the
test runs never write bytecode (PYTHONDONTWRITEBYTECODE), so each run compiles the
source it was given.

Six gaps closed (2026-12-23, each reproduced on the old code first; the lesson is
Digi's, PR #67-72): (1) A file is restored byte for byte. It used to be rewritten as
text, which turned a CRLF checkout into LF. (2) SIGTERM (a cancelled CI job, a
``timeout`` around the probe) restores the file as well; it used to leave the mutant in
the tree. A signal that arrives during the restore waits for its end (2026-12-24: it
could leave the file empty). SIGKILL cannot be caught: check ``git status`` after one. (3) A run has a time
limit derived from its class's baseline. An endless mutant used to hang the probe; it is
now TIMEOUT, which is no kill, because no test said anything. (4) A site must occur once
with overlaps counted: "aa" occurs twice in "aaa", ``str.count`` says once. (5) The
baseline needs at least one test that really passed, and an expected test must not be
marked ``expectedFailure``: such a test turns "unexpected success" or stays quiet, but it
does not fail like a test. (6) A mutant after which the test class cannot be loaded (an
ImportError, or the class is gone) is INVALID. unittest then runs a placeholder and
reports "Ran 1 test ... FAILED (errors=1)", which counted as a kill although no test of
the class ran. Kills in which no test FAILed but some raised an ERROR are marked
"ERROR only" and counted: they are valid, but show a crash, not an assertion. The
exception types stand next to the mark (2026-12-24): a contract's own exception raised
where it must not be is what the test is for, an incidental KeyError inside the test is
not, and only reading tells them apart.

Independent of this hand-written catalogue: ``scripts/operator_mutants.py`` derives
mutants from the syntax tree.

Run from anywhere (every file is restored, also on failure, Ctrl+C and SIGTERM):
    python scripts/mutation_probe.py
Exit codes: 0 every mutant killed; 1 a mutant survived, was killed elsewhere
than its expected tests, ran into its time limit, or was not a valid test failure; 2 a mutant
no longer applies (source moved on); 3 the baseline is red, or a test a mutant expects
was skipped or is an expected failure (the probe proves nothing then); 130 Ctrl+C; 143 SIGTERM.
"""
from __future__ import annotations

import builtins
import functools
import json
import os
import pathlib
import re
import signal
import subprocess
import symtable
import sys
import time
from typing import NamedTuple

REPO = pathlib.Path(__file__).resolve().parent.parent
TOOLKIT = REPO / "src" / "toolkit"


class Mutant(NamedTuple):
    module: str
    original: str
    mutated: str
    test: str
    # test methods (names without class) that must be among the failures
    expect: tuple[str, ...] = ()


CK = "checkpoint_integration_hex_v3.py"
DS = "dataset_split_hex_v3.py"
RU = "runner_hex_v3.py"
DCP = "scripts/oracles/distributed_checkpoint_bundle_v1.py"
E1DP = "scripts/oracles/e1d_refinement_sensitivity_pilot.py"
RC = "reference_case_hex_v3.py"
FV = "hex_fv_solver_hex_v3.py"
NM = "hex_neumann_hex_v3.py"
NML = "test_hex_neumann_hex_v3.TestLattice"
NMO = "test_hex_neumann_hex_v3.TestOperator"
NMC = "test_hex_neumann_hex_v3.TestCoefficients"
NMH = "test_hex_neumann_hex_v3.TestHeat"
NMM = "test_hex_neumann_hex_v3.TestNeumannMode"
NMB = "scripts/oracles/neumann_boundary_shift_oracle.py"
NMS = "test_hex_neumann_hex_v3.TestBoundaryShiftBound"
T1 = "heat_operator_task_hex_v3.py"
P1 = "phase1_protocol_hex_v3.py"
PRN = "phase1_run_hex_v3.py"
PRV = "phase1_verify_hex_v3.py"
PRT = "test_gino_phase1_run_hex_v3."
LB = "linear_baseline_hex_v3.py"
NT = "ntk_trajectory_hex_v3.py"
DDP = "ddp_hex_v3.py"
T2 = "test_ddp_hex_v3.TestTwoRanks"
I82 = "test_phase1_protocol_hex_v3.TestIssue82Residuals"
RBC = "test_phase1_protocol_hex_v3.TestRefinedBaselineCurve"
FRR = "test_phase1_protocol_hex_v3.TestFairRefinementAndRichardson"
ME = "test_mid_epoch_resume_hex_v3.TestMidEpochResume"
NF = "test_runner_hex_v3.TestNonFiniteGradient"
OSF = "test_runner_hex_v3.TestOptimizerStateFinite"
RSF = "test_runner_hex_v3.TestResumeStateFinite"
EIB = "test_ema_hex_v3.TestInfiniteBuffers"
CS = "test_runner_hex_v3.TestConsecutiveSkips"
SPP = "test_phase1_protocol_hex_v3.TestComparatorSplitProbe"
RSE = "test_phase1_protocol_hex_v3.TestRefinementSensitivity"
RBP = "test_phase1_protocol_hex_v3.TestRegisteredBaselineCurve"
SD = "test_ddp_hex_v3.TestResumeStateDigest"
CS8 = "test_ddp_hex_v3.TestComparableState"
W1 = "test_ddp_hex_v3.TestWorldSizeOne"
W3 = "test_ddp_hex_v3.TestCarriersWP3"
GT = "gino_training_hex_v3.py"
GM = "test_gino_training_hex_v3.TestGinoRunnerModule"
GL = "test_gino_training_hex_v3.TestRelativeL2Loss"
GD = "test_gino_training_hex_v3.TestRunnerPairDataset"
GS = "test_gino_training_hex_v3.TestMeanRelL2"
GB = "test_gino_training_hex_v3.TestBuildPhase1Runner"
GR = "test_gino_training_hex_v3.TestPhase1TrainingRecipe"
PB = "test_hex_timestep_contract.TestMutationProbeBaseline"
OM = "scripts/operator_mutants.py"
OMT = "test_operator_mutants"
RUW = "test_runner_hex_v3.TestWarmup"
RUS = "test_runner_hex_v3.TestSpikeBaseline"
RUB = "test_runner_hex_v3.TestReplayCapsuleBudget"
RCG = "test_reference_case_hex_v3.TestOperatorMutantGaps"
CKR = "test_checkpoint_integration_hex_v3.TestReadableModelCheckpoints"
PE = "test_hex_timestep_contract.TestMutationProbeEvidence"
CKO = "test_checkpoint_integration_hex_v3.TestOperatorMutantGaps"
T1A = "test_heat_operator_task_hex_v3.TestAliasing"
T1M = "test_heat_operator_task_hex_v3.TestMetrics"
T1E = "test_h1_is_the_energy_form_with_dirichlet_edges"
T1F = "test_a_dataset_exists_exactly_where_the_sampled_basis_has_full_rank"
EN = "src/hexantk_v3.py"
EG = "scripts/engine_gate.py"
ENG = "test_hex_timestep_contract.TestEngineNanGates"
CIL = "scripts/ci_local.py"
CIX = "test_ci_parity.TestChainExecution"
ENR = "test_engine_hex_v3.TestRawCheckpointGivesBackWhatItWasGiven"
ENO = "test_engine_hex_v3.TestOperatorContext"
ENL = "test_engine_hex_v3.TestLoadRefusesWhatNoSaveWrites"
SV = "test_dataset_split_hex_v3.TestSplitValidation"
AG = "abstain_gate_hex_v3.py"
AGR = "test_abstain_gate_hex_v3.TestAlphaAndRank"
AGX = "test_abstain_gate_hex_v3.TestExactExchangeability"
AGD = "test_abstain_gate_hex_v3.TestCalibrateAndDecide"
AGK = "test_abstain_gate_hex_v3.TestKnnNoveltyScores"
AGG = "test_abstain_gate_hex_v3.TestScalesAndGroups"
AGM = "test_abstain_gate_hex_v3.TestMondrian"
AGC = "test_abstain_gate_hex_v3.TestRiskCoverage"
AGV = "test_abstain_gate_hex_v3.TestConditionalValidity"
AGS = "test_abstain_gate_hex_v3.TestSelectiveReport"
AGB = "test_abstain_gate_hex_v3.TestRecordBinding"
AGO = "test_abstain_gate_hex_v3.TestDecisionOrientation"
AGI = "test_abstain_gate_hex_v3.TestIndependentAudit"
_SHADOW_SITE = ("        if isinstance(attr, str) and attr not in tolerated"
                " and _is_method(inspect.getattr_static(cls, attr, None))\n")
RS = "test_resume_with_other_shared_state_on_one_rank_fails_both"
CO = "test_other_optimizer_or_scheduler_at_construction_fails_both"
RW = "test_resume_with_other_weights_on_one_rank_fails_both"
DV = "test_ranks_applying_other_gradients_stop_before_any_checkpoint"

_TRIPWIRE_CALL = "    if check is not None:\n        check(union)\n"
_READINGS_AFTER_THE_UNION = (
    "    fronts = tuple(f for f, _, _ in per_block) + (union,)\n"
    "    reference = per_block[0][0]\n"
    '    guarded = (_guarded_reading("reference_or_all", (reference, union), reference.name, union),\n'
    '               _guarded_reading("every_front", fronts, reference.name, union))\n')

MUTANTS = (
    # #40 P3-2: non-main ranks store the raw metric object.
    Mutant(CK, "            self.best_metric_value = metric\n            self.best_metric_name = metric_name\n"
           "            return {\n",
           "            self.best_metric_value = metric_value\n            self.best_metric_name = metric_name\n"
           "            return {\n",
           "test_checkpoint_integration_hex_v3.TestNonMainRankStoresValidatedFloat"),
    # #40 P3-3: no commit when the file was replaced but dir-fsync failed.
    Mutant(CK, "            self.best_metric_value = metric\n            self.best_metric_name = metric_name\n"
           "            try:\n", "            try:\n",
           "test_checkpoint_integration_hex_v3.TestDurabilityErrorAfterReplace"),
    # Codex review on #46: run identity / metric identity / EMA decay.
    # Since NR-03 the manifest run_id check fires first for a foreign writer;
    # the payload run_id check is pinned by a correctly pinned foreign best.pt.
    Mutant(CK, '        if disk_run_id is None or disk_run_id != state.get("run_id"):\n',
           "        if False:\n",
           "test_checkpoint_integration_hex_v3.TestBestGenerationPin"),
    Mutant(CK, "        if disk_name != recorded_name:\n", "        if False:\n",
           "test_checkpoint_integration_hex_v3.TestResumeRestoresBestMetric"),
    Mutant("resume_utils_hex_v3.py", "        if recorded != current_decay:\n",
           "        if False:\n",
           "test_checkpoint_integration_hex_v3.TestResumeEmaState"),
    # Codex review #46 (PRRT_kwDOSwvSC86m2eei): the decay is mandatory with EMA
    # state -- on save, for the current EMA on load, and in the checkpoint.
    Mutant("resume_utils_hex_v3.py", "    if ema_state_dict is None:\n        return None\n",
           "    if ema_state_dict is None or ema_decay is None:\n        return None\n",
           "test_resume_utils_hex_v3.TestEmaDecayContract"),
    Mutant("resume_utils_hex_v3.py",
           '    if ema_model is not None and "ema_state_dict" in payload:\n        # Fail-closed',
           '    if ema_model is not None and "ema_state_dict" in payload and ema_decay is not None:\n'
           "        # Fail-closed",
           "test_resume_utils_hex_v3.TestEmaDecayContract"),
    Mutant("resume_utils_hex_v3.py",
           "        if recorded_decay is None:\n            raise EMADecayError(\n",
           "        if recorded_decay is None:\n            recorded_decay = ema_decay\n"
           "        if False:\n            raise EMADecayError(\n",
           "test_resume_utils_hex_v3.TestEmaDecayContract"),
    # Resume best restore: trust the record without checking best.pt.
    Mutant(CK, "        if not at_least_as_good:\n", "        if False:\n",
           "test_checkpoint_integration_hex_v3.TestResumeRestoresBestMetric"),
    Mutant(CK, 'on_disk <= value if self.best_policy.mode == "min" else on_disk >= value',
           "on_disk <= value",
           "test_checkpoint_integration_hex_v3.TestResumeRestoresBestMetric"),
    Mutant(CK, '        if not os.path.lexists(best_path):\n            return False, "best_checkpoint_missing"\n', "",
           "test_checkpoint_integration_hex_v3.TestResumeRestoresBestMetric"),
    # NR-03 / NR-R8-03: best.pt only from pinned, once-read bytes.
    Mutant(CK, '        if len(data) != expected["size"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:\n',
           "        if False:\n",
           "test_checkpoint_integration_hex_v3.TestBestGenerationPin"),
    Mutant(CK, '        if manifest["run_id"] != state.get("run_id"):\n', "        if False:\n",
           "test_checkpoint_integration_hex_v3.TestBestGenerationPin"),
    Mutant(CK, 'torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)',
           'torch.load(best_path, map_location="cpu", weights_only=True)',
           "test_checkpoint_integration_hex_v3.TestBestGenerationPin"),
    Mutant(CK, 'instead of trusting unverified bytes.\n        self._publish_generation("best.pt", pin)\n',
           "instead of trusting unverified bytes.\n",
           "test_checkpoint_integration_hex_v3.TestBestGenerationPin"),
    # #40 counters: accept non-integral / negative values.
    Mutant("resume_utils_hex_v3.py", "    if count != value or count < 0:\n", "    if count < 0:\n",
           "test_resume_utils_hex_v3.TestAsStepCount"),
    Mutant("resume_utils_hex_v3.py", "    if count != value or count < 0:\n", "    if count != value:\n",
           "test_resume_utils_hex_v3.TestAsStepCount"),
    # Detector: median of an empty window for window_size=1.
    Mutant(RU, "        self.min_history = max(1, window_size // 2)", "        self.min_history = window_size // 2",
           "test_runner_hex_v3.TestDetectorContract"),
    # Resume without the EMA average.
    Mutant(RU, "            ema_model=self.ema_model,\n            ema_decay=",
           "            ema_decay=",
           "test_runner_hex_v3.TestFullResumeEquivalence"),
    # Final epoch not checkpointed.
    Mutant(RU, "epoch % self.config.save_every_n_epochs == 0 or is_final_epoch",
           "epoch % self.config.save_every_n_epochs == 0",
           "test_runner_hex_v3.TestCheckpointSchedule"),
    # Empty validation treated as a measurement.
    Mutant(RU, '        if val_report.get("n_batches", 1) == 0:', "        if False:",
           "test_runner_hex_v3.TestEmptyValidationAndTrainEpoch"),
    # #42: precision-split dt keys accepted again.
    Mutant(DS, "    if group_by_dt:\n        _reject_precision_split_dt_keys",
           "    if False:\n        _reject_precision_split_dt_keys",
           "test_dataset_split_hex_v3.TestDtPrecisionSplitIssue42"),
    # #40 P3-5: bool ids / non-canonical strings accepted again.
    Mutant(DS, "    if isinstance(value, (bool, bytes, bytearray)):", "    if isinstance(value, (bytes, bytearray)):",
           "test_dataset_split_hex_v3.TestTrajectoryIdContractIssue40"),
    Mutant(DS, '_CANONICAL_INT_STR = re.compile(r"0|-?[1-9][0-9]*")', '_CANONICAL_INT_STR = re.compile(r"-?[0-9]+")',
           "test_dataset_split_hex_v3.TestTrajectoryIdContractIssue40"),
    # Warmstart: silent key collision.
    Mutant("warmstart_utils_hex_v3.py", "        if new_key in result:\n", "        if False:\n",
           "test_warmstart_utils_hex_v3.TestPrefixTransforms"),
    # EMA: decay outside [0, 1] accepted.
    Mutant("ema_hex_v3.py", "    decay = _validate_decay(decay)\n", "", "test_ema_hex_v3.TestDecayContract"),
    # #59 P2: shard contents are no longer flushed before the marker.
    Mutant(DCP, '    for item in manifest["files"]:\n        fsync_file(bundle_path / item["path"])\n', "",
           "test_distributed_checkpoint_bundle_v1.TestShardContentDurabilityIssue59"),
    Mutant(DCP, '    with path.open("rb+") as stream:\n        os.fsync(stream.fileno())\n',
           '    with path.open("rb+") as stream:\n        pass\n',
           "test_distributed_checkpoint_bundle_v1.TestShardContentDurabilityIssue59"),
    # #59 P2: metric_semantics_label missing from __all__ again.
    Mutant("benchmark_hex_v3.py", '    "metric_semantics_label",\n', "",
           "test_benchmark_hex_v3.TestPublicApiMatchesMetricSpecV4"),
    # #59 P3: dt keys compared purely relatively again (0.0 vs 1e-46 accepted).
    Mutant(DS, "    if bits_lower is not None and bits_upper is not None:\n", "    if False:\n",
           "test_dataset_split_hex_v3.TestDtPrecisionSplitIssue42"),
    # #59 P3: raw bit patterns compared, so -0.0 and 0.0 count as different.
    Mutant(DS, 'struct.unpack("<f", bits_lower)[0] == struct.unpack("<f", bits_upper)[0]',
           "bits_lower == bits_upper", "test_dataset_split_hex_v3.TestDtPrecisionSplitIssue42"),
    # Reality Anchor Phase 0a (hex-heat-tri, #60): operator, analysis, gate.
    Mutant(FV, "        return weight * float(kappa) * (gathered.sum(axis=1) - 6.0 * arr)\n",
           "        return weight * float(kappa) * (gathered.sum(axis=1) - (nb >= 0).sum(axis=1) * arr)\n",
           "test_reference_case_hex_v3.TestLameModesAreExactDiscreteEigenvectors"),
    Mutant(RC, "    p = abs(math.log(abs(quotient))) / math.log(r)\n", "    p = abs(math.log(abs(quotient)))\n",
           "test_reference_case_hex_v3.TestConvergenceAnalysis"),
    Mutant(RC, '        "C5_observed_order": _within(celik_fine["observed_order"], ORDER_BAND),\n',
           '        "C5_observed_order": True,\n', "test_reference_case_hex_v3.TestGateDiscrimination"),
    Mutant(RC, '        "C9_gci_covers_exact_error": celik_fine["gci_fine"] >= exact_rel_error_fine,\n',
           '        "C9_gci_covers_exact_error": True,\n', "test_reference_case_hex_v3.TestGateDiscrimination"),
    Mutant(RC, "    if all(criteria[k] for k in keys):\n", "    if True:\n",
           "test_reference_case_hex_v3.TestGateDiscrimination"),
    Mutant(FV, "    if np.any(off_arr < 0.0):\n", "    if False:\n",
           "test_hex_fv_solver_hex_v3.TestPositivityGateIssue60"),
    Mutant(FV, "    if dt > bound:\n", "    if False:\n", "test_hex_fv_solver_hex_v3.TestPositivityGateIssue60"),
    # Reality Anchor Phase 0b (hex-heat-torus, hex-mms-tri, solver layer).
    Mutant(FV, "        ni = np.where(nj == n, ni + n // 2, ni)\n", "        ni = np.where(nj == n, ni, ni)\n",
           "test_hex_fv_solver_hex_v3.TestTorusLattice"),
    Mutant(FV, "        midpoints = lattice.coords + 0.5 * lattice.h * SLOT_DIRECTIONS[slot]\n",
           "        midpoints = lattice.coords + 0.0 * lattice.h * SLOT_DIRECTIONS[slot]\n",
           "test_hex_fv_solver_hex_v3.TestEdgeConductances"),
    Mutant(FV, "        if not np.array_equal(c[rows, slot], c[lattice.neighbors[rows, slot], slot + 3]):\n",
           "        if False:\n", "test_hex_fv_solver_hex_v3.TestEdgeConductances"),
    Mutant(FV, "        if not curvature > 0.0:\n", "        if False:\n",
           "test_hex_fv_solver_hex_v3.TestConjugateGradient"),
    Mutant(FV, '        raise ValueError("solve_steady_diffusion supports the Dirichlet triangle only (singular on the '
               'torus)")\n',
           "        pass\n", "test_hex_fv_solver_hex_v3.TestSteadySolve"),
    Mutant(RC, "        return self.kappa(xy) * neg_laplacian - (self.kappa_gradient(xy) * self.solution_gradient(xy))"
               ".sum(axis=1)\n",
           "        return self.kappa(xy) * neg_laplacian\n", "test_reference_case_hex_v3.TestHexMmsTriStudyGate"),
    Mutant(RC, '        "O2_source_matches_flux_divergence": source_error <= _MMS_SOURCE_TOL,\n',
           '        "O2_source_matches_flux_divergence": True,\n',
           "test_reference_case_hex_v3.TestMmsGateDiscrimination"),
    # 2026-10-12 (E1012-07): the I1 rule moved into _i1_level_holds (V1/V2); same defect.
    Mutant(RC, '    return bool(level["cg_relative_residual"] <= bound\n'
               '                and level["iterative_to_discretisation_ratio"] <= _MMS_ITERATIVE_RATIO)\n',
           '    return bool(level["cg_relative_residual"] <= bound)\n',
           "test_reference_case_hex_v3.TestMmsGateDiscrimination"),
    Mutant(RC, "        criteria[\"C10_conservation\"] = all(level[\"conservation_residual\"] <= _CONSERVATION_TOL for "
               "level in levels)\n",
           "        criteria[\"C10_conservation\"] = True\n", "test_reference_case_hex_v3.TestHexHeatTorusStudyGate"),
    # Phase 1 instruments (T1 hex-heat-operator, Crank-Nicolson baseline).
    Mutant(FV, "    half = 0.5 * dt\n", "    half = dt\n", "test_hex_fv_solver_hex_v3.TestCrankNicolson"),
    Mutant(FV, "            raise ValueError(\"x0 is not representable at the scale of b\")\n"
               "        r = rhs - np.asarray(apply_a(x), dtype=np.float64)\n",
           "            raise ValueError(\"x0 is not representable at the scale of b\")\n"
           "        r = rhs.copy()\n",
           "test_hex_fv_solver_hex_v3.TestConjugateGradient"),
    # 2026-10-12 P1: the stopping rule is decided on the TRUE residual b - A x.
    Mutant(FV, "        # Pre-check passed: the true residual decides.\n"
               "        r = rhs - np.asarray(apply_a(x), dtype=np.float64)\n"
               "        rr = float(r @ r)\n",
           "        rr = rr_new\n",
           "test_hex_fv_solver_hex_v3.TestConjugateGradient"),
    Mutant(T1, "            for n in range(m, bound + 1):\n", "            for n in range(1, bound + 1):\n",
           "test_heat_operator_task_hex_v3.TestBasis"),
    Mutant(T1, "    sigma = (eigenvalues.min() / eigenvalues) ** float(config.spectral_decay)\n",
           "    sigma = (eigenvalues.min() / eigenvalues) ** 0.0\n",
           "test_heat_operator_task_hex_v3.TestPriorAndTruth"),
    Mutant(T1, "    digest.update(np.ascontiguousarray(u_t, dtype=\"<f8\").tobytes())\n", "",
           "test_heat_operator_task_hex_v3.TestManifest"),
    # 2026-12-29: the H1 seminorm is a sum of squared edge differences, each edge once, on scaled fields.
    Mutant(T1, "np.nonzero((neighbors < 0) | (neighbors >", "np.nonzero((neighbors >", T1M, expect=(T1E,)),
    Mutant(T1, "(neighbors > np.arange(neighbors.shape[0])[:, None])", "(neighbors >= 0)", T1M, expect=(T1E,)),
    Mutant(T1, "u[row] - np.where(interior, u[other], 0.0)", "u[row] - u[other]", T1M, expect=(T1E,)),
    Mutant(T1, " / 3.0**0.25\n", " / 3.0**0.5\n", T1M, expect=(T1E,)),
    Mutant(T1, "    norms = [_row_norm((u[row] - np.where(interior, u[other], 0.0))[None])[0] for u in v]\n",
           "    norms = [max(-lattice.cell_area * float(u @ __import__('hex_fv_solver_hex_v3').apply_hex_laplacian("
           "u, lattice)), 0.0) ** 0.5 * 3.0**0.25 for u in v]\n", T1M,
           expect=("test_h1_agrees_with_exact_arithmetic_on_top_of_a_constant", "test_h1_of_a_constant_on_the_torus")),
    Mutant(T1, "    lattice = _check_lattice(lattice)\n    p = np.atleast_2d(", "    p = np.atleast_2d(", T1M,
           expect=("test_every_metric_checks_the_lattice",)),
    Mutant(T1, "_h1_seminorm(_scaled_pair(t, t)[1], lattice) == 0.0", "_h1_seminorm(scaled_t, lattice) == 0.0", T1M,
           expect=("test_metrics_are_exact_at_extreme_finite_scales",)),
    Mutant(T1, "_h1_seminorm(_scaled_pair(t, t)[1], lattice) == 0.0", "np.all(t == 0.0, axis=1)", T1M,
           expect=("test_h1_of_a_constant_on_the_torus", "test_one_constant_truth_in_a_batch_is_refused")),
    # 2026-10-23 HNT-R86-03/-04 (issue #82, cross-family GPT-6 R86): whole-string digests,
    # break-even beyond the float range.
    Mutant(P1, '_HEX40 = re.compile(r"^[0-9a-f]{40}\\Z")\n', '_HEX40 = re.compile(r"^[0-9a-f]{40}$")\n',
           "test_phase1_protocol_hex_v3.TestDigestStringsAreWholeStrings"),
    Mutant(P1, '_HEX64 = re.compile(r"^[0-9a-f]{64}\\Z")\n', '_HEX64 = re.compile(r"^[0-9a-f]{64}$")\n',
           "test_phase1_protocol_hex_v3.TestDigestStringsAreWholeStrings"),
    Mutant(P1, "    if math.isfinite(quotient):\n", "    if True:\n",
           "test_phase1_protocol_hex_v3.TestBreakEvenRange"),
    # 2026-10-22 NTK_TRAJECTORY_v1: each guard and each closed-form metric of the trajectory.
    Mutant(NT, "    if given != steps:\n", "    if False:\n", "test_ntk_trajectory_hex_v3.TestFailClosed"),
    # 2026-10-23 HNT-R25-01 (cross-family GPT-6 R25): the duplicate-bytes refusal was
    # retracted (equal bytes prove neither a copy nor stationarity), so its mutant is gone;
    # these pin the markers that replace it and the record check that enforces them.
    Mutant(NT, "        unchanged, stationary = _stationarity(previous, state_digest, kernel_digest)\n",
           "        unchanged, stationary = False, None\n", "test_ntk_trajectory_hex_v3.TestRepeatedStates"),
    Mutant(NT, "        unchanged, stationary = _stationarity(previous, state_digest, kernel_digest)\n",
           "        unchanged, stationary = _stationarity(entries[0] if entries else None, "
           "state_digest, kernel_digest)\n",
           "test_ntk_trajectory_hex_v3.TestRepeatedStates"),
    Mutant(NT, "    return True, \"measured_zero\" if previous.kernel_sha256 == kernel_digest else \"not_measured\"\n",
           "    return True, \"measured_zero\"\n", "test_ntk_trajectory_hex_v3.TestRepeatedStates"),
    Mutant(NT, "            repeated_state_digest_of=None if repeated_of == step else repeated_of,\n",
           "            repeated_state_digest_of=None,\n", "test_ntk_trajectory_hex_v3.TestRepeatedStates"),
    Mutant(NT, "            if e[key] != value or type(e[key]) is not type(value):\n", "            if False:\n",
           "test_ntk_trajectory_hex_v3.TestRecordCheck"),
    Mutant(NT, " or type(e[key]) is not type(value):\n", ":\n", "test_ntk_trajectory_hex_v3.TestRecordCheck"),
    Mutant(NT, "        if value.dtype != ref.dtype or value.shape != ref.shape:\n",
           "        if value.shape != ref.shape:\n", "test_ntk_trajectory_hex_v3.TestFailClosed"),
    Mutant(NT, "        if tensor_sha256(inputs) != inputs_digest:\n", "        if False:\n",
           "test_ntk_trajectory_hex_v3.TestFailClosed"),
    Mutant(NT, "    if any(m.training for m in model.modules()):\n", "    if False:\n",
           "test_ntk_trajectory_hex_v3.TestFailClosed"),
    Mutant(NT, "    return min(1.0, max(0.0, 1.0 - cosine))\n", "    return min(1.0, max(0.0, 1.0 - cosine ** 2))\n",
           "test_ntk_trajectory_hex_v3.TestClosedForms"),
    Mutant(NT, "    if np.array_equal(sa, sb):\n", "    if False:\n", "test_ntk_trajectory_hex_v3.TestBinding"),
    Mutant(NT, "        k0 = entries[0].kernel if entries else kernel\n",
           "        k0 = entries[-1].kernel if entries else kernel\n", "test_ntk_trajectory_hex_v3.TestClosedForms"),
    Mutant(NT, "dist_prev / (step - previous.step)", "dist_prev", "test_ntk_trajectory_hex_v3.TestClosedForms"),
    Mutant(NT, "    effective_rank = float(np.sum(diag)) ** 2 / fro2\n",
           "    effective_rank = float(np.sum(diag)) / math.sqrt(fro2)\n",
           "test_ntk_trajectory_hex_v3.TestClosedForms"),
    Mutant(NT, "(math.sqrt(fro2) * float(target @ target))", "float(target @ target)",
           "test_ntk_trajectory_hex_v3.TestClosedForms"),
    Mutant(NT, "        h.update(encoded)\n", "", "test_ntk_trajectory_hex_v3.TestBinding"),
    Mutant(NT, "    h.update(_tensor_header(t))\n", "", "test_ntk_trajectory_hex_v3.TestBinding"),
    # 2026-10-23 HNT-R85-01: the loader gets the private snapshot; loading the caller's
    # dict would let neuraloperator's loader pop "_metadata" from it.
    Mutant(NT, "        twin.load_state_dict(snapshot, strict=True)\n",
           "        twin.load_state_dict(state, strict=True)\n", "test_ntk_trajectory_hex_v3.TestConstructorMetadata"),
    Mutant(NT, "        if state_dict_sha256(snapshot) != state_digest:\n", "        if False:\n",
           "test_ntk_trajectory_hex_v3.TestPreflightBinding"),
    # 2026-10-23 HNT-R86-01/-02 (cross-family GPT-6 R86): metadata aliasing, drift range.
    Mutant(NT, "            if k == _QUALIFIED_NAME:\n", "            if False:\n",
           "test_ntk_trajectory_hex_v3.TestMetadataAliasing"),
    Mutant(NT, "            if type(k) is not str:\n", "            if False:\n",
           "test_ntk_trajectory_hex_v3.TestMetadataAliasing"),
    Mutant(NT, "    if math.isfinite(drift):\n        return drift  # the v1 formula",
           "    if True:\n        return drift  # the v1 formula", "test_ntk_trajectory_hex_v3.TestDriftRange"),
    Mutant(NT, "    if not math.isfinite(drift):\n        raise NTKTrajectoryError(\"relative drift exceeds",
           "    if False:\n        raise NTKTrajectoryError(\"relative drift exceeds",
           "test_ntk_trajectory_hex_v3.TestDriftRange"),
    Mutant(NT, " or _metadata_bytes(key, value) != _metadata_bytes(key, ref):\n", ":\n",
           "test_ntk_trajectory_hex_v3.TestConstructorMetadata"),
    # 2026-10-26 XF-R88-M2 / XF-R34 (cross-family GPT-6 R88, R34): a callable binds only
    # under a name that leads back to it; the loaded copy must give back the digest.
    Mutant(NT, " and _names_itself(obj, module, qualname)):\n", "):\n",
           "test_ntk_trajectory_hex_v3.TestCrossFamilyR88R98"),
    Mutant(NT, "    if target is obj:\n", "    if True:\n", "test_ntk_trajectory_hex_v3.TestCrossFamilyR88R98"),
    Mutant(NT, "qualname.rpartition(\".\")[2] == name", "True", "test_ntk_trajectory_hex_v3.TestCrossFamilyR88R98"),
    Mutant(NT, "vars(namespace).get(name) is obj", "vars(namespace).get(name) is not None",
           "test_ntk_trajectory_hex_v3.TestCrossFamilyR88R98"),
    Mutant(NT, "        if _loaded_digest(twin, reference) != state_digest:\n", "        if False:\n",
           "test_ntk_trajectory_hex_v3.TestCrossFamilyR88R98"),
    Mutant(NT, "        if _loaded_digest(twin, reference) != state_digest:\n",
           "        if state_dict_sha256(twin.state_dict()) != state_digest:\n",
           "test_ntk_trajectory_hex_v3.TestCrossFamilyR88R98"),
    # DDP runner (spec/DDP_RUNNER_v1.md, ROADMAP "DDP-Integration des Runners"): every
    # rank decision is agreed. A mutant that makes ranks disagree ends in a gloo
    # timeout (60 s) or a wrong result; both turn TestTwoRanks red.
    Mutant(RU, "            status = self.dist.max_int(local)\n", "            status = local\n", T2),
    # DDP_RUNNER v1.1 section 3.6: an error after backward is held and agreed.
    # v1.1 review round: failing ranks named, own error logged and kept, unscale_ held.
    Mutant(DDP, "        flags[self.rank] = 1 if failed_here else 0\n",
           "        flags[0] = 1 if failed_here else 0\n", T2),
    Mutant(DDP, "            if error is None or exc is error:\n", "            if True:\n",
           "test_ddp_hex_v3.TestWorldSizeOne"),
    # Codex P2 on #97: the rank-identification all-reduce runs under keeping(error) too.
    Mutant(DDP, "        with self.keeping(error):\n            ranks = self.failed_ranks(error is not None)\n",
           "        if True:\n            ranks = self.failed_ranks(error is not None)\n",
           "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(DDP, '            logger.error("rank %d: %s failed', '            logger.debug("rank %d: %s failed',
           "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(RU, '                    logger.error("step %d failed after backward on this rank',
           '                    logger.debug("step %d failed after backward on this rank',
           "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(RU, "                self.grad_scaler.scale(loss).backward()\n",
           "                self.grad_scaler.scale(loss).backward()\n"
           "                self.grad_scaler.unscale_(self.optimizer)\n", "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(RU, "        self.dist.raise_agreed_failure(step_error, n_step_failed > 0, self._held_what())\n", "", T2),
    Mutant(RU, '            self.dist.raise_agreed_failure(step_error, n_step_failed > 0, '
           'self._held_what("the mid-epoch save"))\n', "", T2),
    Mutant(RU, "                    self._post_step_error = exc\n                    return loss_val, False, None\n",
           "                    raise\n", T2),
    Mutant(RU, "                    if _is_oom(exc):\n                        del pred\n",
           "                    if False:\n                        del pred\n", "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(RU, 'status == 2, f"training step', 'False, f"training step', T2),
    Mutant(RU, '        self.dist.run_agreed(self._build, what="runner construction")\n',
           "        self._build()\n", T2),
    Mutant(RU, "            loss_sum, n_batches, sq_err_sum, sq_ref_sum = self.dist.all_reduce_sum_rank0(local)\n",
           "            loss_sum, n_batches, sq_err_sum, sq_ref_sum = local\n", T2),
    Mutant(RU, "            self.dist.check_exact_partition(\n                indices,",
           "            (lambda *a, **k: None)(\n                indices,", T2),
    Mutant(RU, "        if self.dist is None:\n            return self._save_checkpoints_local(",
           "        if True:\n            return self._save_checkpoints_local(", T2),
    Mutant(RU, "        if self.dist is not None:\n            self._require_equal_batch_count()\n", "", T2),
    # v1.3: the weights are one of five resume digests; the stop itself has its own mutant below
    Mutant(RU, '            ("model weights", _module_digest(self.raw_model, model_skip)),\n',
           '            ("model weights", _state_digest(None)),\n', T2,
           expect=(RW,)),
    Mutant(RU, '        report = self.dist.run_agreed(self._resume_local, what="resume")\n',
           "        report = self._resume_local()\n", T2),
    Mutant(RU, "            loss_sum, loss_n, grad_sum, grad_n = self.dist.all_reduce_sum(\n"
           "                [loss_sum, loss_n, grad_sum, grad_n]\n            )\n", "            pass\n", T2),
    Mutant(RU, "        self.ckpt_mgr.run_id = self.dist.broadcast_bytes(\n"
           "            bytes.fromhex(self.ckpt_mgr.run_id) if self.dist.rank == 0 else None, 16\n        ).hex()\n",
           "", T2),
    Mutant(DDP, "            failed_somewhere = self.any_true(error is not None)\n",
           "            failed_somewhere = False\n", T2),
    Mutant(DDP, "        if lo != hi:\n", "        if False:\n", T2),
    # Independent review of #92 (2026-10-30): errors before the forward, buffers,
    # config, lying len(), per-rank loader generators, rank-0-bound sums.
    Mutant(RU, "                prepared = self._prepare_step(batch)\n            except StopIteration:",
           "                prepared = None\n            except StopIteration:", T2),
    Mutant(RU, "        if n_exhausted:\n", "        if False:\n", T2),
    Mutant(RU, "            self._sync_buffers()\n", "            pass\n", T2),
    Mutant(RU, "        if self.dist.any_true(ref != mine):\n            raise DistributedContractError(\n"
           "                \"RunnerConfig", "        if False:\n            raise DistributedContractError(\n"
           "                \"RunnerConfig", T2),
    Mutant(RU, "                if per_rank is not None:\n"
           "                    gen.set_state(per_rank[self.dist.rank].cpu())\n",
           "                pass\n", T2),
    Mutant(RU, '            restore_rng_state_tensors({key: states[key][self.dist.rank] for key in ("torch", "python", '
           '"numpy")})\n', '            torch.random.set_rng_state(states["torch"][self.dist.rank])\n', T2),
    Mutant(DDP, "        dist.all_reduce(t, op=dist.ReduceOp.SUM)\n        dist.broadcast(t, src=0)\n",
           "        dist.all_reduce(t, op=dist.ReduceOp.SUM)\n", T2),
    # Review round 2 on 205f293: buffer shapes, OOM while preparing, effective AMP.
    Mutant(DDP, '            [f"{n}|{b.dtype}|{tuple(b.shape)}" for n, b in buffers],\n',
           "            [n for n, _ in buffers],\n", T2),
    Mutant(RU, "        mine = hashlib.sha256(_config_digest(config) + "
           'self._effective_amp().encode("utf-8")).digest()\n',
           "        mine = _config_digest(config)\n", T2),
    Mutant(RU, "                if _is_oom(exc):\n                    # Preparing runs",
           "                if False:\n                    # Preparing runs", "test_ddp_hex_v3.TestWorldSizeOne"),
    # Review round 3: the OOM rescue never raises (it runs before the agreement).
    Mutant(RU, "        except Exception:\n            logger.error(\"OOM rescue: freeing memory failed\")\n",
           "        except ZeroDivisionError:\n            logger.error(\"OOM rescue: freeing memory failed\")\n",
           "test_ddp_hex_v3.TestWorldSizeOne"),
    # Per-rank RNG streams across a resume (dropout + rank seeds must continue).
    Mutant(RU, "        if self.dist is not None:\n            self._restore_rank_rng(report)\n",
           "        pass\n", T2),
    Mutant(RU, "        rank_rng = self._gather_rank_rng_states() if save_state else None\n",
           "        rank_rng = None\n", T2),
    # Mid-epoch resume (spec/MID_EPOCH_RESUME_v1.md): interrupted == uninterrupted.
    Mutant(RU, "        if mid is not None:\n            restore_rng_state_tensors(self._resume_rng_at_step)\n",
           "        if False:\n            restore_rng_state_tensors(self._resume_rng_at_step)\n", ME),
    Mutant(RU, '            torch.random.set_rng_state(mid["epoch_start"]["torch_rng"].cpu())\n', "", ME),
    Mutant(RU, "                if state is not None:\n                    gen.set_state(state.cpu())\n",
           "                pass\n", ME),
    Mutant(RU, '        epoch_losses: List[float] = list(mid["losses"]) if mid is not None else []\n',
           "        epoch_losses: List[float] = []\n", ME),
    Mutant(RU, '            self.anomaly_detector.loss_history.extend(_float_list(history, "anomaly_history"))\n',
           "            pass\n", ME),
    Mutant(RU, "            for done in range(skip):\n", "            for done in range(0):\n", ME),
    # A persistent-worker iterator breaks the replay: refused at construction and at resume.
    Mutant(RU, "        if config.save_every_n_steps > 0:\n            _refuse_persistent_workers(",
           "        if False:\n            _refuse_persistent_workers(", ME),
    Mutant(RU, "            _refuse_persistent_workers(\n                self.train_loader, f\"resume checkpoint",
           "            (\n                self.train_loader, f\"resume checkpoint", ME),
    # Review of #94: skips carried, loader shape pinned, rank buffers under
    # broadcast_buffers=False, per-rank anomaly history, agreed position.
    Mutant(RU, '        n_anomalies = mid["n_anomalies"] if mid is not None else 0\n',
           "        n_anomalies = 0\n", ME),
    Mutant(RU, "    if shape != list(loader_shape):\n", "    if False:\n", ME),
    Mutant(RU, '            if not getattr(self.model, "broadcast_buffers", True):\n',
           "            if False:\n", T2),
    Mutant(RU, '            if mid["buffers"] is not None:\n', "            if False:\n", T2),
    Mutant(RU, "                if got != have:\n", "                if False:\n", "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(RU, '            history = states.get("anomaly_history")\n', "            history = None\n", T2),
    Mutant(RU, "             -1 if done is None else done],\n", "             -1 if done is None else 0],\n", T2),
    # Codex #94: generators owned by the sampler or a batch sampler, each once.
    Mutant(RU, '                (f"{name}.sampler", getattr(loader, "sampler", None)),\n', "", ME),
    Mutant(RU, '                 getattr(getattr(loader, "batch_sampler", None), "sampler", None)),\n',
           "                 None),\n", ME),
    Mutant(RU, "                if isinstance(gen, torch.Generator) and id(gen) not in seen:\n",
           "                if isinstance(gen, torch.Generator):\n",
           "test_runner_hex_v3.TestLoaderGeneratorResume"),
    Mutant(RU, "            if recorded != current:\n", "            if False:\n", ME),
    Mutant(RU, "    if len(losses) + n_anomalies != done or len(grad_norms) > len(losses):\n", "    if False:\n",
           "test_mid_epoch_resume_hex_v3.TestMidEpochRecord"),
    Mutant(RU, '    if record.get("world_size") != world_size:\n', "    if False:\n",
           "test_mid_epoch_resume_hex_v3.TestMidEpochRecord"),
    # The same contract, pinned in-process (world size 1 and no process group).
    Mutant(RU, "            best_report = self.ckpt_mgr.save_best_model_checkpoint(\n"
           "                model=self.raw_model,",
           "            best_report = self.ckpt_mgr.save_best_model_checkpoint(\n"
           "                model=self.model,", "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(RU, "        if self.adapter is not None and self.adapter.model is not self.model:\n",
           "        if False:\n", "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(RU, "        if first != second:\n", "        if False:\n", "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(DDP, "    gauss = _bits_float(py[-1]) if py[-2] else None\n", "    gauss = None\n",
           "test_ddp_hex_v3.TestRunnerWithoutProcessGroup"),
    Mutant(RU, '            self.failure_dir = self.failure_dir / f"rank{self.dist.rank}"\n', "            pass\n",
           "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(RU, "            if callable(set_epoch):\n                set_epoch(epoch)\n",
           "            if False:\n                set_epoch(epoch)\n",
           "test_ddp_hex_v3.TestRunnerWithoutProcessGroup"),
    Mutant(DDP, "        if duplicated or missing:\n", "        if missing:\n", "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(DDP, "        if self.any_true(out_of_range):\n", "        if False:\n", "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(DDP, "        return iter(range(self.rank, self.dataset_len, self.num_replicas))\n",
           "        padded = -(-self.dataset_len // self.num_replicas) * self.num_replicas\n"
           "        return iter([i % max(self.dataset_len, 1) for i in range(self.rank, padded, self.num_replicas)])\n",
           "test_ddp_hex_v3.TestExactDistributedEvalSampler"),
    # DDP_RUNNER v1.2 section 3.7 / NTK-R5-NR03: a non-finite gradient norm skips the
    # update (no NaN weights, EMA or checkpoints), a non-finite parameter after the
    # step stops the run, and the ranks must agree that all or none skipped.
    # R12 phase 2: the no-scaler skip reads the shared ``take`` (retargeted, same guard)
    Mutant(RU, "            if not take:\n", "            if False:\n", NF),
    Mutant(RU, "            self._check_parameters_finite()\n", "            pass\n", NF),
    Mutant(RU, "                if not stepped:\n"
               "                    self._record_skipped_update(batch, loss_val, grad_norm_val)\n",
           "                if not stepped:\n                    pass\n", NF),
    # second round: the GradScaler's own skip (scale backoff) skips the EMA and counts as skipped
    # (third round: retargeted, the backoff test is now an assignment)
    Mutant(RU, "            backoff = self.grad_scaler.get_scale() < scale_before\n",
           "            backoff = False\n", NF),
    Mutant(RU, "            backoff = self.grad_scaler.get_scale() < scale_before\n",
           "            backoff = self.grad_scaler.get_scale() != scale_before\n", NF),
    # third round (HX102-02/-04): a non-finite norm unscale_ did not see skips scaler.step,
    # and only a scale backoff is routine (no capsule)
    Mutant(RU, "        take = math.isfinite(grad_norm_val)\n", "        take = True\n", NF),
    # (the replacement called _scaler_active(), removed in 40ff255: the mutant then died of
    # an AttributeError, not of a test; it now says what the removed helper said)
    Mutant(RU, "        if self._scaler_backoff:\n", "        if self.grad_scaler is not None:\n", NF),
    # third round (HX102-01): an OSError recording a skipped update escapes the held region
    # (HX102-03 put the skip count between the record and the except: site moved with it)
    Mutant(RU, "                        self._count_skip(batch, loss_val, counts=not self._routine_backoff())\n"
               "                except Exception as exc:\n",
           "                        self._count_skip(batch, loss_val, counts=not self._routine_backoff())\n"
           "                except Exception as exc:\n"
           "                    if isinstance(exc, OSError):\n"
           "                        raise\n", "test_ddp_hex_v3.TestWorldSizeOne"),
    Mutant(RU, "            if p.numel() and (p.is_floating_point() or p.is_complex()):\n",
           "            if p.is_floating_point() or p.is_complex():\n", NF),
    # (issue #133: the norm moved to the shared _all_finite, same guard, retargeted)
    Mutant(RU, "    finite = [torch.isfinite(torch.stack(torch._foreach_norm(ts, float(\"inf\")))).all()\n",
           "    finite = [torch.isfinite(torch.stack(torch._foreach_norm(ts, 2.0))).all()\n", NF),
    Mutant(RU, "        if self.config.check_finite_params:\n            self._check_parameters_finite()\n",
           "        if True:\n            self._check_parameters_finite()\n", NF),
    # Issue #133: with float16 parameters a finite gradient norm does not bound the
    # optimizer state (Adam/RMSprop square averages overflow, the weight freezes
    # silently); the state is checked after every applied step, only then.
    Mutant(RU, "            self._check_optimizer_state_finite()\n", "            pass\n", OSF),
    Mutant(RU, "        if not any(p.dtype == torch.float16 for group in self.optimizer.param_groups "
               "for p in group[\"params\"]):\n", "        if True:\n", OSF),
    Mutant(RU, "        if not any(p.dtype == torch.float16 for group in self.optimizer.param_groups "
               "for p in group[\"params\"]):\n", "        if False:\n", OSF),
    # (second round: entries and labels moved into helpers shared with the resume check, retargeted)
    Mutant(RU, "                if t.numel() and (t.is_floating_point() or t.is_complex())]\n",
           "                if t.is_floating_point() or t.is_complex()]\n", OSF),
    Mutant(RU, "        if _all_finite([t for _, _, t in entries]):\n", "        if True:\n", OSF),
    Mutant(RU, "                if not bool(torch.isfinite(t).all())]\n", "                if True]\n", OSF),
    Mutant(RU, "        if not isinstance(state, dict):\n            continue\n",
           "        if not isinstance(state, dict):\n            pass\n", OSF),
    Mutant(RU, "                elif isinstance(item, dict):\n                    stack.extend(item.values())\n",
           "                elif isinstance(item, dict):\n                    pass\n", OSF),
    Mutant(RU, "                elif isinstance(item, (list, tuple)):\n                    stack.extend(item)\n",
           "                elif isinstance(item, (list, tuple)):\n                    pass\n", OSF),
    Mutant(RU, "                    yield param, key, item\n", "                    yield None, key, item\n", OSF),
    # Second round of #133: a resume checkpoint is checked once after loading (weights, EMA
    # weights, optimizer state, every dtype); without it an inf float32 state resumed and froze
    # its weight silently, and load_state_dict casts a finite float32 state above 65504 to inf.
    Mutant(RU, "        self._check_resumed_state_finite(resume_path)\n", "        pass\n", RSF),
    Mutant(RU, "        if not self.config.check_finite_params:\n            return\n        weights = ",
           "        if False:\n            return\n        weights = ", RSF),
    Mutant(RU, "        if self.ema_model is not None:\n            weights += [",
           "        if False:\n            weights += [", RSF),
    Mutant(RU, "for n, p in weights if p.numel() and (p.is_floating_point() or p.is_complex())]\n",
           "for n, p in weights if p.is_floating_point() or p.is_complex()]\n", RSF),
    Mutant(RU, "        if not _all_finite([t for _, t in weights]):\n", "        if False:\n", RSF),
    Mutant(RU, "        if not _all_finite([t for _, _, t in entries]):\n", "        if False:\n", RSF),
    Mutant(RU, "            bad = [n for n, t in weights if not bool(torch.isfinite(t).all())]\n",
           "            bad = [n for n, t in weights]\n", RSF),
    # Codex P2 on #135: broadcast_buffers=False copies each rank's own saved buffers over the
    # checked state; their normalisation statistics are checked inside the agreed resume.
    Mutant(RU, "                if self.config.check_finite_params:\n                    # these overwrite",
           "                if False:\n                    # these overwrite", W1),
    Mutant(RU, "                if self.config.check_finite_params:\n                    # these overwrite",
           "                if True:\n                    # these overwrite", W1),
    Mutant(RU, '                    stats = {n for n, _ in _norm_running_stats(self.raw_model, "")}\n',
           "                    stats = set()\n", W1),
    Mutant(RU, "                    bad = sorted(n for n in stats & saved.keys()"
           " if not bool(torch.isfinite(saved[n]).all()))\n",
           "                    bad = sorted(n for n in stats & saved.keys())\n", W1),
    # Third round of #133: the running statistics of normalisation layers are checked on resume
    # (a NaN running_mean trained on, EMA validation val_loss=nan each epoch), and the EMA gives
    # buffer entries with a +/-inf the exact value instead of torch's lerp NaN (a -inf attention
    # mask turned NaN on the second update).
    Mutant(RU, '        weights += _norm_running_stats(self.raw_model, "")\n', "", RSF),
    Mutant(RU, '            weights += _norm_running_stats(self.ema_model.module, "ema:")\n',
           "            pass\n", RSF),
    Mutant(RU, '            for key in ("running_mean", "running_var"):\n',
           '            for key in ("running_mean",):\n', RSF),
    Mutant(RU, "                if isinstance(t, torch.Tensor) and not nn.parameter.is_lazy(t):\n",
           "                if isinstance(t, torch.Tensor):\n", RSF),
    Mutant(RU, "                if isinstance(t, torch.Tensor) and not nn.parameter.is_lazy(t):\n",
           "                if not nn.parameter.is_lazy(t):\n", RSF),
    Mutant(RU, '(f"{prefix}{name}.{key}" if name else f"{prefix}{key}", t)',
           '(f"{prefix}{name}.{key}", t)', RSF),
    Mutant("ema_hex_v3.py", "            multi_avg_fn = _exact_on_infinite_buffers(multi_avg_fn, decay, ema_module)\n",
           "            pass\n", EIB),
    Mutant("ema_hex_v3.py", '        ema_module["module"] = ema_model.module\n', "", EIB),
    Mutant("ema_hex_v3.py",
           "        buffers = {b.data_ptr() for b in module.buffers()} if module is not None else set()\n",
           "        buffers = {b.data_ptr() for b in module.parameters()} if module is not None else set()\n",
           EIB),
    Mutant("ema_hex_v3.py", "            if e.data_ptr() not in buffers:\n                continue\n", "", EIB),
    Mutant("ema_hex_v3.py", "            sel = (inf_e | inf_m) & ~torch.isnan(e) & ~torch.isnan(m)\n",
           "            sel = (inf_e | inf_m) & ~torch.isnan(m)\n", EIB),
    Mutant("ema_hex_v3.py", "            sel = (inf_e | inf_m) & ~torch.isnan(e) & ~torch.isnan(m)\n",
           "            sel = (inf_e | inf_m) & ~torch.isnan(e)\n", EIB),
    Mutant("ema_hex_v3.py", "            if weight == 0.0:\n", "            if False:\n", EIB),
    Mutant("ema_hex_v3.py", "            elif weight == 1.0:\n", "            elif False:\n", EIB),
    Mutant("ema_hex_v3.py", "                target = torch.where(inf_m, m, e)\n",
           "                target = e.clone()\n", EIB),
    Mutant("ema_hex_v3.py",
           '                target = torch.where(inf_e & inf_m & (e != m), torch.full_like(e, float("nan")), target)\n',
           "                pass\n", EIB),
    Mutant("ema_hex_v3.py", "            e.copy_(torch.where(sel, target, e))\n", "            pass\n", EIB),
    # (the round-2b is_enabled() guard is gone: since HX102-02 a non-finite norm skips
    # before scaler.step, so a disabled scaler behaves like none and its mutant was
    # equivalent -- M167 survived the full probe on 3ba3835; the behaviour stays pinned by
    # test_disabled_grad_scaler_takes_the_no_scaler_path)
    # HX102-03 (E1109-06a): max_consecutive_skips -- reset on a healthy step, the
    # exact limit, 0 = off, both skip paths, the routine-backoff exemption, the
    # count in both resume checkpoints and its restore, the agreed stop under DDP
    Mutant(RU, "            self._consecutive_skips = 0\n            return loss_val, True, grad_norm_val\n",
           "            return loss_val, True, grad_norm_val\n", CS),
    Mutant(RU, "        if limit == 0 or self._consecutive_skips < limit:\n",
           "        if limit == 0 or self._consecutive_skips <= limit:\n", CS),
    Mutant(RU, "        if limit == 0 or self._consecutive_skips < limit:\n",
           "        if self._consecutive_skips < limit:\n", CS),
    Mutant(RU, "                self._count_skip(batch, loss_val, counts=True)\n", "", CS),
    # two lines: the single 20-space line is also a substring of the 24-space DDP one
    Mutant(RU, "                    self._record_skipped_update(batch, loss_val, grad_norm_val)\n"
               "                    self._count_skip(batch, loss_val, counts=not self._routine_backoff())\n",
           "                    self._record_skipped_update(batch, loss_val, grad_norm_val)\n", CS),
    Mutant(RU, "                        self._count_skip(batch, loss_val, counts=not self._routine_backoff())\n"
               "                except Exception as exc:\n",
           "                except Exception as exc:\n", T2),
    Mutant(RU, "        return self._scaler_backoff and self.grad_scaler.get_scale() > 0\n",
           "        return self._scaler_backoff\n", CS),
    Mutant(RU, "        return self._scaler_backoff and self.grad_scaler.get_scale() > 0\n",
           "        return False\n", CS),
    Mutant(RU, "        self._consecutive_skips = skips\n", "        pass\n", CS),
    Mutant(RU, '"mid_epoch": record, "consecutive_skips": self._consecutive_skips}',
           '"mid_epoch": record}', CS),
    Mutant(RU, '                "consecutive_skips": self._consecutive_skips,\n', "", CS),
    Mutant(RU, "        if self.dist is None:\n            raise error\n", "        raise error\n", T2),
    Mutant(RU, "            self._grad_skip_pending = True\n", "            pass\n", T2),
    Mutant(RU, "        if 0 < n_grad_skipped < self.dist.world_size:\n", "        if False:\n", T2),
    Mutant(RU, '        self._agreed_grad_skip(n_grad_skipped, f"step {self.global_step}")\n', "", T2),
    Mutant(RU, '            self._agreed_grad_skip(n_grad_skipped, "the mid-epoch save")\n', "", T2),
    # Issue #82 residuals (2026-10-30): no inf from finite data, dirty-tree slot,
    # break-even bound to the equal-accuracy rule.
    Mutant(P1, "    if np.all(np.isfinite(out)):\n        return out\n", "    return out\n", I82),
    Mutant(P1, "    scale = 2.0 ** -(max(1, int(n)).bit_length() + 1)\n", "    scale = 0.5\n", I82),
    Mutant(P1, "        if not isinstance(dirty, bool):\n", "        if False:\n", I82),
    Mutant(P1, "    if upper < float(fe[-1]) or upper > float(fe[0]):\n        return None\n", "", I82),
    Mutant(P1, "    return np.where(np.isfinite(out), out, fallback)\n", "    return fallback\n", I82),
    # 2026-11-05 D-T1-2 (spec/PHASE1_PROTOCOL_v1.md section 2a, HEX_FV_SOLVER_v1.md nesting): the refined
    # baseline solve, its injection, the input identity and the registered-refinement binding.
    Mutant(FV, "    if k & (k - 1):\n", "    if False:\n", "test_hex_fv_solver_hex_v3.TestNestedNodeIndex"),
    Mutant(FV, "    index = table[k * ci, k * cj]\n", "    index = table[ci, cj]\n",
           "test_hex_fv_solver_hex_v3.TestNestedNodeIndex"),
    Mutant(P1, "        if k & (k - 1):\n", "        if False:\n", RBC),
    # site follows the NaN-safe form of issue #130 (the mutant still removes the identity check)
    Mutant(P1, "    if not deviation <= _REFINED_INPUT_ULPS * np.finfo(np.float64).eps * scale:\n", "    if False:\n",
           RBC),
    Mutant(P1, '        return (out if inject is None else out[inject]), int(info["cg_iterations"])\n',
           '        return (out if inject is None else out[:len(inject)]), int(info["cg_iterations"])\n', RBC),
    Mutant(P1, '        if p["n_solve"] != k * n:\n', "        if False:\n",
           "test_phase1_protocol_hex_v3.TestRefinedCurveInTheDecision"),
    # 2026-11-05 fair prolongation and Richardson (section 2a, second round): the P1 interpolant's
    # midpoint rule and its boundary value, the extrapolation formula, the k = 1 label, and the
    # scheme / prolongation binding of the decision.
    Mutant(FV, "        out[fine.neighbors[index, slot]] = 0.5 * (u + partner_value)\n",
           "        out[fine.neighbors[index, slot]] = u\n", "test_hex_fv_solver_hex_v3.TestProlongateLinear"),
    Mutant(FV, "        partner_value = np.where(partner >= 0, u[np.maximum(partner, 0)], 0.0)\n",
           "        partner_value = u[np.maximum(partner, 0)]\n", "test_hex_fv_solver_hex_v3.TestProlongateLinear"),
    Mutant(P1, '                holder["out"] = ((4.0 * out_f - out_c) / 3.0, it_c + it_f)\n',
           '                holder["out"] = (out_f, it_c + it_f)\n', FRR),
    Mutant(P1, '            n_solve=n_solve, prolongation="none" if k == 1 and scheme == _REGISTERED_SCHEME else '
           'prolongation,\n', '            n_solve=n_solve, prolongation=prolongation,\n', FRR),
    Mutant(P1, '        if p["scheme"] != _REGISTERED_SCHEME:\n', "        if False:\n",
           "test_phase1_protocol_hex_v3.TestRefinedCurveInTheDecision"),
    Mutant(P1, '        if p["prolongation"] != expected_prolongation:\n', "        if False:\n",
           "test_phase1_protocol_hex_v3.TestRefinedCurveInTheDecision"),
    # 2026-12-03 ADR-003 E1d (section 5b): the refinement-sensitivity report and the registered producer.
    Mutant(P1,
           "        refinements=_REGISTERED_REFINEMENTS, prolongation=_REGISTERED_PROLONGATION, richardson=False)\n",
           "        refinements=(1,), prolongation=_REGISTERED_PROLONGATION, richardson=False)\n", RBP,
           expect=("test_every_registered_setting_is_pinned_and_none_is_a_parameter",
                   "test_the_output_passes_every_coordinate_check_and_the_default_producer_does_not")),
    Mutant(P1,
           "    return GuardedRule(rule, True, all(claims), value, basis, dict(values)[reference] is None, values)\n",
           "    return GuardedRule(rule, True, any(claims), value, basis, dict(values)[reference] is None, values)\n",
           RSE, expect=("test_a_guarded_reading_is_never_weaker_than_the_registered_decision",
                        "test_a_refined_point_above_the_chord_flips_the_registered_verdict_and_is_reported")),
    Mutant(P1,
           "    return GuardedRule(rule, True, all(claims), value, basis, dict(values)[reference] is None, values)\n",
           "    return GuardedRule(rule, True, all(claims), value, basis, False, values)\n",
           RSE, expect=("test_the_guard_keeps_what_e1_is_for",)),
    Mutant(P1, "the basis when it ties.\n    value, basis = min(defined, key=lambda pair: pair[0])\n",
           "the basis when it ties.\n    value, basis = max(defined, key=lambda pair: pair[0])\n", RSE,
           expect=("test_a_guarded_reading_is_never_weaker_than_the_registered_decision",)),
    Mutant(P1, "    for x in sorted({low, high, *(k for k in knots if low <= k <= high)}):\n",
           "    for x in sorted({low, high}):\n", RSE, expect=("test_the_chord_lift_is_the_exact_maximum",)),
    Mutant(P1, "    lifted = any(r is not None and r > 1.0 + _LIFT_ROUNDING_FLOOR for r in (e_max, t_max))\n",
           "    lifted = any(r is not None and r > 1.0 for r in (e_max, t_max))\n", RSE,
           expect=("test_a_point_on_the_chord_up_to_rounding_is_no_lift",)),
    Mutant(P1, "        if upper > 0.0:  # a zero bound lies below every floor: no time on either front\n",
           "        if True:\n", RSE, expect=("test_an_all_zero_error_table_is_reported",)),
    Mutant(P1, '        block = [p for p in points if p["n_solve"] in {k * n for k in ks}]\n',
           "        block = list(points)\n", RSE,
           expect=("test_a_refined_point_above_the_chord_flips_the_registered_verdict_and_is_reported",)),
    Mutant(P1, "        if (union.verdict, tuple(r.to_dict() for r in union.rules)) != (\n"
           "                decision.verdict, tuple(r.to_dict() for r in decision.rules)):\n",
           "        if False:\n", RSE,
           expect=("test_a_front_of_all_blocks_that_differs_from_the_record_is_refused",)),
    Mutant(P1, '               _guarded_reading("every_front", fronts, reference.name, union))\n',
           '               _guarded_reading("every_front", (reference, union), reference.name, union))\n', RSE,
           expect=("test_the_mirror_case_needs_the_guard_over_every_front",)),
    # Independent review 2026-12-03 (finding 1): a guard is tied to the registered rule; context readings.
    Mutant(P1, "    if not registered.rules[index].evaluable:\n",
           "    if not [v for _, v in values if v is not None]:\n", RSE,
           expect=("test_a_guard_refuses_where_the_registered_rule_is_not_evaluable",
                   "test_a_guarded_reading_is_never_weaker_than_the_registered_decision")),
    Mutant(P1, "    e_base = None if latency < ft[0] else error_at_time(ft, fe, min(latency, float(ft[-1])))\n",
           "    e_base = error_at_time(ft, fe, latency)\n", RSE,
           expect=("test_the_block_envelope_holds_a_blocks_floor_and_never_interpolates_across_blocks",)),
    Mutant(P1, "    elif upper >= fe[0]:\n        t_base = float(ft[0])\n",
           "    elif upper >= fe[0]:\n        t_base = None\n", RSE,
           expect=("test_the_block_envelope_holds_a_blocks_floor_and_never_interpolates_across_blocks",)),
    Mutant(P1, "    in_time = [e for t, e in zip(times, errors) if t <= latency]\n",
           "    in_time = [e for t, e in zip(times, errors)]\n", RSE,
           expect=("test_the_readings_are_ordered_from_strictest_to_most_lenient",)),
    Mutant(P1, "        if not base.evaluable or not defined:\n", "        if not defined:\n", RSE,
           expect=("test_the_readings_are_ordered_from_strictest_to_most_lenient",)),
    Mutant(P1, "    robust = agree and all(c.verdict == decision.verdict for c in context)\n",
           "    robust = agree\n", RSE,
           expect=("test_a_chord_between_two_blocks_is_reported_as_stricter_than_any_run",)),
    Mutant(P1, "gino_upper_rel_l2=upper) for f, t, e in per_block)\n",
           "gino_upper_rel_l2=upper) for f, t, e in per_block[:1])\n", RSE,
           expect=("test_the_mirror_case_needs_the_guard_over_every_front",)),
    # 2026-12-04: the reading core split out for the pilot oracle must stay the report's content.
    Mutant(P1, "        registered_verdict=decision.verdict, fronts=fronts, guarded=guarded, context=context,\n",
           "        registered_verdict=decision.verdict, fronts=fronts, guarded=guarded, context=context[::-1],\n",
           RSE, expect=("test_the_reading_core_is_the_report_without_the_decision",)),
    # Independent review of #118 (finding 9): the tripwire fires before the further readings, as before the split.
    Mutant(P1, _TRIPWIRE_CALL + _READINGS_AFTER_THE_UNION, _READINGS_AFTER_THE_UNION + _TRIPWIRE_CALL, RSE,
           expect=("test_a_front_of_all_blocks_that_differs_from_the_record_is_refused",)),
    # 2026-12-04 (self-review of #118): the pilot oracle's own arithmetic, one guard or formula each.
    Mutant(E1DP, '"share_of_front_log_time_range": math.log(t1 / t0) / log_range if log_range else None,\n',
           '"share_of_front_log_time_range": (t1 - t0) / log_range if log_range else None,\n',
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_chord_between_two_blocks_against_its_closed_form",)),
    Mutant(E1DP, "            envelope = min(v for v in (", "            envelope = max(v for v in (",
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_chord_between_two_blocks_against_its_closed_form",)),
    Mutant(E1DP, 'key = "removes_claim" if union.verdict == "advantage" else "adds_claim"\n',
           'key = "adds_claim" if union.verdict == "advantage" else "removes_claim"\n',
           "test_e1d_pilot_oracle.TestDecisionMap",
           expect=("test_a_guard_that_strikes_the_f3_claim_is_counted_as_removing",
                   "test_a_context_reading_that_turns_h0_is_counted_as_adding")),
    Mutant(E1DP, "size=times.size))).tolist()\n", "size=times.size) * 0.0)).tolist()\n",
           "test_e1d_pilot_oracle.TestTimePerturbation",
           expect=("test_a_dominated_block_needs_a_factor_above_root_two",)),
    Mutant(E1DP, '"within_rtol": False, "reason": "reference file missing"}\n',
           '"within_rtol": True, "reason": "reference file missing"}\n',
           "test_e1d_pilot_oracle.TestPilotR2CrossCheck",
           expect=("test_a_missing_reference_fails_instead_of_skipping",)),
    Mutant(E1DP, '"within_rtol": same_data and deviation <= R2_RTOL}\n', '"within_rtol": deviation <= R2_RTOL}\n',
           "test_e1d_pilot_oracle.TestPilotR2CrossCheck", expect=("test_another_dataset_or_another_error_fails",)),
    Mutant(E1DP, '            and all(read["decision_map"]["counts"][k] == v for k, v in old_map["counts"].items())\n',
           "",
           "test_e1d_pilot_oracle.TestReread", expect=("test_a_stored_reading_that_differs_is_not_reproduced",)),
    Mutant(E1DP, "        if any(i in r for i in ids for r in _REGISTERED_RANGES):\n",
           "        if any(i in r for i in ids for r in _REGISTERED_RANGES[:1]):\n",
           "test_e1d_pilot_oracle.TestRun", expect=("test_refused_arguments",)),
    Mutant(E1DP, '"passed": bool(cases) and all(', '"passed": all(',
           "test_e1d_pilot_oracle.TestRun", expect=("test_an_empty_report_does_not_pass",)),
    Mutant(E1DP, "sample_ids=ids, dataset_seed=args.dataset_seed)\n", "sample_ids=ids, dataset_seed=R2_DATASET_SEED)\n",
           "test_e1d_pilot_oracle.TestRun", expect=("test_another_seed_is_another_dataset",)),
    Mutant(E1DP, '    ok = report["passed"] and bound\n', '    ok = report["passed"]\n',
           "test_e1d_pilot_oracle.TestRun", expect=("test_exit_zero_needs_the_checks_and_a_bound_source",)),
    # Independent review of #118 (findings 1, 2, 5, 8): chord type, grid-free areas, registered pairs, exact supremum.
    Mutant(E1DP, 'kind = "inside_one_block" if owner[a] == owner[a + 1] else "between_blocks"\n',
           'kind = "between_blocks" if owner[a] == owner[a + 1] else "inside_one_block"\n',
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_chord_between_two_blocks_against_its_closed_form",
                                                      "test_a_front_of_one_block_has_no_area_between_blocks")),
    Mutant(E1DP, "            if inside and owner[a] != owner[a + 1]:\n",
           "            if inside and owner[a] == owner[a + 1]:\n",
           "test_e1d_pilot_oracle.TestDecisionMap",
           expect=("test_a_step_inside_one_block_is_counted_there",
                   "test_a_context_reading_that_turns_h0_is_counted_as_adding")),
    Mutant(E1DP, '"attained_over_registered_sup": e0 / e1,', '"attained_over_registered_sup": e1 / e0,',
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_chord_between_two_blocks_against_its_closed_form",)),
    Mutant(E1DP, "            same_front += pattern(noisy) == measured\n",
           "            same_front += pattern(noisy) != measured\n", "test_e1d_pilot_oracle.TestTimePerturbation",
           expect=("test_a_lift_that_is_measured_stays_under_negligible_noise",
                   "test_a_dominated_block_needs_a_factor_above_root_two")),
    Mutant(E1DP, "        if pp._LATTICE_DOMAIN[short] == domain and n in lattices:\n",
           "        if pp._LATTICE_DOMAIN[short] == domain:\n",
           "test_e1d_pilot_oracle.TestFront", expect=("test_only_the_five_preregistered_pairs_are_registered",)),
    # Oracle v3: the mixture chord, the block envelope with its own domain, the distance from a lift.
    Mutant(E1DP, "    mixture = e0 + (e1 - e0) * (x - t0) / (t1 - t0)\n",
           "    mixture = e0 * (e1 / e0) ** ((x - t0) / (t1 - t0))\n",
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_mixture_chord_against_its_closed_form",)),
    Mutant(E1DP, '"mixture_over_registered_at_s": float(mix_x[int(mix_log.argmax())]),\n',
           '"mixture_over_registered_at_s": float(mix_x[int(mix_log.argmin())]),\n',
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_mixture_chord_against_its_closed_form",)),
    Mutant(E1DP, "        mixture[kind] += (math.log(t1 / t0) / CHORD_ABSCISSAE\n",
           "        mixture[kind] += (math.log(t1 / t0) / (CHORD_ABSCISSAE + 1)\n",
           "test_e1d_pilot_oracle.TestFront",
           expect=("test_the_mixture_area_is_split_by_chord_type_and_free_of_units",)),
    Mutant(E1DP, "        above = numpy.maximum(numpy.asarray(log_ratio) - mix_log, 0.0)\n",
           "        above = numpy.asarray(log_ratio) - mix_log\n",
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_envelope_band_above_the_mixture_line",)),
    Mutant(E1DP, "* float(above.sum()) / _LN10 ** 2),", "* float(mix_log.sum()) / _LN10 ** 2),",
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_envelope_band_above_the_mixture_line",)),
    Mutant(E1DP, '            if (runtime or accuracy) == (union.verdict == "advantage"):\n',
           '            if (runtime and accuracy) == (union.verdict == "advantage"):\n',
           "test_e1d_pilot_oracle.TestDecisionMap",
           expect=("test_the_envelope_with_its_own_domain_adds_the_two_extrapolations",
                   "test_one_cell_of_each_extrapolation")),
    Mutant(E1DP, "            accuracy = base[1] is not None and latency < base[1]\n",
           "            accuracy = base[1] is not None and latency > base[1]\n",
           "test_e1d_pilot_oracle.TestDecisionMap",
           expect=("test_the_envelope_with_its_own_domain_adds_the_two_extrapolations",
                   "test_one_cell_of_each_extrapolation")),
    Mutant(E1DP, "            runtime = base[0] is not None and upper < base[0]\n",
           "            runtime = base[0] is not None and upper < base[1]\n",
           "test_e1d_pilot_oracle.TestDecisionMap",
           expect=("test_the_envelope_with_its_own_domain_adds_the_two_extrapolations",
                   "test_one_cell_of_each_extrapolation")),
    Mutant(E1DP, '                own["adds_runtime_rule_behind_slowest_front_point"] += 1\n',
           '                own["adds_accuracy_rule_above_coarsest_front_error"] += 1\n',
           "test_e1d_pilot_oracle.TestDecisionMap",
           expect=("test_the_envelope_with_its_own_domain_adds_the_two_extrapolations",
                   "test_one_cell_of_each_extrapolation")),
    Mutant(E1DP, '                own["removes_claim"] += 1\n', '                own["adds_claim"] += 1\n',
           "test_e1d_pilot_oracle.TestDecisionMap", expect=("test_one_cell_of_each_extrapolation",)),
    Mutant(E1DP, 'own["adds_in_registered_domain"] == decision_map["per_reading"]["block_envelope"]',
           'own["adds_in_registered_domain"] >= decision_map["per_reading"]["block_envelope"]',
           "test_e1d_pilot_oracle.TestDecisionMap",
           expect=("test_a_claim_the_two_extrapolations_do_not_explain_fails_the_check",)),
    Mutant(E1DP, '                  and own["adds_claim"] == own["adds_in_registered_domain"]\n',
           '                  and own["adds_claim"] >= own["adds_in_registered_domain"]\n',
           "test_e1d_pilot_oracle.TestDecisionMap",
           expect=("test_a_claim_the_two_extrapolations_do_not_explain_fails_the_check",)),
    Mutant(E1DP, "            if lifted([t * factor ** direction if o == 2 else t for t, o in zip(times, owner)]):\n",
           "            if lifted([t * factor ** direction if o == 1 else t for t, o in zip(times, owner)]):\n",
           "test_e1d_pilot_oracle.TestLiftMargin", expect=("test_the_first_factor_against_its_closed_form",)),
    Mutant(E1DP, "    cheaper, dearer = first(-1), first(+1)\n", "    cheaper, dearer = first(+1), first(-1)\n",
           "test_e1d_pilot_oracle.TestLiftMargin", expect=("test_the_first_factor_against_its_closed_form",)),
    Mutant(E1DP, "None if cheaper is None else math.sqrt(cheaper),\n", "cheaper,\n",
           "test_e1d_pilot_oracle.TestLiftMargin", expect=("test_the_first_factor_against_its_closed_form",)),
    Mutant(E1DP, "        for m in range(math.floor(math.log(limit) / math.log(step) + 1e-9) + 1):\n",
           "        for m in range(math.floor(math.log(limit) / math.log(step) + 1e-9) + 2):\n",
           "test_e1d_pilot_oracle.TestLiftMargin",
           expect=("test_a_measured_lift_is_said_and_the_ladder_ends_at_its_limit",)),
    # Second independent review of oracle v3 (P3-10 to P3-13): positive controls the tests lacked.
    Mutant(E1DP, "        for m in range(math.floor(math.log(limit) / math.log(step) + 1e-9) + 1):\n",
           "        for m in range(1, math.floor(math.log(limit) / math.log(step) + 1e-9) + 1):\n",
           "test_e1d_pilot_oracle.TestLiftMargin",
           expect=("test_a_measured_lift_is_said_and_the_ladder_ends_at_its_limit",)),
    Mutant(E1DP, "        for m in range(math.floor(math.log(limit) / math.log(step) + 1e-9) + 1):\n",
           "        for m in range(math.floor(math.log(limit) / math.log(step)) + 1):\n",
           "test_e1d_pilot_oracle.TestLiftMargin",
           expect=("test_a_measured_lift_is_said_and_the_ladder_ends_at_its_limit",)),
    Mutant(E1DP, 'reference=f"k={k}").lifted for k in pp._REGISTERED_REFINEMENTS)\n',
           'reference=f"k={k}").lifted for k in (1,))\n',
           "test_e1d_pilot_oracle.TestLiftMargin", expect=("test_a_dearer_block_can_lift_over_the_other_front",)),
    Mutant(E1DP, "    cheaper, dearer = first(-1), first(+1)\n", "    cheaper, dearer = first(-1), None\n",
           "test_e1d_pilot_oracle.TestLiftMargin", expect=("test_a_dearer_block_can_lift_over_the_other_front",)),
    Mutant(E1DP, "            at = mix_x / f\n", "            at = mix_x\n", "test_e1d_pilot_oracle.TestFront",
           expect=("test_the_part_above_the_line_shrinks_when_mean_times_exceed_the_medians",)),
    Mutant(E1DP, "numpy.maximum(numpy.asarray(log_ratio) + registered_log - line, 0.0), 0.0)\n",
           "numpy.maximum(numpy.asarray(log_ratio) - line, 0.0), 0.0)\n", "test_e1d_pilot_oracle.TestFront",
           expect=("test_the_part_above_the_line_shrinks_when_mean_times_exceed_the_medians",)),
    Mutant(E1DP, "    ratios = [v[2] / v[1] for v in by_steps.values() if 1 in v and 2 in v]\n",
           "    ratios = [v[1] / v[2] for v in by_steps.values() if 1 in v and 2 in v]\n",
           "test_e1d_pilot_oracle.TestLiftMargin", expect=("test_a_block_that_never_lifts_says_none",)),
    Mutant(E1DP, '"lifted_as_measured": lifted(times),\n', '"lifted_as_measured": cheaper is not None,\n',
           "test_e1d_pilot_oracle.TestLiftMargin", expect=("test_the_first_factor_against_its_closed_form",)),
    Mutant(E1DP, '["total"] / attained, 3) if attained else None\n', '["total"] / attained, 3)\n',
           "test_e1d_pilot_oracle.TestRun", expect=("test_exit_zero_needs_the_checks_and_a_bound_source",)),
    # Oracle v5 (2026-12-10): item 10, B3 at the measured mean times, and the closed set of measurements
    # without means with its verified reread_of chain (cross-family review 1e3fa243, part 3).
    Mutant(E1DP, "            m0, m1 = means[index[a]], means[index[a + 1]]\n", "            m0, m1 = t0, t1\n",
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_line_at_the_measured_mean_times",)),
    Mutant(E1DP, '            measured = {"mean_over_median": [m0 / t0, m1 / t1], "line_degenerate": not m1 > m0,\n',
           '            measured = {"mean_over_median": [m0 / t0, m1 / t1], "line_degenerate": False,\n',
           "test_e1d_pilot_oracle.TestFront", expect=("test_two_different_ratios_and_a_mean_below_the_median",)),
    Mutant(E1DP, "        if digest in _MEDIANS_ONLY_MEASUREMENTS:\n            return False\n",
           "        if digest in _MEDIANS_ONLY_MEASUREMENTS:\n            return True\n",
           "test_e1d_pilot_oracle.TestReread",
           expect=("test_the_closed_set_is_the_committed_measurements_without_means",)),
    Mutant(E1DP, "        if resolved is None:\n            return True\n",
           "        if resolved is None:\n            return False\n", "test_e1d_pilot_oracle.TestRun",
           expect=("test_forged_exemptions_fail", "test_the_mean_requirement_follows_the_measurement")),
    Mutant(E1DP, '        if origin["sha256"] not in _digests(raw):\n', "        if False:\n",
           "test_e1d_pilot_oracle.TestRun", expect=("test_forged_exemptions_fail",)),
    Mutant(E1DP, '        if not path.is_relative_to(root):       # no absolute path, no "..", no symlink out of the '
           "repository\n", "        if False:\n", "test_e1d_pilot_oracle.TestRun",
           expect=("test_forged_exemptions_fail",)),
    Mutant(E1DP, '        path = (root / origin["path"].replace("\\\\", "/")).resolve(strict=True)\n',
           '        path = (root / origin["path"]).resolve(strict=True)\n', "test_e1d_pilot_oracle.TestRun",
           expect=("test_a_legacy_reread_stays_rereadable_and_a_forged_one_does_not",)),
    # item 11: the mixture hull of all points at their measured means
    Mutant(E1DP,
           "            hull_area, hull_below = _band_above_reach(grid, envelope_log, chord_log, means, errors)\n",
           "            hull_area, hull_below = _band_above_reach(grid, envelope_log, chord_log, times, errors)\n",
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_hull_reaches_below_the_neighbours_line",)),
    Mutant(E1DP, " - (errors[hull[-1]] - errors[hull[-2]]) * (times[i] - times[hull[-2]])) <= 0.0:\n",
           " - (errors[hull[-1]] - errors[hull[-2]]) * (times[i] - times[hull[-2]])) < 0.0:\n",
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_mixture_hull_of_all_points",)),
    Mutant(E1DP, "    return hull[:best + 1]\n", "    return hull\n", "test_e1d_pilot_oracle.TestFront",
           expect=("test_the_mixture_hull_of_all_points",)),
    Mutant(E1DP, "    if start <= u[0]:\n", "    if True:\n",
           "test_e1d_pilot_oracle.TestFront", expect=("test_the_hull_reaches_below_the_neighbours_line",)),
    Mutant(E1DP, "        return float(((g[1:] + g[:-1]) / 2.0 * numpy.diff(u)).sum())\n",
           "        return float((g[1:-1] * numpy.diff(u)[1:]).sum())\n",
           "test_e1d_pilot_oracle.TestFront", expect=("test_two_different_ratios_and_a_mean_below_the_median",)),
    Mutant(E1DP, '    if not isinstance(before, dict) or before.get("schema") not in _REREADABLE or not '
           "_same_measurement(stored, before):\n",
           '    if not isinstance(before, dict) or before.get("schema") not in _REREADABLE:\n',
           "test_e1d_pilot_oracle.TestRun", expect=("test_forged_exemptions_fail",)),
    Mutant(E1DP,
           '    return frozenset(hashlib.sha256(b).hexdigest() for b in (raw, lf, lf.replace(b"\\n", b"\\r\\n")))\n',
           "    return frozenset(hashlib.sha256(b).hexdigest() for b in (raw, lf))\n", "test_e1d_pilot_oracle.TestRun",
           expect=("test_a_legacy_reread_stays_rereadable_and_a_forged_one_does_not",)),
    Mutant(E1DP, '    return hashlib.sha256(raw.replace(b"\\r\\n", b"\\n")).hexdigest()\n',
           "    return hashlib.sha256(raw).hexdigest()\n", "test_e1d_pilot_oracle.TestRun",
           expect=("test_a_legacy_reread_stays_rereadable_and_a_forged_one_does_not",)),
    Mutant(E1DP, "    for _ in range(_CHAIN_LIMIT + 1):\n", "    for _ in range(_CHAIN_LIMIT + 2):\n",
           "test_e1d_pilot_oracle.TestRun",
           expect=("test_a_legacy_reread_stays_rereadable_and_a_forged_one_does_not",)),
    # v5 before merge: the band part is clipped at the registered chord, the depth below it is apart
    Mutant(E1DP, "    band = numpy.maximum(envelope_log - numpy.maximum(reach, registered_log), 0.0)\n",
           "    band = numpy.maximum(envelope_log - reach, 0.0)\n", "test_e1d_pilot_oracle.TestFront",
           expect=("test_two_different_ratios_and_a_mean_below_the_median",
                   "test_the_hull_reaches_below_the_neighbours_line")),
    Mutant(E1DP, "    below = numpy.maximum(registered_log - reach, 0.0)\n",
           "    below = numpy.maximum(reach - registered_log, 0.0)\n", "test_e1d_pilot_oracle.TestFront",
           expect=("test_the_line_at_the_measured_mean_times",
                   "test_two_different_ratios_and_a_mean_below_the_median")),
    Mutant(E1DP, "            chord_log = numpy.concatenate(([math.log(e0)], registered_log, [math.log(e1)]))\n",
           "            chord_log = numpy.concatenate(([math.log(e1)], registered_log, [math.log(e0)]))\n",
           "test_e1d_pilot_oracle.TestFront", expect=("test_two_different_ratios_and_a_mean_below_the_median",)),
    # Review round 2 (F2): exact ties; each of these survived the class before the tie test existed.
    Mutant(P1, "    in_time = [e for t, e in zip(times, errors) if t <= latency]\n",
           "    in_time = [e for t, e in zip(times, errors) if t < latency]\n", RSE,
           expect=("test_exact_ties_keep_the_strict_inequality_of_the_rule",)),
    Mutant(P1, "    in_error = [t for t, e in zip(times, errors) if e <= upper]\n",
           "    in_error = [t for t, e in zip(times, errors) if e < upper]\n", RSE,
           expect=("test_exact_ties_keep_the_strict_inequality_of_the_rule",)),
    Mutant(P1, "GuardedRule(base.rule, True, gino < value, value, basis, False, tuple(per_front)))\n",
           "GuardedRule(base.rule, True, gino <= value, value, basis, False, tuple(per_front)))\n",
           RSE, expect=("test_exact_ties_keep_the_strict_inequality_of_the_rule",)),
    Mutant(P1, "    if upper < fe[-1]:\n        t_base = None\n",
           "    if upper <= fe[-1]:\n        t_base = None\n", RSE,
           expect=("test_exact_ties_keep_the_strict_inequality_of_the_rule",)),
    Mutant(P1, "    e_base = None if latency < ft[0] else error_at_time(ft, fe, min(latency, float(ft[-1])))\n",
           "    e_base = None if latency <= ft[0] else error_at_time(ft, fe, min(latency, float(ft[-1])))\n", RSE,
           expect=("test_exact_ties_keep_the_strict_inequality_of_the_rule",)),
    Mutant(P1, "    return None if a is None or b is None else min(a / b, sys.float_info.max)\n",
           "    return None if a is None or b is None else a / b\n", RSE,
           expect=("test_extreme_ratios_stay_strict_json",)),
    # 2026-12-29 owner decisions 5 and 10: the timed inputs are registered, an interpolated value is clamped.
    Mutant(P1, "    return float(min(max(value, low), high))\n", "    return float(value)\n",
           "test_phase1_protocol_hex_v3.TestFrontierAndInterpolation",
           expect=("test_rounding_gives_no_advantage_over_a_measured_point",)),
    Mutant(P1, "    return float(min(max(value, low), high))\n", "    return float(max(value, low))\n",
           "test_phase1_protocol_hex_v3.TestFrontierAndInterpolation",
           expect=("test_an_interpolated_value_stays_between_its_two_measured_neighbours",)),
    Mutant(P1, "    return float(min(max(value, low), high))\n", "    return float(min(value, high))\n",
           "test_phase1_protocol_hex_v3.TestFrontierAndInterpolation",
           expect=("test_an_interpolated_value_stays_between_its_two_measured_neighbours",)),
    Mutant(P1, "    i = int(np.count_nonzero(fe > e))", "    i = int(np.count_nonzero(fe > e)) - 1",
           "test_phase1_protocol_hex_v3.TestFrontierAndInterpolation"),
    Mutant(P1, "    i = int(np.searchsorted(ft, t))", "    i = int(np.searchsorted(ft, t)) - 1",
           "test_phase1_protocol_hex_v3.TestFrontierAndInterpolation"),
    Mutant(P1, '        if p["timed_samples"] != PREREGISTERED_TIMED_SAMPLES:\n',
           '        if p["timed_samples"] > PREREGISTERED_TIMED_SAMPLES:\n',
           "test_phase1_protocol_hex_v3.TestPreregisteredDecision",
           expect=("test_only_the_registered_number_of_timed_samples_is_accepted",)),
    Mutant(P1, "    timed_samples: Optional[int] = PREREGISTERED_TIMED_SAMPLES,\n",
           "    timed_samples: Optional[int] = None,\n",
           "test_phase1_protocol_hex_v3.TestRegisteredBaselineCurve",
           expect=("test_every_registered_setting_is_pinned_and_none_is_a_parameter",)),
    # Addendum 2026-12-29: GINO's latency on the same 50 inputs; one config digest for all seeds of a run.
    Mutant(P1, "    if arr.shape != expected:\n", "    if arr.shape[-1:] != expected[-1:]:\n",
           "test_phase1_protocol_hex_v3.TestPreregisteredDecision",
           expect=("test_only_the_registered_latency_layout_is_accepted",)),
    Mutant(P1, "    if arr.shape != expected:\n", "    if arr.shape[:1] != expected[:1]:\n",
           "test_phase1_protocol_hex_v3.TestPreregisteredDecision",
           expect=("test_only_the_registered_latency_layout_is_accepted",)),
    Mutant(GT, "    if len({replace(r, seed=0).digest() for r in recipes}) != 1:\n", "    if False:\n",
           "test_gino_training_hex_v3.TestPhase1ConfigDigest",
           expect=("test_what_is_not_one_configuration_is_refused",)),
    Mutant(GT, "    if len({r.seed for r in ordered}) != len(ordered):\n", "    if False:\n",
           "test_gino_training_hex_v3.TestPhase1ConfigDigest",
           expect=("test_what_is_not_one_configuration_is_refused",)),
    Mutant(GT, "    ordered = sorted(recipes, key=lambda r: r.seed)\n", "    ordered = list(recipes)\n",
           "test_gino_training_hex_v3.TestPhase1ConfigDigest",
           expect=("test_it_is_the_digest_of_the_two_digests",)),
    Mutant(GT, '"gino_config": gino_config.digest(),\n            "recipes"',
           '"gino_config": "",\n            "recipes"',
           "test_gino_training_hex_v3.TestPhase1ConfigDigest",
           expect=("test_model_recipe_and_seeds_each_change_it",)),
    Mutant("gino_training_hex_v3.py", "    weight_decay: float = 0.0\n", "    weight_decay: float = 1e-4\n",
           "test_preregistration_candidate_hex_v3.TestDecisions20261229",
           expect=("test_the_training_settings_are_the_recipe",)),
    # 2026-11-05 D-T1-1 (section 2b): the oracle's rank refusal and the comparator's leakage guard.
    Mutant(P1, "    if rank < len(basis):\n", "    if False:\n", "test_phase1_protocol_hex_v3.TestExactLinearMap"),
    Mutant(P1, "        comparator.predict(inputs, sample_ids)\n", "        pass\n",
           "test_phase1_protocol_hex_v3.TestLinearComparatorPoint"),
    Mutant(LB, '        return fit["p_out"] @ fit["b"].T, (fit["p_in"].T * self.weights[None, :])\n',
           '        return fit["p_out"] @ fit["b"], (fit["p_in"].T * self.weights[None, :])\n',
           "test_linear_baseline_hex_v3.TestViewsAndInvariance"),
    # 2026-11-10 HNTK-98-01 (section 2c): role label and the end-to-end split probe.
    Mutant(P1, '    "pod_ridge": "learned_from_train_split",\n', '    "pod_ridge": "oracle_upper_bound",\n',
           "test_phase1_protocol_hex_v3.TestLinearComparatorPoint"),
    Mutant(P1, "    if shared_ids:\n", "    if False:\n", SPP),
    Mutant(P1, "    if shared_rows:\n", "    if False:\n", SPP),
    Mutant(P1, "    same = _factor_digest(fit(x_train, y_train, relabelled)) == digest\n",
           "    same = _factor_digest(fit(x_train, y_train, tr_ids)) == digest\n", SPP),
    Mutant(P1, "    same_predictions = bool(np.array_equal(swapped_predictions, predictions))\n",
           "    same_predictions = bool(np.array_equal(predictions, predictions))\n", SPP),
    Mutant(P1, "    independent = bool(np.array_equal(reversed_pred, predictions))\n",
           "    independent = True\n", SPP),
    Mutant(P1, "        independent = independent and bool(np.array_equal(run(others, y_test, te_ids)[1][i], "
           "predictions[i]))\n", "        pass\n", SPP),
    Mutant(P1, "    predictions.flags.writeable = False\n    return LinearComparatorPoint(\n",
           "    return LinearComparatorPoint(\n", SPP),
    # Split-probe guards of the Codex/review rounds on #114 (2026-11-29/30, PHASE1_PROTOCOL 2c items
    # (1)-(7)); each measured first by a single discrimination run, red exactly at its named test.
    Mutant(P1, "    exponent = math.frexp(top)[1]\n    return float(np.ldexp(",
           "    exponent = 0\n    return float(np.ldexp(", SPP,
           expect=("test_training_order_does_not_depend_on_the_operators_units",)),
    # Independent review 2026-11-30 of d902897/675c366 (2c item 8): factors and products unscaled, only
    # the norms; numpy division (fail closed); the shift unit sized to the number of steps.
    Mutant(P1, "    s1 = np.linalg.qr(np.hstack([la, -lb]), mode=\"r\")\n",
           "    s1 = np.linalg.qr(np.hstack([la, -lb]), mode=\"r\")\n"
           "    s1 = np.ldexp(s1, -math.frexp(float(np.max(np.abs(s1))))[1])\n", SPP,
           expect=("test_training_order_keeps_the_cross_terms_of_unbalanced_factors",)),
    Mutant(P1, "        return float(np.float64(_frobenius_norm(s1 @ s2.T)) / "
           "np.float64(_frobenius_norm(t1 @ t2.T)))\n",
           "        return float(_frobenius_norm(s1 @ s2.T) / _frobenius_norm(t1 @ t2.T))\n", SPP,
           expect=("test_training_order_does_not_depend_on_the_operators_units",)),
    Mutant(P1, "    return np.maximum(1.0, np.ldexp(1.0, exponents - 2 - bits))\n",
           "    return np.maximum(1.0, np.ldexp(1.0, exponents - 20))\n", SPP,
           expect=("test_replacement_shift_unit_keeps_every_step_finite_and_distinct",)),
    Mutant(P1, "    order_rel = _factored_relative_distance("
           "fit(x_train[::-1], y_train[::-1], tr_ids[::-1]).factors(),\n",
           "    order_rel = 0.0 * model.matrix().sum() + _factored_relative_distance("
           "fit(x_train[::-1], y_train[::-1], tr_ids[::-1]).factors(),\n", SPP,
           expect=("test_training_order_is_measured_without_the_dense_operator",)),
    Mutant(P1, "    return np.maximum(1.0, np.ldexp(1.0, exponents - 2 - bits))\n",
           "    return np.ones(len(exponents))\n", SPP,
           expect=("test_replacement_shifts_move_every_row_and_always_find_a_free_one",)),
    Mutant(P1, "    steps = 2 * rows * len(train_rows) + 1\n", "    steps = 64\n", SPP,
           expect=("test_replacement_shifts_move_every_row_and_always_find_a_free_one",)),
    Mutant(P1, "        if not any(h in train_rows for j, h in enumerate(hashes) if j != keep):\n",
           "        if True:\n", SPP, expect=("test_replacement_inputs_never_reproduce_a_training_row",)),
    Mutant(P1, "        for factor in (2.0, 0.5):\n", "        for factor in (2.0,):\n", SPP,
           expect=("test_replacement_inputs_stay_finite",)),
    Mutant(P1, "        if np.array_equal(candidate, y_test):\n            continue\n", "", SPP,
           expect=("test_antisymmetric_targets_still_get_other_targets",)),
    Mutant(P1, "        try:\n            with np.errstate(over=\"ignore\", invalid=\"ignore\"):\n"
           "                evaluate_predictions(predictions, candidate, lattice)\n        except ValueError:\n"
           "            continue\n", "", SPP,
           expect=("test_substituted_targets_stay_in_the_range_of_the_metrics",)),
    Mutant(P1, "    for candidate in (-y_test[::-1], y_test[::-1], -y_test, "
           "np.ldexp(y_test, -1), np.ldexp(y_test, 1)):\n",
           "    for candidate in (np.ldexp(y_test, -1), -y_test[::-1], y_test[::-1], -y_test, "
           "np.ldexp(y_test, 1)):\n",
           SPP, expect=("test_substitute_targets_prefer_the_exact_swap",)),
    Mutant(P1, "            metric_reads_targets = (swapped.mean_rel_l2 != base.mean_rel_l2) == must_move\n",
           "            metric_reads_targets = swapped.mean_rel_l2 != base.mean_rel_l2\n", SPP,
           expect=("test_target_independent_predictions_are_no_separation_failure",)),
    Mutant(P1, "            metric_reads_targets = (swapped.mean_rel_l2 != base.mean_rel_l2) == must_move\n",
           "            metric_reads_targets = True\n", SPP,
           expect=("test_a_path_that_ignores_the_given_targets_turns_the_target_relation_red",)),
    Mutant(P1, "    except ValueError as exc:\n        # The other rows' predictions are scored too",
           "    except KeyError as exc:\n        # The other rows' predictions are scored too", SPP,
           expect=("test_a_replaced_test_set_outside_the_metrics_domain_is_reported",)),
    Mutant(P1, "        except ValueError as exc:  # LeakageError included: ids and inputs are those the base run "
           "accepted\n",
           "        except KeyError as exc:  # LeakageError included: ids and inputs are those the base run "
           "accepted\n",
           SPP, expect=("test_targets_relation_reports_instead_of_raising",)),
    # Resume agreement over every shared state (2026-11-10, DDP_RUNNER v1.3):
    # each component, the stop itself and the canonical digest.
    Mutant(RU, '            ("optimizer state", _state_digest(optimizer)),\n',
           '            ("optimizer state", _state_digest(None)),\n', T2,
           expect=(RS, CO,)),
    Mutant(RU, '            ("GradScaler state", _state_digest(grad_scaler)),\n',
           '            ("GradScaler state", _state_digest(None)),\n', T2,
           expect=(RS,)),
    Mutant(RU, '            ("EMA state", _module_digest(self.ema_model, ema_skip) if self.ema_model is not None\n',
           '            ("EMA state", _state_digest(None) if self.ema_model is not None\n', T2,
           expect=(RS,)),
    Mutant(RU, "        if names:\n            raise DistributedContractError(\n                f\"{when} state",
           "        if False:\n            raise DistributedContractError(\n                f\"{when} state", T2,
           expect=(RS, CO, RW,)),
    Mutant(RU, '        self._agree_shared_state("initial")\n', "", T2,
           expect=(CO,)),
    Mutant(RU, '        self._agree_shared_state("resumed")\n', "", T2,
           expect=(RS, RW,)),
    Mutant(RU, '        h.update(f"f{value.hex()};".encode("utf-8"))\n',
           '        h.update(f"f{round(value, 6)};".encode("utf-8"))\n', SD,
           expect=('test_every_value_change_is_seen',)),
    Mutant(RU, "        for key_digest, item in sorted(items, key=lambda pair: pair[0]):\n",
           "        for key_digest, item in items:\n", SD,
           expect=('test_equal_state_gives_equal_digest_independent_of_dict_order',)),
    # R8 (2026-11-11): the type-name fallback is gone; the identity gate replaces it
    # (its mutants follow at the end, with the comparable-state guard)
    Mutant(RU, "    if id(type(value)) not in _DIGESTIBLE_TYPE_IDS:\n", "    if False:\n", SD,
           expect=('test_opaque_state_values_are_refused_not_named',)),
    Mutant(RU, '    h.update(f"T|{t.dtype}|{tuple(t.shape)}|".encode("utf-8"))\n',
           '    h.update(b"T|")\n', SD,
           expect=('test_every_value_change_is_seen',)),
    # round 3: digest failures agreed; sparse layouts by value
    Mutant(RU, '        parts = self.dist.run_agreed(lambda: self._shared_state_digests(buffers=buffers),\n'
           '                                     what=f"the {when} state digest")\n',
           '        parts = self._shared_state_digests(buffers=buffers)\n', T2,
           expect=('test_state_digest_error_on_one_rank_is_agreed',)),
    Mutant(RU, "        s = (t.cpu() if t.layout == torch.sparse_coo else t.cpu().to_sparse_coo()).coalesce()\n",
           "        s = t.cpu() if t.layout == torch.sparse_coo else t.cpu().to_sparse_coo()\n", SD,
           expect=('test_sparse_tensors_digest_canonically',)),
    Mutant(RU, '        h.update(f"S|{s.dtype}|{tuple(s.shape)}|{s.sparse_dim()}|".encode("utf-8"))\n',
           '        h.update(b"S|")\n', SD,
           expect=('test_sparse_tensors_digest_canonically',)),
    Mutant(RU, "        _update_tensor_digest(h, s.values())\n", "", SD,
           expect=('test_sparse_tensors_digest_canonically',)),
    Mutant(RU, '            h.update(f"A|{_dtype_token(a.dtype)}|{a.shape}|".encode("utf-8"))\n',
           '            h.update(b"A|")\n', SD,
           expect=('test_numpy_bytes_sets_and_complex_values_are_seen',)),
    Mutant(RU, '            h.update(f"g|{_dtype_token(a.dtype)}|".encode("utf-8"))\n'
               '            h.update(a.tobytes())\n',
           '            h.update(b"g|")\n', SD,
           expect=('test_numpy_bytes_sets_and_complex_values_are_seen',)),
    Mutant(RU, '        h.update(f"c{value.real.hex()},{value.imag.hex()};".encode("utf-8"))\n',
           '        h.update(f"c{value.real.hex()};".encode("utf-8"))\n', SD,
           expect=('test_numpy_bytes_sets_and_complex_values_are_seen',)),
    Mutant(RU, "        for element_digest in sorted(elements):\n", "        for element_digest in elements:\n", SD,
           expect=('test_set_digest_is_independent_of_the_ranks_hash_seed',)),
    Mutant(RU, "            _update_state_digest(h, value.reshape(-1).tolist())\n", "", SD,
           expect=('test_numpy_bytes_sets_and_complex_values_are_seen',)),
    # internal NR SF-R46-01 sweep (2026-11-10): fail-open optional checks closed
    Mutant("gino_adapter_hex_v3.py", "        if allow_unbound:\n            return\n",
           "        return\n", "test_gino_adapter_hex_v3.TestGinoPhase1Adapter",
           expect=("test_unbound_model_is_refused_unless_explicitly_allowed",)),
    Mutant("gino_adapter_hex_v3.py", "        candidates.extend(model.modules())\n", "        pass\n",
           "test_gino_adapter_hex_v3.TestGinoPhase1Adapter",
           expect=("test_unbound_model_is_refused_unless_explicitly_allowed",)),
    Mutant("gino_adapter_hex_v3.py", "    if len(found) > 1:\n", "    if False:\n",
           "test_gino_adapter_hex_v3.TestGinoPhase1Adapter",
           expect=("test_unbound_model_is_refused_unless_explicitly_allowed",)),
    Mutant("scripts/oracles/distributed_checkpoint_bundle_v1.py",
           '        "source_sha_verified": expected_source_sha is not None,\n',
           '        "source_sha_verified": True,\n', "test_distributed_checkpoint_bundle_v1.TestValidateBundle",
           expect=("test_source_binding_must_be_stated",)),
    # the probe's own expect check (KILLED_ELSEWHERE), pinned by its unit test
    Mutant("scripts/mutation_probe.py", "    if any(name not in killed_by for name in expect):\n",
           "    if False:\n", "test_hex_timestep_contract.TestMutationProbeKilledBy",
           expect=("test_verdicts",)),
    Mutant(RU, '            h.update(f"g|{_dtype_token(a.dtype)}|".encode("utf-8"))\n'
           '            _update_state_digest(h, value.item())\n',
           '            h.update(a.tobytes())\n', SD,
           expect=('test_numpy_bytes_sets_and_complex_values_are_seen',)),
    # R8 (2026-11-11, cross-family GPT-6 R8-01 / A7-R2): comparable states by class
    # identity, typed values by exact type. Per comparison: removed, weakened to
    # isinstance/names (the forgeries the reviewer named), narrowed.
    Mutant(RU, "    if id(type(value)) not in _DIGESTIBLE_TYPE_IDS:\n",
           "    if not isinstance(value, _DIGESTIBLE_TYPES):\n", SD,
           expect=('test_opaque_state_values_are_refused_not_named',)),
    Mutant(RU, "    if id(type(value)) not in _DIGESTIBLE_TYPE_IDS:\n",
           "    if type(value).__qualname__ not in {t.__qualname__ for t in _DIGESTIBLE_TYPES}:\n", SD,
           expect=('test_opaque_state_values_are_refused_not_named',)),
    Mutant(RU, "        else:\n            _update_state_digest(h, value)\n    return h.digest()\n",
           "    return h.digest()\n", SD,
           expect=('test_module_extra_state_is_digested_and_opaque_extra_state_refused',)),
    Mutant(RU, "        else:\n            _update_state_digest(h, value)\n    return h.digest()\n",
           "        else:\n            h.update(type(value).__qualname__.encode())\n    return h.digest()\n", SD,
           expect=('test_module_extra_state_is_digested_and_opaque_extra_state_refused',)),
    Mutant(RU, "        else:\n            _update_state_digest(h, value)\n    return h.digest()\n",
           "        elif isinstance(value, dict):\n"
           "            _update_state_digest(h, value)\n    return h.digest()\n", SD,
           expect=('test_module_extra_state_is_digested_and_opaque_extra_state_refused',)),
    Mutant(RU, "    if not any(cls is allowed for allowed in trusted):\n", "    if False:\n", CS8,
           expect=('test_forged_scheduler_class_is_refused',
                   'test_lambda_multiplicative_and_custom_cyclic_lr_are_refused',
                   'test_forged_optimizer_and_grad_scaler_are_refused')),
    Mutant(RU, "    if not any(cls is allowed for allowed in trusted):\n",
           "    if not isinstance(obj, trusted):\n", CS8,
           expect=('test_forged_scheduler_class_is_refused', 'test_forged_optimizer_and_grad_scaler_are_refused')),
    Mutant(RU, "    if not any(cls is allowed for allowed in trusted):\n",
           "    if not any((cls.__module__, cls.__name__) == (t.__module__, t.__name__) for t in trusted):\n", CS8,
           expect=('test_forged_scheduler_class_is_refused',)),
    Mutant(RU, "    if not any(cls is allowed for allowed in trusted):\n",
           "    if cls not in set(trusted):\n", CS8,
           expect=('test_forged_scheduler_class_is_refused',)),
    Mutant(RU, "    if shadowing:\n", "    if False:\n", CS8,
           expect=('test_instance_override_of_state_export_or_behaviour_is_refused',)),
    Mutant(RU, _SHADOW_SITE, '        if attr == "state_dict"\n', CS8,
           expect=('test_instance_override_of_state_export_or_behaviour_is_refused',)),
    Mutant(RU, _SHADOW_SITE,
           "        if isinstance(attr, str) and _is_method(inspect.getattr_static(cls, attr, None))\n", CS8,
           expect=('test_every_trusted_component_is_compared',)),
    Mutant(RU, "    hooked = [attr for attr in _OPTIMIZER_EXPORT_HOOKS if getattr(obj, attr, None)]\n",
           "    hooked = []\n", CS8,
           expect=('test_instance_override_of_state_export_or_behaviour_is_refused',)),
    # retargeted 2026-11-11: R8.1 split the tuple over lines, the old site was STALE (probe exit 2 at 51c03c0)
    Mutant(RU, '    "_optimizer_state_dict_pre_hooks", "_optimizer_state_dict_post_hooks",\n',
           '    "_optimizer_state_dict_post_hooks",\n', CS8,
           expect=('test_instance_override_of_state_export_or_behaviour_is_refused',)),
    Mutant(RU, '    "_optimizer_load_state_dict_pre_hooks", "_optimizer_load_state_dict_post_hooks",\n',
           '    "_optimizer_load_state_dict_post_hooks",\n', CS8,
           expect=('test_optimizer_load_state_dict_hook_is_refused',)),
    Mutant(RU, "    if hooked:\n", "    if len(hooked) > 1:\n", CS8,
           expect=('test_instance_override_of_state_export_or_behaviour_is_refused',)),
    Mutant(RU, "    if any(cls is composite for composite in _COMPOSITE_SCHEDULERS):\n", "    if False:\n", CS8,
           expect=('test_composite_scheduler_with_forged_or_overridden_child_is_refused',)),
    Mutant(RU, "        if type(inner) is not list and type(inner) is not tuple:\n",
           "        if not isinstance(inner, (list, tuple)):\n", CS8,
           expect=('test_composite_scheduler_with_forged_or_overridden_child_is_refused',)),
    Mutant(RU, "        for child in inner:\n", "        for child in inner[:1]:\n", CS8,
           expect=('test_composite_scheduler_with_forged_or_overridden_child_is_refused',)),
    Mutant(RU, '        optimizer = _comparable_state(self.optimizer, _TRUSTED_OPTIMIZERS, "optimizer",\n'
               "                                      tolerated=_OPTIMIZER_INSTANCE_OVERRIDES_TOLERATED)\n",
           "        optimizer = self.optimizer.state_dict()\n", W1,
           expect=('test_shared_state_refuses_untrusted_optimizer_scheduler_and_scaler',)),
    Mutant(RU, '        scheduler = _comparable_state(self.scheduler, _TRUSTED_SCHEDULERS, "scheduler")\n',
           "        scheduler = None if self.scheduler is None else self.scheduler.state_dict()\n", W1,
           expect=('test_shared_state_refuses_untrusted_optimizer_scheduler_and_scaler',)),
    Mutant(RU, '        scheduler = _comparable_state(self.scheduler, _TRUSTED_SCHEDULERS, "scheduler")\n',
           "        scheduler = None if self.scheduler is None else self.scheduler.state_dict()\n", T2,
           expect=('test_untrusted_scheduler_is_refused_on_both_ranks',)),
    Mutant(RU, '        grad_scaler = _comparable_state(self.grad_scaler, _TRUSTED_GRAD_SCALERS, "GradScaler")\n',
           "        grad_scaler = None if self.grad_scaler is None else self.grad_scaler.state_dict()\n", W1,
           expect=('test_shared_state_refuses_untrusted_optimizer_scheduler_and_scaler',)),
    # R12 phase 2 (DDP_RUNNER v1.4, 007acc2 R11): typed NumPy schema digest, schema id,
    # behaviour check agreed before the step (no rank steps), scheduler checked before step.
    Mutant(RU, "    if dtype.names is not None:\n", "    if False:\n", SD,
           expect=("test_structured_dtypes_are_digested_by_their_schema",)),
    Mutant(RU, '            fields.append(f"{len(name)}:{name}|{label}|@{offset}|{_dtype_token(sub)}")\n',
           '            fields.append(f"{label}|@{offset}|{_dtype_token(sub)}")\n', SD,
           expect=("test_structured_dtypes_are_digested_by_their_schema",)),
    Mutant(RU, '            fields.append(f"{len(name)}:{name}|{label}|@{offset}|{_dtype_token(sub)}")\n',
           '            fields.append(f"{len(name)}:{name}|{label}|{_dtype_token(sub)}")\n', SD,
           expect=("test_structured_dtypes_are_digested_by_their_schema",)),
    Mutant(RU, "    if dtype.metadata:\n", "    if False:\n", SD,
           expect=("test_dtype_metadata_is_refused",)),
    Mutant(RU, "    h = hashlib.sha256(_DIGEST_SCHEMA)\n    _update_state_digest(h, state)\n",
           "    h = hashlib.sha256()\n    _update_state_digest(h, state)\n", SD,
           expect=("test_digest_carries_the_schema_version",)),
    Mutant(RU, "                n_failed, n_take = self.dist.sum_ints([error is not None, take])\n",
           "                n_failed, n_take = int(error is not None), int(take)\n", T2,
           expect=("test_behaviour_patch_on_one_rank_stops_every_rank_before_any_step",)),
    Mutant(RU, "            self._agree_before_step(error, take)\n", "            pass\n", W1,
           expect=("test_unscale_error_is_agreed_before_the_step",)),
    Mutant(RU, "                    if exc is self._agreed_pre_step_error:\n", "                    if False:\n", W1,
           expect=("test_unscale_error_is_agreed_before_the_step",)),
    Mutant(RU, "        if take:\n            _admit_behaviour(self.optimizer,",
           "        if False:\n            _admit_behaviour(self.optimizer,", T2,
           expect=("test_behaviour_patch_on_one_rank_stops_every_rank_before_any_step",)),
    Mutant(RU, "            if self.dist is not None:\n                # The scheduler must still behave as held",
           "            if False:\n                # The scheduler must still behave as held", T2,
           expect=("test_scheduler_patch_on_one_rank_is_refused_before_scheduler_step",)),
    # R12 phase 2 self-review: skip split refused before the step; a failure of the
    # pre-step collective is raised, not held; the GradScaler is checked on a skip too.
    Mutant(RU, "            if 0 < n_take < world:\n", "            if False:\n", T2,
           expect=("test_non_finite_gradient_skips_on_both_and_a_split_stops_both",)),
    Mutant(RU, "        except Exception as exc:\n            self._agreed_pre_step_error = exc\n            raise\n",
           "        except Exception:\n            raise\n", W1,
           expect=("test_failure_of_the_pre_step_collective_is_raised_not_held",)),
    Mutant(RU, "        if self.grad_scaler is not None:\n            _admit_behaviour(self.grad_scaler,",
           "        if take and self.grad_scaler is not None:\n            _admit_behaviour(self.grad_scaler,", W1,
           expect=("test_grad_scaler_is_checked_when_the_step_is_skipped_too",)),
    # DDP_RUNNER v1.5 (WP1): the shared states are compared at the end of every epoch
    # and before every mid-epoch save; mid-epoch without the rank-local buffers.
    Mutant(RU, '        self._agree_shared_state(f"end-of-epoch-{epoch}")\n', "", T2,
           expect=(DV,)),
    Mutant(RU, '            self._agree_shared_state(f"mid-epoch-save-step-{self.global_step}", buffers=False)\n',
           "", T2, expect=(DV,)),
    Mutant(RU, '            self._agree_shared_state(f"mid-epoch-save-step-{self.global_step}", buffers=False)\n',
           '            self._agree_shared_state(f"mid-epoch-save-step-{self.global_step}", buffers=True)\n', T2,
           expect=("test_mid_epoch_resume_reproduces_the_uninterrupted_run",)),
    Mutant(RU, "            model_skip = frozenset(n for n, _ in "
               "self.raw_model.named_buffers(remove_duplicate=False))\n",
           "            model_skip = frozenset(self.raw_model.state_dict())\n", T2,
           expect=(DV,)),
    # DDP_RUNNER v1.5 (WP2): a torch wrapper must also carry the builtins it was made with.
    Mutant(RU, " or fn.__globals__ is not env[1] or fn.__builtins__ is not env[4]:\n",
           " or fn.__globals__ is not env[1]:\n", "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_wrapper_with_foreign_builtins_is_refused",)),
    # torch.compile sets its wrapper also on a class that only inherits the method (torch 2.12.1: AdamW).
    Mutant(RU, "            if key[0] not in mro or not _wraps_inherited(items, mro, *key, current[key]):\n",
           "            if True:\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_b_wrapper_set_on_a_class_that_inherits_the_method",)),
    Mutant(RU, "            if key[0] not in mro or not _wraps_inherited(items, mro, *key, current[key]):\n",
           "            if (key[0].__mro__[1], key[1]) not in items:\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_b_wrapper_set_on_a_class_that_inherits_the_method",)),
    Mutant(RU, "for base in behind if (base, name) in items), None)",
           "for base in owner.__mro__[1:] if (base, name) in items), None)",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_b_wrapper_added_between_two_bases_keeps_what_the_class_runs",)),
    Mutant(RU, "for base in behind if (base, name) in items), None)",
           "for base in reversed(behind) if (base, name) in items), None)",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_b_wrapper_set_on_a_class_that_inherits_the_method",)),
    Mutant(RU, "    return inherited is not None and _edge_intact(inherited, added)\n",
           "    return inherited is None or _edge_intact(inherited, added)\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_b_wrapper_set_on_a_class_that_inherits_the_method",)),
    # DDP_RUNNER v1.12: torch.compile before the import, stances, the dynamo cache of a wrapper, foreign containers
    Mutant(RU, "    if kind is _dynamo_eval_frame.DisableContext:\n", "    if False:\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_admission_does_not_depend_on_what_ran_before_the_import",)),
    Mutant(RU, '(dict.get(attrs, "callback", _MISSING) if type(attrs) is dict else _MISSING, (), None)',
           "(None, (), None)", W3, expect=("test_a_disable_context_is_held_with_its_callback",)),
    Mutant(RU, "        if effect is not None:\n", "        if False:\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_a_stance_that_leaves_disabled_functions_alone_is_admitted",
                   "test_a_stance_changed_in_place_or_through_its_class_is_refused")),
    Mutant(RU, '    return ("off" if name in _STANCES_OFF else name, skip)\n', '    return ("off", skip)\n',
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_a_stance_changed_in_place_or_through_its_class_is_refused",)),
    Mutant(RU, '    return ("off" if name in _STANCES_OFF else name, skip)\n', "    return (name, skip)\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_a_stance_that_leaves_disabled_functions_alone_is_admitted",)),
    Mutant(RU, "    if type(name) is not str or type(skip) is not bool:\n", "    if type(skip) is not bool:\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_a_stance_changed_in_place_or_through_its_class_is_refused",)),
    Mutant(RU, "    if type(name) is not str or type(skip) is not bool:\n", "    if type(name) is not str:\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_a_stance_changed_in_place_or_through_its_class_is_refused",)),
    Mutant(RU, "    for helper in _DYNAMO_CLASSES:\n", "    for helper in _DYNAMO_CLASSES[:1]:\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_a_stance_changed_in_place_or_through_its_class_is_refused",)),
    Mutant(RU, "                        pending.append(cache)\n", "                        pass\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_the_dynamo_cache_of_an_admitted_wrapper_is_checked",)),
    Mutant(RU, "    foreign = _foreign_containers(obj) if is_optimizer else []\n", "    foreign = []\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_state_in_containers_of_another_type_is_refused",)),
    Mutant(RU, "    if type(groups) is not list or not all(\n", "    if not all(\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_state_in_containers_of_another_type_is_refused",)),
    Mutant(RU, "(type(g) is dict or type(g) is collections.OrderedDict) and type(dict", "type(dict",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_state_in_containers_of_another_type_is_refused",)),
    Mutant(RU, "(type(g) is dict or type(g) is collections.OrderedDict)", "type(g) is dict",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_state_in_containers_of_another_type_is_refused",)),
    Mutant(RU, ' and type(dict.get(g, "params")) is list for g in groups', " for g in groups",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_state_in_containers_of_another_type_is_refused",)),
    Mutant(RU, " or state.default_factory is not dict or not all(\n", " or not all(\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_state_in_containers_of_another_type_is_refused",)),
    Mutant(RU, "        type(entry) is dict for entry in state.values()\n",
           "        True for entry in state.values()\n",
           "test_ddp_hex_v3.TestBehaviourGuardR12",
           expect=("test_state_in_containers_of_another_type_is_refused",)),
    Mutant(RU, "        if isinstance(self.optimizer, torch.optim.LBFGS):\n", "        if False:\n",
           "test_runner_hex_v3.TestRunnerConstruction",
           expect=("test_every_built_in_optimizer_trains_or_is_refused_before_the_first_step",)),
    Mutant(RU, "        if isinstance(self.optimizer, torch.optim.SparseAdam):\n", "        if False:\n",
           "test_runner_hex_v3.TestRunnerConstruction",
           expect=("test_every_built_in_optimizer_trains_or_is_refused_before_the_first_step",)),
    Mutant(RU, "            self._refuse_sparse_gradients()\n", "", "test_runner_hex_v3.TestRunnerConstruction",
           expect=("test_a_sparse_gradient_is_refused_with_the_parameter_named",)),
    # Codex P2 on aac364f: non-str field titles refused; buffer aliases left out
    Mutant(RU, "            if title and type(title[0]) is not str:\n", "            if False:\n", SD,
           expect=("test_non_string_field_title_is_refused",)),
    Mutant(RU, "named_buffers(remove_duplicate=False))\n            if self.ema_model is not None:",
           "named_buffers())\n            if self.ema_model is not None:", W1,
           expect=("test_buffer_aliases_are_left_out_of_the_buffer_free_digest",)),
    Mutant(RU, "for n, _ in self.ema_model.module.named_buffers(remove_duplicate=False))",
           "for n, _ in self.ema_model.module.named_buffers())", W1,
           expect=("test_buffer_aliases_are_left_out_of_the_buffer_free_digest",)),
    # DDP_RUNNER v1.6 (WP3): carriers (partial, partialmethod, lru_cache wrapper) are held
    # with what they carry; an unknown carrier kind refuses every admission.
    Mutant(RU, "    if not _edge_intact(func_edge, func):\n", "    if False:\n", W3,
           expect=("test_partial_function_replaced_in_place_is_a_change",
                   "test_partialmethod_parts_rebound_are_a_change")),
    Mutant(RU, "    if now_args is not args:\n", "    if False:\n", W3,
           expect=("test_partial_arguments_replaced_in_place_are_a_change",)),
    Mutant(RU, "    if now_kwd is not kwd or (type(kwd) is dict and (\n",
           "    if now_kwd is not kwd or (False and (\n", W3,
           expect=("test_partial_keywords_changed_in_place_are_a_change",)),
    Mutant(RU, "    if now_kwd is not kwd or (type(kwd) is dict and (\n", "    if (type(kwd) is dict and (\n", W3,
           expect=("test_partial_keywords_changed_in_place_are_a_change",)),
    Mutant(RU, "                stack.append(func[1])\n", "", W3,
           expect=("test_function_carried_by_a_partial_changed_in_place_is_a_change",
                   "test_function_behind_an_lru_cache_wrapper_changed_in_place_is_a_change")),
    Mutant(RU, "                stack.extend(v for _, v in args)\n                stack.extend(e[1] for _, e in kws)\n"
               "                continue\n", "                continue\n", W3,
           expect=("test_function_carried_by_a_partial_changed_in_place_is_a_change",)),
    Mutant(RU, "        if _is_behaviour(value) and not _opaque(value) and not any(value is u for u in self.unheld):\n",
           "        if False:\n", W3,
           expect=("test_unknown_carrier_kinds_are_listed_and_opaque_kinds_are_not",)),
    Mutant(RU, "    if kind is functools.partial:\n", "    if isinstance(value, functools.partial):\n", W3,
           expect=("test_unknown_carrier_kinds_are_listed_and_opaque_kinds_are_not",)),
    Mutant(RU, "            or any(type(value) is d for d in _DESCRIPTORS) or isinstance(value, _OPAQUE_TYPES))",
           "            or isinstance(value, _DESCRIPTORS) or isinstance(value, _OPAQUE_TYPES))", W3,
           expect=("test_unknown_carrier_kinds_are_listed_and_opaque_kinds_are_not",)),
    Mutant(RU, "    for value in _GRAPH.unheld:\n", "    for value in ():\n", W3,
           expect=("test_unheld_carrier_refuses_every_admission",)),
    Mutant(RU, "            return (dict.get(attrs, \"__wrapped__\", _MISSING), (), None)\n",
           "            return (_MISSING, (), None)\n", W3,
           expect=("test_function_behind_an_lru_cache_wrapper_changed_in_place_is_a_change",
                   "test_real_graph_holds_every_carrier_and_has_none_unheld")),
    # GINO through the runner (spec/GINO_TRAINING_PHASE1_v1.md, 2026-11-19): one guard off per mutant
    Mutant(GT, "            del state[_BACKEND_METADATA_KEY]\n", "            pass\n", GM,
           expect=("test_backend_state_holds_a_function_and_the_module_state_does_not",)),
    Mutant(GT, "        had_metadata = destination is not None and _BACKEND_METADATA_KEY in destination\n",
           "        had_metadata = False\n", GM,
           expect=("test_metadata_of_another_module_in_the_destination_is_kept",)),
    Mutant(GT, "        if foreign:\n", "        if False:\n", GM,
           expect=("test_other_non_tensor_backend_state_is_refused",)),
    Mutant(GT, "        destination[prefix + CONFIG_DIGEST_KEY] = _digest_tensor(self.config.digest())\n",
           "        pass\n", GM,
           expect=("test_backend_state_holds_a_function_and_the_module_state_does_not",)),
    Mutant(GT, "        elif (not isinstance(saved, torch.Tensor) or saved.dtype != torch.uint8\n",
           "        elif False and (not isinstance(saved, torch.Tensor) or saved.dtype != torch.uint8\n", GM,
           expect=("test_load_checks_the_config_binding",)),
    Mutant(GT, " or saved.dtype != torch.uint8\n", " or False\n", GM,
           expect=("test_load_checks_the_config_binding",)),
    Mutant(GT, "            missing_keys.append(key)\n", "            pass\n", GM,
           expect=("test_load_checks_the_config_binding",)),
    Mutant(GT, "        if x.dtype != self.input_geom.dtype:\n", "        if False:\n", GM,
           expect=("test_forward_is_predict_gino_and_refuses_other_inputs",)),
    Mutant(GT, "        self.gino.eval()\n", "        pass\n", GM,
           expect=("test_predict_runs_in_eval_mode_and_restores_the_mode",)),
    Mutant(GT, "            self.gino.train(was_training)\n", "            pass\n", GM,
           expect=("test_predict_runs_in_eval_mode_and_restores_the_mode",)),
    Mutant(GT, "        if bool((reference == 0).any()):\n", "        if False:\n", GL,
           expect=("test_gradient_and_refusals",)),
    Mutant(GT, "        return (torch.linalg.vector_norm(pred - target, dim=1) / reference).mean()\n",
           "        return torch.linalg.vector_norm(pred - target) / torch.linalg.vector_norm(target)\n", GL,
           expect=("test_equals_the_task_metric",)),
    Mutant(GT, "        if np.any((field != 0.0) & (narrow == 0.0)):\n", "        if False:\n", GD,
           expect=("test_lossy_or_malformed_fields_are_refused",)),
    Mutant(GT, "        if not np.all(np.isfinite(narrow)):\n", "        if False:\n", GD,
           expect=("test_lossy_or_malformed_fields_are_refused",)),
    Mutant(GT, "        model.train(was_training)\n", "        pass\n", GS,
           expect=("test_mode_is_restored_and_inputs_are_checked",)),
    Mutant(GT, "    return math.fsum(values) / len(values)\n",
           "    return math.fsum(values[:-1]) / (len(values) - 1)\n", GS,
           expect=("test_is_the_mean_of_the_per_sample_metric",)),
    Mutant(GT, "        grad_clip_max_norm=float(recipe.grad_clip_max_norm),\n", "", GB,
           expect=("test_runner_is_built_from_the_recipe_alone",)),
    Mutant(GT, "        use_ema=recipe.use_ema,\n", "", GB,
           expect=("test_runner_is_built_from_the_recipe_alone",)),
    Mutant(GT, "    torch.manual_seed(recipe.seed)\n", "    pass\n", GB,
           expect=("test_the_seed_fixes_the_run",)),
    Mutant(GT, "        optimizer, T_max=recipe.epochs, eta_min=float(recipe.cosine_eta_min)\n",
           "        optimizer, T_max=recipe.epochs + 1, eta_min=float(recipe.cosine_eta_min)\n", GB,
           expect=("test_learning_rate_follows_the_cosine_per_epoch",)),
    Mutant(GT, "        if not isinstance(data, RunnerPairDataset) or data.num_nodes != lattice.num_nodes:\n",
           "        if not isinstance(data, RunnerPairDataset):\n", GB,
           expect=("test_inputs_are_checked",)),
    Mutant(GT, '            "weight_decay": float(self.weight_decay).hex(),\n', "", GR,
           expect=("test_digest_binds_every_setting",)),
    # Owner Q7 = (a), never data-parallel (spec/GINO_TRAINING_PHASE1_v1.md 8a v1.4, DDP_RUNNER v1.7):
    # one guard off per mutant; measured 2026-11-29, each KILLED by its named test.
    Mutant("ddp_hex_v3.py", "        if reason is _UNSET:\n            continue\n",
           "        if True:\n            continue\n", "test_ddp_hex_v3.TestRunnerWithoutProcessGroup",
           expect=("test_refuse_data_parallel_reads_the_mark_on_any_submodule",)),
    Mutant(RU, '                refuse_data_parallel(model, what="HexTrainingRunner with a '
               'DistributedDataParallel model")\n',
           "", "test_gino_training_hex_v3.TestNeverDataParallel",
           expect=("test_runner_refuses_gino_inside_ddp_in_a_gloo_group",)),
    Mutant(RU, '            refuse_data_parallel(model, what="HexTrainingRunner(config.distributed=True)")\n',
           "            pass\n", "test_gino_training_hex_v3.TestNeverDataParallel",
           expect=("test_distributed_runner_refuses_gino_without_a_process_group",)),
    Mutant(RU, '        refuse_data_parallel(self.model, what="HexTrainingRunner(config.distributed=True)")\n',
           "", "test_gino_training_hex_v3.TestNeverDataParallel",
           expect=("test_runner_refuses_gino_inside_ddp_in_a_gloo_group",)),
    Mutant("gino_adapter_hex_v3.py", "    setattr(model, DATA_PARALLEL_REFUSAL_ATTR, GINO_DATA_PARALLEL_REFUSAL)\n", "",
           "test_gino_training_hex_v3.TestRealBackend",
           expect=("test_every_built_gino_refuses_data_parallel",)),
    Mutant(GT, "    hexantk_data_parallel_refusal = GINO_DATA_PARALLEL_REFUSAL\n", "",
           "test_gino_training_hex_v3.TestNeverDataParallel",
           expect=("test_the_module_class_carries_the_refusal",)),
    # Codex P2 on #112 (2026-11-29): the recipe checks its integer settings and stores them as
    # Python ints; checked but not stored, a NumPy integer gives the Python int's digest and the
    # build refuses it (spec/GINO_TRAINING_PHASE1_v1.md section 5, v1.5).
    Mutant(GT, "            object.__setattr__(self, name, _int_field(getattr(self, name), name, minimum))\n",
           "            _int_field(getattr(self, name), name, minimum)\n",
           "test_gino_training_hex_v3.TestBuildPhase1Runner",
           expect=("test_numpy_integer_settings_build_the_run_of_their_python_ints",)),
    # the probe's own baseline (2026-12-10): a skipped expected test, a class whose tests
    # were all skipped, a failed test (the baseline run exits 0 either way), a skip inside
    # one subtest, and the expected tests of every mutant of a class; one guard off per mutant
    Mutant("scripts/mutation_probe.py", "    if missing:\n", "    if False:\n", PB,
           expect=("test_baseline_verdicts", "test_the_baseline_run_names_whole_skips")),
    Mutant("scripts/mutation_probe.py", '    if len(report["skipped"]) >= report["ran"]:\n', "    if False:\n", PB,
           expect=("test_baseline_verdicts", "test_the_baseline_run_names_whole_skips")),
    Mutant("scripts/mutation_probe.py", '    if returncode != 0 or not report["ok"]:\n',
           "    if returncode != 0:\n", PB,
           expect=("test_baseline_verdicts", "test_the_baseline_run_names_whole_skips")),
    Mutant("scripts/mutation_probe.py", "result.skipped if not hasattr(t, 'test_case'))\\n\"\n",
           "result.skipped)\\n\"\n", PB,
           expect=("test_the_baseline_run_names_whole_skips",)),
    Mutant("scripts/mutation_probe.py", "        expected.setdefault(mutant.test, set()).update(mutant.expect)\n",
           "        expected.setdefault(mutant.test, set())\n", PB,
           expect=("test_check_baseline_reads_the_expected_tests_of_every_mutant_of_a_class",)),
    # the probe's evidence rules of 2026-12-23, one rule off per mutant
    Mutant("scripts/mutation_probe.py", "        path.write_bytes(original_bytes)\n",
           '        path.write_text(original, encoding="utf-8")\n', PE,
           expect=("test_the_file_is_restored_byte_for_byte",)),
    Mutant("scripts/mutation_probe.py", '    return len(re.findall(f"(?={re.escape(site)})", text))\n',
           "    return text.count(site)\n", PE, expect=("test_overlapping_sites_are_counted",)),
    Mutant("scripts/mutation_probe.py", "                    os.killpg(process.pid, signal.SIGKILL)\n",
           "                    process.kill()\n", PE,
           expect=("test_an_endless_mutant_is_stopped_with_its_children_and_is_no_kill",)),
    Mutant("scripts/mutation_probe.py", '    if returncode is None:\n        return "TIMEOUT", []\n',
           '    if returncode is None:\n        return "KILLED", []\n', PE,
           expect=("test_an_endless_mutant_is_stopped_with_its_children_and_is_no_kill",)),
    Mutant("scripts/mutation_probe.py", "    signal.signal(signal.SIGTERM, _stop)\n", "", PE,
           expect=("test_sigterm_restores_the_file",)),
    Mutant("scripts/mutation_probe.py", ' in output) or _LOAD_FAILED.search(output):\n', " in output):\n", PE,
           expect=("test_a_class_that_cannot_be_loaded_is_no_kill",)),
    Mutant("scripts/mutation_probe.py", '    return kinds == {"ERROR"}\n', '    return "ERROR" in kinds\n', PE,
           expect=("test_kills_by_a_crash_alone_are_marked",)),
    Mutant("scripts/mutation_probe.py", "    if marked:\n", "    if False:\n", PB,
           expect=("test_baseline_verdicts", "test_the_baseline_run_names_whole_skips")),
    Mutant("scripts/mutation_probe.py", '    if len(report["skipped"]) + len(report["xfail"]) >= report["ran"]:\n',
           "    if False:\n", PB, expect=("test_baseline_verdicts", "test_the_baseline_run_names_whole_skips")),
    Mutant("scripts/mutation_probe.py", "        _TIME_LIMITS[test] = 60.0 + 10.0 * (time.monotonic() - started)\n",
           "", PB, expect=("test_check_baseline_reads_the_expected_tests_of_every_mutant_of_a_class",)),
    # scripts/operator_mutants.py (2026-12-23): what makes its verdicts worth reading
    Mutant(OM, "    if first is None or _LOAD_FAILED.search(output):\n", "    if first is None:\n", OMT + ".TestJudge",
           expect=("test_verdicts",)),
    Mutant(OM, "            os.waitpid(pid, 0)\n    print(",
           "            done, status = os.waitpid(pid, 0)\n    print(", OMT + ".TestRun",
           expect=("test_forked_run",)),
    Mutant(OM, "                if code != 0:\n", "                if code is None:\n", OMT + ".TestRun",
           expect=("test_a_red_baseline_ends_the_run",)),
    Mutant(OM, '    data = source.encode("utf-8")\n    starts = [0]\n',
           '    data = source.encode("latin-1", "replace")\n    starts = [0]\n', OMT + ".TestSites",
           expect=("test_offsets_are_bytes_and_precedence_survives",)),
    Mutant(OM, "        if isinstance(node, ast.Raise) or _call_name(node) in", "        if _call_name(node) in",
           OMT + ".TestSites", expect=("test_what_cannot_change_behaviour_is_left_alone",)),
    # Issue #129: the engine guards written as "x < bound" let NaN, inf and bool through.
    # operator mutants of the engine, phase1_protocol and the gate scripts (2026-12-25)
    Mutant(EG, "    if sys.flags.optimize:\n", "    if False:\n", "test_engine_hex_v3.TestEngineGate",
           expect=("test_an_optimized_interpreter_is_refused",)),
    Mutant(EG, "selftests_ok and attempted > 0 and passed", "selftests_ok and passed",
           "test_engine_hex_v3.TestEngineGate", expect=("test_only_a_checked_engine_passes",)),
    Mutant(OM, "    if outside or not (REPO / relative)", "    if not (REPO / relative)", OMT + ".TestRun",
           expect=("test_bad_calls",)),
    Mutant(EN, "                os.fsync(f.fileno())\n", "                pass\n",
           "test_engine_hex_v3.TestAtomicWriter", expect=("test_the_bytes_are_on_disk_before_the_name_changes",)),
    Mutant(EN, "np.isnan(loss) or np.isinf(loss)", "np.isnan(loss)", "test_engine_hex_v3.TestSafeTrainStep",
           expect=("test_every_failure_is_returned_and_recorded",)),
    Mutant(P1, "    if upper < floor:\n", "    if upper <= floor:\n", "test_phase1_protocol_hex_v3.TestDecisionRules",
           expect=("test_the_ends_of_the_frontier_are_inside_the_measured_range",)),
    Mutant(P1, "    if not callable(clock):\n", "    if False:\n", "test_phase1_protocol_hex_v3.TestMeasureLatency",
           expect=("test_backwards_clock_and_bad_arguments_fail_closed",)),
    Mutant(NT, "        _check_state(snapshot, reference, step)\n        twin", "        twin",
           "test_ntk_trajectory_hex_v3.TestCodexRound8761e55",
           expect=("test_mapping_that_changes_before_the_preflight_digest_is_checked_again",)),
    Mutant(FV, '        if rr == 0.0:\n'
               '            return give_up(_cg_underflow(best, exponent, best_relative, iteration), "underflow")\n'
               '        p = r.copy()',
           "        p = r.copy()",
           "test_hex_fv_solver_hex_v3.TestConjugateGradient",
           expect=("test_an_underflow_seen_by_the_true_residual_only_is_not_convergence",)),
    # the local chain itself: until 2026-12-25 no test ran run_chain
    Mutant(CIL, "    return 1 if failed or not results else 0\n", "    return 0\n", CIX,
           expect=("test_the_chain_is_green_only_if_every_selected_step_is", "test_which_steps_run")),
    Mutant(CIL, "    return 1 if failed or not results else 0\n", "    return 1 if failed else 0\n", CIX,
           expect=("test_which_steps_run",)),
    Mutant(CIL, '"-e", "-c", preamble + script]', '"-c", preamble + script]', CIX,
           expect=("test_the_chain_is_green_only_if_every_selected_step_is",)),
    Mutant(CIL, "    if drift:\n", "    if False:\n", CIX, expect=("test_a_broken_parity_runs_nothing",)),
    Mutant(CIL, "            env.update(dict(step.env))\n", "", CIX, expect=("test_what_a_step_gets",)),
    Mutant(CIL, '("" if install else _PREAMBLE_VERIFY)', '("" if not install else _PREAMBLE_VERIFY)', CIX,
           expect=("test_what_a_step_gets",)),
    Mutant(CIL, '    if "all" in groups:\n        groups = set(GROUPS)\n', "", CIX,
           expect=("test_the_command_line_reaches_the_chain",)),
    Mutant(CIL, '                raise self.fail("block scalar line less indented than its first line")\n',
           "                pass\n", "test_ci_parity.TestReader", expect=("test_unsupported_constructs_fail_closed",)),
    # engine round of 2026-12-25: _raw checkpoints give back what they were given, or refuse it on every rank
    Mutant(EN, "            if not isinstance(key, str):\n", "            if False:\n", ENR,
           expect=("test_refused_on_every_rank_and_nothing_is_written_or_remembered",
           "test_a_tensor_and_the_state_of_an_optimizer")),
    Mutant(EN, "            _require_json_state(item, f\"{where}[{index}]\", depth + 1)\n",
           "            if isinstance(item, dict):\n"
           "                _require_json_state(item, f\"{where}[{index}]\", depth + 1)\n",
           ENR, expect=("test_refused_on_every_rank_and_nothing_is_written_or_remembered",)),
    # 2026-12-28: a nesting that the encoder of the main rank alone refuses; two metric names of one file
    Mutant(EN, "    elif depth >= _JSON_DEPTH and", "    elif depth > _JSON_DEPTH and", ENR,
           expect=("test_a_state_nested_too_deeply_is_refused_and_every_file_stays",)),
    Mutant(EN, "_JSON_DEPTH = 200\n", "_JSON_DEPTH = 199\n", ENR,
           expect=("test_the_deepest_state_comes_back",)),
    Mutant(EN, "f\"{where}[{index}]\", depth + 1)", "f\"{where}[{index}]\", depth)", ENR,
           expect=("test_a_state_nested_too_deeply_is_refused_and_every_file_stays",)),
    Mutant(EN, "f\"{where}[{key!r}]\", depth + 1)", "f\"{where}[{key!r}]\", depth)", ENR,
           expect=("test_a_state_nested_too_deeply_is_refused_and_every_file_stays",)),
    Mutant(EN, "            except RecursionError as exc:\n", "            except MemoryError as exc:\n", ENL,
           expect=("test_a_nesting_that_no_save_writes",)),
    Mutant(EN, "        if first_name != metric_name:\n", "        if False:\n", ENR,
           expect=("test_a_second_name_of_one_file_is_refused_and_every_file_stays",)),
    Mutant(EN, "        if first_name != metric_name:\n", "        if True:\n", ENR,
           expect=("test_names_of_different_files_stay_apart",)),
    Mutant(EN, "        if first_name != metric_name:\n",
           "        if self.is_main_process and first_name != metric_name:\n", ENR,
           expect=("test_a_second_name_of_one_file_is_refused_and_every_file_stays",)),
    Mutant(EN, "_IGNORED_IN_NAMES.sub(\"\", label)).casefold()", "_IGNORED_IN_NAMES.sub(\"\", label))", ENR,
           expect=("test_a_second_name_of_one_file_is_refused_and_every_file_stays",)),
    Mutant(EN, "    return unicodedata.normalize(\"NFD\", _IGNORED_IN_NAMES.sub(\"\", label)).casefold()\n",
           "    return _IGNORED_IN_NAMES.sub(\"\", label).casefold()\n", ENR,
           expect=("test_a_second_name_of_one_file_is_refused_and_every_file_stays",)),
    Mutant(EN, "_IGNORED_IN_NAMES.sub(\"\", label)", "label", ENR,
           expect=("test_a_second_name_of_one_file_is_refused_and_every_file_stays",)),
    Mutant(EN, "unicodedata.normalize(\"NFD\", _IGNORED", "unicodedata.normalize(\"NFKD\", _IGNORED", ENR,
           expect=("test_names_of_different_files_stay_apart",)),
    # 2026-12-28: a dataset of T1 only where the nodes tell the modes apart
    Mutant(T1, "    if not _modes_distinct_on_nodes(config, lattice.n):\n", "    if False:\n", T1A, expect=(T1F,)),
    Mutant(T1, "all(mode.m + mode.n < n for", "all(mode.m + mode.n <= n for", T1A, expect=(T1F,)),
    Mutant(T1, "all(mode.m + mode.n < n for", "all(mode.m + mode.n < n - 1 for", T1A, expect=(T1F,)),
    Mutant(T1, "4 * mode.q**2 < n * n for", "4 * mode.q**2 <= n * n for", T1A, expect=(T1F,)),
    Mutant(T1, "4 * mode.q**2 < n * n for", "4 * mode.q**2 < n * n - n for", T1A, expect=(T1F,)),
    # 2026-12-26: only what JSON gives back is written and read (finite, one name once, an object at the top)
    Mutant(EN, "                if math.isfinite(item):\n                    continue\n",
           "                continue\n", ENR,
           expect=("test_a_number_that_is_not_finite_is_refused_and_every_file_stays",)),
    Mutant(EN, "        if not math.isfinite(value):\n", "        if False:\n", ENR,
           expect=("test_a_number_that_is_not_finite_is_refused_and_every_file_stays",)),
    Mutant(EN, "        if not value.isascii() and _SPLIT_CHARACTER.search(value):\n", "        if False:\n", ENR,
           expect=("test_a_character_split_into_two_is_refused_and_every_file_stays",)),
    Mutant(EN, "            if not key.isascii():\n", "            if False:\n", ENR,
           expect=("test_a_character_split_into_two_is_refused_and_every_file_stays",)),
    Mutant(EN, "        _require_json_state(metric_name, \"metric_name\")\n", "", ENR,
           expect=("test_the_name_of_the_metric_is_checked_like_a_state",)),
    Mutant(EN, "    if len(fields) != len(pairs):\n", "    if False:\n", ENL,
           expect=("test_a_field_given_twice",)),
    Mutant(EN, "        if not isinstance(payload, dict):\n", "        if False:\n", ENL,
           expect=("test_no_object_at_the_top",)),
    Mutant(EN, "            _require_json_state(value, name)\n", "            pass\n", ENL,
           expect=("test_a_number_that_is_not_finite",)),
    Mutant(EN, "        _require_json_state(ema_state_dict, \"ema_state_dict\")\n", "", ENR,
           expect=("test_refused_on_every_rank_and_nothing_is_written_or_remembered",)),
    Mutant(EN, "        _require_json_state(model_state_dict, \"model_state_dict\")\n"
           "        epoch = _exact_counter(epoch, \"epoch\")\n"
           "        if not self.is_main_process:\n            return {\"saved\": False, \"reason\": \"not_main\"}\n",
           "        epoch = _exact_counter(epoch, \"epoch\")\n"
           "        if not self.is_main_process:\n            return {\"saved\": False, \"reason\": \"not_main\"}\n"
           "        _require_json_state(model_state_dict, \"model_state_dict\")\n", ENR,
           expect=("test_refused_on_every_rank_and_nothing_is_written_or_remembered",)),
    Mutant(EN, "        _require_json_state(resume_payload, \"resume_payload\")\n",
           "        if self.is_main_process:\n            _require_json_state(resume_payload, \"resume_payload\")\n",
           ENR,
           expect=("test_refused_on_every_rank_and_nothing_is_written_or_remembered",)),
    # an integer that every limit of Python reads, a counter that is one, a metric name that is a file name
    Mutant(EN, "_JSON_INT_BITS = 2126\n", "_JSON_INT_BITS = 2127\n", ENR,
           expect=("test_an_integer_that_some_limit_refuses_is_refused_and_every_file_stays",)),
    Mutant(EN, "_JSON_INT_BITS = 2126\n", "_JSON_INT_BITS = 2125\n", ENR,
           expect=("test_the_longest_integer_comes_back_under_every_limit",)),
    Mutant(EN, "            elif isinstance(item, int) and int.bit_length(item) <= _JSON_INT_BITS:\n",
           "            elif isinstance(item, int):\n", ENR,
           expect=("test_an_integer_that_some_limit_refuses_is_refused_and_every_file_stays",)),
    Mutant(EN, "        if int.bit_length(value) > _JSON_INT_BITS:\n", "        if False:\n", ENR,
           expect=("test_an_integer_that_some_limit_refuses_is_refused_and_every_file_stays",)),
    Mutant(EN, "        number = operator.index(value)\n", "        number = int(value)\n", ENR,
           expect=("test_a_counter_is_an_integer_or_refused_and_every_file_stays",)),
    Mutant(EN, "    if number is None or isinstance(value, bool):\n", "    if number is None:\n", ENR,
           expect=("test_a_counter_is_an_integer_or_refused_and_every_file_stays",)),
    Mutant(EN, "    _require_json_state(number, name)\n", "", ENR,
           expect=("test_a_counter_is_an_integer_or_refused_and_every_file_stays",)),
    Mutant(EN, "        epoch = _exact_counter(epoch, \"epoch\")\n        metric_value", "        metric_value", ENR,
           expect=("test_a_counter_is_an_integer_or_refused_and_every_file_stays",
                   "test_every_kind_of_integer_counts_exactly")),
    Mutant(EN, "        epoch = _exact_counter(epoch, \"epoch\")\n"
           "        if not self.is_main_process:\n            return {\"saved\": False, \"reason\": \"not_main\"}\n",
           "        if not self.is_main_process:\n            return {\"saved\": False, \"reason\": \"not_main\"}\n"
           "        epoch = _exact_counter(epoch, \"epoch\")\n", ENR,
           expect=("test_a_counter_is_an_integer_or_refused_and_every_file_stays",)),
    Mutant(EN, "        _require_counter_fields(resume_payload)  #", "        #", ENR,
           expect=("test_a_counter_in_a_payload_made_by_hand",)),
    Mutant(EN, "        _require_counter_fields(payload)\n", "", ENL,
           expect=("test_a_counter_that_no_save_writes",)),
    Mutant(EN, "        if isinstance(value, bool) or not isinstance(value, int):\n",
           "        if not isinstance(value, int):\n", ENR, expect=("test_a_counter_in_a_payload_made_by_hand",)),
    Mutant(EN, "        if not isinstance(resume_payload, dict):\n", "        if False:\n", ENR,
           expect=("test_a_resume_payload_that_is_no_object_is_refused_and_the_file_stays",)),
    Mutant(EN, "        _require_file_label(metric_name)\n", "", ENR,
           expect=("test_a_metric_name_that_is_no_file_name_everywhere_is_refused_and_every_file_stays",)),
    Mutant(EN, "<>:\"/\\\\|?*", "<>:\"\\\\|?*", ENR,
           expect=("test_a_metric_name_that_is_no_file_name_everywhere_is_refused_and_every_file_stays",)),
    Mutant(EN, "    if type(label) is not str:", "    if not isinstance(label, str):", ENR,
           expect=("test_a_metric_name_that_is_no_file_name_everywhere_is_refused_and_every_file_stays",)),
    Mutant(EN, "    if len(f\"best_{label}.json\".encode(\"utf-8\")) > 255:\n",
           "    if len(f\"best_{label}.json\") > 255:\n", ENR,
           expect=("test_a_metric_name_that_is_no_file_name_everywhere_is_refused_and_every_file_stays",)),
    Mutant(EN, "        if len(os.fsencode(prefix)) > 230:", "        if False:", "test_engine_hex_v3.TestAtomicWriter",
           expect=("test_the_longest_names_have_room_for_a_temporary_file",)),
    Mutant(EN, "        with open(checkpoint_path, \"r\", encoding=\"utf-8\") as f:\n",
           "        with open(checkpoint_path, \"r\") as f:\n", ENL,
           expect=("test_the_file_is_utf_8_on_every_platform",)),
    Mutant(EN, "        expected_semantics: Optional[str],\n", "        expected_semantics: Optional[str] = None,\n",
           "test_engine_hex_v3.TestCheckpointManager",
           expect=("test_the_kind_of_a_file_is_not_left_unchecked_by_accident",)),
    Mutant(EN, "            if edges.size and (edges.min() < 0 or edges.max() >= n_points):\n",
           "            if edges.size and edges.max() >= n_points:\n", ENO, expect=("test_refused",)),
    Mutant(EN, "edges.max() >= n_points", "edges.max() > n_points", ENO, expect=("test_refused",)),
    Mutant(EN, "            if edges.ndim != 2 or edges.shape[0] != 2:\n", "            if edges.ndim != 2:\n",
           ENO, expect=("test_refused",)),
    Mutant(EN, "            if self.boundary_mask.dtype != np.bool_:\n", "            if False:\n", ENO,
           expect=("test_refused",)),
    Mutant(EN, "        if not _is_finite_real(self.min_delta) or self.min_delta < 0:\n",
           "        if self.min_delta < 0:\n", ENG,
           expect=("test_min_delta_must_be_a_finite_real_at_least_zero",)),
    Mutant(EN, "    if isinstance(value, bool) or not isinstance(value, numbers.Real):\n        return False\n",
           "    if not isinstance(value, numbers.Real):\n        return False\n", ENG,
           expect=("test_min_delta_must_be_a_finite_real_at_least_zero",)),
    Mutant(EN, "    try:\n        return math.isfinite(value)\n    except OverflowError:\n        return False\n",
           "    return math.isfinite(value)\n", ENG,
           expect=("test_min_delta_must_be_a_finite_real_at_least_zero",)),
    Mutant(EN, "        metric_value = _finite_metric_value(metric_value)\n        first_name =",
           "        first_name =", ENG,
           expect=("test_non_finite_metric_is_refused_before_any_state_change",
                   "test_non_finite_metric_is_refused_on_every_rank")),
    Mutant(EN, "        metric_value = _finite_metric_value(metric_value)\n        first_name =",
           "        if self.is_main_process:\n            metric_value = _finite_metric_value(metric_value)\n"
           "        first_name =", ENG,
           expect=("test_non_finite_metric_is_refused_on_every_rank",)),
    Mutant(EN, "    if not math.isfinite(result):\n        raise ValueError(message)\n    return result\n",
           "    if math.isnan(result):\n        raise ValueError(message)\n    return result\n", ENG,
           expect=("test_non_finite_metric_is_refused_before_any_state_change",)),
    Mutant(EN, "    try:\n        result = float(value)\n    except OverflowError as exc:\n"
               "        # Exact Reals beyond binary64 range (10**400, Fraction(10**400)).\n"
               "        raise ValueError(message) from exc\n",
           "    result = float(value)\n", ENG,
           expect=("test_non_finite_metric_is_refused_before_any_state_change",)),
    Mutant(EN, "    if isinstance(value, bool) or not isinstance(value, numbers.Integral):\n",
           "    if not isinstance(value, numbers.Integral):\n", ENG,
           expect=("test_gaot_integer_fields_refuse_nan_inf_fractions_floats_and_bool",)),
    Mutant(EN, "    if isinstance(value, bool) or not isinstance(value, numbers.Integral):\n",
           "    if isinstance(value, bool) or not isinstance(value, numbers.Real):\n", ENG,
           expect=("test_gaot_integer_fields_refuse_nan_inf_fractions_floats_and_bool",)),
    Mutant(EN, "    if value < 1:\n        raise ValueError(f\"{name} must be an int >= 1, got {value!r}\")\n",
           "    if value < 0:\n        raise ValueError(f\"{name} must be an int >= 1, got {value!r}\")\n", ENG,
           expect=("test_gaot_integer_fields_refuse_nan_inf_fractions_floats_and_bool",
                   "test_gaot_latent_grid_shape_needs_positive_int_entries")),
    Mutant(EN, "        _require_positive_int(self.n_scales, \"n_scales\")\n",
           "        if self.n_scales < 1:\n"
           "            raise ValueError(f\"n_scales must be >= 1, got {self.n_scales}\")\n",
           ENG, expect=("test_gaot_integer_fields_refuse_nan_inf_fractions_floats_and_bool",)),
    Mutant(EN, "        if len(self.latent_grid_shape) == 0:\n"
               "            raise ValueError(\"latent_grid_shape must not be empty\")\n",
           "", ENG, expect=("test_gaot_latent_grid_shape_needs_positive_int_entries",)),
    Mutant(EN, "        for d in self.latent_grid_shape:\n"
               "            _require_positive_int(d, \"latent_grid_shape entries\")\n",
           "", ENG, expect=("test_gaot_latent_grid_shape_needs_positive_int_entries",)),
    Mutant(EN, "        for name in (\"geometry_embed_dim\", \"patch_size\", \"vit_depth\",\n",
           "        for name in (\"patch_size\", \"vit_depth\",\n", ENG,
           expect=("test_gaot_integer_fields_refuse_nan_inf_fractions_floats_and_bool",)),
    Mutant(EN, "            if isinstance(r, bool) or not isinstance(r, numbers.Real):\n",
           "            if not isinstance(r, numbers.Real):\n", ENG,
           expect=("test_gaot_radii_refuse_bool_and_non_real",)),
    Mutant(EN, "                if not math.isfinite(diam):\n", "                if False:\n", ENG,
           expect=("test_gaot_coords_with_non_finite_diameter_fail_closed",)),
    Mutant(EN, "                if not math.isfinite(diam):\n", "                if math.isnan(diam):\n", ENG,
           expect=("test_gaot_coords_with_non_finite_diameter_fail_closed",)),
    # Issue #130: "deviation > band" is False for a NaN field, which then passed as reproducing u0.
    Mutant(P1, "    if not deviation <= _REFINED_INPUT_ULPS * np.finfo(np.float64).eps * scale:\n",
           "    if deviation > _REFINED_INPUT_ULPS * np.finfo(np.float64).eps * scale:\n", RBC,
           expect=("test_non_finite_refined_input_is_refused_by_the_identity_check",)),
    # #128 (Quella Q4) shipped the NaN-safe split guards without revert mutants; one per guard (2026-12-17).
    Mutant(DS, "    if not (0.0 < val_fraction < 1.0):\n        raise ValueError(\"val_fraction must satisfy",
           "    if val_fraction <= 0.0 or val_fraction >= 1.0:\n"
           "        raise ValueError(\"val_fraction must satisfy", SV,
           expect=("test_val_fraction_non_finite_and_bool_rejected_at_the_boundary",)),
    Mutant(DS, "    if isinstance(min_val_groups, bool) or not isinstance(min_val_groups, numbers.Integral):\n",
           "    if isinstance(min_val_groups, bool):\n", SV, expect=("test_min_val_groups_must_be_an_int",)),
    Mutant(DS, "    if isinstance(min_val_groups, bool) or not isinstance(min_val_groups, numbers.Integral):\n",
           "    if not isinstance(min_val_groups, numbers.Integral):\n", SV,
           expect=("test_min_val_groups_must_be_an_int",)),
    Mutant(DS, "    if not min_val_groups >= 1:\n", "    if not min_val_groups >= 0:\n", SV,
           expect=("test_min_val_groups_must_be_an_int",)),
    # spec/ABSTAIN_GATE_v1.md (2026-12-21): one mutant per guarantee-bearing line of the conformal gate,
    # several of them the defects of the input's section 3.5 put back.
    Mutant(AG, "    k = math.ceil((n + 1) * (1 - a))\n", "    k = math.floor((n + 1) * (1 - a))\n", AGR,
           expect=("test_rank_matches_exact_formula",)),
    Mutant(AG, "    if k > n:\n        raise InsufficientCalibrationError(",
           "    k = min(k, n)\n    if k > n:\n        raise InsufficientCalibrationError(", AGR,
           expect=("test_minimum_group_counts", "test_input_rule_min_one_is_invalid_below_n_min")),
    Mutant(AG, "        value = Fraction(repr(as_float))\n", "        value = Fraction(as_float)\n", AGR,
           expect=("test_float_alpha_is_read_as_its_shortest_decimal",)),
    Mutant(AG, "threshold=ordered[rank - 1],", "threshold=ordered[min(rank, len(ordered) - 1)],", AGX,
           expect=("test_exactly_k_of_n_plus_one_singletons", "test_exactly_k_of_n_plus_one_groups")),
    Mutant(AG, "    group_ids, maxima = group_maxima(combined, labels)\n",
           "    group_ids, maxima = tuple(str(i) for i in range(len(labels))), combined\n", AGX,
           expect=("test_exactly_k_of_n_plus_one_groups",)),
    Mutant(AG, "    within = combined <= thresholds\n", "    within = combined < thresholds\n", AGD,
           expect=("test_equality_accepts_and_next_float_abstains", "test_accept_iff_p_value_above_alpha")),
    Mutant(AG, '        at_least = maxima.size - np.searchsorted(maxima, combined, side="left")\n',
           '        at_least = maxima.size - np.searchsorted(maxima, combined, side="right")\n', AGD,
           expect=("test_accept_iff_p_value_above_alpha",)),
    Mutant(AG, "    check_disjoint_groups(reference=sorted(reference), calibration=sorted(groups))\n", "",
           AGD, expect=("test_calibration_contract",)),
    Mutant(AG, "        check_disjoint_groups(reference=sorted(self.reference_groups or ()),\n",
           "        check_disjoint_groups(reference=(),\n", AGD, expect=("test_test_group_leakage",)),
    Mutant(AG, "    if not gate.threshold == maxima[rank - 1]:", "    if False:", AGD,
           expect=("test_tampered_records_fail_closed",)),
    Mutant(AG, "                    dist[diag - q0, diag - r0] = np.inf\n", "                    pass\n", AGK,
           expect=("test_leave_one_out_excludes_only_the_row_itself", "test_matches_brute_force")),
    Mutant(AG, "    valid = np.isfinite(q).all(axis=1) & np.isfinite(q_norms)\n",
           "    valid = np.ones(q.shape[0], dtype=bool)\n", AGK, expect=("test_bad_query_rows_abstain_alone",)),
    Mutant(AG, "            out.append(str(int(label)))\n", '            out.append(f"i{int(label)}")\n', AGG,
           expect=("test_labels_are_canonical_and_typed",)),
    Mutant(AG, "    if np.isnan(values).any():\n", "    if False:\n", AGG, expect=("test_group_maxima",)),
    Mutant(AG, "        if home.setdefault(label, stratum) != stratum:\n", "        if False:\n", AGM,
           expect=("test_contract",)),
    Mutant(AG, "    if not known:\n", "    if False:\n", AGM,
           expect=("test_unknown_stratum_abstains_per_row",)),
    Mutant(AG, "    cumulative = before[block] + (position - starts[block]) * (block_sum / sizes)[block]\n",
           "    cumulative = np.cumsum(sorted_loss)\n", AGC,
           expect=("test_aurc_with_ties_is_the_mean_over_tie_orders",)),
    Mutant(AG, "    return math.fsum(cumulative / position) / n\n",
           "    return math.fsum(np.diff(np.r_[0, ends + 1]) * np.cumsum(sorted_loss)[ends] / (ends + 1)) / n\n", AGC,
           expect=("test_aurc_with_ties_is_the_mean_over_tie_orders", "test_perfect_ranking_has_zero_e_aurc")),
    Mutant(AG, "    x = float(1 - alpha) - eps\n", "    x = float(1 - alpha) + eps\n", AGV,
           expect=("test_matches_exact_binomial_tail",)),
    Mutant(AG, "    if not (np.isfinite(loss[accepted]).all() and (loss[accepted] >= 0).all()):\n",
           "    if False:\n", AGS, expect=("test_contract",)),
    Mutant(AG, "rows[int(rng.integers(len(rows)))]", "rows[0]", AGG, expect=("test_one_sample_per_group",)),
    # Hardening of #138 after cd6a9da (record and scorer binding, orientation, masked input; 2026-12-23):
    # each guard removed alone must turn its own test red.
    Mutant(AG, '        if record["record_digest"] != _record_digest(record):\n', "        if False:\n", AGB,
           expect=("test_every_changed_field_is_noticed",)),
    Mutant(AG, '        if expected_record_digest is not None and not hmac.compare_digest(record["record_digest"],\n',
           '        if False and not hmac.compare_digest(record["record_digest"],\n', AGB,
           expect=("test_the_kept_digest_refuses_a_resealed_forgery",)),
    Mutant(AG, "        if given != self.scorer:\n", "        if False:\n", AGB,
           expect=("test_other_scorer_settings_are_refused",)),
    Mutant(AG, "        self.check_scorer(scorer)\n", "        pass\n", AGB,
           expect=("test_other_scorer_settings_are_refused",)),
    Mutant(AG, "    first.check_scorer(scorer)\n", "    pass\n", AGB,
           expect=("test_other_scorer_settings_are_refused",)),
    Mutant(AG, '"reference_sha256": self._digest}', '"reference_sha256": None}', AGB,
           expect=("test_knn_settings_name_every_parameter_of_a_score", "test_other_scorer_settings_are_refused")),
    Mutant(AG, 'dtype="<f8", order="C") + 0.0  # -0.0 -> 0.0', 'dtype="<f8", order="C")', AGB,
           expect=("test_knn_settings_name_every_parameter_of_a_score",)),
    Mutant(AG, "        if np.ma.getmaskarray(values).any():\n", "        if False:\n", AGO,
           expect=("test_masked_entries_are_refused",)),
    Mutant(AG, "        p = np.where(combined <= self.threshold, np.maximum(p, above), np.minimum(p, not_above))\n", "",
           AGO, expect=("test_p_value_decides_like_the_gate",)),
    Mutant(AG, "        not_above = nearest if Fraction(nearest) <= self.alpha else math.nextafter(nearest, 0.0)\n",
           "        not_above = nearest\n", AGO, expect=("test_p_value_decides_like_the_gate",)),
    Mutant(AG, "        _check_gate(self)\n", "        pass\n", AGO, expect=("test_every_construction_is_checked",)),
    Mutant(AG, "    tested = finite & ~hard & known\n", "    tested = finite\n", AGO,
           expect=("test_all_public_fields_tell_the_same_decision",)),
    Mutant(AG, "        if reference != gate.reference_groups:\n", "        if False:\n", AGI,
           expect=("test_external_split_prevents_null_downgrade",)),
    Mutant(AG, "        gate.check_scorer(expected_scorer)\n", "        pass\n", AGI,
           expect=("test_external_scorer_checked",)),
    Mutant(AG, "            if not seen.isdisjoint(g.calibration_groups):\n", "            if False:\n", AGI,
           expect=("test_mondrian_duplicate_groups",)),
    Mutant(AG, "    if len(labels) != len(raw):\n", "    if False:\n", AGI,
           expect=("test_duplicated_labels_in_record",)),
    Mutant(AG, "    if isinstance(values, np.ndarray) and values.ndim != 1:\n", "    if False:\n", AGI,
           expect=("test_zero_dimensional_labels",)),
    Mutant(AG, "        if g.stratum != key:\n", "        if False:\n", AGM,
           expect=("test_a_gate_is_refused_under_another_stratum",)),
    # k-NN kernel with a fixed order of summation (2026-12-23): another order changes bits.
    Mutant(AG, "[math.fsum(row) / nearest.shape[1] for row in nearest.tolist()]", "nearest.mean(axis=1)", AGK,
           expect=("test_the_mean_does_not_rely_on_the_order_partition_returns",
                   "test_scores_follow_the_fixed_order_of_summation")),
    Mutant(AG, "                for j in range(dim):\n", "                for j in reversed(range(dim)):\n", AGK,
           expect=("test_scores_follow_the_fixed_order_of_summation",)),
    # pairwise sum along the contiguous axis (the order before 2026-12-23); (columns * columns).sum(axis=0)
    # would be an equivalent mutant: numpy adds the rows of a (dim, N) array one after another.
    Mutant(AG, "        return np.sqrt(total)\n",
           "        return np.sqrt((np.ascontiguousarray(columns.T) ** 2).sum(axis=1))\n", AGK,
           expect=("test_scores_follow_the_fixed_order_of_summation",)),
    Mutant(AG, "        if q.shape[1] != self._shape[1]:\n", "        if False:\n", AGB,
           expect=("test_knn_scorer_prepares_the_reference_once",)),
    Mutant(AG, "        return _scores_against(self._columns, q, _row_norms(q), self._k, self._normalize, "
               "exclude_self=False)\n",
           "        return knn_novelty_scores(np.ascontiguousarray(self._columns.T), q, self._k, "
           "normalize=self._normalize)\n", AGB, expect=("test_knn_scorer_prepares_the_reference_once",)),
    # Fourth review of #138 (2026-12-23, Equalita N1-N4, Gemini HX138-F1/F3/F4).
    Mutant(AG, "    _refuse_masked(array, name, depth=0)\n", "", AGO,
           expect=("test_a_mask_behind_array_or_a_subclass_operator_does_not_decide",)),
    Mutant(AG, "                    value = np.asanyarray(value)\n", "                    pass\n", AGO,
           expect=("test_a_mask_behind_array_or_a_subclass_operator_does_not_decide",)),
    Mutant(AG, "    return np.asarray(array)\n\n\ndef _real_array", "    return array\n\n\ndef _real_array", AGO,
           expect=("test_a_mask_behind_array_or_a_subclass_operator_does_not_decide",)),
    Mutant(AG, "            out.append(str.__str__(label))", "            out.append(str(label))", AGG,
           expect=("test_a_label_is_its_characters_or_its_int",)),
    Mutant(AG, "else str.__str__(value))", "else str(value))", AGG,
           expect=("test_a_label_is_its_characters_or_its_int",)),
    Mutant(AG, "        if g.stratum is None:\n", "        if False:\n", AGM,
           expect=("test_every_gate_names_its_stratum_and_decides_only_its_rows",)),
    Mutant(AG, "        self.check_stratum(stratum)\n", "", AGM,
           expect=("test_every_gate_names_its_stratum_and_decides_only_its_rows",)),
    Mutant(AG, "    if len(set(keys)) != len(keys):\n", "    if False:\n", AGM,
           expect=("test_every_gate_names_its_stratum_and_decides_only_its_rows",)),
    Mutant(AG, "        if g.alpha != first.alpha or g.reference_digest != first.reference_digest:\n",
           "        if g.alpha != first.alpha:\n", AGM, expect=("test_gates_of_another_reference_are_refused",)),
    Mutant(AG, "    if not 0.0 < float(value) < 1.0:", "    if False:", AGR,
           expect=("test_alpha_must_stay_inside_zero_one_as_a_float",)),
    # GPT HX-01 (2026-12-23): fields frozen on construction, decisions read-only.
    Mutant(AG, "        for name, value in _frozen_fields(self).items():\n"
           "            object.__setattr__(self, name, value)\n", "", AGI,
           expect=("test_what_is_passed_in_cannot_change_the_gate_later",)),
    Mutant(AG, '"component_scales": values("component_scales", _real_value),',
           '"component_scales": gate.component_scales,', AGI,
           expect=("test_what_is_passed_in_cannot_change_the_gate_later",)),
    Mutant(AG, '"calibration_maxima": values("calibration_maxima", _real_value),',
           '"calibration_maxima": gate.calibration_maxima,', AGI,
           expect=("test_what_is_passed_in_cannot_change_the_gate_later",)),
    Mutant(AG, '"reference_groups": labels("reference_groups"),', '"reference_groups": gate.reference_groups,', AGI,
           expect=("test_what_is_passed_in_cannot_change_the_gate_later",)),
    Mutant(AG, "    if _is_bool(value) or not isinstance(value, numbers.Real):\n"
           "        raise GateContractError(f\"{name} must hold real",
           "    if not isinstance(value, numbers.Real):\n        raise GateContractError(f\"{name} must hold real", AGI,
           expect=("test_what_is_passed_in_cannot_change_the_gate_later",)),
    Mutant(AG, "        array.flags.writeable = False", "        pass", AGO,
           expect=("test_all_public_fields_tell_the_same_decision",)),
    # two defects found by the triage of scripts/operator_mutants.py (2026-12-23)
    Mutant(AG, '            if "e" in alpha.lower() and not 0.0 < float(alpha) < 1.0:\n', "            if False:\n",
           "test_abstain_gate_hex_v3.TestOperatorMutantGaps", expect=("test_a_huge_exponent_is_refused_at_once",)),
    Mutant(AG, "    except OverflowError:  # an int or Fraction beyond binary64, e.g. 10**400\n",
           "    except ZeroDivisionError:\n", "test_abstain_gate_hex_v3.TestOperatorMutantGaps",
           expect=("test_an_int_beyond_binary64_is_a_contract_error",)),
    # an incidental exception is no proof that the rule was tested: the report names the type (2026-12-24)
    Mutant("scripts/mutation_probe.py",
           '            trace = block[block.rfind("\\nTraceback (most recent call last):\\n") + 1:]',
           '            trace = block[block.find("\\nTraceback (most recent call last):\\n") + 1:]', PE,
           expect=("test_a_crash_is_named_by_the_exception_that_ended_the_test",)),
    # gaps of further modules shown by scripts/operator_mutants.py (2026-12-24): each of these survived there
    Mutant("benchmark_hex_v3.py", "    return numerator / denominator\n", "    return numerator * denominator\n",
           "test_benchmark_hex_v3.TestOperatorMutantGaps", expect=("test_nrmse_equals_an_independent_calculation",)),
    Mutant("benchmark_hex_v3.py", "        h1_nrmse = h1_rmse / (h1_target + eps_value)\n",
           "        h1_nrmse = h1_rmse * (h1_target + eps_value)\n",
           "test_benchmark_hex_v3.TestOperatorMutantGaps",
           expect=("test_rollout_h1_agrees_with_the_single_metric_functions",)),
    Mutant(CK, "        payload = torch.load(path, map_location=map_location, weights_only=True)\n",
           "        payload = torch.load(path, map_location=map_location, weights_only=False)\n", CKO,
           expect=("test_best_load_never_unpickles_objects",)),
    Mutant(CK, "                os.fsync(f.fileno())\n", "", CKO,
           expect=("test_content_is_synced_before_the_rename_and_the_directory_after_it",)),
    Mutant(CK, '                self._publish_generation("best.pt", pin)\n            except OSError:\n',
           "                pass\n            except OSError:\n", CKO,
           expect=("test_replaced_file_is_pinned_although_its_durability_error_is_raised",)),
    Mutant(CK, '        if not at_least_as_good:\n            return False, "best_checkpoint_mismatch"\n',
           '        if not at_least_as_good:\n            return True, "best_checkpoint_mismatch"\n', CKO,
           expect=("test_every_refused_restore_says_false_and_adopts_nothing",)),
    Mutant("resume_utils_hex_v3.py",
           '        ema_model.load_state_dict(payload["ema_state_dict"], strict=strict)\n', "",
           "test_resume_utils_hex_v3.TestOperatorMutantGaps", expect=("test_ema_weights_and_counter_are_restored",)),
    Mutant("resume_utils_hex_v3.py", '        grad_scaler.load_state_dict(payload["grad_scaler_state_dict"])\n', "",
           "test_resume_utils_hex_v3.TestOperatorMutantGaps", expect=("test_grad_scaler_state_is_restored",)),
    Mutant(NT, '        h.update(len(encoded).to_bytes(8, "little"))\n', "",
           "test_ntk_trajectory_hex_v3.TestOperatorMutantGaps",
           expect=("test_digests_follow_the_documented_byte_layout",)),
    Mutant("spectral_audit_hex_v3.py", "        spectral = diff / o_norm if o_norm > 0.0",
           "        spectral = diff * o_norm if o_norm > 0.0", "test_spectral_audit_hex_v3.TestOperatorMutantGaps",
           expect=("test_derived_metrics_have_their_closed_form_values",)),
    # defects found by the independent review of this change (2026-12-24)
    Mutant(OM, "                    for runner in every:\n                        runner.stop()\n", "",
           OMT + ".TestRun", expect=("test_a_stopped_run_leaves_no_process_and_no_copy_behind",)),
    Mutant(OM, "                    _kill_group(self._process)\n                    return None, \"\"\n",
           "                    self._process.kill()\n                    return None, \"\"\n", OMT + ".TestRun",
           expect=("test_a_timeout_leaves_no_process_behind",)),
    Mutant("scripts/mutation_probe.py", "            _SIGNAL[\"defer\"] = True  #",
           "            _SIGNAL[\"defer\"] = False  #", PE,
           expect=("test_a_signal_during_the_restore_waits_for_its_end",)),
    Mutant(AG, "        return form(value)\n    except ValueError:\n",
           "        return form(value)\n    except ZeroDivisionError:\n",
           "test_abstain_gate_hex_v3.TestOperatorMutantGaps",
           expect=("test_an_int_too_long_to_print_is_a_contract_error",)),
    # DDP_RUNNER v1.10 (2026-12-24): the warm-up LR, the spike baseline, the capsules, the shapes
    Mutant(RU, "        finally:\n            for group, rate in zip(self.optimizer.param_groups, rates):\n"
           '                group["lr"] = rate\n', "        finally:\n            pass\n", RUW,
           expect=("test_the_full_rate_is_reached_and_kept",)),
    Mutant(RU, "        factor = start + (1.0 - start) * (self.global_step / steps)\n", "        factor = start\n", RUW,
           expect=("test_the_scheduler_computes_on_the_unscaled_rate",)),
    Mutant(RU, '            if group["lr"] != base:\n', "            if False:\n", RUW,
           expect=("test_a_checkpoint_with_a_scaled_rate_is_refused",)),
    Mutant(RU, "        self.loss_history.append(loss_val)\n        spike = bool(reason)\n",
           "        spike = bool(reason)\n        if not spike:\n            self.loss_history.append(loss_val)\n",
           RUS, expect=("test_the_baseline_follows_a_lasting_rise",)),
    Mutant(RU, '            wanted = kind != "Loss_Spike" or not self.anomaly_detector.spike_continues\n',
           "            wanted = True\n", RUS,
           expect=("test_one_capsule_per_run_of_spikes_and_the_canonical_kind",)),
    Mutant(RU, "                kind=kind,\n                step=self.global_step,\n"
           '                locus="train_step_loss_check",\n',
           "                kind=reason,\n                step=self.global_step,\n"
           '                locus="train_step_loss_check",\n', RUS,
           expect=("test_one_capsule_per_run_of_spikes_and_the_canonical_kind",)),
    Mutant(RU, "        if limit and written >= limit:\n", "        if False:\n", RUB,
           expect=("test_capsules_are_limited_and_records_are_not",)),
    Mutant(RU, "    if isinstance(value, dict):\n", "    if False:\n", RUB,
           expect=("test_the_context_survives_as_data",)),
    Mutant(RU, '            _require_target_shape(pred, target, f"training step {self.global_step}")\n', "",
           "test_runner_hex_v3.TestPredictionShape", expect=("test_training_and_validation_refuse_a_broadcast",)),
    Mutant(RU, '            _require_target_shape(pred, target, "validation")\n', "",
           "test_runner_hex_v3.TestPredictionShape", expect=("test_training_and_validation_refuse_a_broadcast",)),
    # scripts/operator_mutants.py: which tests run, in which order, and --recheck (2026-12-24)
    Mutant(OM, "        tests.sort(key=lambda test: rank.get(test.id(), -1))", "        pass", OMT + ".TestRun",
           expect=("test_the_tests_that_reach_the_mutant_go_first_and_the_others_are_left_out",)),
    Mutant(OM, "                    if profile and ordered:\n", "                    if profile:\n",
           OMT + ".TestRun", expect=("test_tests_that_depend_on_their_order_keep_it",)),
    Mutant(OM, '        same = (report["module"], report["module_sha256"]) == (args.module, digest)\n',
           "        same = True\n", OMT + ".TestRun",
           expect=("test_recheck_runs_the_survivors_and_keeps_the_other_verdicts",)),
    Mutant(OM, "            entry[2] = entry[2] or bool(opaque)\n", "", OMT + ".TestRun",
           expect=("test_no_test_that_could_notice_the_mutant_is_left_out",)),
    Mutant(OM, "        _posixsubprocess.fork_exec = fork_exec\n", "", OMT + ".TestRun",
           expect=("test_no_test_that_could_notice_the_mutant_is_left_out",)),
    Mutant(OM, "            linecache.clearcache()  #", "            #", OMT + ".TestRun",
           expect=("test_no_test_that_could_notice_the_mutant_is_left_out",)),
    Mutant(OM, 'if test.id() in rank or type(test).__name__ == "_FailedTest"]', "if test.id() in rank]",
           OMT + ".TestRun", expect=("test_no_test_that_could_notice_the_mutant_is_left_out",)),
    Mutant(OM, '    every = not lines or profile[""][2] or bool(lines.intersection(profile[""][1]))\n',
           "    every = False\n",
           OMT + ".TestRun", expect=("test_no_test_that_could_notice_the_mutant_is_left_out",)),
    # reference_case: divergence is no convergence; checked numbers are the ones used (2026-12-24)
    Mutant(RC, '        "C6_monotone": not (celik_fine["oscillatory"] or celik_fine["diverging"]),\n',
           '        "C6_monotone": not celik_fine["oscillatory"],\n', RCG,
           expect=("test_a_sequence_that_runs_away_from_its_limit_is_no_convergence",)),
    Mutant(RC, '    if celik["diverging"]:\n        gci = math.nan\n', "", RCG,
           expect=("test_only_usable_orders_and_estimates_reach_the_reference_spec",)),
    Mutant(RC, "        object.__setattr__(config, name, value)\n", "        pass\n", RCG,
           expect=("test_numpy_numbers_give_the_evidence_of_python_numbers",)),
    # checkpoint: a file the safe loader refuses never replaces a readable one (2026-12-24)
    Mutant(CK, "        self.min_delta = float(self.min_delta)\n", "", CKR,
           expect=("test_a_min_delta_from_numpy_leaves_best_and_resume_readable",)),
    Mutant(CK, "pin=pin, weights_only=True)\n", "pin=pin)\n", CKR,
           expect=("test_what_the_safe_loader_refuses_is_not_written_and_the_good_file_stays",)),
    Mutant(OM, '                        if status != "KILLED":  # at once: a stopped run keeps what it has found\n',
           "                        if False:\n", OMT + ".TestRun",
           expect=("test_a_stopped_run_has_named_the_survivors_so_far",)),
    # the same, found by the independent review: processes started outside the tests, order-dependent kills
    Mutant(OM, '            shared.update(".".join(side[:depth]) + "." for side in sides if len(side) == 3)\n',
           "            pass\n", OMT + ".TestRun",
           expect=("test_a_process_started_outside_the_tests_counts_for_them",)),
    Mutant(OM, "            depth = 2 if sides[0][0] == sides[1][0] else 1\n", "            depth = 2\n",
           OMT + ".TestRun", expect=("test_a_process_started_outside_the_tests_counts_for_them",)),
    Mutant(OM, """any(not name.endswith(".pyc") for name in names)\n""", "False\n", OMT + ".TestRun",
           expect=("test_a_process_started_outside_the_tests_counts_for_them",)),
    Mutant(OM, "                    if go(source, needed)[0] != 0:", "                    if False:",
           OMT + ".TestRun", expect=("test_a_kill_needs_the_same_tests_to_pass_without_the_mutant",)),
    # --explain (2026-12-25): what would make it call a difference what is none, or miss one
    Mutant(OM, "        if len({len(run) for run in runs}) > 1:\n            continue\n", "", OMT + ".TestDifferences",
           expect=("test_what_differs_without_the_mutant_says_nothing",)),
    Mutant(OM, "    if any(record[:2] != first[:2] for record in without):  #", "    if False:  #",
           OMT + ".TestDifferences",
           expect=("test_what_differs_without_the_mutant_says_nothing",)),
    Mutant(OM, "            if not _under(path, noise):\n", "            if not noise:\n", OMT + ".TestDifferences",
           expect=("test_only_the_part_that_differs_without_the_mutant_says_nothing",)),
    Mutant(OM, "path == place or (path.startswith(place) and path[len(place)] in \".[\")", "path.startswith(place)",
           OMT + ".TestWhere", expect=("test_every_place_where_two_values_part",)),
    Mutant(OM, ", (3, 5, f\"{first[0]} left its argument\")):\n", ",):\n", OMT + ".TestDifferences",
           expect=("test_what_the_function_wrote_into_its_arguments_counts_too",)),
    Mutant(OM, "    for test in sorted({*mutant}.union(*without)):\n", "    for test in sorted(mutant):\n",
           OMT + ".TestDifferences", expect=("test_another_number_of_values_and_what_happens_outside_the_tests",)),
    Mutant(OM, "        if mutant[digest] == first[digest]:\n", "        if False:\n", OMT + ".TestDifferences",
           expect=("test_a_value_too_large_to_show_is_compared_by_its_digest",)),
    # the third recording, of the moment a survivor shows a difference
    Mutant(OM, "            found = differences((*twice, today), with_mutant)\n",
           "            found = differences(twice, with_mutant)\n", OMT + ".TestRun",
           expect=("test_explain_knows_what_has_changed_for_every_run_since_it_recorded",)),
    Mutant(OM, "        noise = [path for record in others\n", "        noise = [path for record in others[:1]\n",
           OMT + ".TestThreeRecordings",
           expect=("test_the_new_day_hides_its_own_place_and_not_the_value_next_to_it",)),
    # both recordings from one server process: what follows an address is then the same in both
    Mutant(OM, "                    return record(one, source, limit), record(two, neutral, limit)\n",
           "                    return record(one, source, limit), record(one, neutral, limit)\n", OMT + ".TestRun",
           expect=("test_explain_knows_what_has_changed_for_every_run_since_it_recorded",)),
    Mutant(OM, "            neutral = source + (\"\" if source.endswith(\"\\n\") else \"\\n\") + "
           "\"# operator_mutants\\n\"\n", "            neutral = source\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                                elif answer is None:\n",
           "                                elif False:\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                and (not pairs or all(x[0] == y[0] for x, y in zip(a, b))):\n", "                :\n",
           OMT + ".TestWhere", expect=("test_values_of_another_kind_or_length_are_shown_whole",)),
    Mutant(OM, "        a, b, pairs = one[-1], two[-1], len(one) == 3  #",
           "        a, b, pairs = one[-1], two[-1], False  #", OMT + ".TestWhere",
           expect=("test_the_path_names_attributes_keys_and_items",)),
    Mutant(OM, "                return [name, \"items\", [[shape(key, deeper, state), shape(item, deeper, state)]\n",
           "                return [name, [[shape(key, deeper, state), shape(item, deeper, state)]\n",
           OMT + ".TestWhere", expect=("test_the_path_names_attributes_keys_and_items",)),
    Mutant(OM, "                depth[0] -= 1\n                if depth[0] == 0:\n"
           "                    frame = id(sys._getframe(1))\n",
           "                depth[0] -= 1\n                if True:\n"
           "                    frame = id(sys._getframe(1))\n",
           OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                                (events.PY_YIELD, leave(\"yielded\", False)), "
           "(events.PY_UNWIND, unwound)):\n",
           "                                (events.PY_UNWIND, unwound)):\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                        objects = held.pop(id(trace.tb_frame), None)\n",
           "                        pass\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                        note(code, \"raised\", exception, objects)\n",
           "                    pass\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                    note(code, how, value, held.pop(frame, None) if last else held.get(frame))\n",
           "                    note(code, how, value, held.pop(frame, None))\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                if frame.f_code is code:\n",
           "                if False:\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    # the recording inside the tests: a trap a test has set for the code under test, a record of an earlier run
    # what recording must not change in the tests it watches, and what it would miss
    Mutant(OM, "                    objects.append([name, new_ref(item), True])\n",
           "                    objects.append([name, item, False])\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                local.clear()  #", "                pass  #", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                    item = {key: one for key, one in item.items() if not fixed(one)}\n", "",
           OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    # a default of the function told as if the caller had received it
    Mutant(OM, "                if fixed(item):\n                    continue\n", "", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "            if depth[0] == 0 or code.co_flags & 0x2A0:\n                frame = sys._getframe(1)\n",
           "            if depth[0] == 0:\n                frame = sys._getframe(1)\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "for number in (4, 3) if mon.get_tool(number) is None",
           "for number in (2, 3) if mon.get_tool(number) is None", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "        def thrown(code, offset, exception):  # a generator resumed by throw(); cannot be disabled\n"
           "            if inside(code):\n                depth[0] += 1\n",
           "        def thrown(code, offset, exception):  # a generator resumed by throw(); cannot be disabled\n"
           "            if inside(code):\n                pass\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, " and not busy[0] and ident() == main_thread\n", " and not busy[0]\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "            super().stopTest(test)\n            current[0] = \"\"\n",
           "            super().stopTest(test)\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                 text if len(text) <= shown else None,", "                 text,", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "                    text = dumps(shape(value))\n",
           "                    text = json.dumps(shape(value))\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "            try:\n                known[name] = realpath(name) == target\n"
           "            except Exception:  # replaced for the length of a test: asked again after it\n"
           "                return False\n", "            known[name] = realpath(name) == target\n", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    Mutant(OM, "        (self.tree / \"output.txt.seen.json\").unlink(missing_ok=True)  #", "        pass  #",
           OMT + ".TestRun", expect=("test_a_run_that_ends_before_its_record_does_not_get_the_one_before",)),
    Mutant(OM, "                        row.pop(\"received\", None), row.pop(\"difference\", None)"
           "  # of an earlier report\n", "", OMT + ".TestRun",
           expect=("test_explain_says_whether_a_test_received_another_value",)),
    # as a JSON number 0.0 and -0.0 are two texts and one value: a digest that differs, and no place that does
    Mutant(OM, "            return [name, float.hex(value)]\n", "            return [name, float(value)]\n",
           OMT + ".TestWhere", expect=("test_every_place_where_two_values_part",)),
    Mutant(OM, "            if hasattr(value, \"tobytes\") and not value.dtype.hasobject:\n",
           "            if hasattr(value, \"tobytes\"):\n", OMT + ".TestShape",
           expect=("test_arrays_are_their_dtype_shape_and_bytes",)),
    Mutant(OM, "    except Exception as exc:  # an object that cannot be read is its class; never an error inside "
           "a test\n        return [name, f\"unreadable: {type(exc).__name__}\"]\n",
           "    finally:\n        pass\n", OMT + ".TestShape",
           expect=("test_what_cannot_be_read_ends_and_raises_nothing",)),
    Mutant(OM, "        if id(value) in state[1]:\n", "        if False:\n", OMT + ".TestShape",
           expect=("test_what_cannot_be_read_ends_and_raises_nothing",)),
    Mutant(OM, "            state[1].discard(id(value))\n", "            pass\n", OMT + ".TestShape",
           expect=("test_what_cannot_be_read_ends_and_raises_nothing",)),
    Mutant(OM, "        if level > 40 or state[0] <= 0:\n", "        if level > 40:\n", OMT + ".TestShape",
           expect=("test_what_cannot_be_read_ends_and_raises_nothing",)),
    Mutant(OM, "                    if grad is not None:  #", "                    if False:  #", OMT + ".TestShape",
           expect=("test_what_backward_left_and_where_the_entries_are_stored",)),
    Mutant(OM, "                word += \" grad_fn\" if value.grad_fn is not None else \"\"\n", "", OMT + ".TestShape",
           expect=("test_what_backward_left_and_where_the_entries_are_stored",)),
    Mutant(OM, "                    value = value.to_dense()\n", "                    pass\n", OMT + ".TestShape",
           expect=("test_what_backward_left_and_where_the_entries_are_stored",)),
    Mutant(OM, "                    word += f\" {value.layout}\"\n", "", OMT + ".TestShape",
           expect=("test_what_backward_left_and_where_the_entries_are_stored",)),
    Mutant(OM, "base.__name__ in (\"ndarray\", \"generic\", \"Tensor\")\n               for base in kind.__mro__):\n",
           "base.__name__ in (\"ndarray\", \"generic\", \"Tensor\")\n               for base in kind.__mro__) "
           "or (hasattr(kind, \"dtype\") and hasattr(kind, \"shape\")):\n", OMT + ".TestShape",
           expect=("test_a_class_with_a_dtype_and_a_shape_is_an_object_like_any_other",)),
    Mutant(OM, "        if kind.__module__ == \"unittest.mock\":  #", "        if False:  #", OMT + ".TestShape",
           expect=("test_it_leaves_the_value_as_it_was",)),
    Mutant(OM, "                items = list.__iter__(value) if isinstance(value, list) else tuple.__iter__(value)\n",
           "                items = value\n", OMT + ".TestShape", expect=("test_it_leaves_the_value_as_it_was",)),
    Mutant(OM, "                word += \" requires_grad\" if value.requires_grad else \"\"\n", "", OMT + ".TestShape",
           expect=("test_arrays_are_their_dtype_shape_and_bytes", "test_what_a_caller_can_tell_apart_stays_apart")),
    Mutant(OM, "                parts.append((\"args\", BaseException.args.__get__(value)))\n", "", OMT + ".TestShape",
           expect=("test_values_that_compare_equal_and_are_not_the_same_stay_apart",)),
    Mutant(OM, "                    mangled = key.startswith(\"__\") and not key.endswith(\"__\")\n",
           "                    mangled = False\n", OMT + ".TestShape",
           expect=("test_what_a_caller_can_tell_apart_stays_apart",)),
    # what the first fixes of 2026-12-24 left open (independent review)
    Mutant(RC, '            not (celik_coarse["oscillatory"] or celik_coarse["diverging"])  '
           "# else its order means nothing\n            and abs(", "            abs(", RCG,
           expect=("test_the_asymptotic_range_needs_a_coarse_triplet_that_converges",)),
    Mutant(RU, "    if dataclasses.is_dataclass(value) and not isinstance(value, type):\n", "    if False:\n",
           RUB, expect=("test_the_context_of_an_adapter_run_survives_as_data",)),
    Mutant(RU, "            return value.detach().cpu().clone()", "            return value.detach().cpu()",
           RUB,
           expect=("test_a_view_is_saved_without_the_rest_of_its_storage",)),
    Mutant(RU, """        with self._warmup_rates():
            if self.grad_scaler is not None:
                self.grad_scaler.step(self.optimizer)
            else:
                self.optimizer.step()
""", """        if self.grad_scaler is not None:
            self.grad_scaler.step(self.optimizer)
        else:
            with self._warmup_rates():
                self.optimizer.step()
""", RUW, expect=("test_the_grad_scaler_steps_at_the_warmup_rate",)),
    # a red baseline names the tests that failed (2026-12-24)
    Mutant("scripts/mutation_probe.py", "            failed = failed_tests(result.stderr)  # a rerun may be green: "
           "name them now\n", "            failed = []\n", PB,
           expect=("test_a_red_baseline_names_the_failed_tests",)),
    # DDP_RUNNER v1.10 (f), (g): a batch sampler that shuffles by itself; a scheduler that needs a metric
    Mutant(RU, '            getattr(loader, "batch_sampler", None),\n            getattr(getattr(',
           "            getattr(getattr(", ME,
           expect=("test_a_batch_sampler_with_set_epoch_orders_every_epoch_anew",)),
    Mutant(RU, '                (f"{name}.batch_sampler", getattr(loader, "batch_sampler", None)),  # last: older '
           'files name the others\n', "", ME,
           expect=("test_interrupted_equals_uninterrupted_with_a_batch_sampler_that_shuffles",)),
    Mutant(RU, "        if isinstance(self.scheduler, _lrs.ReduceLROnPlateau):", "        if False:",
           "test_runner_hex_v3.TestRunnerConstruction",
           expect=("test_a_scheduler_that_needs_a_metric_is_refused_before_the_first_step",)),
    # 2026-12-29: a deadlock in torch's gloo teardown, and a baseline run of this probe that it held for good
    Mutant("ddp_hex_v3.py", "    _CLOSED_BACKENDS.extend(group", "    list(group",
           "test_ddp_hex_v3.TestCloseProcessGroup",
           expect=("test_the_group_ends_although_the_worker_waits_for_the_gil",)),
    Mutant("ddp_hex_v3.py", "    _require_initialized()\n    group = dist.group.WORLD\n",
           "    group = dist.group.WORLD\n",
           "test_ddp_hex_v3.TestCloseProcessGroup", expect=("test_without_a_group_it_is_refused",)),
    Mutant("scripts/mutation_probe.py", '    if returncode is None:\n        return "stopped', '    if False:\n        '
           'return "stopped', PB, expect=("test_a_hanging_baseline_is_stopped_and_red",)),
    Mutant("scripts/mutation_probe.py", "timeout=_TIME_LIMITS.get(test, " "_DEFAULT_LIMIT)",
           "timeout=_TIME_LIMITS.get(test)", PB, expect=("test_a_hanging_baseline_is_stopped_and_red",)),
    # 2026-12-29: the no-flux layer on the triangle (HEX_NEUMANN_v1)
    Mutant(NM, "np.where(along, 0.5, 1.0)", "np.where(along, 1.0, 1.0)", NMO,
           expect=("test_equals_the_lumped_p1_finite_element_operator",
                   "test_closed_form_modes_are_the_complete_spectrum",
                   "test_second_order_for_a_variable_coefficient")),
    Mutant(NM, "np.array([6, 3, 1], dtype=np.int64)", "np.array([6, 3, 2], dtype=np.int64)", NMO,
           expect=("test_equals_the_lumped_p1_finite_element_operator",
                   "test_closed_form_modes_are_the_complete_spectrum")),
    Mutant(NM, "np.any(sides & _sides(ni, nj, n), axis=1)", "sides.any(axis=1) & _sides(ni, nj, n).any(axis=1)",
           NMO,
           expect=("test_equals_the_lumped_p1_finite_element_operator",)),
    Mutant(NM, "        or not all(\n", "        or False and not all(\n", NML,
           expect=("test_only_the_factory_lattice_is_accepted",)),
    Mutant(NM, "        or not float(h) == canonical.h\n", "", NML,
           expect=("test_only_the_factory_lattice_is_accepted",)),
    Mutant(NM, "(ii + jj <= n - 1))[0]", "(ii + jj <= n))[0]", NML,
           expect=("test_interior_nodes_are_the_dirichlet_unknowns",)),
    Mutant(NM, "    return (coupling * (u[np.maximum(neighbors, 0)] - u[:, None])).sum(axis=1)\n",
           "    return (coupling * u[np.maximum(neighbors, 0)]).sum(axis=1) - coupling.sum(axis=1) * u\n", NMH,
           expect=("test_a_constant_is_kept_bit_for_bit",)),
    Mutant(NM, "        c[lattice.neighbors[rows, slot], slot + 3] = values\n",
           "        c[lattice.neighbors[rows, slot], slot + 3] = values * (1.0 + 1e-15)\n", NMC,
           expect=("test_midpoints_symmetry_and_missing_edges",)),
    Mutant(NM, "+ 0.5 * lattice.h * SLOT_DIRECTIONS[slot]), dtype", "+ 0.0 * lattice.h * SLOT_DIRECTIONS[slot]), dtype",
           NMC, expect=("test_midpoints_symmetry_and_missing_edges",)),
    Mutant(NM, "        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):\n", "        if False:\n", NMC,
           expect=("test_invalid",)),
    Mutant(NM, "    if not np.all(np.isfinite(c)) or np.any(c[edge] <= 0.0):\n",
           "    if not np.all(np.isfinite(c)):\n", NMC, expect=("test_invalid",)),
    Mutant(NM, "    if np.any(c[~edge] != 0.0):\n", "    if False:\n", NMC, expect=("test_invalid",)),
    Mutant(NM, "        if not np.array_equal(c[rows, slot], c[lattice.neighbors[rows, slot], slot + 3]):\n",
           "        if False:\n", NMC, expect=("test_invalid",)),
    Mutant(NM, "    if dt > bound:\n", "    if False:\n", NMH, expect=("test_positivity_bound",)),
    Mutant(NM, "    half = 0.5 * dt\n", "    half = dt\n", NMH, expect=("test_a_mode_decays_with_the_scheme_factor",)),
    Mutant(NM, "        return phi * v - half * _net_flux(coupling, lattice.neighbors, v)\n",
           "        return v - half * _net_flux(coupling, lattice.neighbors, v)\n", NMH,
           expect=("test_a_mode_decays_with_the_scheme_factor",)),
    Mutant(NM, "    if not np.all(np.isfinite(u)):\n", "    if False:\n", NMH, expect=("test_invalid",)),
    Mutant(NM, "        return sum(func(xy @ (g @ k)) for g, _ in _GROUP)\n",
           "        return sum(sign * func(xy @ (g @ k)) for g, sign in _GROUP)\n", NMM,
           expect=("test_no_flux_on_every_side", "test_constant_and_swapped_indices")),
    Mutant(NM, '        if self.parity == "sin" and self.m == self.n:\n', "        if False:\n", NMM,
           expect=("test_invalid",)),
    # the bound of a boundary shift: the study scores means, a mean of bounds per sample is too high (2026-12-29)
    Mutant(NMB, "    share = (on_b[k] - on_a[k]) / (a[k] + b[k])\n", "    share = 0.0\n", NMS,
           expect=("test_against_all_choices",)),
    Mutant(NMB, "    order = np.argsort(only_a / only_b, kind=\"stable\")\n", "    order = np.arange(only_a.size)\n",
           NMS,
           expect=("test_against_all_choices",)),
    Mutant(NMB, "    q = b[k] / (a[k] + b[k])\n", "    q = 0.5\n", NMS, expect=("test_against_all_choices",)),
    Mutant(NMB, "    bound = d / (norm_a + norm_b)\n", "    bound = d / (2.0 * norm_b)\n", NMS,
           expect=("test_errors_of_one_answer_to_two_equations",)),
    # 2026-12-30 spec/PHASE1_RUN_v1.md: the program that runs Phase 1.
    # training adds float32 gradients in the order the threads arrive
    Mutant(PRN, "                with _repeatable_training():\n", "                with contextlib.nullcontext():\n",
           PRT + "TestRehearsal",
           expect=("test_gradients_repeat_in_training_and_the_setting_does_not_reach_the_latency",)),
    # a virus scanner that holds a file for a moment ends a training of days
    Mutant(CK, 'getattr(exc, "winerror", None) not in _SHARING_WINERRORS or attempt', "attempt",
           PRT + "TestSharingViolations", expect=("test_only_a_sharing_violation_is_tried_again_and_not_for_ever",)),
    Mutant(CK, "            retry_sharing_violation(lambda: os.replace(tmp_path, path))\n",
           "            os.replace(tmp_path, path)\n", PRT + "TestSharingViolations",
           expect=("test_a_checkpoint_a_step_and_the_ledger_survive_a_file_held_open",)),
    Mutant(PRN, "    retry_sharing_violation(lambda: os.replace(tmp, path))\n", "    os.replace(tmp, path)\n",
           PRT + "TestSharingViolations",
           expect=("test_a_checkpoint_a_step_and_the_ledger_survive_a_file_held_open",)),
    Mutant(PRN, 'with retry_sharing_violation(lambda: open(path, "a", encoding="utf-8")) as',
           'with open(path, "a", encoding="utf-8") as', PRT + "TestSharingViolations",
           expect=("test_a_checkpoint_a_step_and_the_ledger_survive_a_file_held_open",)),
    # a full disk is found after days
    Mutant(PRN, '    if environment.get("disk_free_bytes", _MIN_FREE_BYTES) < _MIN_FREE_BYTES:\n', "    if False:\n",
           PRT + "TestPreflight", expect=("test_the_good_state_passes_and_every_single_deviation_blocks",)),
    # the second bound: normal instead of t quantile, no sample part, the claims of the registered bound
    Mutant("phase1_protocol_hex_v3.py", "_T_975_DF4 = 2.7764451051977987", "_T_975_DF4 = 1.96",
           "test_phase1_protocol_hex_v3.TestSeedTUpper", expect=("test_it_is_the_t_interval_of_the_log_seed_means",)),
    Mutant("phase1_protocol_hex_v3.py", "/ logs.size + float(of_samples))", "/ logs.size)",
           "test_phase1_protocol_hex_v3.TestSeedTUpper",
           expect=("test_unequal_samples_widen_it_and_agreeing_seeds_leave_only_them",)),
    Mutant(PRN, "strict = pp._rules(t_upper, latency", "strict = pp._rules(upper, latency", PRT + "TestDecisionShaped",
           expect=("test_the_decision_is_made_and_verified_and_a_rehearsal_hides_it",)),
    # the check of a finished directory: each line of it, blind
    *(Mutant(PRV, original, changed, PRT + "TestVerifyAndStatus",
             expect=("test_a_finished_run_passes_and_every_edit_is_found",))
      for original, changed in (
          ('        if digest != body.get("result_sha256"):\n', "        if False:\n"),
          ('        if body.get("git_sha") not in revisions:\n', "        if False:\n"),
          ('    if "finished" in steps:\n', "    if False:\n"),
          ("    if tests and before and min(tests) < max(before):\n", "    if False:\n"),
          ("    if any(b < a - _CLOCK_TOLERANCE_S for a, b in zip(times, times[1:])):\n", "    if False:\n"),
          ('    if best != steps["selection"]["selected"]:\n', "    if False:\n"),
          ("        if not same:\n", "        if False:\n"),
          ("hexdigest() != digest:\n", "hexdigest() == digest and False:\n"))),
    Mutant(PRV, 'not pp.is_approved(frozen["preregistration"]["status"])',
           'not frozen["preregistration"]["status"].startswith("APPROVED ")', PRT + "TestVerifyAndStatus",
           expect=("test_a_registered_directory_needs_the_registered_plan_and_the_approval",)),
    *(Mutant(PRV, old, new, PRT + "TestVerifyAndStatus", expect=("test_a_finished_run_passes_and_every_edit_is_found",))
      for old, new in (
          ('or timed.get("sample_ids") != test["sample_ids"][:count]):\n', "or False):\n"),
          ('len(timed["times_s"]) != count\n', "False\n"))),
    Mutant(PRV, "    if registered and frozen[\"data\"] != pr.T1Data.kind:\n", "    if False:\n",
           PRT + "TestDecisionShaped", expect=("test_the_registered_branch_runs_as_a_whole_and_is_verified",)),
    Mutant(PRV, "        if json.loads(json.dumps(again)) != ",
           "        if False and json.loads(json.dumps(again)) != ",
           PRT + "TestDecisionShaped", expect=("test_the_registered_branch_runs_as_a_whole_and_is_verified",)),
    # a registered run measures latencies on battery
    Mutant(PRN, '    if environment.get("power") == "battery":\n', "    if False:\n", PRT + "TestPreflight",
           expect=("test_the_good_state_passes_and_every_single_deviation_blocks",)),
    # a rehearsal hides that a decision cannot be stored
    Mutant(PRN, "        stored = _json_bytes(body)\n", '        stored = b""\n', PRT + "TestRehearsal",
           expect=("test_a_value_that_cannot_be_stored_shows_up_in_the_rehearsal",)),
    # the drift of the machine is not reported
    Mutant(PRN, 'return {"times_s": times, "ratio_per_sample": ratios, "after_over_before": float(np.median(ratios))}',
           'return {"times_s": times, "ratio_per_sample": ratios, "after_over_before": 1.0}', PRT + "TestRehearsal",
           expect=("test_the_latency_after_the_baseline_is_compared_with_the_one_before",)),
    # a slowdown is reported as a speedup
    Mutant(PRN, "np.median(b) / np.median(a)", "np.median(a) / np.median(b)", PRT + "TestRehearsal",
           expect=("test_the_latency_after_the_baseline_is_compared_with_the_one_before",)),
    # other code continues a run without a reason
    Mutant(PRN, " and self.deviation and self.deviation.strip():\n", ":\n", PRT + "TestTampering",
           expect=("test_other_code_continues_a_run_only_with_a_recorded_reason",)),
    # a stated reason also buys another plan
    Mutant(PRN, '        elif differing:\n', "        elif differing and not self.deviation:\n", PRT + "TestTampering",
           expect=("test_other_code_continues_a_run_only_with_a_recorded_reason",)),
    # the manifest names the code of the first start after a deviation
    Mutant(PRN, '            "git_sha": self.git_sha, "worktree_dirty"',
           '            "git_sha": self.record["git_sha"], "worktree_dirty"', PRT + "TestTampering",
           expect=("test_other_code_continues_a_run_only_with_a_recorded_reason",)),
    # the resolution axis loses its pairing by sample id
    Mutant("phase1_protocol_hex_v3.py", "new_cols = ref_cols if paired else rng", "new_cols = rng",
           "test_phase1_protocol_hex_v3.TestOodLoss",
           expect=("test_a_constant_shift_has_no_uncertainty_when_paired",)),
    # reordered ids are taken as independent samples
    Mutant("phase1_protocol_hex_v3.py", "    if not paired and set(ref_ids) & set(new_ids):\n", "    if False:\n",
           "test_phase1_protocol_hex_v3.TestOodLoss",
           expect=("test_half_paired_ids_and_other_seeds_are_refused",)),
    # a gain on a shifted set is reported as a loss
    Mutant("phase1_protocol_hex_v3.py", '"loss": new_iqm - ref_iqm,', '"loss": abs(new_iqm - ref_iqm),',
           "test_phase1_protocol_hex_v3.TestOodLoss",
           expect=("test_the_points_are_the_ones_of_the_decision_statistic_and_a_gain_keeps_its_sign",)),
    Mutant(PRN, "    if not pp.is_approved(status):\n", "    if False:\n", PRT + "TestPreflight",
           expect=("test_the_draft_blocks_today_and_nothing_is_written",)),
    # T1 data without an approval: past the preflight, or with a mode that is "rehearsal" there and nowhere else
    Mutant(PRN, "        problems = _approval_problems()\n        if problems:\n",
           "        problems = _approval_problems()\n        if False:\n", PRT + "TestT1Data",
           expect=("test_no_way_to_the_t1_data_leads_around_the_approval",)),
    Mutant(PRN, "        if type(self.mode) is not str or self.mode not in", "        if self.mode not in",
           PRT + "TestRegisteredPlan", expect=("test_a_mode_that_answers_every_comparison_is_refused",)),
    # an approval that is none: no date of the calendar, a remark, another place, a second status
    *(Mutant(P1, old, new, "test_phase1_protocol_hex_v3.TestPreregisteredDecision",
             expect=("test_an_unreadable_status_is_not_an_approval",))
      for old, new in (
          ("bool(datetime.date.fromisoformat(match.group(1)))", "True"),
          ("_APPROVED.fullmatch(status)", "_APPROVED.match(status)"),
          ('if (not title.startswith("# ") or above or below or', "if (above or below or"),
          ('if (not title.startswith("# ") or above or below or', 'if (not title.startswith("# ") or below or'),
          ('if (not title.startswith("# ") or above or below or', 'if (not title.startswith("# ") or above or'),
          ("or text.count(_STATUS_MARK.strip()) != 1 or not", "or not"),
          ('    lines = text.split("\\n")\n', "    lines = text.splitlines()\n"))),
    Mutant(PRN, '    if revision["worktree_dirty"]:\n', "    if False:\n", PRT + "TestPreflight",
           expect=("test_the_good_state_passes_and_every_single_deviation_blocks",)),
    Mutant(PRN, "                if flips != 0:\n", "                if flips > 1:\n", PRT + "TestPreflight",
           expect=("test_one_flip_on_one_lattice_blocks_and_every_pair_is_surveyed",)),
    Mutant(PRN, "        if value != str(plan.threads):\n", "        if value and value != str(plan.threads):\n",
           PRT + "TestPreflight", expect=("test_the_good_state_passes_and_every_single_deviation_blocks",)),
    Mutant(PRN, "        if not bool(torch.isfinite(loss)):\n", "        if False:\n", PRT + "TestFailures",
           expect=("test_a_non_finite_loss_fails_the_configuration_and_it_cannot_be_selected",)),
    Mutant(PRN, '        finished = [r for r in runs if r["status"] == "finished"]\n',
           "        finished = list(runs)\n", PRT + "TestRehearsal",
           expect=("test_selection_takes_the_lowest_validation_error_and_the_grid_order_breaks_ties",)),
    Mutant(PRN, "        if len(alive) < len(plan.final_seeds):\n", "        if not alive:\n", PRT + "TestFailures",
           expect=("test_a_failed_final_seed_gives_no_decision_but_every_number_there_is",)),
    Mutant(PRN, "        if bad:\n", "        if bad < 0:\n", PRT + "TestFailures",
           expect=("test_a_non_finite_prediction_is_reported_and_gives_no_decision",)),
    Mutant(PRN, '        if self.events(f"{phase}_budget_exhausted"):\n', "        if False:\n", PRT + "TestBudget",
           expect=("test_training_stops_inside_a_run_and_a_later_start_does_not_extend_it",)),
    Mutant(PRN, "        self.check()\n        loss = ", "        loss = ", PRT + "TestBudget",
           expect=("test_training_stops_inside_a_run_and_a_later_start_does_not_extend_it",)),
    Mutant(PRN, 'self._phase_start[phase] = float(rows[0]["time"])\n', "self._phase_start[phase] = self.clock()\n",
           PRT + "TestBudget", expect=("test_downtime_counts",)),
    Mutant(PRN, "resume_from=str(resume) if resume.exists() else None, resume_trusted=resume.exists())\n",
           "resume_from=None)\n", PRT + "TestInterruption",
           expect=("test_a_crash_after_an_epoch_continues_instead_of_starting_over",)),
    Mutant(PRN, '        if body.get("result_sha256") != ', '        if False and body.get("result_sha256") != ',
           PRT + "TestTampering", expect=("test_an_edited_step_a_foreign_plan_and_foreign_files_are_refused",)),
    Mutant(PRN, '        if _state_sha256(state) != result["weights_sha256"]:\n', "        if False:\n",
           PRT + "TestTampering",
           expect=("test_other_test_data_than_the_frozen_ones_and_other_weights_are_refused",)),
    Mutant(PRN, "            if self.data.digest(data) != ", "            if False and self.data.digest(data) != ",
           PRT + "TestTampering",
           expect=("test_other_test_data_than_the_frozen_ones_and_other_weights_are_refused",)),
    Mutant(PRN, "        elif differing:\n", "        elif False:\n", PRT + "TestTampering",
           expect=("test_an_edited_step_a_foreign_plan_and_foreign_files_are_refused",)),
    Mutant(PRN, "    if path.exists():\n        raise Phase1RunError", "    if False:\n        raise Phase1RunError",
           PRT + "TestTampering", expect=("test_a_step_is_never_replaced",)),
    Mutant(PRN, ' = {row["step"]: row["time"] for row in self.events("step_started")}\n',
           ' = {row["step"]: row["time"] for row in reversed(self.events("step_started"))}\n', PRT + "TestInterruption",
           expect=("test_the_time_between_a_crash_and_the_next_start_is_no_step_time",)),
    Mutant(P1, 'if is_approved(self.provenance["preregistration_status"]) else "draft"', 'if True else "draft"',
           "test_phase1_protocol_hex_v3.TestPreregisteredDecision",
           expect=("test_the_summary_is_computed_from_the_raw_table",)),
)


_RAN = re.compile(r"^Ran (\d+) tests?", re.MULTILINE)


_TIME_LIMITS: dict[str, float] = {}  # seconds per target class, set by check_baseline
_DEFAULT_LIMIT = 600.0  # and the limit of a baseline run; the slowest class takes about a minute


def _run_tests(test: str, command: list[str] | None = None,
               cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess:
    """One run of a target class; returncode None = stopped at its time limit."""
    command = command or [sys.executable, "-m", "unittest", test]
    with subprocess.Popen(
        command,
        cwd=cwd or TOOLKIT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},  # a mutated module is never cached
        start_new_session=True,  # its own process group, so that its children can be stopped too
    ) as process:
        try:
            out, err = process.communicate(timeout=_TIME_LIMITS.get(test, _DEFAULT_LIMIT))
            return subprocess.CompletedProcess(command, process.returncode, out, err)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(command, None, "", "")
        finally:
            if process.returncode is None:  # time limit, Ctrl+C or SIGTERM: stop the whole group
                if hasattr(os, "killpg"):
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()


def occurrences(text: str, site: str) -> int:
    """How often ``site`` starts in ``text``, overlaps included (``str.count`` skips them)."""
    return len(re.findall(f"(?={re.escape(site)})", text))


def _drop_bytecode(path: pathlib.Path) -> None:
    """Delete every cached .pyc of ``path`` (any interpreter tag or optimisation level)."""
    for cached in (path.parent / "__pycache__").glob(f"{path.stem}.*.pyc"):
        cached.unlink(missing_ok=True)


def _tests_ran(output: str) -> int:
    match = _RAN.search(output)
    return int(match.group(1)) if match else 0


_SELF_ATTR = re.compile(r"\bself\.([A-Za-z_][A-Za-z0-9_]*)")
# Names every module has without defining them (module attributes set by the import system).
_MODULE_NAMES = frozenset({"__name__", "__doc__", "__package__", "__loader__", "__spec__", "__file__",
                           "__cached__", "__builtins__", "__annotations__", "__dict__"})


@functools.lru_cache(maxsize=64)
def _unresolved_globals(text: str, filename: str) -> frozenset[str]:
    """Global names ``text`` reads that it never binds at module level and that are no builtins.

    Uses the compiler's own scope analysis (``symtable``), as pyflakes' and ruff's
    undefined-name rule (F821) do: a name read in a function, class or the module
    body that resolves to the global scope must be bound there (assignment,
    import, def, class) or be a builtin.
    """
    table = symtable.symtable(text, filename, "exec")
    known = {sym.get_name() for sym in table.get_symbols()
             if sym.is_assigned() or sym.is_imported() or sym.is_namespace()}
    known |= set(dir(builtins)) | _MODULE_NAMES
    unresolved = {sym.get_name() for sym in table.get_symbols() if sym.is_referenced()} - known
    stack = list(table.get_children())
    while stack:
        scope = stack.pop()
        stack.extend(scope.get_children())
        unresolved |= {sym.get_name() for sym in scope.get_symbols()
                       if sym.is_global() and sym.is_referenced() and sym.get_name() not in known}
    return frozenset(unresolved)


def static_invalid(module_text: str, mutant: Mutant) -> str | None:
    """Why ``mutant`` is broken on ``module_text`` without running a test, else None.

    Checked: the mutated module still parses (Python modules only); every
    ``self.<name>`` the replacement uses already occurs in the module as
    ``self.<name>`` or as ``def <name>`` (so it names something real, not a
    helper that has since been removed); and the replacement makes no global
    name unresolved that was resolved before (a removed module-level helper
    called without ``self.``, 2026-11-24). Only names the mutation newly
    leaves unresolved count, so nothing already in the module can trigger it.
    """
    mutated = module_text.replace(mutant.original, mutant.mutated)
    if mutant.module.endswith(".py"):
        try:
            compile(mutated, mutant.module, "exec")
        except SyntaxError as exc:
            return f"mutated module does not parse: {exc.msg} (line {exc.lineno})"
        new = sorted(_unresolved_globals(mutated, mutant.module) - _unresolved_globals(module_text, mutant.module))
        if new:
            return f"replacement uses {', '.join(new)}, which {mutant.module} never binds and which is no builtin"
    known = set(_SELF_ATTR.findall(module_text)) | set(re.findall(r"\bdef ([A-Za-z_][A-Za-z0-9_]*)", module_text))
    unknown = sorted(set(_SELF_ATTR.findall(mutant.mutated)) - known)
    if unknown:
        return f"replacement uses self.{', self.'.join(unknown)}, which {mutant.module} never defines"
    return None



# unittest's "FAIL: test_name (module.Class.test_name) [sub] (k=v)" / "ERROR: ..."
_FAILED = re.compile(r"^(?:FAIL|ERROR): (\w+) \(", re.MULTILINE)
# The placeholder unittest runs (and counts as "Ran 1 test") when it cannot load what it was given.
_LOAD_FAILED = re.compile(r"^ERROR: \S+ \(unittest\.loader\._FailedTest", re.MULTILINE)


def failed_tests(output: str) -> list[str]:
    """The test methods that failed or errored in a unittest run, sorted, once each."""
    return sorted(set(_FAILED.findall(output)))


def error_only(output: str) -> bool:
    """True if tests raised, but none failed by assertion."""
    kinds = set(re.findall(r"^(FAIL|ERROR): \w+ \(", output, re.MULTILINE))
    return kinds == {"ERROR"}


def error_types(output: str) -> list[str]:
    """The exceptions that ended the errored tests of a unittest run, sorted, once each."""
    types = set()
    for block in re.split(r"^={70}$", output, flags=re.MULTILINE)[1:]:
        if block.startswith("\nERROR: "):
            trace = block[block.rfind("\nTraceback (most recent call last):\n") + 1:]  # the last of a chain
            types.update(re.findall(r"^[^\s:]+", "\n".join(trace.splitlines()[1:]), re.MULTILINE)[:1])
    return sorted(types)


def judge(returncode: int | None, output: str, expect: tuple[str, ...] = ()) -> tuple[str, list[str]]:
    """Verdict and ``killed_by`` of one mutant run (see the module docstring)."""
    if returncode is None:
        return "TIMEOUT", []
    if returncode == 0:
        return "SURVIVED", []
    killed_by = failed_tests(output)
    if not (_tests_ran(output) > 0 and "FAILED (" in output) or _LOAD_FAILED.search(output):
        return "INVALID", killed_by
    if any(name not in killed_by for name in expect):
        return "KILLED_ELSEWHERE", killed_by
    return "KILLED", killed_by


def run_mutant(mutant: Mutant) -> str:
    """Apply one mutant, run its test class, restore.

    Returns "KILLED", "SURVIVED", "KILLED_ELSEWHERE" (red, but an expected
    test stayed green), "TIMEOUT" or "INVALID" (the run failed without executing
    tests, e.g. a crash before discovery).
    """
    return run_mutant_detail(mutant)[0]


def run_mutant_detail(mutant: Mutant) -> tuple[str, list[str]]:
    """``run_mutant`` plus the failing test methods (``killed_by``)."""
    return run_mutant_output(mutant)[:2]


def run_mutant_output(mutant: Mutant) -> tuple[str, list[str], str]:
    """``run_mutant_detail`` plus the output of the test run."""
    path = (REPO if "/" in mutant.module else TOOLKIT) / mutant.module
    original_bytes = path.read_bytes()
    original = path.read_text(encoding="utf-8")
    if occurrences(original, mutant.original) != 1:
        raise LookupError(f"{mutant.module}: mutation site not found exactly once: {mutant.original!r}")
    reason = static_invalid(original, mutant)
    if reason is not None:
        print(f"    INVALID before running: {reason}")
        return "INVALID", [], ""
    _drop_bytecode(path)  # same size and mtime second as an earlier mutant would reuse its bytecode
    try:
        try:
            path.write_text(original.replace(mutant.original, mutant.mutated), encoding="utf-8")
            result = _run_tests(mutant.test)
        finally:
            _SIGNAL["defer"] = True  # a signal that arrives earlier than this still meets the ``finally`` below
    finally:
        path.write_bytes(original_bytes)
        _drop_bytecode(path)
        _SIGNAL["defer"] = False
        if _SIGNAL["pending"]:
            _stop(_SIGNAL["pending"], None)
    output = result.stderr + result.stdout
    return *judge(result.returncode, output, mutant.expect), output


# The baseline run of one target class: the TestProgram of ``python -m unittest``,
# then one JSON line with what a mutant run's summary does not say -- which tests
# were skipped as a whole, and why (a skip inside one subtest leaves the test able
# to fail and is not listed), and which are expected failures.
_BASELINE_RUN = (
    "import json, sys, unittest\n"
    "result = unittest.main(module=None, argv=['python -m unittest', sys.argv[1]], exit=False).result\n"
    "skipped = sorted([getattr(t, '_testMethodName', str(t)), str(why)]\n"
    "                 for t, why in result.skipped if not hasattr(t, 'test_case'))\n"
    "xfail = sorted({getattr(getattr(t, 'test_case', t), '_testMethodName', str(t))\n"
    "                for t, _ in result.expectedFailures})\n"
    "print('\\n' + json.dumps({'ran': result.testsRun, 'ok': result.wasSuccessful(), 'skipped': skipped,\n"
    "                         'xfail': xfail}))\n"
)


def _run_baseline(test: str, cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess:
    return _run_tests(test, [sys.executable, "-c", _BASELINE_RUN, test], cwd)


def baseline_red(returncode: int | None, stdout: str, expect: frozenset[str] = frozenset()) -> str | None:
    """Why one target class's unmutated run proves nothing, else None.

    Red when the run ended without its report (a crash), a test failed or
    errored, no test ran, no test really passed (all skipped or expected
    failures), or a test a mutant names in ``expect`` was skipped or is an
    expected failure: such a test cannot fail here, so its mutant would end
    SURVIVED for want of a running test, not for want of a guard.
    """
    if returncode is None:
        return "stopped at its time limit: a test hangs"
    lines = stdout.strip().splitlines()
    try:
        report = json.loads(lines[-1])
    except (IndexError, ValueError):
        return "no report: the run ended before its result"
    if returncode != 0 or not report["ok"]:
        return "a test failed or errored"
    if report["ran"] == 0:
        return "no test ran"
    missing = [f"{name} ({why})" for name, why in report["skipped"] if name in expect]
    if missing:
        return f"expected tests skipped, their mutants could not be killed here: {'; '.join(missing)}"
    if len(report["skipped"]) >= report["ran"]:
        reasons = "; ".join(sorted({why for _, why in report["skipped"]}))
        return f"all {report['ran']} tests skipped ({reasons})"
    marked = sorted(expect.intersection(report["xfail"]))
    if marked:
        return f"expected tests are marked expectedFailure, they cannot fail: {', '.join(marked)}"
    if len(report["skipped"]) + len(report["xfail"]) >= report["ran"]:
        return f"none of {report['ran']} tests really passed (skipped or expected failures)"
    return None


def check_baseline() -> list[str]:
    """Every target class must pass unmutated, with every expected test run; return the red ones.

    Also sets each class's time limit: ten times its baseline plus a minute.
    """
    expected: dict[str, set[str]] = {}
    for mutant in MUTANTS:
        expected.setdefault(mutant.test, set()).update(mutant.expect)
    red = []
    for test in sorted(expected):
        started = time.monotonic()
        result = _run_baseline(test)
        _TIME_LIMITS[test] = 60.0 + 10.0 * (time.monotonic() - started)
        reason = baseline_red(result.returncode, result.stdout, frozenset(expected[test]))
        if reason is not None:
            failed = failed_tests(result.stderr)  # a rerun may be green: name them now
            red.append(f"{test}: {reason}" + (f": {', '.join(failed)}" if failed else ""))
    return red


# "defer": a file is being restored, so a signal waits as "pending" until it is whole again.
_SIGNAL = {"defer": False, "pending": 0}


def _stop(signum: int, frame: object) -> None:
    if _SIGNAL["defer"]:
        _SIGNAL["pending"] = signum
        return
    _SIGNAL["defer"], _SIGNAL["pending"] = True, 0  # a second signal does not disturb the way out
    raise SystemExit(128 + signum)  # unwinds through the ``finally`` that restores the file


def main() -> int:
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    red = check_baseline()
    if red:
        for test in red:
            print(f"[BASELINE RED] {test}")
        print("[MUTATION-PROBE] baseline red - no mutant result is valid | FAIL")
        return 3
    killed = by_error = 0
    for index, mutant in enumerate(MUTANTS, 1):
        try:
            status, killed_by, output = run_mutant_output(mutant)
        except LookupError as exc:
            print(f"M{index:02d} STALE     {exc}")
            return 2
        killed += status == "KILLED"
        line = f"M{index:02d} {status:<8}  {mutant.module} -> {mutant.test.rsplit('.', 1)[-1]}"
        if mutant.expect or status == "KILLED_ELSEWHERE":
            line += f" | expect {','.join(mutant.expect)} | killed_by {','.join(killed_by) or '-'}"
        if status == "KILLED" and error_only(output):
            by_error += 1
            line += f" | ERROR only ({', '.join(error_types(output))})"
        print(line, flush=True)  # a run of the whole catalogue takes long: show where it is
    ok = killed == len(MUTANTS)
    print(f"[MUTATION-PROBE] baseline green | {killed}/{len(MUTANTS)} killed | {by_error} by ERROR only | "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
