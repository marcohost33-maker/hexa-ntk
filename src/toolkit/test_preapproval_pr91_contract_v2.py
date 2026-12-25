"""PR #91 pinned candidate contract and adversarial red/green probes.

All tests use explicitly fabricated metadata or transcribed fixture values; they
never assert an official GitHub measurement verification. No PyTorch dependency.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import pathlib
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import preapproval_budget_hex_v3 as audit
from test_preapproval_budget_hex_v3 import evidence


def candidate_like() -> dict:
    x = evidence()
    x["source"]["github_sha"] = None
    x["source"]["git_sha"] = audit.PR91_MEASUREMENT_TREE
    x["environment"] = {
        "python": "3.12.10",
        "torch": "2.6.0+cpu",
        "numpy": "2.5.3",
        "neuraloperator": "2.0.0",
        "dtype": "float32",
        "amp": False,
        "cuda_available": False,
        "torch_num_threads": 4,
    }
    x["hardware"] = {
        "cpu_name": "Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz",
        "physical_cores": 4,
        "logical_processors": 8,
        "ram_bytes": 8260374528,
        "os": "Microsoft Windows 11 Home 10.0.26200 build 26200",
    }
    x["data"].update(
        {
            "geometry": "triangle_hex_lattice(32), 465 nodes",
            "batch_size": 20,
            "n_train": 1800,
            "n_val": 200,
            "steps_per_epoch": 90,
            "data_seed": 20261029,
            "shuffle_seed": 0,
            "model_seed": 0,
        }
    )
    x["protocol"].update(
        {
            "warmup_steps": 10,
            "warmup_val_passes": 1,
            "clock": "time.perf_counter",
            "optimizer": "Adam",
            "schedule": "CosineAnnealingLR",
            "loss": "relative L2 (mean over batch)",
        }
    )
    x["command"] = [
        "python.exe",
        "scripts/oracles/gino_epoch_cost_synthetic.py",
        "--threads",
        "4",
        "--output",
        "results/2026-10-29_gino_epoch_cost_synthetic.json",
    ]
    digests = {}
    for cfg in x["configs"]:
        cfg.update(
            {
                "n_layers": 4,
                "n_parameters": 1024,
                "warmup_steps_seconds": 2.1,
                "warmup_val_pass_seconds": 1.2,
                "losses_finite": True,
                "last_batch_loss_per_epoch": [1.0, 0.9, 0.8],
            }
        )
        pair = (cfg["hidden_channels"], cfg["latent_resolution"])
        if pair not in digests:
            digests[pair] = f"{len(digests) + 1:064x}"
        cfg["config_digest"] = digests[pair]
    medians = [statistics.median(c["epoch_seconds"]) for c in x["configs"]]
    x["summary"] = {
        "epoch_seconds_median_min": min(medians),
        "epoch_seconds_median_max": max(medians),
        "epoch_seconds_median_sum": sum(medians),
    }
    return x


def survey_like() -> dict:
    rows = []
    ratios = {
        (16, 1.5): 3.53,
        (24, 1.5): 1.14,
        (16, 2.25): 2.10,
        (24, 2.25): 0.82,
        (16, 2.5): 1.11,
        (24, 2.5): 1.32,
        (16, 2.75): 2.20,
        (24, 2.75): 0.80,
        (48, 2.75): 0.32,
    }
    for (latent, factor), ratio in ratios.items():
        rows.append(
            {
                "latent_resolution": latent,
                "radius_factor": factor,
                "margin_over_float32_error": ratio,
                "float32_error_near_radius": 0.0001,
                "min_relative_margin": ratio * 0.0001,
            }
        )
    return {
        "source": {"bound": True, "git_sha": audit.PR91_SURVEY_TREE, "worktree_dirty": False},
        "environment": {"neuraloperator": "2.0.0", "numpy": "2.5.3", "python": "3.12.10", "torch": "2.6.0+cpu"},
        "survey": {
            "passed": True,
            "positive_control": {"flip_detector_saw_a_flip": True, "default_flips_total": 16},
            "flip_free_candidates": rows,
        },
    }


class TestPR91Contract(unittest.TestCase):
    def assert_invalid(
        self, modify, pattern="PR91|invalid|mismatch|incomplete|finite|digest changed|integer in|duplicate"
    ):
        x = candidate_like()
        modify(x)
        with self.assertRaisesRegex(audit.EvidenceError, pattern):
            audit.verify_pr91_contract(x)

    def test_contract_proposal_fixture_passes_but_is_not_source(self):
        r = audit.verify_pr91_contract(candidate_like())
        self.assertEqual(r["configuration_count"], 8)
        self.assertFalse(r["research_data"])
        self.assertFalse(r["checkpoint_io_budgeted"])
        self.assertNotEqual(r["measurement_scheduler_t_max"], r["planned_scheduler_t_max"])

    def test_original_sha256_constant_and_blob_pin_are_full_length(self):
        self.assertEqual(len(audit.PR91_EVIDENCE_SHA256), 64)
        self.assertEqual(len(audit.PR91_EVIDENCE_BLOB), 40)
        self.assertEqual(len(audit.PR91_HEAD), 40)

    def test_non_original_fixture_denied_by_both_pins(self):
        b = json.dumps(candidate_like(), sort_keys=True).encode()
        with self.assertRaisesRegex(audit.EvidenceError, "pinned commit"):
            audit.verify_pr91_bytes(b)

    def test_single_byte_flip_is_rejected(self):
        source = b'{"x":123}'
        for mutation in (source, source[:-1] + b' ', source + b' '):
            with self.subTest(mutation=mutation), self.assertRaises(audit.EvidenceError):
                audit.verify_pr91_bytes(mutation)

    def test_oversized_evidence_bytes_rejected(self):
        with self.assertRaisesRegex(audit.EvidenceError, "byte stream"):
            audit.verify_pr91_bytes(b' ' * (audit.MAX_SOURCE_BYTES + 1))

    def test_source_revision_forgery(self):
        self.assert_invalid(lambda x: x["source"].__setitem__("git_sha", "a" * 40))

    def test_unregistered_github_sha(self):
        self.assert_invalid(lambda x: x["source"].__setitem__("github_sha", "b" * 40))

    def test_wrong_config_width(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("hidden_channels", 48))

    def test_wrong_learning_rate(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("learning_rate", 0.01))

    def test_grid_missing_configuration(self):
        self.assert_invalid(lambda x: x["configs"].pop(), "eight")

    def test_grid_duplicate_configuration(self):
        self.assert_invalid(lambda x: x["configs"].__setitem__(1, copy.deepcopy(x["configs"][0])))

    def test_layer_mismatch(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("n_layers", 1))

    def test_radius_mismatch(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("radius_factor", 2.5))

    def test_n_modes_mismatch(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("n_modes", 7))

    def test_config_digest_malformed(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("config_digest", "x" * 64))

    def test_model_digest_differs_by_lr(self):
        self.assert_invalid(lambda x: x["configs"][1].__setitem__("config_digest", "0" * 64))

    def test_zero_parameter_count(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("n_parameters", 0))

    def test_wrong_cpu_is_rejected(self):
        self.assert_invalid(lambda x: x["hardware"].__setitem__("cpu_name", "different"))

    def test_wrong_memory_is_rejected(self):
        self.assert_invalid(lambda x: x["hardware"].__setitem__("ram_bytes", 100))

    def test_torch_version_is_pinned(self):
        self.assert_invalid(lambda x: x["environment"].__setitem__("torch", "2.7.0"))

    def test_cuda_is_not_silently_enabled(self):
        self.assert_invalid(lambda x: x["environment"].__setitem__("cuda_available", True))

    def test_amp_is_not_silently_enabled(self):
        self.assert_invalid(lambda x: x["environment"].__setitem__("amp", True))

    def test_wrong_training_samples(self):
        self.assert_invalid(lambda x: x["data"].__setitem__("n_train", 1000))

    def test_wrong_batch_size(self):
        self.assert_invalid(lambda x: x["data"].__setitem__("batch_size", 40))

    def test_wrong_geometry(self):
        self.assert_invalid(lambda x: x["data"].__setitem__("geometry", "torus"))

    def test_wrong_optimizer(self):
        self.assert_invalid(lambda x: x["protocol"].__setitem__("optimizer", "SGD"))

    def test_missing_scheduler(self):
        self.assert_invalid(lambda x: x["protocol"].__setitem__("schedule", "none"))

    def test_wrong_clock(self):
        self.assert_invalid(lambda x: x["protocol"].__setitem__("clock", "time.time"))

    def test_extra_sampled_epoch(self):
        self.assert_invalid(lambda x: x["protocol"].__setitem__("measured_epochs", 4))

    def test_missing_loss_series(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("last_batch_loss_per_epoch", []))

    def test_nonfinite_loss_rejected(self):
        self.assert_invalid(lambda x: x["configs"][0]["last_batch_loss_per_epoch"].__setitem__(1, math.inf))

    def test_false_losses_finite_rejected(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("losses_finite", False))

    def test_summary_mismatch_rejected(self):
        self.assert_invalid(lambda x: x["summary"].__setitem__("epoch_seconds_median_sum", 0))

    def test_summary_max_mismatch_rejected(self):
        self.assert_invalid(lambda x: x["summary"].__setitem__("epoch_seconds_median_max", 0))

    def test_forged_median_pass_flag_still_rejected(self):
        self.assert_invalid(lambda x: x["configs"][0].__setitem__("epoch_seconds_median", 999), "median")

    def test_recursion_bomb_fails_with_evidence_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "bomb.json"
            p.write_bytes(b'[' * 2200 + b'0' + b']' * 2200)
            with self.assertRaises(audit.EvidenceError):
                audit.read_evidence(p)

    def test_cli_fixture_is_explicit_not_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "fake.json"
            p.write_text(json.dumps(candidate_like(), allow_nan=False), encoding="utf-8")
            cmd = [sys.executable, str(pathlib.Path(audit.__file__)), str(p)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=20)
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(json.loads(proc.stdout)["release_verdict"], "HOLD_INVALID_EVIDENCE")
            proc2 = subprocess.run(cmd + ["--fixture-only"], capture_output=True, text=True, check=False, timeout=20)
            self.assertEqual(proc2.returncode, 0)
            self.assertEqual(json.loads(proc2.stdout)["release_verdict"], "HOLD_UNPINNED_TEST_FIXTURE")

    def test_extreme_budget_is_controlled_rejection(self):
        with self.assertRaisesRegex(audit.EvidenceError, "overflow"):
            audit.audit_cost(candidate_like(), budget_hours=1e308)

    def test_valid_json_decoded_from_one_byte_snapshot(self):
        raw = json.dumps(candidate_like(), allow_nan=False).encode("utf-8")
        self.assertEqual(audit._decode_evidence(raw), candidate_like())

    def test_radius_survey_contract_fixture(self):
        r = audit.verify_radius_survey(survey_like())
        self.assertEqual(r["selected_radius_factor"], 1.5)
        self.assertFalse(r["cross_hardware_claim"])

    def test_radius_survey_must_have_positive_control(self):
        d = survey_like()
        d["survey"]["positive_control"]["flip_detector_saw_a_flip"] = False
        with self.assertRaises(audit.EvidenceError):
            audit.verify_radius_survey(d)

    def test_radius_survey_rejects_margin_forgery(self):
        d = survey_like()
        d["survey"]["flip_free_candidates"][0]["margin_over_float32_error"] = 6
        with self.assertRaisesRegex(audit.EvidenceError, "ratio mismatch"):
            audit.verify_radius_survey(d)

    def test_radius_survey_rejects_unstable_pair(self):
        d = survey_like()
        d["survey"]["flip_free_candidates"][1]["margin_over_float32_error"] = 0.8
        d["survey"]["flip_free_candidates"][1]["min_relative_margin"] = 0.00008
        with self.assertRaisesRegex(audit.EvidenceError, "too close"):
            audit.verify_radius_survey(d)

    def test_radius_survey_rejects_missing_pair(self):
        d = survey_like()
        d["survey"]["flip_free_candidates"][1]["latent_resolution"] = 22
        with self.assertRaisesRegex(audit.EvidenceError, "absent"):
            audit.verify_radius_survey(d)

    def test_radius_survey_rejects_changed_best_radius(self):
        d = survey_like()
        for c in d["survey"]["flip_free_candidates"]:
            if c["radius_factor"] == 2.5:
                c["margin_over_float32_error"] = 5.0
                c["min_relative_margin"] = 0.0005
        with self.assertRaisesRegex(audit.EvidenceError, "highest minimum"):
            audit.verify_radius_survey(d)

    def test_strict_preflight_end_to_end_with_rebound_test_pins_only(self):
        """Exercise full strict logic using fixture-owned local hashes (NOT GitHub evidence)."""
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            cost = root / "fake_cost.json"
            survey = root / "fake_survey.json"
            cost.write_text(json.dumps(candidate_like(), sort_keys=True), encoding="utf8")
            survey.write_text(json.dumps(survey_like(), sort_keys=True), encoding="utf8")

            def git_blob(raw):
                return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest()

            x = cost.read_bytes()
            y = survey.read_bytes()
            with (
                mock.patch.object(audit, "PR91_EVIDENCE_SHA256", hashlib.sha256(x).hexdigest()),
                mock.patch.object(audit, "PR91_EVIDENCE_BLOB", git_blob(x)),
                mock.patch.object(audit, "PR91_SURVEY_SHA256", hashlib.sha256(y).hexdigest()),
                mock.patch.object(audit, "PR91_SURVEY_BLOB", git_blob(y)),
            ):
                r = audit.preflight_pr91(cost, survey)
                self.assertEqual(r["release_verdict"], "HOLD_OWNER_APPROVAL_REQUIRED")
                self.assertEqual(r["radius_survey_gate"]["selected_radius_factor"], 1.5)
                self.assertEqual(r["config_count"], 8)

    def test_strict_preflight_rejects_unpinned_radius_survey(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            c = root / "fake_cost.json"
            s = root / "fake_survey.json"
            c.write_text(json.dumps(candidate_like(), sort_keys=True), encoding="utf8")
            s.write_text(json.dumps(survey_like(), sort_keys=True), encoding="utf8")
            x = c.read_bytes()
            with (
                mock.patch.object(audit, "PR91_EVIDENCE_SHA256", hashlib.sha256(x).hexdigest()),
                mock.patch.object(
                    audit, "PR91_EVIDENCE_BLOB", hashlib.sha1(b"blob " + str(len(x)).encode() + b"\x00" + x).hexdigest()
                ),
            ):
                with self.assertRaisesRegex(audit.EvidenceError, "radius survey"):
                    audit.preflight_pr91(c, s)

    def test_cost_has_no_false_confidence_bound(self):
        r = audit.audit_cost(candidate_like())
        self.assertEqual(r["fit_epochs_counted"], 650)
        self.assertEqual(r["validation_passes_counted"], 13)
        self.assertLess(r["median_training_hours"], r["estimated_median_hours"])
        self.assertLess(r["estimated_median_hours"], 48)
        self.assertGreater(r["stress_hours_median_base"]["1.10x"], 48)


def _put(record: dict, path: str, value) -> dict:
    """``record`` with one entry replaced, e.g. ``configs.0.n_modes``."""
    *parents, last = (int(k) if k.isdigit() else k for k in path.split("."))
    node = record
    for key in parents:
        node = node[key]
    node[last] = value
    return record


class TestOperatorMutantGaps(unittest.TestCase):
    """Gaps found by scripts/operator_mutants.py on 2026-12-23: 107 of 387 mutants survived both test
    modules, among them a wrong sign of both headrooms and a survey from any commit."""

    def test_budget_in_closed_form(self) -> None:
        # medians 2, 4 s (maxima 6, 5) per epoch and 1, 3 s (2, 4) per validation pass; 10 epochs, 2 final fits
        record = candidate_like()
        record["configs"] = record["configs"][:2]
        for row, epochs, passes in zip(record["configs"], ([1.0, 2.0, 6.0], [3.0, 5.0, 4.0]),
                                       ([0.5, 2.0, 1.0], [4.0, 3.0, 1.0])):
            row.update(epoch_seconds=epochs, epoch_seconds_median=statistics.median(epochs),
                       val_pass_seconds=passes, val_pass_seconds_median=statistics.median(passes))
        r = audit.audit_cost(record, epochs=10, final_seeds=2, budget_hours=0.125, expected_configs=2)
        train, train_max = 10 * (2 + 4 + 2 * 4), 10 * (6 + 5 + 2 * 6)
        val, val_max = 1 + 3 + 2 * 3, 2 + 4 + 2 * 4
        expected = {
            "median_training_hours": train / 3600, "median_validation_hours": val / 3600,
            "estimated_median_hours": (train + val) / 3600, "median_headroom_hours": (450 - train - val) / 3600,
            "observed_sample_max_scenario_hours": (train_max + val_max) / 3600,
            "observed_sample_max_headroom_hours": (450 - train_max - val_max) / 3600,
            "median_break_even_train_slowdown_factor": (450 - val) / train,
            "observed_max_break_even_train_slowdown_factor": (450 - val_max) / train_max,
            "config_count": 2, "measured_epochs_per_config": 3, "epochs_per_fit": 10, "final_seeds_assumed": 2,
            "budget_hours": 0.125, "validation_passes_counted": 4, "fit_epochs_counted": 40,
        }
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(r[key], value, places=12)
        for table, base, passes in (("stress_hours_median_base", train, val),
                                    ("stress_hours_sample_max_base", train_max, val_max)):
            self.assertEqual(list(r[table]), ["1.00x", "1.05x", "1.10x", "1.20x"])
            for label, hours in r[table].items():
                with self.subTest(table=table, factor=label):
                    self.assertAlmostEqual(hours, (float(label[:-1]) * base + passes) / 3600, places=12)

    def test_defaults_are_the_proposed_phase1_budget(self) -> None:
        record = candidate_like()
        self.assertEqual(audit.audit_cost(record), audit.audit_cost(record, epochs=50, final_seeds=5, budget_hours=48.0,
                                                                    expected_configs=8))

    def test_a_break_even_factor_uses_up_the_budget_exactly(self) -> None:
        r = audit.audit_cost(candidate_like())
        for factor, train in (("median_break_even_train_slowdown_factor", r["median_training_hours"]),):
            self.assertAlmostEqual(r[factor] * train + r["median_validation_hours"], 48.0, places=9)
        self.assertAlmostEqual(r["estimated_median_hours"] + r["median_headroom_hours"], 48.0, places=9)
        self.assertAlmostEqual(r["observed_sample_max_scenario_hours"] + r["observed_sample_max_headroom_hours"], 48.0,
                               places=9)

    def test_scalars_and_limits(self) -> None:
        self.assertEqual(audit.MAX_SOURCE_BYTES, 2**20)
        self.assertEqual([audit._integer(n, "n", 1, 3) for n in (1, 2, 3)], [1, 2, 3])
        for value in (0, 4, 2.0, True, "2", None):
            with self.subTest(value=value), self.assertRaisesRegex(audit.EvidenceError, r"n: integer in \[1,3\]"):
                audit._integer(value, "n", 1, 3)
        for value, text in ((True, "finite positive number"), ("1", "finite positive number"), (0, "finite positive"),
                            (-1.0, "finite positive"), (math.nan, "finite positive"), (10**400, "unrepresentable")):
            with self.subTest(value=repr(value)[:9]), self.assertRaisesRegex(audit.EvidenceError, "x: " + text):
                audit._number(value, "x")
        exactly_full = b'{"a": 1}'.ljust(audit.MAX_SOURCE_BYTES)
        self.assertEqual(audit._decode_evidence(exactly_full), {"a": 1})
        pins = {"sha256_pin": hashlib.sha256(exactly_full).hexdigest(), "blob_pin": _git_blob(exactly_full)}
        self.assertEqual(audit._verify_named_bytes(exactly_full, label="x", **pins),
                         {"sha256": pins["sha256_pin"], "git_blob": pins["blob_pin"]})

    def test_integer_ranges(self) -> None:
        for name, high in (("epochs", 10000), ("final_seeds", 100), ("expected_configs", 64)):
            for value in (0, high + 1):
                with self.subTest(name=name, value=value), \
                        self.assertRaisesRegex(audit.EvidenceError, rf"{name}: integer in \[1,{high}\]"):
                    audit.audit_cost(candidate_like(), **{name: value})
        for path, high in (("protocol.measured_epochs", 100), ("configs.0.hidden_channels", 4096),
                           ("configs.0.latent_resolution", 4096), ("configs.0.n_modes", 4096)):
            for value in (0, high + 1):
                with self.subTest(path=path, value=value), \
                        self.assertRaisesRegex(audit.EvidenceError, rf"integer in \[1,{high}\]"):
                    audit.audit_cost(_put(candidate_like(), path, value))

    def test_cost_record_refusals_name_the_broken_rule(self) -> None:
        for path, value, text in (
            ("hardware", None, "hardware: object"), ("environment", [], "environment: object"),
            ("protocol.statistic", "mean", "median statistic"), ("configs", {}, "number of configurations"),
            ("configs", candidate_like()["configs"][:7], "number of configurations"),
            ("configs.0.epoch_seconds", [1e306] * 3, "stale or fabricated epoch"),
        ):
            with self.subTest(path=path), self.assertRaisesRegex(audit.EvidenceError, text):
                audit.audit_cost(_put(candidate_like(), path, value))
        with self.assertRaisesRegex(audit.EvidenceError, "not strict UTF-8 JSON"):
            audit._decode_evidence(b"\xff{}")
        huge = candidate_like()
        huge["configs"][0].update(epoch_seconds=[1e307] * 3, epoch_seconds_median=1e307)
        with self.assertRaisesRegex(audit.EvidenceError, "projected duration overflow"):
            audit.audit_cost(huge)

    def test_contract_refusals_name_the_broken_rule(self) -> None:
        for path, value, text in (
            ("passed", False, "PR91 passed"), ("command", ["python.exe"], "PR91 command"),
            ("configs.0.config_digest", None, "invalid config digest"),
            ("configs.0.config_digest", "A" * 64, "invalid config digest"),
            ("configs.0.n_parameters", 100_000_001, r"n_parameters: integer in \[1,100000000\]"),
            ("configs.0.warmup_steps_seconds", 0, "warmup_steps_seconds: finite"),
            ("configs.0.warmup_val_pass_seconds", None, "warmup_val_pass_seconds: finite"),
            ("summary.epoch_seconds_median_sum", 1.0, "summary mismatch: epoch_seconds_median_sum"),
            ("summary.epoch_seconds_median_max", 1.0, "summary mismatch: epoch_seconds_median_max"),
            ("summary.epoch_seconds_median_min", 1.0, "summary mismatch: epoch_seconds_median_min"),
        ):
            with self.subTest(path=path, value=str(value)[:9]), self.assertRaisesRegex(audit.EvidenceError, text):
                audit.verify_pr91_contract(_put(candidate_like(), path, value))
        r = audit.verify_pr91_contract(candidate_like())
        self.assertIs(r["hardware_verified_against_candidate"], True)
        self.assertEqual((r["measurement_scheduler_t_max"], r["planned_scheduler_t_max"]), (3, 50))

    def test_survey_refusals_name_the_broken_rule(self) -> None:
        rows = "survey.flip_free_candidates"
        nine = survey_like()["survey"]["flip_free_candidates"]
        without_grid_point = [{**row, "radius_factor": 3.0} if row["radius_factor"] == 2.25 else row for row in nine]
        at_the_error = {**nine[0], "margin_over_float32_error": 1.0, "min_relative_margin": 0.0001}
        self.assertEqual((nine[0]["latent_resolution"], nine[0]["radius_factor"]), (16, 1.5))
        for path, value, text in (
            ("source.bound", False, "survey source.bound"), ("source.worktree_dirty", True, "worktree_dirty"),
            ("source.git_sha", "a" * 40, "survey source git SHA"), ("environment.torch", "2.7.0", "environment.torch"),
            ("environment.python", "3.12.3", "environment.python"), ("survey.passed", False, "survey.passed"),
            ("survey.positive_control.default_flips_total", 0, r"default_flips_total: integer in \[1,1000000\]"),
            ("survey.positive_control.default_flips_total", 1000001, "default_flips_total: integer"),
            (rows, tuple(nine), "candidate count"), (rows, nine[:8], "candidate count"),
            (rows, [*nine[:8], nine[0]], "duplicate survey margin"), (rows, without_grid_point, "grid incomplete"),
            (rows, [at_the_error, *nine[1:]], "too close to float32"),
            (rows + ".0.latent_resolution", 4097, r"latent_resolution: integer in \[1,4096\]"),
        ):
            with self.subTest(path=path, text=text), self.assertRaisesRegex(audit.EvidenceError, text):
                audit.verify_radius_survey(_put(survey_like(), path, value))
        for inside in (1, 1000000):
            audit.verify_radius_survey(_put(survey_like(), "survey.positive_control.default_flips_total", inside))

    def test_each_of_the_two_byte_pins_decides_alone(self) -> None:
        raw = b"evidence"
        sha, blob = hashlib.sha256(raw).hexdigest(), _git_blob(raw)
        for sha_pin, blob_pin in (("0" * 64, blob), (sha, "0" * 40)):
            with mock.patch.multiple(audit, PR91_EVIDENCE_SHA256=sha_pin, PR91_EVIDENCE_BLOB=blob_pin), \
                    self.subTest(sha=sha_pin[:4], blob=blob_pin[:4]):
                with self.assertRaisesRegex(audit.EvidenceError, "differ from pinned commit"):
                    audit.verify_pr91_bytes(raw)
                with self.assertRaisesRegex(audit.EvidenceError, "survey: bytes differ"):
                    audit._verify_named_bytes(raw, sha256_pin=sha_pin, blob_pin=blob_pin, label="survey")
        with mock.patch.multiple(audit, PR91_EVIDENCE_SHA256=sha, PR91_EVIDENCE_BLOB=blob):
            self.assertEqual(audit.verify_pr91_bytes(raw),
                             {"sha256": sha, "git_blob": blob, "head_revision": audit.PR91_HEAD})
        for bad in ("text", b" " * (audit.MAX_SOURCE_BYTES + 1)):
            with self.subTest(type=type(bad).__name__), self.assertRaisesRegex(audit.EvidenceError, "byte budget"):
                audit._verify_named_bytes(bad, sha256_pin=sha, blob_pin=blob, label="survey")

    def test_cli_codes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "fixture.json"
            path.write_text(json.dumps(candidate_like(), allow_nan=False), encoding="utf-8")
            for args, code, text in (([str(path)], 2, "requires --radius-survey"),
                                     ([str(path), "--radius-survey", str(path)], 2, "differ from pinned commit"),
                                     ([str(path), "--fixture-only"], 0, "HOLD_UNPINNED_TEST_FIXTURE")):
                out = io.StringIO()
                with self.subTest(args=args[1:]), mock.patch.object(sys, "argv", ["audit", *args]), \
                        contextlib.redirect_stdout(out):
                    self.assertEqual(audit.main(), code)
                    self.assertIn(text, out.getvalue())


def _git_blob(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\x00" + raw).hexdigest()


if __name__ == "__main__":
    unittest.main()
