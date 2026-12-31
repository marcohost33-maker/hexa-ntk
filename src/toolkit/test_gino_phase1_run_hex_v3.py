"""Tests for phase1_run_hex_v3 (spec/PHASE1_RUN_v1.md).

No model is fit or evaluated on T1 data: every run here is a rehearsal on synthetic
standard-normal tensors (spec/PREREGISTRATION_PHASE1_v1.md, lines 14-15). Most runs use a
stand-in with the backend's call signature; ``TestRealBackend`` runs the pinned GINO (the
``gate`` job installs it) and is skipped where the backend is absent.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib.util
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn as nn

import gino_training_hex_v3 as gt
import phase1_protocol_hex_v3 as pp
import phase1_run_hex_v3 as pr
import phase1_verify_hex_v3 as pv
from checkpoint_integration_hex_v3 import AtomicCheckpointWriter, retry_sharing_violation
from gino_adapter_hex_v3 import CONFIG_DIGEST_ATTR
from heat_operator_task_hex_v3 import HeatOperatorTaskConfig
from heat_operator_task_hex_v3 import generate_dataset as real_generate
from hex_fv_solver_hex_v3 import triangle_hex_lattice

_ROOT = Path(__file__).resolve().parents[2]
_PREREG = (_ROOT / "spec" / "PREREGISTRATION_PHASE1_v1.md").read_text(encoding="utf-8")
_HAS_BACKEND = importlib.util.find_spec("neuralop") is not None


def _approve(directory: Path) -> Path:
    """A copy of the preregistration as the owner's approval would leave it (its section "Approval")."""
    path = directory / "PREREGISTRATION_PHASE1_v1.md"
    path.write_text(_PREREG.replace("**Status:** DRAFT — NOT binding.", "**Status:** APPROVED 2027-01-15"),
                    encoding="utf-8")
    return path


def setUpModule() -> None:
    logging.disable(logging.CRITICAL)


def tearDownModule() -> None:
    logging.disable(logging.NOTSET)


class _FakeGino(nn.Module):
    """The backend's call signature; a pointwise map, so it runs on every lattice."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, input_geom, latent_queries, output_queries, x):
        return self.net(x)


def _fake_build(config, lattice):
    model = _FakeGino(config.hidden_channels)
    setattr(model, CONFIG_DIGEST_ATTR, config.digest())
    return model


_GRID = tuple(dataclasses.replace(g, width=w, n_layers=1) for g, w in zip(pr.REGISTERED_GRID, (2, 3)))
_PLAN = pr.Phase1Plan(
    mode="rehearsal", grid=_GRID, epochs=2, train_pool=20, final_seeds=(0, 1), test_samples=3, timed_samples=1,
    pairs=(("id", 32), ("resolution_ood", 16), ("composite_ood", 32)), steps_grid=(1, 2), throughput_batch=2,
    audit_samples=1, threads=1)


class _Crash(Exception):
    pass


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._threads = torch.get_num_threads()
        self.addCleanup(lambda: torch.set_num_threads(self._threads))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        backend = patch.object(gt, "build_gino", side_effect=_fake_build)
        backend.start()
        self.addCleanup(backend.stop)

    def run_at(self, name: str = "run", plan: pr.Phase1Plan = _PLAN, **kwargs) -> pr.Phase1Run:
        return pr.Phase1Run(self.tmp / name, plan, **kwargs)

    def ledger(self, name: str = "run"):
        return [json.loads(line) for line in (self.tmp / name / "ledger.jsonl").read_text().splitlines()]

    def started(self, name: str = "run"):
        return [e["step"] for e in self.ledger(name) if e["event"] == "step_started"]


class TestRegisteredPlan(unittest.TestCase):
    """The constants are the preregistration's, read from its text."""

    def test_grid_is_the_table_of_section_8(self):
        rows = re.findall(r"^\| (G\d) \| (\d+) \| (\d+) \| (\d+) \| (\S+) \|", _PREREG, flags=re.M)
        self.assertEqual(len(rows), 8)
        plan = pr.registered_plan()
        self.assertEqual([(g.name, g.width, g.latent, g.n_modes, g.learning_rate) for g in plan.grid],
                         [(a, int(b), int(c), int(d), float(e)) for a, b, c, d, e in rows])
        self.assertEqual({(g.n_layers, g.radius_factor) for g in plan.grid}, {(4, 1.5)})

    def test_machine_is_the_d5_table(self):
        table = dict(re.findall(r"^\| D5 (\w+) \| (.+?) \|$", _PREREG, flags=re.M))
        machine = dict(pr.REGISTERED_MACHINE)
        for key in ("cpu", "python", "torch", "neuraloperator", "numpy"):
            self.assertEqual(machine[key], table[key])
        self.assertEqual(machine["cpu_count"], int(re.search(r"(\d+) logical", table["cores"]).group(1)))
        self.assertIn(machine["os"].removeprefix("Windows "), table["os"])
        self.assertEqual(machine["threads"], int(table["threads"].split()[0]))
        self.assertEqual((machine["cuda"], table["gpu"]), (False, "none (CUDA available: False)"))

    def test_numbers_of_sections_2_to_5(self):
        plan = pr.registered_plan()
        epochs, batch, _, steps = re.search(
            r"(\d+) epochs at batch size (\d+) \((\d+) steps per epoch, (\d+) per run\)", _PREREG).groups()
        self.assertEqual((plan.epochs, plan.batch_size), (int(epochs), int(batch)))
        self.assertEqual(plan.epochs * plan.train_pool * 9 // 10 // plan.batch_size, int(steps))
        hours = re.search(r"Budget: (\d+) h wall-clock for training, (\d+) h for the measurements", _PREREG).groups()
        self.assertEqual((plan.training_budget_s, plan.measurement_budget_s), tuple(3600.0 * int(h) for h in hours))
        self.assertIn("500 samples in batches of 100", _PREREG)
        self.assertIn("the first 8 sample ids", " ".join(_PREREG.split()))
        self.assertEqual((plan.throughput_batch, plan.audit_samples, plan.timed_samples), (100, 8, 50))
        self.assertEqual((plan.selection_seed, plan.final_seeds), (0, (0, 1, 2, 3, 4)))
        self.assertEqual(plan.pairs, (("id", 32), ("resolution_ood", 16), ("resolution_ood", 64),
                                      ("resolution_ood", 128), ("composite_ood", 32)))
        self.assertTrue(plan.decision_shaped)

    def test_the_torus_references_are_the_ones_of_section_2(self):
        zero, no_flux = re.search(r"zero boundary values \((0\.\d+)\) and with no flux \((0\.\d+)\)", _PREREG).groups()
        self.assertEqual(dict(pr.TORUS_REFERENCES), {"zero_boundary_values": float(zero), "no_flux": float(no_flux)})

    def test_a_tiny_rehearsal_reaches_every_lattice_when_asked(self):
        self.assertEqual(pr.rehearsal_plan("tiny").pairs, pr.registered_plan().pairs)
        self.assertEqual({n for _, n in pr.rehearsal_plan("tiny", max_n=32).pairs}, {16, 32})

    def test_no_field_of_a_registered_plan_can_be_changed(self):
        for change in ({"epochs": 51}, {"threads": 8}, {"training_budget_s": 1e9}, {"final_seeds": (0, 1)},
                       {"grid": pr.REGISTERED_GRID[:7]}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, next(iter(change))):
                dataclasses.replace(pr.registered_plan(), **change)

    def test_a_mode_that_answers_every_comparison_is_refused(self):
        class Both(str):  # "registered" where the data are chosen and "rehearsal" where the approval is asked
            def __eq__(self, other):
                return True

            __hash__ = str.__hash__

        with self.assertRaisesRegex(ValueError, "mode"):
            pr.Phase1Plan(mode=Both("rehearsal"))

    def test_a_malformed_rehearsal_plan_is_refused(self):
        for change in ({"mode": "x"}, {"grid": ()}, {"final_seeds": (0, 0)}, {"pairs": (("id", 64),)},
                       {"timed_samples": 4}, {"audit_samples": 4}, {"train_pool": 9}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                dataclasses.replace(_PLAN, **change)


class TestPreflight(_Base):
    def good(self):
        """An approved copy of the text, its pin, the D5 machine: nothing blocks."""
        path = _approve(self.tmp)
        environment = {**pr.REGISTERED_MACHINE, "thread_env": dict.fromkeys(pr._THREAD_VARIABLES, "4")}
        return path, environment, {"git_sha": "a" * 40, "worktree_dirty": False}

    def check(self, path, environment, revision, flips=lambda config, domain, n: 0, pin=None):
        with patch.object(pp, "_PREREGISTRATION_FILE", path), \
                patch.object(pr, "_sources_pin", lambda p: pin or pp.file_sha256(p)[:16]):
            return pr.preflight(pr.registered_plan(), environment, revision, flips)

    def test_the_good_state_passes_and_every_single_deviation_blocks(self):
        path, env, rev = self.good()
        self.assertEqual(self.check(path, env, rev), [])
        for key in pr.REGISTERED_MACHINE:
            with self.subTest(key=key):
                self.assertEqual(len(self.check(path, {**env, key: "other"}, rev)), 1)
        for name in pr._THREAD_VARIABLES:
            with self.subTest(name=name):
                thread_env = {**env["thread_env"], name: None}
                self.assertRegex(self.check(path, {**env, "thread_env": thread_env}, rev)[0], name)
        self.assertRegex(self.check(path, env, {**rev, "worktree_dirty": True})[0], "dirty")
        self.assertRegex(self.check(path, {**env, "power": "battery"}, rev)[0], "battery")
        for power in ("ac", "unknown"):
            self.assertEqual(self.check(path, {**env, "power": power}, rev), [])
        self.assertIn(pr.power_source(), ("ac", "battery", "unknown"))
        self.assertRegex(self.check(path, {**env, "disk_free_bytes": 4.9e9}, rev)[0], "4.9 GB are free")
        self.assertEqual(self.check(path, {**env, "disk_free_bytes": 5e9}, rev), [])
        self.assertRegex(self.check(path, env, rev, pin="0" * 16)[0], "SOURCES")
        self.assertRegex(self.check(path, env, rev, flips=None)[0], "no radius survey")

    def test_one_flip_on_one_lattice_blocks_and_every_pair_is_surveyed(self):
        path, env, rev = self.good()
        seen = []

        def flips(config, domain, n):
            seen.append((config.latent_resolution, domain, n))
            return int((config.latent_resolution, n) == (24, 128))

        problems = self.check(path, env, rev, flips)
        self.assertEqual(len(problems), 1)
        self.assertRegex(problems[0], "1 flips for latent 24 on resolution_ood N=128")
        self.assertEqual(len(set(seen)), 10)

    def test_the_draft_blocks_today_and_nothing_is_written(self):
        path, env, rev = self.good()
        self.assertEqual([p for p in self.check(pp._PREREGISTRATION_FILE, env, rev)],
                         ["the preregistration is not approved: status DRAFT"])
        run = self.run_at("registered", pr.registered_plan(), radius_flips=lambda *a: 0)
        with self.assertRaisesRegex(pr.Phase1RunError, "not approved"):
            run.execute()
        self.assertEqual([p.name for p in (self.tmp / "registered").iterdir()], ["run.lock"])

    def test_the_real_pin_of_the_preregistration_is_found(self):
        self.assertTrue(pp.file_sha256(pp._PREREGISTRATION_FILE).startswith(pr._sources_pin(pp._PREREGISTRATION_FILE)))
        self.assertIsNone(pr._sources_pin(Path("NO_SUCH_FILE.md")))

    def test_the_environment_record_names_what_preflight_reads(self):
        record = pr.environment_record()
        self.assertLessEqual(set(pr.REGISTERED_MACHINE) | {"thread_env"}, set(record))
        self.assertEqual(record["numpy"], np.__version__)


class TestRehearsal(_Base):
    def test_every_stage_runs_in_order_and_no_verdict_is_written(self):
        generated = []

        def generate(config, *, n, sample_ids, dataset_seed):
            generated.extend(sample_ids)
            return real_generate(config, n=n, sample_ids=sample_ids, dataset_seed=dataset_seed)

        with patch.object(pr, "generate_dataset", side_effect=generate):
            report = self.run_at().execute()
        self.assertEqual((report["status"], report["mode"], report["failed_runs"]), ("complete", "rehearsal", []))
        self.assertIs(report["selection_seed_repeats_bitwise"], True)
        # T1 functions only for the solver's exact start, on pilot ids no registered set uses.
        self.assertEqual(set(generated), set(range(900_000, 900_003)))
        order = self.started()
        self.assertEqual(len(order), len(set(order)))
        kinds = [name.split("/")[0] for name in order]
        blocks = ["data", "train", "selection", "train", "test", "latency", "baseline", "latency_after", "manifest",
                  "decision", "ood_loss", "throughput",
                  "upper_bound", "finished"]
        positions = [kinds.index("data"), kinds.index("train"), kinds.index("selection"),
                     len(kinds) - 1 - kinds[::-1].index("train"), kinds.index("test"), kinds.index("latency"),
                     kinds.index("baseline"), kinds.index("latency_after"), kinds.index("manifest"),
                     kinds.index("decision"), kinds.index("ood_loss"), kinds.index("throughput"),
                     kinds.index("upper_bound"), kinds.index("finished")]
        self.assertEqual(positions, sorted(positions), blocks)
        for path in (self.tmp / "run" / "steps").rglob("*.json"):
            body = json.loads(path.read_text())
            self.assertEqual((body["mode"], body["data"]), ("rehearsal", "synthetic-standard-normal"))
            self.assertNotIn("advantage", path.read_text())
        self.assertEqual({r["grade"] for r in report["decisions"].values()}, {"rehearsal"})
        self.assertEqual(len(report["decisions"]), 3)
        self.assertEqual({k: v["basis"] for k, v in report["coverage"].items()},
                         {"id_n32": "rehearsal", "resolution_ood_n16": "rehearsal", "composite_ood_n32": "rehearsal"})
        self.assertNotIn("advantage", json.dumps(report))

    def test_selection_takes_the_lowest_validation_error_and_the_grid_order_breaks_ties(self):
        rows = [{"grid_entry": n, "status": s, "val_mean_rel_l2": v}
                for n, s, v in (("G1", "finished", 0.5), ("G2", "failed", 0.1), ("G3", "finished", 0.3),
                                ("G4", "finished", 0.3))]
        self.assertEqual(self.run_at()._selection(rows)["selected"], "G3")
        self.assertIsNone(self.run_at()._selection(rows[1:2])["selected"])

    def test_the_manifest_passes_the_content_check_of_every_test_set(self):
        self.run_at().execute()
        manifest = json.loads((self.tmp / "run/steps/manifest.json").read_text())["result"]
        for test_set in ("id", "resolution_ood", "composite_ood"):
            if _HAS_BACKEND:
                pp._check_registered_manifest_content(manifest, test_set)
            self.assertIn(test_set, manifest["datasets"])
        self.assertIn("resolution_ood/n=16", manifest["datasets"])
        self.assertEqual(manifest["extra"]["mode"], "rehearsal")
        self.assertEqual(manifest, pp._verified_run_manifest(manifest))
        self.assertIn("test/id_n32_seed1", manifest["result_digests"])
        self.assertIn("latency_after/id_n32", manifest["result_digests"])

    def test_a_value_that_cannot_be_stored_shows_up_in_the_rehearsal(self):
        with patch.object(pp, "break_even_at_equal_accuracy", return_value=float("nan")), \
                self.assertRaisesRegex(ValueError, "JSON"):
            self.run_at().execute()

    def test_gradients_repeat_in_training_and_the_setting_does_not_reach_the_latency(self):
        index = torch.randint(0, 465, (20000,), generator=torch.Generator().manual_seed(0))
        values = torch.randn(20000, 64, generator=torch.Generator().manual_seed(1))

        def gradient():
            x = torch.zeros(465, 64, requires_grad=True)
            (x[index] * values).sum().backward()
            return x.grad.numpy().tobytes()

        torch.set_num_threads(4)
        with pr._repeatable_training():
            self.assertEqual(len({gradient() for _ in range(10)}), 1)
        seen = {"train": set(), "call": set()}
        forward, call = pr._GuardedLoss.forward, pr.Phase1Run._call

        def loss(module, *args):
            seen["train"].add(torch.are_deterministic_algorithms_enabled())
            return forward(module, *args)

        def timed(*args):
            seen["call"].add(torch.are_deterministic_algorithms_enabled())
            return call(*args)

        with patch.object(pr._GuardedLoss, "forward", loss), patch.object(pr.Phase1Run, "_call", staticmethod(timed)):
            self.run_at().execute()
        self.assertEqual(seen, {"train": {True}, "call": {False}})

    def test_the_accuracy_lost_on_each_axis_is_reported_against_the_id_test(self):
        report = self.run_at().execute()
        self.assertEqual(report["ood_loss"]["exercised"], ["composite_ood_n32", "resolution_ood_n16"])
        self.assertNotIn("resolution_ood_n16", report["ood_loss"])  # no number about random fields
        run = self.run_at()
        run._open()
        run.plan = copy.copy(_PLAN)
        object.__setattr__(run.plan, "mode", "registered")
        loss = run._ood_loss()
        errors = {k: np.array([run.load(f"test/{k}_seed{s}")["rel_l2"] for s in (0, 1)])
                  for k in ("id_n32", "resolution_ood_n16", "composite_ood_n32")}
        for key, paired in (("resolution_ood_n16", True), ("composite_ood_n32", False)):
            self.assertIs(loss[key]["paired_by_sample_id"], paired)
            self.assertAlmostEqual(loss[key]["loss"], errors[key].mean() - errors["id_n32"].mean(), places=14)

    def test_the_latency_after_the_baseline_is_compared_with_the_one_before(self):
        real, slow = pp.measure_latency, []

        def measure(fn, protocol=pp.TimingProtocol(), **kwargs):
            out = real(fn, protocol, **kwargs)
            factor = 3.0 if slow else 1.0
            return dataclasses.replace(out, times_s=tuple(factor * (1 + i) for i in range(len(out.times_s))))

        curve = pr.Phase1Run._curve

        def then_throttled(run, *args):
            points = curve(run, *args)
            slow.append(1)
            return points

        plan = dataclasses.replace(_PLAN, pairs=(("composite_ood", 32),))
        with patch.object(pp, "measure_latency", measure), patch.object(pr.Phase1Run, "_curve", then_throttled):
            self.run_at(plan=plan).execute()
        run = self.run_at(plan=plan)
        run._open()
        self.assertAlmostEqual(run.load("latency_after/composite_ood_n32")["after_over_before"], 3.0)
        run._selected, run.plan = plan.grid[0], copy.copy(plan)
        object.__setattr__(run.plan, "mode", "registered")
        body = run._decision("composite_ood", 32, run.load("manifest"), 1.0)
        self.assertAlmostEqual(body["latency_drift"]["after_over_before"], 3.0)
        self.assertEqual(set(body["latency_drift"]["claims_with_latency_after"]), {"equal_runtime", "equal_accuracy"})
        self.assertEqual(body["reference_errors"], dict(pr.TORUS_REFERENCES))

    def test_an_h0_without_a_comparison_is_told_apart_from_one_after_it(self):
        # Baseline front: 1..4 s, error 0.4..0.1.
        def coverage(upper, latency):
            runtime, accuracy, verdict = pp._rules(upper, latency, [1.0, 2.0, 4.0], [0.4, 0.2, 0.1])
            record = json.loads(json.dumps({"verdict": verdict, "rules": [runtime.to_dict(), accuracy.to_dict()]}))
            entry = self.run_at()._coverage({"decision/id_n32": {"record": record}}, "budget")["id_n32"]
            self.assertEqual({name: rule["reason"] for name, rule in entry["rules"].items()},
                             {"equal_runtime": runtime.reason, "equal_accuracy": accuracy.reason})
            return (entry["verdict"], entry["basis"],
                    [(entry["rules"][r]["evaluable"], entry["rules"][r]["claim"])
                     for r in ("equal_runtime", "equal_accuracy")])

        lost, blind = (True, False), (False, False)
        for upper, latency, expected in (
                (0.3, 2.0, ("H0", "compared", [lost, lost])),
                (0.2, 8.0, ("H0", "compared", [blind, lost])),          # slower than the front, error inside it
                (0.5, 2.0, ("H0", "compared", [lost, blind])),
                (0.05, 8.0, ("H0", "not_evaluable", [blind, blind])),   # more accurate than any baseline point
                (0.5, 8.0, ("H0", "not_evaluable", [blind, blind])),
                (0.05, 2.0, ("advantage", "compared", [(True, True), blind])),
                (0.15, 2.0, ("advantage", "compared", [(True, True), (True, True)]))):
            with self.subTest(upper=upper, latency=latency):
                self.assertEqual(coverage(upper, latency), expected)
        # Every test set of the plan has its own entry, and a missing decision keeps its reason.
        entries = self.run_at()._coverage({}, "measurement budget exhausted")
        self.assertEqual(entries, {key: {"basis": "no_decision", "reason": "measurement budget exhausted"}
                                   for key in ("id_n32", "resolution_ood_n16", "composite_ood_n32")})

    def test_a_claim_that_was_not_made_says_whether_it_was_compared(self):
        plan = dataclasses.replace(_PLAN, pairs=(("resolution_ood", 16),), final_seeds=(0, 1, 2, 3, 4))
        self.run_at(plan=plan).execute()
        run = self.run_at(plan=plan)
        run._open()
        run._selected, run.plan = plan.grid[0], copy.copy(plan)
        object.__setattr__(run.plan, "mode", "registered")
        real = run.load

        def decide(error, drift):
            """Baseline 1..4 s with error 0.4..0.1; GINO takes 2 s with ``error`` on every seed and sample."""
            def load(name):
                body = copy.deepcopy(real(name))
                if name.startswith("test/"):
                    body["rel_l2"] = [error] * len(body["rel_l2"])
                elif name.startswith("latency/"):
                    body["times_s"] = [[2.0] * len(row) for row in body["times_s"]]
                elif name.startswith("latency_after/"):
                    body["after_over_before"] = drift
                elif name.startswith("baseline/"):
                    body = [{**body[0], "median_wall_time_s": t, "mean_rel_l2": e}
                            for t, e in ((1.0, 0.4), (2.0, 0.2), (4.0, 0.1))]
                return body

            with patch.object(run, "load", load):
                out = json.loads(pr._json_bytes(run._decision("resolution_ood", 16, real("manifest"), 1.0)))

            def seen(rules):
                return [(r["rule"], r["evaluable"], r["claim"]) for r in rules]

            again, by_seed = out["latency_drift"], out["seed_sensitivity"]
            # The shorter maps of claims say the same, without the reason.
            self.assertEqual(again["claims_with_latency_after"],
                             {r["rule"]: r["claim"] for r in again["rules_with_latency_after"]})
            self.assertEqual(by_seed["claims_with_seed_t_upper"],
                             {r["rule"]: r["claim"] for r in by_seed["rules_with_seed_t_upper"]})
            return (set(out["break_even_queries"].values()), seen([out["break_even_rule"]]),
                    seen(again["rules_with_latency_after"]), seen(by_seed["rules_with_seed_t_upper"]))

        def rules(runtime, accuracy):
            return [("equal_runtime", *runtime), ("equal_accuracy", *accuracy)]

        lost, blind = (True, False), (False, False)
        # Compared and lost: 2 s against 4/3 s at error 0.3. After the drift the latency leaves the front.
        # The second bound lies on the other side of the coarsest baseline error than the registered one.
        with patch.object(pp, "seed_t_upper", return_value=0.6):
            self.assertEqual(decide(0.3, 4.0), ({None}, [("equal_accuracy", *lost)],
                                                rules(blind, lost), rules(lost, blind)))
        # Above the coarsest baseline error: the same None and the same False, but nothing was compared.
        with patch.object(pp, "seed_t_upper", return_value=0.3):
            self.assertEqual(decide(0.5, 4.0), ({None}, [("equal_accuracy", *blind)],
                                                rules(blind, blind), rules(lost, lost)))

    def test_a_finished_run_is_not_computed_again(self):
        first = self.run_at().execute()
        before = self.started()
        late = self.run_at(clock=lambda: 4e9)  # decades after every budget
        second = late.execute()
        self.assertEqual(self.started(), before)
        self.assertEqual((second["status"], second["starts"]), ("complete", 2))
        self.assertEqual(second["test_errors"], first["test_errors"])


class TestInterruption(_Base):
    def test_a_crash_in_a_test_evaluation_repeats_only_that_step_and_is_recorded(self):
        calls = []

        def crash_once(*args):
            calls.append(1)
            if len(calls) == 2:
                raise _Crash
            return real(*args)

        real = pr.evaluate_predictions
        with patch.object(pr, "evaluate_predictions", side_effect=crash_once):
            with self.assertRaises(_Crash):
                self.run_at().execute()
            report = self.run_at().execute()
        starts = {name: r["evaluation_starts"] for name, r in report["test_errors"].items()}
        self.assertEqual(starts.pop("test/id_n32_seed1"), 2)
        self.assertEqual(set(starts.values()), {1})
        self.assertEqual(self.started().count("test/id_n32_seed0"), 1)

    def test_a_run_cut_inside_an_epoch_ends_with_the_bits_of_the_uninterrupted_run(self):
        whole = self.run_at("whole").execute()
        real, count = pr._GuardedLoss.forward, []

        def cut(module, pred, target):
            count.append(1)
            if len(count) == 5:  # second epoch of the first run: 2 train steps + 1 validation batch per epoch
                raise _Crash
            return real(module, pred, target)

        with patch.object(pr._GuardedLoss, "forward", cut):
            with self.assertRaises(_Crash):
                self.run_at("cut").execute()
            resumed = self.run_at("cut").execute()
        for name, run in whole["training"].items():
            self.assertEqual(resumed["training"][name]["weights_sha256"], run["weights_sha256"], name)
        self.assertEqual(resumed["training"]["train/G1"]["attempts"], 2)
        self.assertEqual([e["event"] for e in self.ledger("cut")].count("attempt_resumed"), 1)

    def test_a_crash_after_an_epoch_continues_instead_of_starting_over(self):
        real, count = pr._GuardedLoss.forward, []

        def forward(module, pred, target):
            count.append(1)
            if len(count) == 4:  # epoch 1: two training batches and one validation batch
                raise _Crash
            return real(module, pred, target)

        plan = dataclasses.replace(_PLAN, grid=_GRID[:1])
        with patch.object(pr._GuardedLoss, "forward", forward):
            with self.assertRaises(_Crash):
                self.run_at(plan=plan).execute()
            count[:] = [1] * 10
            with patch.object(pr.Phase1Run, "_selection", side_effect=_Crash), self.assertRaises(_Crash):
                self.run_at(plan=plan).execute()
        self.assertEqual(len(count) - 10, 3)  # only the second epoch

    def test_the_time_between_a_crash_and_the_next_start_is_no_step_time(self):
        now = [1000.0]
        with patch.object(pr.Phase1Run, "_selection", side_effect=_Crash), self.assertRaises(_Crash):
            self.run_at(clock=lambda: now[0]).execute()
        now[0] += 500.0
        report = self.run_at(clock=lambda: now[0]).execute()
        self.assertEqual(report["step_seconds"]["selection"], 0.0)

    def test_a_torn_ledger_line_does_not_swallow_the_next_event(self):
        run = self.run_at()
        run.dir.mkdir()
        run.log("a")
        with open(run.dir / "ledger.jsonl", "a", encoding="utf-8") as handle:
            handle.write('{"event": "a", "ti')
        run.log("b")
        self.assertEqual((len(run.events("a")), len(run.events("b"))), (1, 1))


class TestFailures(_Base):
    def inject(self, bad):
        """build_phase1_runner whose loss is NaN for the runs ``bad`` accepts."""
        real = pr.build_phase1_runner

        def build(recipe, config, *args, **kwargs):
            runner, module = real(recipe, config, *args, **kwargs)
            if bad(recipe, config):
                inner = runner.loss_fn
                runner.loss_fn = lambda p, t: inner(p, t) * float("nan")
            return runner, module

        return patch.object(pr, "build_phase1_runner", side_effect=build)

    def test_a_non_finite_loss_fails_the_configuration_and_it_cannot_be_selected(self):
        with self.inject(lambda recipe, config: config.hidden_channels == 2):
            report = self.run_at().execute()
        self.assertEqual(report["failed_runs"], ["train/G1"])
        self.assertRegex(report["training"]["train/G1"]["reason"], "loss is nan")
        self.assertEqual((report["selection"]["selected"], report["status"]), ("G2", "complete"))

    def test_a_failed_final_seed_gives_no_decision_but_every_number_there_is(self):
        with self.inject(lambda recipe, config: recipe.seed == 1):
            report = self.run_at().execute()
        self.assertEqual((report["status"], report["decisions"]), ("no_decision", {}))
        self.assertIn("[1]", report["reason"])
        self.assertEqual(list(report["coverage"].values()), 3 * [{"basis": "no_decision", "reason": report["reason"]}])
        self.assertEqual({n[-5:] for n in report["test_errors"]}, {"seed0"})

    def test_no_configuration_left_opens_no_test_set(self):
        with self.inject(lambda recipe, config: True):
            report = self.run_at().execute()
        self.assertEqual((report["status"], report["selection"]["selected"]), ("no_decision", None))
        self.assertEqual(report["test_errors"], {})

    def test_a_non_finite_prediction_is_reported_and_gives_no_decision(self):
        real = pr.Phase1Run._call

        def call(module, u0):
            out = real(module, u0)
            return out * np.nan if len(u0) == 3 and u0.shape[1] == 105 else out

        with patch.object(pr.Phase1Run, "_call", staticmethod(call)):
            report = self.run_at().execute()
        self.assertEqual((report["status"], report["decisions"]), ("no_decision", {}))
        self.assertEqual(report["test_errors"]["test/resolution_ood_n16_seed0"]["status"], "failed")


class TestBudget(_Base):
    def test_training_stops_inside_a_run_and_a_later_start_does_not_extend_it(self):
        now = [1000.0]
        real = pr._GuardedLoss.forward

        def slow(module, pred, target):
            now[0] += 10.0
            return real(module, pred, target)

        plan = dataclasses.replace(_PLAN, training_budget_s=35.0)
        with patch.object(pr._GuardedLoss, "forward", slow):
            report = self.run_at(plan=plan, clock=lambda: now[0]).execute()
        self.assertEqual((report["status"], report["training"]), ("incomplete", {}))
        self.assertEqual(report["test_errors"], {})
        now[0] = 1001.0  # even with the clock set back
        again = self.run_at(plan=plan, clock=lambda: now[0]).execute()
        self.assertEqual((again["status"], again["training"]), ("incomplete", {}))
        self.assertIn("not extended", again["reason"])

    def test_downtime_counts(self):
        now = [1000.0]
        plan = dataclasses.replace(_PLAN, training_budget_s=35.0)
        with patch.object(pr._GuardedLoss, "forward", side_effect=_Crash), self.assertRaises(_Crash):
            self.run_at(plan=plan, clock=lambda: now[0]).execute()
        now[0] += 36.0
        self.assertEqual(self.run_at(plan=plan, clock=lambda: now[0]).execute()["status"], "incomplete")

    def test_an_exhausted_measurement_budget_costs_the_secondary_numbers_first(self):
        now = [1000.0]
        real = pr.Phase1Run._throughput

        def slow(run, *args):
            now[0] += 100.0
            return real(run, *args)

        plan = dataclasses.replace(_PLAN, measurement_budget_s=50.0)
        with patch.object(pr.Phase1Run, "_throughput", slow):
            report = self.run_at(plan=plan, clock=lambda: now[0]).execute()
        self.assertEqual((report["status"], len(report["decisions"])), ("incomplete", 3))
        self.assertFalse([n for n in report["steps_done"] if n.startswith("upper_bound")])

    def test_a_clock_before_the_start_is_refused(self):
        run = self.run_at(clock=lambda: 1000.0)
        run.dir.mkdir()
        run._phase_start = {"training": 2000.0}
        with self.assertRaisesRegex(pr.Phase1RunError, "clock"):
            run.check_budget("training")


class TestTampering(_Base):
    def test_an_edited_step_a_foreign_plan_and_foreign_files_are_refused(self):
        self.run_at().execute()
        with self.assertRaisesRegex(pr.Phase1RunError, r"\['plan'\]"):
            self.run_at(plan=dataclasses.replace(_PLAN, epochs=3)).execute()
        path = self.tmp / "run/steps/test/id_n32_seed0.json"
        body = json.loads(path.read_text())
        body["result"]["rel_l2"][0] = 0.0
        path.write_text(json.dumps(body))
        with self.assertRaisesRegex(pr.Phase1RunError, "edited"):
            self.run_at().execute()
        (self.tmp / "other").mkdir()
        (self.tmp / "other/x").write_text("")
        with self.assertRaisesRegex(pr.Phase1RunError, "empty directory"):
            self.run_at("other").execute()

    def test_other_code_continues_a_run_only_with_a_recorded_reason(self):
        def revision(letter):
            clean = {"git_sha": letter * 40, "worktree_dirty": False}
            return patch.object(pp, "source_revision", lambda root=None: dict(clean))

        with revision("a"), patch.object(pr.Phase1Run, "_manifest", side_effect=_Crash), self.assertRaises(_Crash):
            self.run_at().execute()
        done = self.started()
        for reason in (None, "", "  "):
            with self.subTest(reason=reason), revision("b"), self.assertRaisesRegex(pr.Phase1RunError, "git_sha"):
                self.run_at(deviation=reason).execute()
        with revision("b"):
            report = self.run_at(deviation="manifest step crashed").execute()
        self.assertEqual(report["status"], "complete")
        self.assertEqual([s for s in self.started()[len(done):] if s.startswith(("train/", "test/"))], [])
        (row,) = report["deviations"]
        self.assertEqual((row["reason"], row["previous_git_sha"], row["git_sha"]),
                         ("manifest step crashed", "a" * 40, "b" * 40))
        self.assertIn("latency_after/id_n32", row["steps_done"])
        self.assertNotIn("manifest", row["steps_done"])
        body = json.loads((self.tmp / "run/steps/manifest.json").read_text())
        self.assertEqual((body["git_sha"], body["result"]["git_sha"]), ("b" * 40, "b" * 40))
        self.assertEqual(body["result"]["extra"]["deviations"], [row])
        self.assertEqual(json.loads((self.tmp / "run/steps/selection.json").read_text())["git_sha"], "a" * 40)
        with revision("b"):  # the recorded code goes on without a new reason, the old one does not
            self.assertEqual(len(self.run_at().execute()["deviations"]), 1)
        with revision("a"), self.assertRaisesRegex(pr.Phase1RunError, "git_sha"):
            self.run_at().execute()
        with revision("c"), self.assertRaisesRegex(pr.Phase1RunError, "plan"):  # a reason buys no other plan
            self.run_at(plan=dataclasses.replace(_PLAN, epochs=3), deviation="x").execute()

    def test_a_step_is_never_replaced(self):
        run = self.run_at()
        pr._publish(run.dir / "a.json", b"1")
        with self.assertRaisesRegex(pr.Phase1RunError, "not written twice"):
            pr._publish(run.dir / "a.json", b"2")
        self.assertEqual((run.dir / "a.json").read_bytes(), b"1")

    def test_other_test_data_than_the_frozen_ones_and_other_weights_are_refused(self):
        with patch.object(pr.Phase1Run, "_test", side_effect=_Crash), self.assertRaises(_Crash):
            self.run_at().execute()
        weights = self.tmp / "run/weights/final_seed0.pt"
        good = weights.read_bytes()
        weights.write_bytes((self.tmp / "run/weights/final_seed1.pt").read_bytes())
        with self.assertRaisesRegex(pr.Phase1RunError, "weights of seed 0"):
            self.run_at().execute()
        weights.write_bytes(good)
        real = pr.SyntheticData.fields

        def shifted(data, domain, n, ids):
            out = real(data, domain, n, ids)
            if n == 16:
                out["u0"][0, 0] += 1.0
            return out

        with patch.object(pr.SyntheticData, "fields", shifted), \
                self.assertRaisesRegex(pr.Phase1RunError, "resolution_ood N=16 is not the data"):
            self.run_at().execute()

    def test_two_processes_cannot_share_a_run_directory(self):
        with pr._exclusive(self.tmp / "run/run.lock"):
            with self.assertRaisesRegex(pr.Phase1RunError, "another process"):
                self.run_at().execute()
        self.assertEqual(self.run_at().execute()["status"], "complete")


class TestT1Data(_Base):
    """The registered source, on pilot ids or with a generator that makes nothing; no model."""

    def test_no_way_to_the_t1_data_leads_around_the_approval(self):
        def generate(*args, **kwargs):  # stands for the generator: this test makes no T1 data
            raise _Crash

        def rehearsal_on_t1():
            run = self.run_at("switched")
            run.data = pr.T1Data()
            run.execute()

        ways = {"fields": lambda: pr.T1Data().fields("triangle_dirichlet", 32, [0]),
                "train data": lambda: self.run_at("direct", pr.registered_plan())._train_data(),
                "a rehearsal with the other source": rehearsal_on_t1}
        good = _approve(self.tmp)
        bad = self.tmp / "bad.md"
        bad.write_text(good.read_text(encoding="utf-8").replace("2027-01-15", "2026-99-99", 1), encoding="utf-8")
        pinned, unpinned = (lambda p: pp.file_sha256(p)[:16]), (lambda p: "0" * 16)
        for text, pin, refusal in ((pp._PREREGISTRATION_FILE, pinned, "status DRAFT"),
                                   (bad, pinned, "exactly one status"), (good, unpinned, "SOURCES"),
                                   (good, pinned, None)):
            for name, way in ways.items():
                with self.subTest(way=name, text=text.name, refusal=refusal), patch.object(pr, "_sources_pin", pin), \
                        patch.object(pp, "_PREREGISTRATION_FILE", text), patch.object(pr, "generate_dataset", generate):
                    with self.assertRaises((pr.Phase1RunError, pp.DecisionProvenanceError, _Crash)) as caught:
                        way()
                    # Only the approval opens the ways; without it none of them reaches the generator.
                    self.assertIs(isinstance(caught.exception, _Crash), refusal is None)
                    if refusal is not None:  # assertRegex refuses an empty pattern
                        self.assertRegex(str(caught.exception), refusal)
                shutil.rmtree(self.tmp / "switched", ignore_errors=True)

    def test_fields_are_verified_and_a_changed_value_is_refused(self):
        source = pr.T1Data()
        with patch.object(pp, "_PREREGISTRATION_FILE", _approve(self.tmp)), \
                patch.object(pr, "_sources_pin", lambda p: pp.file_sha256(p)[:16]):
            data = source.fields("triangle_dirichlet", 16, [900_000, 900_001])
        self.assertEqual(source.verify(data), {"integrity": True, "reproducible": True, "bitwise_identical": True})
        self.assertEqual(data["manifest"]["dataset_seed"], 1)
        self.assertEqual(source.digest(data), data["manifest"]["dataset_sha256"])
        data["uT"][0, 0] += 1e-3
        with self.assertRaisesRegex(pr.Phase1RunError, "verify_dataset"):
            source.verify(data)


@unittest.skipUnless(_HAS_BACKEND, "optional neuraloperator backend not installed (the manifest names 2.0.0)")
class TestDecisionShaped(_Base):
    """The registered decision path on synthetic numbers of the registered shapes."""

    def test_the_decision_is_made_and_verified_and_a_rehearsal_hides_it(self):
        plan = dataclasses.replace(_PLAN, final_seeds=(0, 1, 2, 3, 4), pairs=(("resolution_ood", 16),),
                                   test_samples=500, timed_samples=50, steps_grid=pp._DEFAULT_STEPS_GRID, epochs=1,
                                   audit_samples=0, throughput_batch=100)
        self.assertTrue(plan.decision_shaped)

        def curve(config, u0, truth, lattice):
            """The registered points measured on one input, labelled with the registered counts (saves minutes)."""
            points = pp.baseline_cost_accuracy_curve(config, u0[:1], truth[:1], lattice, refinements=(1, 2))
            return tuple(dataclasses.replace(p, sample_count=500, timed_samples=50) for p in points)

        with patch.object(pp, "registered_baseline_curve", curve), \
                patch.object(pr.Phase1Run, "_upper_bound", lambda *a: []):
            report = self.run_at(plan=plan).execute()
        self.assertEqual((report["status"], report["decisions"]["decision/resolution_ood_n16"]["exercised"]),
                         ("complete", "decide_preregistered"))
        # The same evidence as a registered run would write it, under today's DRAFT.
        run = self.run_at(plan=plan)
        run._open()
        run._selected = plan.grid[0]
        run.plan = copy.copy(plan)
        object.__setattr__(run.plan, "mode", "registered")
        out = run._decision("resolution_ood", 16, run.load("manifest"), 1.0)
        self.assertEqual(out["record"]["grade"], "draft")
        by_seed = out["seed_sensitivity"]
        self.assertGreater(by_seed["seed_t_upper"], float(np.exp(np.mean(np.log(by_seed["seed_mean_rel_l2"])))))
        self.assertEqual(set(by_seed["claims_with_seed_t_upper"]), {"equal_runtime", "equal_accuracy"})
        self.check_verification_recomputes_the_decision(run, out)
        self.assertEqual(out["record"]["provenance"]["preregistration_status"], "DRAFT")
        self.assertEqual(set(out["break_even_queries"]), {"one_training_run", "selection_and_all_seeds"})
        self.assertIsNone(out["standing_against_linear_maps"]["pod_ridge"])
        self.assertEqual(set(out["standing_against_linear_maps"]["exact_linear_map"]),
                         {"gino_more_accurate", "gino_faster"})
        pr._json_bytes(out)
        # A model that wins takes the other branches (claims, break-even): they must be storable, too.
        curve_error = sorted(p["mean_rel_l2"] for p in run.load("baseline/resolution_ood_n16"))[1]
        real = run.load

        def winning(name):
            body = copy.deepcopy(real(name))
            if name.startswith("test/"):
                body["rel_l2"] = [curve_error] * 500
            if name.startswith("latency/"):
                body["times_s"] = [[1e-9] * 10] * 50
            return body

        with patch.object(run, "load", winning):
            won = json.loads(pr._json_bytes(run._decision("resolution_ood", 16, real("manifest"), 1.0)))
        self.assertEqual(won["record"]["verdict"], "advantage")
        # The second bound has its own claims: seeds that spread can take the advantage away.
        with patch.object(run, "load", winning), patch.object(pp, "seed_t_upper", return_value=1e9):
            spread = run._decision("resolution_ood", 16, real("manifest"), 1.0)
        self.assertEqual(spread["record"]["verdict"], "advantage")
        self.assertEqual(set(spread["seed_sensitivity"]["claims_with_seed_t_upper"].values()), {False})
        self.assertIsInstance(won["break_even_queries"]["one_training_run"], int)
        self.assertGreaterEqual(won["break_even_queries"]["selection_and_all_seeds"],
                                won["break_even_queries"]["one_training_run"])


    def test_the_registered_branch_runs_as_a_whole_and_is_verified(self):
        """Mode "registered" from the first step to the report, on synthetic fields: no model sees T1 data."""
        plan = dataclasses.replace(_PLAN, final_seeds=(0, 1, 2, 3, 4), pairs=(("id", 32), ("resolution_ood", 16)),
                                   test_samples=500, timed_samples=50, steps_grid=pp._DEFAULT_STEPS_GRID, epochs=1,
                                   audit_samples=0, throughput_batch=100)
        object.__setattr__(plan, "mode", "registered")
        run = self.run_at(plan=plan)
        run.data = pr.SyntheticData()

        def curve(config, u0, truth, lattice):
            points = pp.baseline_cost_accuracy_curve(config, u0[:1], truth[:1], lattice, refinements=(1, 2),
                                                     protocol=pp.TimingProtocol(warmup=0, repeats=1))
            registered = pp.TimingProtocol()
            return tuple(dataclasses.replace(
                p, sample_count=500, timed_samples=50, warmup=registered.warmup, repeats=registered.repeats,
                timing_protocol_sha256=registered.digest()) for p in points)

        with patch.object(pp, "registered_baseline_curve", curve), patch.object(pr, "preflight", lambda *a: []), \
                patch.object(pr.Phase1Run, "_upper_bound", lambda *a: []):
            report = run.execute()
        self.assertEqual((report["status"], report["mode"]), ("complete", "registered"))
        for key in ("id_n32", "resolution_ood_n16"):
            record, seen = report["decisions"][f"decision/{key}"]["record"], report["coverage"][key]
            self.assertIn(record["verdict"], ("H0", "advantage"))
            self.assertEqual(seen["verdict"], record["verdict"])
            self.assertEqual([(name, r["evaluable"], r["claim"]) for name, r in seen["rules"].items()],
                             [(r["rule"], r["evaluable"], r["claim"]) for r in record["rules"]])
        self.assertEqual(set(report["ood_loss"]), {"resolution_ood_n16"})
        checked = pv.verify_run(run.dir)
        # Nothing is wrong but what makes this no registered result.
        expected = ["plan.json is not the preregistered plan", "the run started under status DRAFT",
                    "the run used synthetic-standard-normal data"]
        self.assertEqual([p for p in checked["problems"] if "uncommitted" not in p], expected)
        self.assertEqual(checked["decisions_recomputed"], 2)
        path = run.dir / "steps/ood_loss.json"
        body = json.loads(path.read_text(encoding="utf-8"))
        body["result"]["resolution_ood_n16"]["loss"] += 1e-9
        body["result_sha256"] = hashlib.sha256(pr._json_bytes(body["result"])).hexdigest()
        path.write_bytes(pr._json_bytes(body))
        self.assertIn("ood_loss: resolution_ood N=16 does not follow from the test errors",
                      pv.verify_run(run.dir)["problems"])

    def check_verification_recomputes_the_decision(self, run, out):
        steps = {name: run.load(name) for name in run._steps_done()}
        steps["decision/resolution_ood_n16"] = json.loads(pr._json_bytes(out))
        seeds = list(range(5))
        self.assertEqual(pv._decision(steps, "resolution_ood", 16, seeds), [])
        for name, change in (("test/resolution_ood_n16_seed3", lambda r: r["rel_l2"].__setitem__(7, 0.5)),
                             ("latency/resolution_ood_n16", lambda r: r["times_s"][0].__setitem__(0, 9.0)),
                             ("test/resolution_ood_n16_seed3", lambda r: r["sample_ids"].reverse())):
            forged = copy.deepcopy(steps)
            change(forged[name])
            with self.subTest(name=name):
                self.assertEqual(len(pv._decision(forged, "resolution_ood", 16, seeds)), 1)
        del steps["test/resolution_ood_n16_seed3"]
        self.assertRegex(pv._decision(steps, "resolution_ood", 16, seeds)[0], "missing")


@unittest.skipUnless(_HAS_BACKEND, "optional neuraloperator backend not installed")
class TestRealBackend(unittest.TestCase):
    def test_a_minimal_rehearsal_with_the_pinned_gino(self):
        plan = dataclasses.replace(_PLAN, grid=tuple(dataclasses.replace(g, width=4) for g in _GRID[:1]), epochs=1,
                                   train_pool=10, pairs=(("resolution_ood", 16),), test_samples=1, audit_samples=0)
        before = torch.get_num_threads()
        self.addCleanup(lambda: torch.set_num_threads(before))
        with tempfile.TemporaryDirectory() as tmp:
            report = pr.Phase1Run(Path(tmp) / "run", plan).execute()
        self.assertEqual(report["status"], "complete")
        audit = [n for n in report["steps_done"] if n.startswith("audit/")]
        self.assertEqual(len(audit), 2)

    def test_the_command_line_names_what_blocks_and_refuses_a_directory_in_the_repository(self):
        script = str(_ROOT / "scripts" / "run_phase1.py")
        check = subprocess.run([sys.executable, script, "--check"], capture_output=True, text=True)
        self.assertEqual(check.returncode, 1, check.stderr)
        self.assertIn("[BLOCKED] the preregistration is not approved: status DRAFT", check.stdout)
        self.assertNotIn("NUM_THREADS", check.stdout)  # the script sets them before NumPy
        self.assertNotIn("radius graph", check.stdout)  # 0 flips here
        inside = subprocess.run([sys.executable, script, "--mode", "rehearsal", "--output", str(_ROOT / "x")],
                                capture_output=True, text=True)
        self.assertEqual(inside.returncode, 2)
        self.assertFalse((_ROOT / "x").exists())


class TestVerifyAndStatus(_Base):
    """A finished directory passes; every single edit of it is found."""

    def finished(self) -> Path:
        self.assertEqual(self.run_at().execute()["status"], "complete")
        return self.tmp / "run"

    def rewrite(self, path: Path, change, *, seal: bool = False) -> None:
        body = json.loads(path.read_text(encoding="utf-8"))
        change(body)
        if seal:  # a forger who also renews the digest of the step
            body["result_sha256"] = hashlib.sha256(pr._json_bytes(body["result"])).hexdigest()
        path.write_bytes(pr._json_bytes(body))

    def test_a_finished_run_passes_and_every_edit_is_found(self):
        good = self.finished()
        report = pv.verify_run(good)
        self.assertEqual((report["problems"], report["complete"]), ([], True))
        self.assertEqual(report["steps"], len(_PLAN.step_names()))

        def edit_ledger(root, change):
            rows = [json.loads(line) for line in (root / "ledger.jsonl").read_text().splitlines()]
            (root / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in change(rows)))

        def shifted_clock(rows):
            for row in rows[10:]:
                row["time"] -= 3600.0
            return rows

        def early_test(rows):
            i = next(i for i, r in enumerate(rows) if r.get("step", "").startswith("test/"))
            return [rows[0], rows[i], *rows[1:i], *rows[i + 1:]]

        def late(rows):
            row = next(r for r in rows if r["event"] == "training_started")
            row["time"] -= 80 * 3600.0
            return rows

        test = "steps/test/id_n32_seed1.json"
        cases = {
            "edited after": lambda r: self.rewrite(r / test, lambda b: b["result"]["rel_l2"].__setitem__(0, 0.0)),
            "not the file the manifest names": lambda r: self.rewrite(
                r / test, lambda b: b["result"]["rel_l2"].__setitem__(0, 0.0), seal=True),
            "another plan": lambda r: self.rewrite(r / test, lambda b: b.update(plan_sha256="0" * 64)),
            "which the run does not record": lambda r: self.rewrite(r / test, lambda b: b.update(git_sha="0" * 40)),
            "unreadable": lambda r: (r / test).write_text("{"),
            "latency/id_n32: not timed on the first 1 inputs": lambda r: self.rewrite(
                r / "steps/latency/id_n32.json", lambda b: b["result"].update(sample_ids=[100_001]), seal=True),
            "latency/resolution_ood_n16: not timed": lambda r: self.rewrite(
                r / "steps/latency/resolution_ood_n16.json", lambda b: b["result"].pop("sample_ids"), seal=True),
            "latency/composite_ood_n32: not timed": lambda r: self.rewrite(
                r / "steps/latency/composite_ood_n32.json", lambda b: b["result"]["times_s"].append([1.0]), seal=True),
            "id_n32_seed1: missing": lambda r: (r / test).unlink(),
            "the validation errors select": lambda r: self.rewrite(
                r / "steps/selection.json",
                lambda b: b["result"].update(selected=({"G1", "G2"} - {b["result"]["selected"]}).pop()), seal=True),
            "weights of seed 1 are not": lambda r: (r / "weights/final_seed1.pt").write_bytes(
                (r / "weights/final_seed0.pt").read_bytes()),
            "weights of seed 0 are missing": lambda r: (r / "weights/final_seed0.pt").unlink(),
            "weights of seed 0 are not": lambda r: (r / "weights/final_seed0.pt").write_bytes(b"x"),
            "clock was set back": lambda r: edit_ledger(r, shifted_clock),
            "before the training": lambda r: edit_ledger(r, early_test),
            "started after the training budget": lambda r: edit_ledger(r, late),
            "finished more than once": lambda r: edit_ledger(r, lambda rows: rows + [
                next(x for x in rows if x["event"] == "step_finished")]),
            "no start in the ledger": lambda r: edit_ledger(r, lambda rows: [
                x for x in rows if x.get("step") != "data"]),
            "ledger.jsonl is missing": lambda r: (r / "ledger.jsonl").unlink(),
        }
        for i, (message, forge) in enumerate(cases.items()):
            with self.subTest(message=message):
                copy_ = self.tmp / f"forged{i}"
                shutil.copytree(good, copy_)
                forge(copy_)
                self.assertRegex("\n".join(pv.verify_run(copy_)["problems"]), message)
        self.assertEqual(pv.verify_run(good)["problems"], [])

    def test_a_registered_directory_needs_the_registered_plan_and_the_approval(self):
        root = self.finished()
        plan = json.loads((root / "plan.json").read_text())
        plan["plan"]["mode"] = "registered"
        (root / "plan.json").write_bytes(pr._json_bytes(plan))
        problems = "\n".join(pv.verify_run(root)["problems"])
        self.assertRegex(problems, "not the preregistered plan")
        self.assertRegex(problems, "started under status DRAFT")
        for status, found in (("APPROVED 2026-99-99", True), ("APPROVED 2027-01-15", False)):
            plan["preregistration"]["status"] = status
            (root / "plan.json").write_bytes(pr._json_bytes(plan))
            with self.subTest(status=status):
                self.assertIs(f"the run started under status {status}" in pv.verify_run(root)["problems"], found)

    def test_the_status_of_a_running_a_crashed_and_a_finished_run(self):
        with self.assertRaisesRegex(pr.Phase1RunError, "no plan.json"):
            pr.run_status(self.tmp)
        seen = []
        curve = pr.Phase1Run._curve

        def crash(run, *args):
            seen.append(pr.run_status(run.dir))
            raise _Crash

        with patch.object(pr.Phase1Run, "_curve", crash), self.assertRaises(_Crash):
            self.run_at().execute()
        self.assertEqual(curve, pr.Phase1Run._curve)
        self.assertEqual((seen[0]["current_step"], seen[0]["last_stop"]), ("baseline/id_n32", None))
        self.assertLess(seen[0]["last_sign_of_life_min"], 1.0)
        self.assertEqual(seen[0]["steps_total"], len(_PLAN.step_names()))
        later = pr.run_status(self.tmp / "run", now=self.ledger()[0]["time"] + 30 * 3600.0)
        self.assertAlmostEqual(later["phases"]["training"]["left_h"], 42.0, delta=0.1)
        self.assertLess(later["phases"]["measurement"]["left_h"], 0.0)
        report = self.run_at().execute()
        after = pr.run_status(self.tmp / "run")
        self.assertEqual((after["steps_done"], after["current_step"], after["last_stop"], after["starts"]),
                         (after["steps_total"], None, "complete", 2))
        self.assertEqual(sorted(report["steps_done"]), sorted(_PLAN.step_names()))
        self.assertEqual(self.started()[:3], _PLAN.step_names()[:3])


class TestSharingViolations(unittest.TestCase):
    """Another program holds a file for a moment (virus scanner, indexer)."""

    @staticmethod
    def error(winerror=None):
        exc = PermissionError(13, "denied")
        if winerror is not None:
            exc.winerror = winerror
        return exc

    def test_only_a_sharing_violation_is_tried_again_and_not_for_ever(self):
        waits = []
        action = Mock(side_effect=[self.error(5), self.error(32), "done"])
        self.assertEqual(retry_sharing_violation(action, sleep=waits.append), "done")
        self.assertEqual(waits, [0.01, 0.02])
        action = Mock(side_effect=self.error(5))
        with self.assertRaises(PermissionError):
            retry_sharing_violation(action, sleep=waits.append)
        self.assertEqual(action.call_count, 10)
        for exc in (self.error(), self.error(1224), FileNotFoundError()):
            action = Mock(side_effect=exc)
            with self.assertRaises(type(exc)):
                retry_sharing_violation(action, sleep=waits.append)
            self.assertEqual(action.call_count, 1)

    def test_a_checkpoint_a_step_and_the_ledger_survive_a_file_held_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            # On Windows a file that Python holds open cannot be replaced (WinError 5); elsewhere it can.
            target = Path(tmp) / "resume_last.pt"
            AtomicCheckpointWriter.save_torch_payload_atomic(target, {"step": 1})
            held = open(target, "rb")
            timer = threading.Timer(0.2, held.close)
            timer.start()
            AtomicCheckpointWriter.save_torch_payload_atomic(target, {"step": 2})
            timer.join()
            self.assertEqual(torch.load(target, weights_only=True)["step"], 2)

            replace, failures = os.replace, [self.error(32), self.error(5)]

            def flaky(source, destination):
                if failures:
                    raise failures.pop()
                replace(source, destination)

            with patch.object(os, "replace", flaky):
                pr._publish(Path(tmp) / "step.json", b"{}")
                failures += [self.error(33)]
                AtomicCheckpointWriter.save_torch_payload_atomic(target, {"step": 3})
            self.assertEqual(((Path(tmp) / "step.json").read_bytes(), failures), (b"{}", []))
            self.assertEqual(torch.load(target, weights_only=True)["step"], 3)

            opened = [self.error(32)]

            def busy(*args, **kwargs):
                if opened:
                    raise opened.pop()
                return open(*args, **kwargs)

            run = pr.Phase1Run(tmp, _PLAN)
            with patch.object(pr, "open", busy, create=True):
                run.log("start")
            self.assertEqual((len(run.events("start")), opened), (1, []))


class TestSupervisor(unittest.TestCase):
    def setUp(self) -> None:
        spec = importlib.util.spec_from_file_location("run_phase1_cli", _ROOT / "scripts" / "run_phase1.py")
        self.cli = importlib.util.module_from_spec(spec)
        path = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), path))
        spec.loader.exec_module(self.cli)

    def codes(self, *codes, argv=("--mode", "rehearsal", "--restarts", "2", "--output", "/x")):
        calls = []

        def run(command):
            calls.append(command[2:])
            return subprocess.CompletedProcess(command, codes[len(calls) - 1])

        with patch.object(self.cli.subprocess, "run", run), patch.object(self.cli.time, "sleep", lambda s: None):
            return self.cli.main(list(argv)), calls

    def test_a_death_is_restarted_and_a_result_or_refusal_is_not(self):
        code, calls = self.codes(5, -11, 0)
        self.assertEqual((code, len(calls)), (0, 3))
        self.assertEqual(calls[0], ["--mode", "rehearsal", "--output", "/x"])
        self.assertEqual(self.codes(0, argv=("--restarts=2", "--mode", "rehearsal", "--output", "/x"))[1], calls[:1])
        self.assertEqual(self.codes(5, 5, 5)[0], 5)
        for final in (0, 1, 2, 3, 4, 6):
            self.assertEqual(self.codes(final), (final, calls[:1]))

    def test_a_real_child_process_gets_the_arguments_and_its_refusal_comes_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            command = [sys.executable, str(_ROOT / "scripts" / "run_phase1.py"), "--restarts", "3",
                       "--mode", "registered", "--output", str(Path(tmp) / "run")]
            done = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertEqual(done.stderr.count("[REFUSED]"), 1)

    def test_a_run_whose_files_do_not_verify_is_not_reported_as_complete(self):
        report = dict.fromkeys(("mode", "data", "reason", "failed_runs", "starts", "selection_seed_repeats_bitwise"))
        report |= {"status": "complete", "step_seconds": {}}
        for problems, code in (([], 0), (["edited"], 6)):
            with patch.object(pr.Phase1Run, "execute", lambda run: report), \
                    patch.object(pv, "verify_run", lambda path: {"problems": problems}):
                self.assertEqual(self.cli.main(["--mode", "rehearsal"]), code)

    def test_an_unexpected_error_is_told_apart_from_a_refusal(self):
        for error, code in ((OSError("disk"), 5), (pr.Phase1RunError("no"), 1)):
            with patch.object(pr.Phase1Run, "execute", side_effect=error):
                self.assertEqual(self.cli.main(["--mode", "rehearsal"]), code)


class TestStoredPointsRoundTrip(unittest.TestCase):
    def test_a_curve_point_survives_the_step_file(self):
        lattice = triangle_hex_lattice(16)
        data = pr.SyntheticData().fields("triangle_dirichlet", 16, [1])
        point = pp.baseline_cost_accuracy_curve(HeatOperatorTaskConfig(), data["u0"], data["uT"], lattice,
                                                steps_grid=(1,))[0]
        row = json.loads(pr._json_bytes(point.to_dict()))
        self.assertEqual(pp.CostAccuracyPoint(**{**row, "wall_time_ci_s": tuple(row["wall_time_ci_s"])}), point)


if __name__ == "__main__":
    unittest.main()
