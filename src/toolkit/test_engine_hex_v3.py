"""
test_engine_hex_v3.py
=====================
Contract tests for ``src/hexantk_v3.py`` beside its own doctests and selftests:
failure records, the atomic writer, the JSON checkpoint manager, warm start,
the guarded training step and the GAOT/operator validation; and for its CI
gate ``scripts/engine_gate.py``.

Written on 2026-12-25 against the mutants the engine's own selftests and
``test_hex_timestep_contract`` let live (``scripts/operator_mutants.py
src/hexantk_v3``). The values of the timestep bounds and the NaN gates stay in
``test_hex_timestep_contract``. What the review found wrong in the engine was
corrected on the same day: ``_raw`` checkpoints refuse what JSON does not give
back, ``load_raw`` needs an expected kind, ``edge_index`` and
``boundary_mask`` are checked against their documented contract.

The engine is loaded by path (it is not a toolkit module).
"""

from __future__ import annotations

import contextlib
import dataclasses
import doctest
import enum
import importlib.util
import io
import json
import numbers
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

_ENGINE = Path(__file__).resolve().parents[1] / "hexantk_v3.py"
_spec = importlib.util.spec_from_file_location("hexantk_v3_engine_tests", _ENGINE)
assert _spec is not None and _spec.loader is not None
engine = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = engine  # dataclasses resolve their module while the classes are created
_spec.loader.exec_module(engine)


class _InTempDir(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.dir = Path(holder.name)

    def names(self, directory=None):
        return sorted(p.name for p in (directory or self.dir).iterdir())


class TestOwnTests(unittest.TestCase):
    """The engine's doctests and selftests, and that ``run_all_tests`` reports a failure."""

    def _run(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            return engine.run_all_tests(), out.getvalue()

    def test_doctests_and_every_selftest_pass(self):
        result = doctest.testmod(engine, verbose=False)
        self.assertEqual(result.failed, 0)
        self.assertGreater(result.attempted, 0)
        ok, text = self._run()
        self.assertIs(ok, True)
        # Every selftest the module defines is in the list that runs.
        defined = [name for name in vars(engine) if name.startswith("test_")]
        self.assertIn(f"Results: {len(defined)}/{len(defined)} PASS", text)

    def test_a_failing_or_raising_selftest_turns_the_run_red(self):
        def raises():
            raise AssertionError("broken")

        for broken in (lambda: False, raises):
            with mock.patch.object(engine, "test_module_hash_stable", broken):
                ok, text = self._run()
            self.assertIs(ok, False)
            self.assertIn("-> FAIL", text)
            self.assertNotIn("ALL TESTS PASSED", text)


class TestEngineGate(_InTempDir):
    """``scripts/engine_gate.py``, the required CI step: red for a broken engine and for a run that checks nothing."""

    _ENGINE = '''"""A stand-in engine."""
def double(x):
    """
    >>> double(2)
    4
    """
    return 2 * x
def run_all_tests():
    assert double(3) == 6
    return True
'''

    def _gate(self, engine_text, *options, **environment):
        root = self.dir / "repo"
        for folder in ("scripts", "src"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        gate = root / "scripts" / "engine_gate.py"
        gate.write_bytes((_ENGINE.parents[1] / "scripts" / "engine_gate.py").read_bytes())
        (root / "src" / "hexantk_v3.py").write_text(engine_text, encoding="utf-8")
        run = subprocess.run([sys.executable, "-B", *options, str(gate)], capture_output=True, text=True, timeout=60,
                             env={**os.environ, "PYTHONOPTIMIZE": "", **environment})
        return run.returncode, run.stdout

    def test_only_a_checked_engine_passes(self):
        code, out = self._gate(self._ENGINE)
        self.assertEqual((code, "doctests 1/1 | selftests_ok=True | overall=PASS" in out), (0, True), out)
        # the line it prints is what a reader of the CI log has: the counts in it are checked, not only the verdict
        for name, (broken, line) in {
            "doctest": (self._ENGINE.replace("    4\n", "    5\n"), "doctests 0/1 | selftests_ok=True"),
            "one of two doctests": (self._ENGINE.replace("    4\n", "    4\n    >>> double(1)\n    3\n"),
                                    "doctests 1/2 | selftests_ok=True"),
            "selftest": (self._ENGINE.replace("return True", "return False"), "doctests 1/1 | selftests_ok=False"),
            "no doctests": (self._ENGINE.replace(">>>", "..."), "doctests 0/0 | selftests_ok=True"),
        }.items():
            with self.subTest(broken=name):
                code, out = self._gate(broken)
                self.assertEqual((code, f"[ENGINE-GATE] {line} | overall=FAIL" in out), (1, True), out)

    def test_an_optimized_interpreter_is_refused(self):
        # -O strips every assert of the selftests, -OO the docstrings too: the gate passed with 0/0 doctests.
        for name, arguments in {"-O": (("-O",), {}), "-OO": (("-OO",), {}),
                                "environment": ((), {"PYTHONOPTIMIZE": "1"})}.items():
            with self.subTest(optimized_by=name):
                code, out = self._gate(self._ENGINE, *arguments[0], **arguments[1])
                self.assertEqual((code, "strips the asserts" in out), (1, True), out)


class TestFailureSignature(_InTempDir):
    def test_the_record_holds_every_field_in_a_directory_that_may_be_missing(self):
        signature = engine.FailureSignature(kind="Loss_Spike", step=12, locus="here", observable="x > y",
                                            replay_capsule="capsule.pt", timestamp="2026-12-25T00:00:00+00:00")
        target = self.dir / "a" / "b"
        for _ in range(2):                                        # a second record meets the directory
            path = signature.register(target)
        self.assertEqual(path, str(target / "failure_12_Loss_Spike.json"))
        self.assertEqual(json.loads(Path(path).read_text(encoding="utf-8")), {
            "kind": "Loss_Spike", "step": 12, "locus": "here", "observable": "x > y",
            "replay_capsule": "capsule.pt", "timestamp": "2026-12-25T00:00:00+00:00"})

    def test_a_missing_timestamp_is_the_current_time_in_utc(self):
        before = datetime.now(timezone.utc)
        stamp = datetime.fromisoformat(engine.FailureSignature("Unknown", 0, "l", "o").timestamp)
        self.assertEqual(stamp.utcoffset(), timedelta(0))
        self.assertTrue(before <= stamp <= datetime.now(timezone.utc))

    def test_an_unknown_kind_is_kept_with_a_warning_and_a_known_one_is_silent(self):
        with self.assertLogs(engine.logger, "WARNING") as caught:
            signature = engine.FailureSignature("Disk_Full", 1, "l", "o")
        self.assertEqual(signature.kind, "Disk_Full")
        self.assertIn("'Disk_Full' not in ALLOWED_KINDS", caught.output[0])
        self.assertEqual(engine.FailureSignature.ALLOWED_KINDS, {
            "NaN_or_Inf_Loss", "Loss_Spike", "CUDA_OOM", "Grad_Explosion", "Unknown"})
        for kind in engine.FailureSignature.ALLOWED_KINDS:
            with self.subTest(kind=kind), self.assertNoLogs(engine.logger, "WARNING"):
                engine.FailureSignature(kind, 1, "l", "o")


class TestAtomicWriter(_InTempDir):
    def setUp(self):
        super().setUp()
        self.writer = engine.AtomicCheckpointWriter()

    def test_the_bytes_are_on_disk_before_the_name_changes(self):
        # Write, flush and fsync the temporary file beside the target, only then os.replace: a crash
        # at any point leaves the old or the new file, never a truncated one.
        target = self.dir / "sub" / "x.bin"
        events = []
        real_fsync, real_replace = os.fsync, os.replace

        def fsync(fd):
            events.append(("fsync", os.fstat(fd).st_size))
            real_fsync(fd)

        def replace(source, destination):
            events.append(("replace", Path(source).parent, Path(source).name.startswith("x.bin."), destination))
            real_replace(source, destination)

        with mock.patch.object(engine.os, "fsync", fsync), mock.patch.object(engine.os, "replace", replace):
            self.writer.save_bytes_atomic(b"12345", target)
        self.assertEqual(events, [("fsync", 5), ("replace", target.parent, True, str(target))])
        self.assertEqual(target.read_bytes(), b"12345")
        self.writer.save_bytes_atomic(b"67", target)               # the directory and the file exist now
        self.assertEqual(target.read_bytes(), b"67")
        self.assertEqual(self.names(target.parent), ["x.bin"])

    def test_a_failed_write_keeps_the_old_file_and_reports_its_own_error(self):
        target = self.dir / "x.bin"
        target.write_bytes(b"old")
        with mock.patch.object(engine.os, "replace", side_effect=OSError("no replace")), \
                self.assertRaisesRegex(OSError, "no replace"):
            self.writer.save_bytes_atomic(b"new", target)
        self.assertEqual((target.read_bytes(), self.names()), (b"old", ["x.bin"]))

        def vanish(source, _):                                    # somebody cleaned the temporary file up already
            os.unlink(source)
            raise OSError("vanished")

        with mock.patch.object(engine.os, "replace", vanish), self.assertRaisesRegex(OSError, "vanished"):
            self.writer.save_bytes_atomic(b"new", target)
        self.assertEqual((target.read_bytes(), self.names()), (b"old", ["x.bin"]))

    def test_the_longest_names_have_room_for_a_temporary_file(self):
        folder = self.dir / ("\u00e4" * 60)
        for name in ("x" * 251 + ".bin", "\u4e2d" * 83 + ".bin"):     # 255 and 253 bytes
            with self.subTest(name=ascii(name)):
                try:
                    (self.dir / name).write_bytes(b"")
                except OSError:  # pragma: no cover - Windows without long paths
                    self.skipTest("no file names of 255 bytes here")
                os.unlink(self.dir / name)
                try:
                    self.writer.save_bytes_atomic(b"1", folder / name)
                    self.writer.save_bytes_atomic(b"2", folder / name)
                except OSError as refusal:
                    self.fail(f"the file fits, its temporary file does not: {type(refusal).__name__}")
                self.assertEqual((self.names(folder), (folder / name).read_bytes()), ([name], b"2"))
                os.unlink(folder / name)

    def test_torch_payloads_round_trip_and_name_a_missing_torch(self):
        import torch

        payload = {"w": torch.arange(5000.0), "epoch": 3}
        target = self.dir / "p.pt"
        self.writer.save_torch_payload_atomic(payload, target)
        loaded = torch.load(target, weights_only=True)
        self.assertTrue(torch.equal(loaded["w"], payload["w"]))
        self.assertEqual(loaded["epoch"], 3)
        with mock.patch.dict(sys.modules, {"torch": None}), self.assertRaisesRegex(ImportError, "requires PyTorch"):
            self.writer.save_torch_payload_atomic(payload, self.dir / "q.pt")
        self.assertEqual(self.names(), ["p.pt"])


class TestResumePayload(unittest.TestCase):
    _REQUIRED = {"checkpoint_type", "checkpoint_semantics", "version", "module_hash", "epoch", "global_step",
                 "model_state_dict", "optimizer_state_dict", "requires_trusted_load"}
    _OPTIONAL = {"scheduler_state_dict": "scheduler_state_dict", "grad_scaler_state_dict": "grad_scaler_state_dict",
                 "rng_states": "rng_states", "extra": "extra", "ema_state_dict": "ema_state_dict"}

    def _build(self, **more):
        return engine.build_resume_payload(model_state_dict={"w": 1}, optimizer_state_dict={"m": 2},
                                           epoch=np.int64(3), global_step=np.int64(4), **more)

    def test_a_part_is_present_exactly_when_it_was_given(self):
        plain = self._build()
        self.assertEqual(set(plain), self._REQUIRED)
        self.assertEqual((plain["checkpoint_type"], plain["checkpoint_semantics"], plain["version"]),
                         ("resume", "resume_full", engine.__version__))
        self.assertEqual((plain["model_state_dict"], plain["optimizer_state_dict"]), ({"w": 1}, {"m": 2}))
        self.assertEqual([type(plain[key]) for key in ("epoch", "global_step")], [int, int])
        for argument, key in self._OPTIONAL.items():
            with self.subTest(argument=argument):
                payload = self._build(**{argument: {}})            # an empty state is a state, not a missing one
                self.assertEqual(set(payload), self._REQUIRED | {key})
                self.assertEqual(payload[key], {})
                self.assertIs(payload["requires_trusted_load"], argument == "rng_states")


class TestBestPolicy(unittest.TestCase):
    def test_better_is_strictly_more_than_min_delta(self):
        for mode, sign in (("min", -1.0), ("max", 1.0)):
            policy = engine.BestCheckpointPolicy(mode=mode, min_delta=0.25)
            with self.subTest(mode=mode):
                self.assertIs(policy.is_better(1.0 + sign * 0.25, 1.0), False)
                self.assertIs(policy.is_better(1.0 + sign * 0.2500001, 1.0), True)
                self.assertIs(policy.is_better(1.0 - sign * 0.5, 1.0), False)
                self.assertIs(policy.is_better(1.0, None), True)
        default = engine.BestCheckpointPolicy()
        self.assertEqual((default.mode, default.min_delta), ("min", 1e-4))
        with self.assertRaisesRegex(ValueError, "mode must be 'min' or 'max'"):
            engine.BestCheckpointPolicy(mode="median")


class TestCheckpointManager(_InTempDir):
    def setUp(self):
        super().setUp()
        self.out = self.dir / "run" / "ckpt"
        self.manager = engine.CheckpointIntegrationManager(self.out)
        self.policy = engine.BestCheckpointPolicy(mode="min", min_delta=0.0)

    def _best(self, manager, value, **more):
        return manager.save_best_model_checkpoint_raw(
            **{"model_state_dict": {"w": [1.0]}, "metric_value": value, "metric_name": "loss", "epoch": 7,
               "policy": self.policy, **more})

    def test_best_payload_and_reports(self):
        engine.CheckpointIntegrationManager(self.out)              # an existing directory is fine
        report = self._best(self.manager, 1)
        path = str(self.out / "best_loss.json")
        self.assertEqual(report, {"saved": True, "path": path, "is_improvement": True, "best_metric": 1.0})
        expected = {"checkpoint_type": "best_model", "checkpoint_semantics": "best_model",
                    "version": engine.__version__, "module_hash": engine.module_hash(), "metric_name": "loss",
                    "metric_value": 1.0, "epoch": 7, "model_state_dict": {"w": [1.0]}}
        self.assertEqual(self.manager.load_raw(path, "best_model"), expected)
        self.assertEqual(self._best(self.manager, 2.0),
                         {"saved": False, "path": None, "is_improvement": False, "best_metric": 1.0})
        self.assertEqual(self.manager.load_raw(path, "best_model"), expected)     # the worse one wrote nothing
        self._best(self.manager, 0.5, extra={}, ema_state_dict={})
        loaded = self.manager.load_raw(path, "best_model")
        self.assertEqual((set(loaded) - set(expected), loaded["extra"], loaded["ema_state_dict"]),
                         ({"extra", "ema_state_dict"}, {}, {}))

    def test_every_metric_has_its_own_best(self):
        self._best(self.manager, 0.1)
        other = self._best(self.manager, 5.0, metric_name="nrmse", epoch=8)
        self.assertTrue(other["saved"])
        self.assertEqual(self.names(self.out), ["best_loss.json", "best_nrmse.json"])
        self.assertEqual((self.manager._best_metric, self.manager._best_epoch),
                         ({"loss": 0.1, "nrmse": 5.0}, {"loss": 7, "nrmse": 8}))

    def test_last_and_resume_are_distinct_kinds(self):
        last = self.manager.save_last_model_raw(model_state_dict={"w": [3.0]}, epoch=np.int64(9))
        self.assertEqual(last, {"saved": True, "path": str(self.out / "last.json")})
        self.assertEqual(self.manager.load_raw(last["path"], "last_model_only"), {
            "checkpoint_type": "last_model", "checkpoint_semantics": "last_model_only",
            "version": engine.__version__, "module_hash": engine.module_hash(), "epoch": 9,
            "model_state_dict": {"w": [3.0]}})
        with self.assertRaisesRegex(ValueError, "got 'last_model_only', expected 'resume_full'"):
            self.manager.load_raw(last["path"], "resume_full")
        payload = engine.build_resume_payload(model_state_dict={}, optimizer_state_dict={}, epoch=1, global_step=2)
        resume = self.manager.save_resume_raw(resume_payload=payload)
        self.assertEqual(resume, {"saved": True, "path": str(self.out / "resume_last.json")})
        self.assertEqual(self.manager.load_raw(resume["path"], "resume_full"), payload)
        with self.assertRaisesRegex(ValueError, "must be 'resume_full'"):
            self.manager.save_resume_raw(resume_payload={"model_state_dict": {}})

    def test_the_kind_of_a_file_is_not_left_unchecked_by_accident(self):
        last = self.manager.save_last_model_raw(model_state_dict={}, epoch=0)["path"]
        with self.assertRaisesRegex(TypeError, "expected_semantics"):
            self.manager.load_raw(last)
        self.assertEqual(self.manager.load_raw(last, None)["checkpoint_semantics"], "last_model_only")   # said so

    def test_another_rank_writes_nothing(self):
        worker = engine.CheckpointIntegrationManager(self.out, is_main_process=False)
        self.assertEqual(self._best(worker, 0.5), {"saved": False, "path": None, "is_improvement": False,
                                                   "best_metric": None, "reason": "not_main"})
        refused = {"saved": False, "reason": "not_main"}
        self.assertEqual(worker.save_last_model_raw(model_state_dict={}, epoch=0), refused)
        self.assertEqual(worker.save_resume_raw(resume_payload={"checkpoint_semantics": "resume_full"}), refused)
        self.assertEqual(self.names(self.out), [])


class TestRawCheckpointGivesBackWhatItWasGiven(_InTempDir):
    """The ``_raw`` files are JSON: what JSON does not give back is refused, on every rank, before anything changes."""

    NOT_JSON = {
        "numpy array": (np.zeros(3), r"\['w'\] is a numpy\.ndarray;"),
        "numpy float32": (np.float32(0.1), r"\['w'\] is a numpy\.float32;"),
        "numpy integer": (np.int64(3), r"\['w'\] is a numpy\.int64;"),
        "a set": ({1}, r"\['w'\] is a builtins\.set;"),
        "bytes": (b"x", r"\['w'\] is a builtins\.bytes;"),
        "deep inside": ([1.0, {"a": (2, [Path("x")])}], r"\['w'\]\[1\]\['a'\]\[1\]\[0\] is a pathlib"),
        "an integer key": ({"state": {0: 1.0}}, r"\['w'\]\['state'\] has the key 0 \(int\); .* give back '0'"),
        "a key None": ({None: 1.0}, r"\['w'\] has the key None \(NoneType\)"),
        "a key in a list": ([{1.5: 0}], r"\['w'\]\[0\] has the key 1.5 \(float\)"),
    }

    def _saves(self, manager):
        """The four places a state enters a ``_raw`` file by, and the name it has in the message."""
        def best(**state):
            return manager.save_best_model_checkpoint_raw(
                **{"model_state_dict": {}, "metric_value": 0.5, "metric_name": "loss", "epoch": 0,
                   "policy": engine.BestCheckpointPolicy(min_delta=0.0), **state})

        def resume(state):
            return manager.save_resume_raw(resume_payload=engine.build_resume_payload(
                model_state_dict={}, optimizer_state_dict=state, epoch=0, global_step=0))
        return {"model_state_dict": lambda state: best(model_state_dict=state),
                "extra": lambda state: best(extra=state), "ema_state_dict": lambda state: best(ema_state_dict=state),
                r"resume_payload\['optimizer_state_dict'\]": resume,
                "model_state_dict ": lambda state: manager.save_last_model_raw(model_state_dict=state, epoch=0)}

    def test_refused_on_every_rank_and_nothing_is_written_or_remembered(self):
        for main in (True, False):
            manager = engine.CheckpointIntegrationManager(self.dir / "out", is_main_process=main)
            for place, save in self._saves(manager).items():
                for name, (value, message) in self.NOT_JSON.items():
                    with self.subTest(main=main, place=place, value=name), \
                            self.assertRaisesRegex(TypeError, "^" + place.strip() + message):
                        save({"w": value})
            self.assertEqual(self.names(self.dir / "out"), [])
            self.assertEqual((manager._best_metric, manager._best_epoch), ({}, {}))

    def test_the_message_names_the_way_out(self):
        manager = engine.CheckpointIntegrationManager(self.dir)
        with self.assertRaisesRegex(TypeError, r"\.tolist\(\).*save_torch_payload_atomic"):
            manager.save_last_model_raw(model_state_dict={"w": np.zeros(3)}, epoch=0)

    def test_another_kind_of_payload_is_refused_on_every_rank(self):
        worker = engine.CheckpointIntegrationManager(self.dir, is_main_process=False)
        with self.assertRaisesRegex(ValueError, "semantics 'best_model', must be 'resume_full'"):
            worker.save_resume_raw(resume_payload={"checkpoint_semantics": "best_model"})

    def test_a_tensor_and_the_state_of_an_optimizer(self):
        try:
            import torch
        except ImportError:  # pragma: no cover - the CI installs it
            self.skipTest("needs torch")
        manager = engine.CheckpointIntegrationManager(self.dir)
        # its text had 433 letters, "..." instead of most of the 2000 weights
        with self.assertRaisesRegex(TypeError, r"^model_state_dict\['weight'\] is a torch\.Tensor;"):
            manager.save_last_model_raw(model_state_dict=dict(torch.nn.Linear(100, 20).state_dict()), epoch=0)
        # the keys of the state are parameter numbers: as strings torch loads them and finds no parameter
        parameter = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.SGD([parameter], lr=0.1, momentum=0.9)
        parameter.grad = torch.ones(1)
        optimizer.step()
        state = optimizer.state_dict()
        state["state"] = {number: {"momentum_buffer": entry["momentum_buffer"].tolist()}
                          for number, entry in state["state"].items()}
        payload = engine.build_resume_payload(model_state_dict={}, optimizer_state_dict=state, epoch=0, global_step=1)
        with self.assertRaisesRegex(TypeError, r"\['optimizer_state_dict'\]\['state'\] has the key 0 \(int\)"):
            manager.save_resume_raw(resume_payload=payload)
        self.assertEqual(self.names(), [])
        as_json = json.loads(json.dumps(state))              # what the file would have held
        optimizer.load_state_dict(as_json)
        self.assertEqual(dict(optimizer.state[parameter]), {})   # no error, and no momentum

    def test_whatever_is_accepted_comes_back(self):
        random = np.random.default_rng(20261225)

        def state(depth):
            kind = int(random.integers(0, 9 if depth else 7))
            if kind == 7:
                return [state(depth - 1) for _ in range(int(random.integers(0, 4)))]
            if kind == 8:
                return {f"k{n}": state(depth - 1) for n in range(int(random.integers(0, 4)))}
            return (None, True, int(random.integers(-2 ** 62, 2 ** 62)) * 2 ** 40, float(random.normal() * 1e-300),
                    -sys.float_info.max, "\u00e4\ud800\n\"", np.float64(random.random()))[kind]

        manager = engine.CheckpointIntegrationManager(self.dir)
        for _ in range(200):
            given = {"w": state(4), "v": state(4)}
            path = manager.save_last_model_raw(model_state_dict=given, epoch=0)["path"]
            self.assertEqual(manager.load_raw(path, "last_model_only")["model_state_dict"], given)
        # the one conversion: a tuple is a list
        path = manager.save_last_model_raw(model_state_dict={"betas": (0.9, 0.999)}, epoch=0)["path"]
        self.assertEqual(manager.load_raw(path, "last_model_only")["model_state_dict"], {"betas": [0.9, 0.999]})

    def _with_one_file_of_each_kind(self):
        """A manager with a best, a last and a resume file, and what must not change when a save is refused."""
        manager = engine.CheckpointIntegrationManager(self.dir)
        manager.save_best_model_checkpoint_raw(
            model_state_dict={"w": 1.0}, metric_value=1.0, metric_name="loss", epoch=3,
            policy=engine.BestCheckpointPolicy())       # worse than the 0.5 of _saves, which would replace it
        manager.save_last_model_raw(model_state_dict={"w": 1.0}, epoch=3)
        manager.save_resume_raw(resume_payload=engine.build_resume_payload(
            model_state_dict={"w": 1.0}, optimizer_state_dict={}, epoch=3, global_step=4))

        def everything():
            return ({path.name: path.read_bytes() for path in self.dir.iterdir()},
                    dict(manager._best_metric), dict(manager._best_epoch), dict(manager._name_of_file))
        self.assertEqual(sorted(everything()[0]), ["best_loss.json", "last.json", "resume_last.json"])
        return manager, everything

    def _assert_refused(self, values):
        """Every place refuses every value with its message, on every rank, and leaves files and best alone."""
        manager, everything = self._with_one_file_of_each_kind()
        before = everything()
        for main in (True, False):
            manager.is_main_process = main
            for place, save in self._saves(manager).items():
                for value, message in values:
                    with self.subTest(main=main, place=place, message=message):    # the text of a long int is refused
                        with self.assertRaisesRegex(ValueError, "^" + place.strip() + message):
                            save({"w": value})
                        self.assertEqual(everything(), before)

    def test_a_number_that_is_not_finite_is_refused_and_every_file_stays(self):
        finite_only = "; a JSON checkpoint holds finite numbers only$"
        self._assert_refused([
            case for number, text in ((float("nan"), "nan"), (float("inf"), "inf"), (float("-inf"), "-inf"),
                                      (np.float64("nan"), "nan"), (np.float64("-inf"), "-inf"))
            for case in ((number, rf"\['w'\] is {text}{finite_only}"),
                         ([0.5, 1, number], rf"\['w'\]\[2\] is {text}{finite_only}"),
                         ([{"a": (None, [number])}], rf"\['w'\]\[0\]\['a'\]\[1\]\[0\] is {text}{finite_only}"))])

    def test_a_character_split_into_two_is_refused_and_every_file_stays(self):
        split = " has a character split into two surrogates; JSON would give back one$"
        self._assert_refused([
            ("a\ud83d\ude00", r"\['w'\]" + split),
            ([1.0, "\ud83d\ude00"], r"\['w'\]\[1\]" + split),
            # both keys are the same text in the file: load_raw would refuse what was saved
            ({"\U0001f600": 1, "\ud83d\ude00": 2}, r"\['w'\]: the key '\\ud83d\\ude00'" + split)])

    def test_an_integer_that_some_limit_refuses_is_refused_and_every_file_stays(self):
        class Integer(int):
            """An int of another type, as an IntEnum member is one."""

        def said(bits):
            return rf" is an integer of {bits} bits; a JSON checkpoint holds at most 2126 \(640 digits\)$"
        self._assert_refused([
            case for number, bits in ((2 ** 2126, 2127), (-2 ** 2126, 2127), (10 ** 4300, 14285),
                                      (Integer(2 ** 2126), 2127))
            for case in ((number, r"\['w'\]" + said(bits)), ([0.5, number], r"\['w'\]\[1\]" + said(bits)),
                         ([{"a": (None, [number])}], r"\['w'\]\[0\]\['a'\]\[1\]\[0\]" + said(bits)))])

    def test_the_longest_integer_comes_back_under_every_limit(self):
        self.addCleanup(sys.set_int_max_str_digits, sys.get_int_max_str_digits())
        manager = engine.CheckpointIntegrationManager(self.dir)
        state = {"w": 2 ** 2126 - 1, "l": [1 - 2 ** 2126, 2 ** 2126 - 1]}
        for limit in (640, 4300, 0):                       # 640 is the lowest, 0 is none
            sys.set_int_max_str_digits(limit)
            with self.subTest(limit=limit):
                try:
                    path = manager.save_last_model_raw(model_state_dict=state, epoch=2 ** 2126 - 1)["path"]
                    loaded = manager.load_raw(path, "last_model_only")
                except ValueError as refusal:
                    self.fail(f"refused, though every limit reads it: {refusal}")
                self.assertTrue(loaded["model_state_dict"] == state and loaded["epoch"] == 2 ** 2126 - 1)

    def _counting(self, manager):
        """Every place a counter enters by: (its name, the call)."""
        def resume(**counter):
            return manager.save_resume_raw(resume_payload=engine.build_resume_payload(
                **{"model_state_dict": {}, "optimizer_state_dict": {}, "epoch": 0, "global_step": 0, **counter}))
        return [("epoch", lambda value: manager.save_last_model_raw(model_state_dict={}, epoch=value)),
                ("epoch", lambda value: manager.save_best_model_checkpoint_raw(
                    model_state_dict={}, metric_value=0.5, metric_name="loss", epoch=value,
                    policy=engine.BestCheckpointPolicy())),
                ("epoch", lambda value: resume(epoch=value)), ("global_step", lambda value: resume(global_step=value))]

    def test_a_counter_is_an_integer_or_refused_and_every_file_stays(self):
        manager, everything = self._with_one_file_of_each_kind()
        before = everything()
        for main in (True, False):
            manager.is_main_process = main
            for place, (name, save) in enumerate(self._counting(manager)):
                # int() made 1, 2, 2, 1 of the first four; nan raised on the main rank alone
                for value in (1.5, 2.0, "2", True, float("nan"), np.bool_(True), np.float64(2), None, [1]):
                    with self.subTest(main=main, place=place, value=repr(value)):
                        with self.assertRaisesRegex(TypeError, f"^{name} must be an integer, got "):
                            save(value)
                        self.assertEqual(everything(), before)
                with self.subTest(main=main, place=place), \
                        self.assertRaisesRegex(ValueError, f"^{name} is an integer of 2127 bits; "):
                    save(2 ** 2126)
                self.assertEqual(everything(), before)

    def test_a_counter_in_a_payload_made_by_hand(self):
        manager, everything = self._with_one_file_of_each_kind()
        before = everything()
        for main in (True, False):
            manager.is_main_process = main
            for name in ("epoch", "global_step"):
                payload = {"checkpoint_semantics": "resume_full", "epoch": 1, "global_step": 2}
                for value in (1.5, 2.0, "2", True, None, [1]):
                    with self.subTest(main=main, name=name, value=value), \
                            self.assertRaisesRegex(ValueError, f"^{name} must be an integer, got "):
                        manager.save_resume_raw(resume_payload={**payload, name: value})
                # as anywhere in a state: build_resume_payload converts it, the payload is not changed here
                with self.subTest(main=main, name=name), \
                        self.assertRaisesRegex(TypeError, rf"^resume_payload\['{name}'\] is a numpy\.int64;"):
                    manager.save_resume_raw(resume_payload={**payload, name: np.int64(3)})
            self.assertEqual(everything(), before)

    def test_every_kind_of_integer_counts_exactly(self):
        for value in (0, -1, np.int64(-3), np.uint64(2 ** 64 - 1), np.array(7), 2 ** 70):
            for place in range(4):
                manager = engine.CheckpointIntegrationManager(self.dir / "out")
                name, save = self._counting(manager)[place]
                with self.subTest(place=place, value=repr(value)):
                    try:
                        loaded = manager.load_raw(save(value)["path"], None)
                    except TypeError as refusal:
                        self.fail(f"an integer is refused: {refusal}")
                    self.assertEqual((loaded[name], type(loaded[name])), (int(value), int))
                    self.assertEqual([(best, type(best)) for best in manager._best_epoch.values()],
                                     [(int(value), int)] if place == 1 else [])

    def test_a_metric_name_that_is_no_file_name_everywhere_is_refused_and_every_file_stays(self):
        class Metric(str, enum.Enum):
            LOSS = "loss"                                  # JSON writes loss, the file was best_Metric.LOSS.json

        manager, everything = self._with_one_file_of_each_kind()
        before = everything()
        no_name = "is no part of a file name on every platform$"
        for main in (True, False):
            manager.is_main_process = main
            for name, kind, message in (
                    *((text, ValueError, no_name) for text in (
                        "", " ", "val/loss", "../x", "a/../../x", "a\\b", "a:b", "a*", "a?", 'a"', "<a", "a>", "a|b",
                        "a\x00", "a\nb", "\x1f", "\ud800", "a\udfff")),
                    *((text, ValueError, "has more than 255 bytes$") for text in (
                        "x" * 246, "\u00e4" * 123, "\U0001f6b2" * 62)),
                    *((value, TypeError, "must be a str, got ") for value in (5, None, True, Metric.LOSS))):
                with self.subTest(main=main, name=ascii(name)):
                    with self.assertRaisesRegex(kind, "^metric_name .*" + message):
                        manager.save_best_model_checkpoint_raw(
                            model_state_dict={}, metric_value=0.5, metric_name=name, epoch=0,
                            policy=engine.BestCheckpointPolicy())
                    self.assertEqual(everything(), before)

    def test_every_other_metric_name_is_its_file(self):
        # reserved on Windows, or cut there at the end: not between "best_" and ".json"
        names = ["CON", "nul", "loss.", "loss ", ".loss", "..", "val_h1", "\u00e4", "\U0001f6b2" * 3]
        try:
            (self.dir / ("x" * 255)).write_bytes(b"")
            os.unlink(self.dir / ("x" * 255))
            names += ["x" * 245, "\u4e2d" * 81]                 # the file name has 255 and 253 bytes
        except OSError:  # pragma: no cover - Windows without long paths
            pass
        manager = engine.CheckpointIntegrationManager(self.dir)
        for name in names:
            path = manager.save_best_model_checkpoint_raw(
                model_state_dict={}, metric_value=0.5, metric_name=name, epoch=0,
                policy=engine.BestCheckpointPolicy())["path"]
            with self.subTest(name=ascii(name)):
                self.assertEqual(manager.load_raw(path, "best_model")["metric_name"], name)
        self.assertEqual(self.names(), sorted(f"best_{name}.json" for name in names))

    def _best_as(self, manager, name, value=0.5, epoch=0):
        return manager.save_best_model_checkpoint_raw(
            model_state_dict={}, metric_value=value, metric_name=name, epoch=epoch,
            policy=engine.BestCheckpointPolicy())

    def test_a_second_name_of_one_file_is_refused_and_every_file_stays(self):
        for first, second in (
                ("loss", "Loss"), ("LOSS", "loss"),                      # Windows and macOS ignore case
                ("\u00e4", "a\u0308"), ("a\u0308", "\u00c4"),            # macOS ignores composition
                ("\u03c3", "\u03c2"), ("k", "\u212a"), ("stra\u00dfe", "STRASSE"),
                ("\u1fb3\u0301", "\u1fb4"),                              # the accents in another order
                ("loss", "lo\u200dss"), ("loss", "loss\ufe0f")):         # and some file systems what shows nothing
            for main in (True, False):
                manager = engine.CheckpointIntegrationManager(self.dir / "out", is_main_process=main)
                self._best_as(manager, first, 1.0)
                with self.subTest(main=main, first=ascii(first), second=ascii(second)):
                    for value in (0.5, 2.0):                             # better or worse, every rank says the same
                        with self.assertRaises(ValueError) as caught:
                            self._best_as(manager, second, value)
                        self.assertIn(f"metric_name {second!r} is the file of {first!r} ", str(caught.exception))
                    self.assertEqual(self._best_as(manager, first, 0.5)["saved"], main)      # the first name goes on
                    if main:
                        self.assertEqual(manager._best_metric, {first: 0.5})
                        self.assertEqual(manager.load_raw(manager.output_dir / f"best_{first}.json", "best_model")
                                         ["metric_name"], first)

    def test_names_of_different_files_stay_apart(self):
        names = ["loss", "loss2", "los", "l\u00f6ss", "lo-ss", "\u0131", "i", "\u00df", "s", "\u00e4", "a", "\uff21"]
        for main in (True, False):
            manager = engine.CheckpointIntegrationManager(self.dir / str(main), is_main_process=main)
            for value in (1.0, 0.5):
                for name in names:
                    try:
                        self.assertEqual(self._best_as(manager, name, value)["saved"], main)
                    except ValueError as refusal:
                        self.fail(f"a name with a file of its own is refused: {ascii(str(refusal))}")
        self.assertEqual(sorted(path.name for path in (self.dir / "True").iterdir()),
                         sorted(f"best_{name}.json" for name in names))

    def test_a_refused_call_takes_no_name(self):
        for main in (True, False):
            manager = engine.CheckpointIntegrationManager(self.dir / "out", is_main_process=main)
            for wrong in ({"value": float("nan")}, {"epoch": 1.5}):
                with self.assertRaises((TypeError, ValueError)):
                    self._best_as(manager, "Loss", **wrong)
            self.assertEqual(self._best_as(manager, "loss")["saved"], main)

    def test_no_file_system_here_joins_names_the_manager_keeps_apart(self):
        """The file system of this machine is the oracle: whatever it takes for one name has one identity."""
        letters = [chr(code) for code in (*range(0x41, 0x5b), *range(0x61, 0x7b), *range(0xa0, 0x250),
                                          *range(0x370, 0x530), *range(0x1e00, 0x2000), 0x2126, 0x212a, 0x212b)]
        directory = self.dir / "letters"
        directory.mkdir()
        joined = 0
        for letter in letters:
            path = directory / f"best_{letter}.json"
            if path.exists():                                            # never on a file system that keeps all apart
                joined += 1
                other = path.read_text(encoding="utf-8")
                self.assertEqual(engine._file_identity(other), engine._file_identity(letter), ascii((other, letter)))
            else:
                path.write_text(letter, encoding="utf-8")
        if os.name == "nt":
            self.assertGreater(joined, 26)

    def test_a_manager_knows_its_own_calls_only(self):
        """The limit named in the docstring: a new manager replaces what lies in the directory."""
        self._best_as(engine.CheckpointIntegrationManager(self.dir), "loss", 0.1)
        report = self._best_as(engine.CheckpointIntegrationManager(self.dir), "loss", 0.9)
        self.assertEqual((report["saved"], json.loads(Path(report["path"]).read_text())["metric_value"]), (True, 0.9))

    @staticmethod
    def _nested(levels, kind):
        """``levels`` containers, one in the other, around a number."""
        value = 1.0
        for _ in range(levels):
            value = {"list": [value], "tuple": (value,), "dict": {"a": value}}[kind]
        return value

    def test_a_state_nested_too_deeply_is_refused_and_every_file_stays(self):
        # with a raised limit the check of every rank passed and the encoder of the main rank alone refused
        self.addCleanup(sys.setrecursionlimit, sys.getrecursionlimit())
        sys.setrecursionlimit(8000)      # more costs memory without the guard: the path of the message grows by level
        ring = []
        ring.append(ring)
        self._assert_refused([
            (value, r".*\.\.\. is nested too deeply; a JSON checkpoint holds at most 200 levels$")
            for value in (*(self._nested(levels, kind) for levels in (200, 5000) for kind in ("list", "tuple", "dict")),
                          ring)])

    def test_the_deepest_state_comes_back(self):
        manager = engine.CheckpointIntegrationManager(self.dir)
        for kind in ("list", "dict"):
            state = {"w": self._nested(199, kind)}
            try:
                path = manager.save_last_model_raw(model_state_dict=state, epoch=0)["path"]
            except ValueError as refusal:
                self.fail(f"200 levels are refused: {refusal}")
            self.assertEqual(manager.load_raw(path, "last_model_only")["model_state_dict"], state)

    def test_the_name_of_the_metric_is_checked_like_a_state(self):
        manager, everything = self._with_one_file_of_each_kind()
        before = everything()
        for main in (True, False):
            manager.is_main_process = main
            with self.subTest(main=main), self.assertRaisesRegex(ValueError, "^metric_name is nan;"):
                manager.save_best_model_checkpoint_raw(
                    model_state_dict={}, metric_value=0.5, metric_name=float("nan"), epoch=0,
                    policy=engine.BestCheckpointPolicy())
        self.assertEqual(everything(), before)

    def test_a_resume_payload_that_is_no_object_is_refused_and_the_file_stays(self):
        manager, everything = self._with_one_file_of_each_kind()
        before = everything()
        for payload in ([], None, "resume_full", [("checkpoint_semantics", "resume_full")]):
            with self.subTest(payload=payload), \
                    self.assertRaisesRegex(TypeError, "^resume_payload must be a dict, got "):
                manager.save_resume_raw(resume_payload=payload)
        self.assertEqual(everything(), before)

    def test_every_finite_value_comes_back_to_the_bit(self):
        class Float(float):
            """A float of another type, as numpy.float64 is one."""

        state = {"floats": [0.0, -0.0, 0.1, 5e-324, -2.2250738585072014e-308, sys.float_info.max, 1.0, 1e16, 2.0 ** 53],
                 "integers": [0, -1, 2 ** 53 + 1, 10 ** 400], "words": [True, False, None],
                 "text": ["", "\u00e4", "\u4e2d", "\U0001f600", "\ud800", "\ude00\ud83d", "NaN", "\x00\n\"\\"],
                 "empty": [[], {}, [[]], {"": []}], "\u00e4\U0001f600\ud800": 1, "NaN": {"Infinity": -0.0}}
        manager = engine.CheckpointIntegrationManager(self.dir)
        resume = engine.build_resume_payload(model_state_dict=state, optimizer_state_dict=state, epoch=0, global_step=0)
        policy = engine.BestCheckpointPolicy()
        try:
            files = (
                (manager.save_last_model_raw(model_state_dict=state, epoch=0)["path"], ["model_state_dict"]),
                (manager.save_resume_raw(resume_payload=resume)["path"], ["model_state_dict", "optimizer_state_dict"]),
                (manager.save_best_model_checkpoint_raw(
                    model_state_dict=state, metric_value=-0.0, metric_name="m\u00e4", epoch=0, policy=policy,
                    extra=state, ema_state_dict=state)["path"], ["model_state_dict", "extra", "ema_state_dict"]))
        except ValueError as refusal:
            self.fail(f"refused, though JSON gives it back: {refusal}")
        for path, names in files:
            loaded = manager.load_raw(path, None)
            for name in names:
                with self.subTest(file=Path(path).name, name=name):   # == holds for -0.0 and 0.0, True and 1
                    self.assertEqual(ascii(loaded[name]), ascii(state))
        self.assertEqual((ascii(loaded["metric_value"]), loaded["metric_name"]), ("-0.0", "m\u00e4"))
        for value in (np.float64(0.1), np.float64(-0.0), Float(5e-324)):
            path = manager.save_last_model_raw(model_state_dict={"w": value, "l": [value]}, epoch=0)["path"]
            back = manager.load_raw(path, "last_model_only")["model_state_dict"]
            with self.subTest(value=repr(value)):
                self.assertEqual(ascii(back), ascii({"w": float(value), "l": [float(value)]}))


class TestLoadRefusesWhatNoSaveWrites(_InTempDir):
    """``load_raw`` reads what ``save_*_raw`` writes; a file changed by hand or by another program is refused."""

    KIND = '"checkpoint_semantics": "last_model_only"'

    def _load(self, text, expected="last_model_only"):
        path = self.dir / "x.json"
        path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
        return engine.CheckpointIntegrationManager(self.dir).load_raw(path, expected)

    def _assert_refused(self, text, message):
        for expected in ("last_model_only", None):         # None waives the kind of the file, nothing else
            with self.subTest(text=text, expected=expected):
                with self.assertRaises(Exception) as caught:
                    self._load(text, expected)
                self.assertIs(type(caught.exception), ValueError)
                self.assertRegex(str(caught.exception), message)

    def test_a_number_that_is_not_finite(self):
        for number, shown in (("NaN", "nan"), ("Infinity", "inf"), ("-Infinity", "-inf"), ("1e9999", "inf"),
                              ("-1e9999", "-inf"), ("1" + "0" * 400 + ".0", "inf")):
            for field, where in ((f'"v": {number}', "v"), (f'"v": [1.0, {number}]', r"v\[1\]"),
                                 (f'"v": {{"a": [{{"b": {number}}}]}}', r"v\['a'\]\[0\]\['b'\]")):
                self._assert_refused(f"{{{self.KIND}, {field}}}", f"^{where} is {shown}; .* finite numbers only$")

    def test_a_field_given_twice(self):
        for fields, name in (('"v": 1, "v": 2', "v"), ('"v": 1, "v": 1', "v"), ('"v": 1, "\\u0076": 2', "v"),
                             ('"v": {"a": 1, "b": 2, "b": 3}', "b"), ('"v": [{"a": {"c": [], "c": []}}]', "c"),
                             (self.KIND, "checkpoint_semantics")):
            self._assert_refused(f"{{{self.KIND}, {fields}}}", f"^duplicate field '{name}' in JSON checkpoint$")
        # the same name in two objects is no duplicate
        self.assertEqual(self._load(f'{{{self.KIND}, "v": {{"v": [{{"v": 1}}, {{"v": 2}}]}}}}')["v"],
                         {"v": [{"v": 1}, {"v": 2}]})

    def test_no_object_at_the_top(self):
        for text, kind in (("[]", "list"), ("null", "NoneType"), ("1", "int"), ("NaN", "float"), ("true", "bool"),
                           ('"last_model_only"', "str"), (f"[{{{self.KIND}}}]", "list")):
            self._assert_refused(text, f"^a JSON checkpoint is an object, got {kind}$")

    def test_an_integer_that_no_save_writes(self):
        self.assertEqual(self._load(f'{{{self.KIND}, "v": {2 ** 2126 - 1}}}')["v"], 2 ** 2126 - 1)
        for field, where in ((f'"v": {10 ** 640}', "v"), (f'"v": [1.0, {-10 ** 640}]', r"v\[1\]"),
                             (f'"epoch": {10 ** 640}', "epoch")):
            self._assert_refused(f"{{{self.KIND}, {field}}}", f"^{where} is an integer of 2127 bits; ")

    def test_a_nesting_that_no_save_writes(self):
        for levels in (201, 100000):                       # the second one is too deep for the decoder of Python
            for start, end in (("[", "]"), ('{"a": ', "}")):
                self._assert_refused(f'{{{self.KIND}, "v": {start * levels}1{end * levels}}}', "nested too deeply")

    def test_a_counter_that_no_save_writes(self):
        for name in ("epoch", "global_step"):
            self.assertEqual(self._load(f'{{{self.KIND}, "{name}": -1}}')[name], -1)
            for value in ("1.5", "2.0", '"2"', "true", "null", "[1]"):
                self._assert_refused(f'{{{self.KIND}, "{name}": {value}}}', f"^{name} must be an integer, got ")

    def test_the_file_is_utf_8_on_every_platform(self):
        def open_elsewhere(file, mode="r", *rest, encoding=None, **more):    # a platform whose default is not UTF-8
            return open(file, mode, *rest, encoding=encoding or (None if "b" in mode else "latin-1"), **more)

        with mock.patch.object(engine, "open", open_elsewhere, create=True):
            self.assertEqual(self._load(f'{{{self.KIND}, "v": "\u00e4\U0001f600"}}')["v"], "\u00e4\U0001f600")
        for broken in (b'{"v": "\xe4"}', b"", b"{"):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                self._load(broken, None)


class TestWarmstart(unittest.TestCase):
    def test_prefixes_change_only_the_start_of_a_name(self):
        state = {"module.enc.w": 1, "head.module.w": 2, "enc.module.enc.w": 3}
        payload = {"model_state_dict": state, "epoch": 4, "optimizer_state_dict": {}, "rng_states": {}}
        out = engine.load_partial_checkpoint_raw(payload, strip_prefixes=["module."], prefix_map={"enc.": "back."})
        self.assertEqual(out["model_state_dict"], {"back.w": 1, "head.module.w": 2, "back.module.enc.w": 3})
        self.assertEqual((out["action"], out["checkpoint_semantics"]), ("warmstart", "warmstart"))
        self.assertEqual(out["dropped_keys"], ["optimizer_state_dict", "rng_states"])
        self.assertIn("INTENTIONALLY dropped", out["warning"])
        self.assertEqual(list(state), ["module.enc.w", "head.module.w", "enc.module.enc.w"])
        self.assertEqual(engine.load_partial_checkpoint_raw(payload)["model_state_dict"], state)

    def test_a_missing_state_is_empty_and_another_type_is_refused(self):
        self.assertEqual(engine.load_partial_checkpoint_raw({})["model_state_dict"], {})
        with self.assertRaisesRegex(TypeError, "model_state_dict must be dict"):
            engine.load_partial_checkpoint_raw({"model_state_dict": [("w", 1)]})


def _real(as_integer_ratio):
    """A ``numbers.Real`` that is neither int, float nor Fraction, with the given ``as_integer_ratio``."""
    value = type("OtherReal", (), {"as_integer_ratio": as_integer_ratio})()
    numbers.Real.register(type(value))
    return value


class TestExactInputs(unittest.TestCase):
    """The timestep helpers refuse an operand for its own reason and use any other exact Real as given."""

    def _bounds(self, **changed):
        for function in (engine.hex_cfl_max_dt, engine.hex_positivity_max_dt):
            yield function, {"h": 1.0, "D_v": 1.0, "safety": 1.0, **changed}

    def test_refusals_name_the_operand_and_the_reason(self):
        def not_finite(_):
            raise OverflowError("no ratio")

        for value, reason in ((0, "must be > 0"), (0.0, "must be > 0"), (-1.0, "must be > 0"),
                              (float("nan"), "must be finite"), (float("inf"), "must be finite"),
                              # "$": the refusal after this one starts with the same words and adds the type
                              (np.float32("nan"), "has no exact rational representation$"),
                              (_real(not_finite), "has no exact rational representation$"),
                              (_real(lambda _: (1, 0)), "has no exact rational representation$"),
                              (_real(None), r"has no exact rational representation \(OtherReal\)$"),
                              ("1", "must be a real numeric scalar, got str"),
                              (np.bool_(True), "must be a real numeric scalar, got bool"),
                              (1 + 0j, "must be a real numeric scalar, got complex")):
            with self.subTest(value=repr(value), reason=reason):
                with self.assertRaisesRegex(ValueError, "^h " + reason):
                    engine.hex_laplacian_stencil_weight(value)
                for name in ("h", "D_v"):
                    for function, arguments in self._bounds(**{name: value}):
                        with self.assertRaisesRegex(ValueError, f"^{name} " + reason):
                            function(**arguments)

    def test_safety_is_in_the_half_open_unit_interval(self):
        for safety in (0, -0.5, 1.0000001, 2):
            for function, arguments in self._bounds(safety=safety):
                with self.subTest(function=function.__name__, safety=safety), \
                        self.assertRaisesRegex(ValueError, "safety must satisfy 0 < safety <= 1"):
                    function(**arguments)

    def test_the_stencil_weight_is_the_nearest_double(self):
        # A weight is no bound: it is rounded to nearest, up or down (the timestep bounds round toward zero).
        directions = set()
        for h in (0.1, 0.3, 0.7, 1.0, 1.1, 1.9, 3.0):
            exact = Fraction(2) / (3 * Fraction(h) ** 2)
            with self.subTest(h=h):
                self.assertEqual(engine.hex_laplacian_stencil_weight(h), float(exact))
            directions.add(Fraction(float(exact)) > exact)
        self.assertEqual(directions, {False, True})

    def test_another_exact_real_is_used_as_given(self):
        three_halves = _real(lambda _: (3, 2))
        for value in (three_halves, np.float32(1.5), np.longdouble(1.5)):
            with self.subTest(type=type(value).__name__):
                self.assertEqual(engine.hex_positivity_max_dt(value, 1.0), 0.5625)    # h^2 / 4
        self.assertEqual(engine.hex_cfl_max_dt(np.int64(3), np.uint8(1), safety=1), 3.0)
        self.assertEqual(engine.hex_cfl_max_dt(1.5, 1.0), engine.hex_cfl_max_dt(1.5, 1.0, safety=0.85))


class TestSafeTrainStep(_InTempDir):
    def _step(self, fn):
        return engine.safe_train_step(fn, global_step=6, failure_dir=self.dir)

    @staticmethod
    def _raising(error):
        def step():
            raise error
        return step

    def test_a_good_step_hands_loss_and_prediction_on(self):
        prediction = object()
        self.assertEqual(self._step(lambda: (np.float32(0.5), prediction)),
                         {"status": "ok", "loss": 0.5, "pred": prediction, "failure_signature": None})
        self.assertEqual(self.names(), [])

    def test_every_failure_is_returned_and_recorded(self):
        cases = {
            "inf": (lambda: (float("inf"), 1), "nan", "NaN_or_Inf_Loss", "Loss value: inf"),
            "-inf": (lambda: (float("-inf"), 1), "nan", "NaN_or_Inf_Loss", "Loss value: -inf"),
            "nan": (lambda: (float("nan"), 1), "nan", "NaN_or_Inf_Loss", "Loss value: nan"),
            "oom": (self._raising(RuntimeError("CUDA Out Of Memory")), "oom", "CUDA_OOM", "CUDA Out Of Memory"),
            "other": (self._raising(RuntimeError("shape")), "error", "Unknown", "shape"),
        }
        for name, (step, status, kind, observable) in cases.items():
            with self.subTest(case=name):
                result = self._step(step)
                signature = result.pop("failure_signature")
                self.assertEqual(result, {"status": status, "loss": None, "pred": None})
                self.assertEqual((signature.kind, signature.step, signature.locus, signature.observable),
                                 (kind, 6, "safe_train_step", observable))
                record = json.loads((self.dir / f"failure_6_{kind}.json").read_text(encoding="utf-8"))
                self.assertEqual(record, dataclasses.asdict(signature))

    def test_an_error_of_another_type_is_not_swallowed(self):
        with self.assertRaisesRegex(KeyError, "batch"):
            self._step(self._raising(KeyError("batch")))
        self.assertEqual(self.names(), [])


class TestGAOTConfig(unittest.TestCase):
    def test_a_single_other_field_is_no_paper_default(self):
        self.assertIs(engine.GAOTConfig().matches_paper_default(), True)
        for field, value in {"tokenization": "low_dim_projection", "latent_grid_shape": (64, 64),
                             "ball_radii_relative": (0.08, 0.16, 0.33), "geometry_embed_dim": 33, "patch_size": 8,
                             "vit_depth": 9, "vit_heads": 4, "vit_hidden_dim": 128}.items():
            with self.subTest(field=field):
                self.assertIs(engine.GAOTConfig(**{field: value}).matches_paper_default(), False)

    def test_radii_reach_the_whole_domain_and_strictly_increase(self):
        self.assertEqual(engine.GAOTConfig(n_scales=2, ball_radii_relative=(0.5, 1.0)).ball_radii_relative, (0.5, 1.0))
        for radii in ((0.5, 1.0000001), (0.0, 0.5), (-0.1, 0.5)):
            with self.subTest(radii=radii), self.assertRaisesRegex(ValueError, r"must be in \(0,1\]"):
                engine.GAOTConfig(n_scales=2, ball_radii_relative=radii)
        for radii in ((0.2, 0.2, 0.3), (0.1, 0.3, 0.2), (0.1, 0.2, 0.2)):
            with self.subTest(radii=radii), self.assertRaisesRegex(ValueError, "strictly increasing"):
                engine.GAOTConfig(ball_radii_relative=radii)
        with self.assertRaisesRegex(ValueError, "has length 2, expected 3"):
            engine.GAOTConfig(ball_radii_relative=(0.1, 0.2))

    def test_every_size_may_be_one(self):
        smallest = engine.GAOTConfig(latent_grid_shape=(1,), n_scales=1, ball_radii_relative=(1.0,), patch_size=1,
                                     geometry_embed_dim=1, vit_depth=1, vit_heads=1, vit_hidden_dim=1)
        self.assertEqual((smallest.dim(), smallest.matches_paper_default()), (1, False))

    def test_the_other_refusals_name_their_field_and_a_config_is_immutable(self):
        with self.assertRaisesRegex(ValueError, "tokenization must be one of"):
            engine.GAOTConfig(tokenization="grid")
        for shape in ((30, 32), (32, 30)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "not divisible by patch_size 4"):
                engine.GAOTConfig(latent_grid_shape=shape)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            engine.GAOTConfig().patch_size = 1


class TestOperatorContext(unittest.TestCase):
    """Every accepted shape passes and every refused one is refused for its own reason."""

    def _validate(self, kind="GINO", **fields):
        context = {"x": np.zeros((2, 10, 3)), "coords": np.random.default_rng(1).random((10, 2)), **fields}
        engine.OperatorContext(**context).validate(engine.OperatorType[kind])

    def test_accepted(self):
        per_sample = np.random.default_rng(2).random((2, 10, 2))
        config = engine.GAOTConfig()
        for name, fields in {
            "shared": {}, "GINOT": {"kind": "GINOT"}, "coords per sample": {"coords": per_sample},
            "not shared": {"kind": "GINOT", "coords": per_sample, "shared_geometry": False},
            "GNO": {"kind": "GNO", "edge_index": np.zeros((2, 0), dtype=int)},
            "first and last point": {"kind": "GNO", "edge_index": np.array([[0, 9], [9, 0]], dtype=np.int32)},
            "unsigned edges": {"kind": "GNO", "edge_index": np.array([[0], [9]], dtype=np.uint8)},
            "sdf per point": {"sdf": np.zeros(10)}, "sdf per sample": {"sdf": np.zeros((2, 10))},
            "mask per point": {"boundary_mask": np.zeros(10, dtype=bool)},
            "mask per sample": {"boundary_mask": np.zeros((2, 10), dtype=bool)},
            "GAOT": {"kind": "GAOT", "gaot_config": config},
            "GAOT per sample": {"kind": "GAOT", "gaot_config": config, "coords": per_sample},
            "a ball as large as the domain": {"kind": "GAOT", "gaot_config": engine.GAOTConfig(
                n_scales=2, ball_radii_relative=(0.5, 1.0))},
            # a diameter per sample is not estimated: no density, no warning
            "sparse per sample": {"kind": "GAOT", "coords": per_sample, "gaot_config": engine.GAOTConfig(
                n_scales=1, ball_radii_relative=(0.01,))},
        }.items():
            with self.subTest(case=name), self.assertNoLogs(engine.logger, "WARNING"):
                self._validate(**fields)

    def test_refused(self):
        config = engine.GAOTConfig()
        for message, cases in {
            "x must be 3D": [{"x": np.zeros((10, 3))}, {"x": np.zeros((2, 10, 3, 1))}],
            "coords 2D must have 10 points": [{"coords": np.zeros((9, 2))}],
            "2D coords implies shared_geometry=True": [{"kind": "GINOT", "shared_geometry": False}],
            "coords 3D shape must be": [{"coords": np.zeros((3, 10, 2))}, {"coords": np.zeros((2, 9, 2))}],
            "coords must be 2D or 3D, got 1D": [{"coords": np.zeros(10)}],
            "coords must be 2D or 3D, got 4D": [{"coords": np.zeros((2, 10, 2, 1))}],
            "GINO requires shared_geometry=True": [{"coords": np.zeros((2, 10, 2)), "shared_geometry": False}],
            "GNO requires edge_index": [{"kind": "GNO"}],
            r"edge_index must be \(2, E\)": [{"kind": "GNO", "edge_index": np.zeros(shape, dtype=int)}
                                             for shape in ((2,), (7, 2), (3, 2), (2, 4, 1))],
            "edge_index must have an integer dtype, got (float64|bool)": [
                {"kind": "GNO", "edge_index": np.zeros((2, 4), dtype=dtype)} for dtype in (float, bool)],
            # -1 would take the last point; the field is checked for every kind that carries it
            r"edge_index must lie in \[0, 10\), got \[-1, 0\]": [{"kind": "GNO", "edge_index": np.array([[0], [-1]])}],
            r"edge_index must lie in \[0, 10\), got \[0, 10\]": [{"edge_index": np.array([[0], [10]])}],
            "GAOT requires gaot_config": [{"kind": "GAOT"}],
            "coords dim=3 does not match": [{"kind": "GAOT", "gaot_config": config, "coords": np.zeros((10, 3))},
                                            {"kind": "GAOT", "gaot_config": config, "coords": np.zeros((2, 10, 3))}],
            "sdf 1D shape must be": [{"sdf": np.zeros(9)}],
            "sdf 2D shape must be": [{"sdf": np.zeros((3, 10))}, {"sdf": np.zeros((2, 9))}],
            "sdf must be 1D or 2D, got 3D": [{"sdf": np.zeros((2, 10, 1))}],
            "boundary_mask 1D shape must be": [{"boundary_mask": np.zeros(9, dtype=bool)}],
            "boundary_mask must be 1D or 2D, got 0D": [{"boundary_mask": np.array(True)}],
            "boundary_mask must be 1D or 2D, got 3D": [{"boundary_mask": np.zeros((2, 10, 2), dtype=bool)}],
            # as integers 0 and 1 would select the points 0 and 1
            "boundary_mask must have dtype bool, got (int64|float64)": [
                {"boundary_mask": np.zeros(10, dtype=dtype)} for dtype in (np.int64, float)],
            "boundary_mask 2D shape must be": [{"boundary_mask": np.zeros((3, 10), dtype=bool)},
                                               {"boundary_mask": np.zeros((2, 9), dtype=bool)}],
        }.items():
            for index, fields in enumerate(cases):
                with self.subTest(message=message, case=index), self.assertRaisesRegex(ValueError, message):
                    self._validate(**fields)

    def test_a_ball_with_too_few_points_warns_at_the_documented_density(self):
        # r_min * n / diameter with r_min relative to the diameter: below half a point per ball.
        for smallest, warns in ((0.049, True), (0.05, False)):
            config = engine.GAOTConfig(ball_radii_relative=(smallest, 0.16, 0.32))
            for scale in (0.01, 1.0, 100.0):                      # the density does not depend on the units
                line = np.column_stack([np.linspace(0.0, scale, 10), np.zeros(10)])
                with self.subTest(smallest=smallest, scale=scale):
                    if warns:
                        with self.assertLogs(engine.logger, "WARNING") as caught:
                            self._validate("GAOT", gaot_config=config, coords=line)
                        self.assertIn(f"smallest radius {smallest * scale:.4f} with 10 points", caught.output[0])
                    else:
                        with self.assertNoLogs(engine.logger, "WARNING"):
                            self._validate("GAOT", gaot_config=config, coords=line)

    def test_two_points_are_the_smallest_density(self):
        config = engine.GAOTConfig(n_scales=1, ball_radii_relative=(0.2,))
        with self.assertLogs(engine.logger, "WARNING"):
            self._validate("GAOT", x=np.zeros((2, 2, 3)), coords=np.array([[0.0, 0.0], [1.0, 0.0]]), gaot_config=config)

    def test_points_without_an_extent_have_no_density(self):
        config = engine.GAOTConfig(ball_radii_relative=(0.01, 0.16, 0.32))
        for x, coords in ((np.zeros((2, 10, 3)), np.ones((10, 2))), (np.zeros((2, 1, 3)), np.ones((1, 2)))):
            with self.subTest(points=len(coords)), self.assertNoLogs(engine.logger, "WARNING"):
                self._validate("GAOT", x=x, coords=coords, gaot_config=config)


if __name__ == "__main__":
    unittest.main()
