"""
test_hex_timestep_contract.py
=============================
Post-merge regression tests for PR #45 (hex L2 stability vs positivity).

Covers the Codex review threads on PR #45:
  * overflow/underflow of h*h must not yield inf/0.0 bounds (fail-closed);
  * returned timestep bounds never exceed the exact analytic boundary
    (rounded toward zero), checked against exact rational arithmetic;
  * the canonical spec carries the positivity contract h^2/(4 D);
  * README source anchors resolve to the code they quote.

The engine is loaded by path (it is not a toolkit module).
"""
from __future__ import annotations

import doctest
import hashlib
import importlib.util
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]


def _load_ci_local():
    """scripts/ci_local.py of THIS tree (logical_lines is shared with the CI parity guard)."""
    name = "ci_local_contract"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / "ci_local.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses resolve their module via sys.modules
        spec.loader.exec_module(module)
    return sys.modules[name]
_ENGINE = _ROOT / "src" / "hexantk_v3.py"
_spec = importlib.util.spec_from_file_location("hexantk_v3_contract", _ENGINE)
assert _spec is not None and _spec.loader is not None
engine = importlib.util.module_from_spec(_spec)
# dataclasses resolve their module via sys.modules during class creation
sys.modules[_spec.name] = engine
_spec.loader.exec_module(engine)


def _discovered_test_count(start_dir: Path) -> int:
    """Number of test cases ``unittest discover`` finds under ``start_dir``.

    A module that fails to import is not a test case: discover counts it as one
    placeholder and records the traceback in ``TestLoader.errors``. Comparing that
    count with the README would report a stale README instead of the real cause
    (e.g. torch missing: 336 instead of 971), so such modules fail here, named.
    """
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(start_dir), pattern="test_*.py", top_level_dir=str(start_dir))
    if loader.errors:
        raise AssertionError(
            f"{len(loader.errors)} test module(s) under {start_dir} did not import, so the count is not "
            "the tree's count (install the test dependencies, e.g. torch, before comparing):\n"
            + "\n".join(loader.errors))
    return suite.countTestCases()


def _exact_l2(h: float, d: float, safety: float = 1.0) -> Fraction:
    return Fraction(safety) * Fraction(h) ** 2 / (3 * Fraction(d))


def _exact_pos(h: float, d: float, safety: float = 1.0) -> Fraction:
    return Fraction(safety) * Fraction(h) ** 2 / (4 * Fraction(d))


class TestUnrepresentableBoundsRejected(unittest.TestCase):
    """Finite, valid inputs whose bound is not a finite positive binary64."""

    def test_cfl_overflow_rejected(self):
        with self.assertRaises(ValueError):
            engine.hex_cfl_max_dt(1e200, 1.0)

    def test_cfl_underflow_rejected(self):
        with self.assertRaises(ValueError):
            engine.hex_cfl_max_dt(1e-200, 1.0)

    def test_positivity_overflow_rejected(self):
        with self.assertRaises(ValueError):
            engine.hex_positivity_max_dt(1e200, 1.0)

    def test_positivity_underflow_rejected(self):
        with self.assertRaises(ValueError):
            engine.hex_positivity_max_dt(1e-200, 1.0)

    def test_stencil_weight_tiny_h_rejected(self):
        # before: ZeroDivisionError (not the documented ValueError contract)
        with self.assertRaises(ValueError):
            engine.hex_laplacian_stencil_weight(1e-200)

    def test_stencil_weight_huge_h_rejected(self):
        # before: silently 0.0
        with self.assertRaises(ValueError):
            engine.hex_laplacian_stencil_weight(1e200)

    def test_extreme_but_representable_is_exact(self):
        # h*h overflows binary64 in naive order, but h^2/D is representable.
        dt = engine.hex_positivity_max_dt(1e200, 1e200)
        self.assertTrue(0.0 < dt < float("inf"))
        self.assertLessEqual(Fraction(dt), _exact_pos(1e200, 1e200))


class TestBoundsRoundTowardZero(unittest.TestCase):
    """Returned dt must never exceed the exact rational bound."""

    CASE = (1.3865996863827346, 0.6157903110245121)  # from the review thread

    def test_review_case_positivity_centre_weight_nonnegative(self):
        h, d = self.CASE
        dt = engine.hex_positivity_max_dt(h, d)
        centre = 1 - 4 * Fraction(d) * Fraction(dt) / Fraction(h) ** 2
        self.assertGreaterEqual(centre, 0)

    def test_review_case_l2_not_above_exact(self):
        h, d = self.CASE
        self.assertLessEqual(Fraction(engine.hex_cfl_max_dt(h, d, 1.0)), _exact_l2(h, d))

    def test_random_scan_never_above_exact_and_within_one_ulp(self):
        rng = random.Random(20260927)
        for _ in range(5000):
            h = rng.uniform(1e-3, 1e3)
            d = rng.uniform(1e-3, 1e3)
            s = rng.choice([1.0, 0.85, rng.uniform(1e-3, 1.0)])
            for fn, exact_fn in ((engine.hex_positivity_max_dt, _exact_pos),
                                 (engine.hex_cfl_max_dt, _exact_l2)):
                got = fn(h, d, s)
                exact = exact_fn(h, d, s)
                self.assertLessEqual(Fraction(got), exact, (fn.__name__, h, d, s))
                # tight: the next representable value above is already > exact
                self.assertGreater(Fraction(float(np.nextafter(got, np.inf))), exact)


class TestExactFromGivenReal(unittest.TestCase):
    """Bounds are computed from the GIVEN numbers.Real, not from float(x)."""

    def _centre(self, h, d, dt) -> Fraction:
        return 1 - 4 * Fraction(d) * Fraction(dt) / Fraction(h) ** 2

    def test_int_above_2_53_centre_weight_nonnegative(self):
        # float(2**53 + 3) == 2**53 + 4: the old path bounded a larger h.
        h, d = 2**53 + 3, 1
        dt = engine.hex_positivity_max_dt(h, d)
        self.assertGreaterEqual(self._centre(h, d, dt), 0)
        self.assertLessEqual(Fraction(dt), _exact_pos(h, d))

    def test_fraction_inputs_centre_weight_nonnegative(self):
        h, d = Fraction(7, 3), Fraction(1, 7)
        dt = engine.hex_positivity_max_dt(h, d)
        self.assertGreaterEqual(self._centre(h, d, dt), 0)
        self.assertLessEqual(Fraction(engine.hex_cfl_max_dt(h, d, 1)), _exact_l2(h, d))

    def test_fraction_scan_never_above_exact_bound_of_given_inputs(self):
        rng = random.Random(20260927)
        for _ in range(3000):
            h = Fraction(rng.randint(1, 10**6), rng.randint(1, 10**6))
            d = Fraction(rng.randint(1, 10**6), rng.randint(1, 10**6))
            self.assertLessEqual(Fraction(engine.hex_positivity_max_dt(h, d)), _exact_pos(h, d))
            self.assertLessEqual(Fraction(engine.hex_cfl_max_dt(h, d, 1)), _exact_l2(h, d))

    def test_safety_just_above_one_rejected(self):
        # rounds to 1.0 in binary64 but is > 1 exactly
        with self.assertRaises(ValueError):
            engine.hex_positivity_max_dt(1.0, 1.0, Fraction(2**60 + 1, 2**60))

    def test_numpy_scalars_are_exact(self):
        h, d = np.float32(0.1), np.int64(3)
        dt = engine.hex_positivity_max_dt(h, d)
        self.assertLessEqual(Fraction(dt), Fraction(*h.as_integer_ratio()) ** 2 / (4 * 3))


class TestExactOperandsBeyondBinary64(unittest.TestCase):
    """Codex #47: operands are validated exactly; only the RESULT must be a
    finite positive binary64 (spec 5.2a)."""

    @staticmethod
    def _call(fn, *args):
        """Result or the raised ValueError, so a rejection fails by assertion."""
        try:
            return fn(*args)
        except ValueError as exc:
            return exc

    def test_huge_operands_that_cancel_give_exact_result(self):
        self.assertEqual(self._call(engine.hex_positivity_max_dt, 10**400, 10**800), 0.25)
        dt = self._call(engine.hex_cfl_max_dt, 10**400, 10**800, 1)
        self.assertIsInstance(dt, float)
        self.assertLessEqual(Fraction(dt), Fraction(1, 3))
        self.assertEqual(dt, engine.hex_cfl_max_dt(1.0, 1.0, 1.0))

    def test_tiny_operands_that_cancel_give_exact_result(self):
        h, d = Fraction(1, 10**400), Fraction(1, 10**800)
        self.assertEqual(self._call(engine.hex_positivity_max_dt, h, d), 0.25)

    def test_unrepresentable_result_still_raises(self):
        with self.assertRaises(ValueError):
            engine.hex_positivity_max_dt(10**400, 1)  # overflow
        with self.assertRaises(ValueError):
            engine.hex_positivity_max_dt(Fraction(1, 10**400), 1)  # underflow to 0
        with self.assertRaises(ValueError):
            engine.hex_laplacian_stencil_weight(Fraction(1, 10**200))  # overflow

    def test_invalid_operands_still_rejected(self):
        for bad in (float("nan"), float("inf"), -1, 0, Fraction(0), True, "1.0",
                    np.float64("nan"), np.float32("inf"), None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                engine.hex_positivity_max_dt(bad, 1.0)
        for bad_safety in (Fraction(10**400 + 1, 10**400), 0, float("nan")):
            with self.assertRaises(ValueError, msg=repr(bad_safety)):
                engine.hex_positivity_max_dt(1.0, 1.0, bad_safety)


class TestEngineNanGates(unittest.TestCase):
    """Issue #129: engine guards written as ``x < bound`` let NaN, inf and bool through.

    Every comparison with NaN is False, so ``min_delta < 0``, ``vit_depth < 1``
    and ``diam > 0`` passed NaN silently. Each guard below has a revert mutant in
    scripts/mutation_probe.py that names the test pinning it.
    """

    _NOT_FINITE = (float("nan"), float("inf"), float("-inf"), 10 ** 400)

    def test_min_delta_must_be_a_finite_real_at_least_zero(self):
        for bad in (*self._NOT_FINITE, True, False, "x", None, -1e-9, np.float64("nan")):
            with self.subTest(min_delta=bad), self.assertRaisesRegex(ValueError, "min_delta must be a finite"):
                engine.BestCheckpointPolicy(mode="min", min_delta=bad)
        for good in (0, 0.0, -0.0, 1e-4, Fraction(1, 10), np.float64(0.5), np.int64(2)):
            with self.subTest(min_delta=good):
                self.assertEqual(engine.BestCheckpointPolicy(mode="max", min_delta=good).min_delta, good)
        # is_better is unchanged: strict improvement by more than min_delta, first observation always better.
        policy = engine.BestCheckpointPolicy(mode="min", min_delta=0.1)
        self.assertTrue(policy.is_better(0.5, None))
        self.assertTrue(policy.is_better(0.39, 0.5))
        self.assertFalse(policy.is_better(0.45, 0.5))

    def _manager(self, directory: str, *, main: bool = True):
        return engine.CheckpointIntegrationManager(output_dir=directory, is_main_process=main)

    def _save(self, manager, value, epoch=0):
        return manager.save_best_model_checkpoint_raw(
            model_state_dict={"w": [1.0]}, metric_value=value, metric_name="loss", epoch=epoch,
            policy=engine.BestCheckpointPolicy(mode="min", min_delta=0.0))

    def test_non_finite_metric_is_refused_before_any_state_change(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            manager = self._manager(d)
            for bad in self._NOT_FINITE:
                with self.subTest(first_metric=bad), self.assertRaisesRegex(ValueError, "metric_value must be"):
                    self._save(manager, bad)
            # Before the fix a NaN first observation became the best and blocked every later one.
            self.assertEqual(sorted(Path(d).iterdir()), [])
            self.assertEqual(manager._best_metric, {})
            self.assertTrue(self._save(manager, 0.5)["saved"])
            with self.assertRaisesRegex(ValueError, "metric_value must be"):
                self._save(manager, float("nan"), epoch=1)
            self.assertEqual(manager._best_metric, {"loss": 0.5})
            report = self._save(manager, 0.4, epoch=2)
            self.assertTrue(report["saved"])
            self.assertEqual(report["best_metric"], 0.4)

    def test_non_finite_metric_is_refused_on_every_rank(self):
        # The guard runs before the rank check, so a non-main rank fails exactly where rank 0 does.
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            worker = self._manager(d, main=False)
            for bad in self._NOT_FINITE:
                with self.subTest(metric=bad), self.assertRaisesRegex(ValueError, "metric_value must be"):
                    self._save(worker, bad)
            self.assertEqual(self._save(worker, 0.5)["reason"], "not_main")

    def test_gaot_integer_fields_refuse_nan_inf_fractions_floats_and_bool(self):
        fields = ("geometry_embed_dim", "patch_size", "vit_depth", "vit_heads", "vit_hidden_dim", "n_scales")
        for name in fields:
            for bad in (float("nan"), float("inf"), 2.5, 8.0, True):
                with self.subTest(field=name, value=bad), self.assertRaisesRegex(TypeError, f"{name} must be an int"):
                    engine.GAOTConfig(**{name: bad})
            for bad in (0, -1):
                with self.subTest(field=name, value=bad), self.assertRaisesRegex(ValueError, f"{name} must be an int"):
                    engine.GAOTConfig(**{name: bad})
        for name in ("geometry_embed_dim", "patch_size", "vit_depth", "vit_heads", "vit_hidden_dim"):
            with self.subTest(field=name, value="np.int64"):
                self.assertEqual(getattr(engine.GAOTConfig(**{name: np.int64(4)}), name), 4)
        self.assertEqual(engine.GAOTConfig(n_scales=np.int64(3)).n_scales, 3)

    def test_gaot_latent_grid_shape_needs_positive_int_entries(self):
        with self.assertRaisesRegex(ValueError, "latent_grid_shape must not be empty"):
            engine.GAOTConfig(latent_grid_shape=())
        # (0, 32) and (-4, 32) passed the divisibility test before (0 % 4 == 0, -4 % 4 == 0).
        for bad in ((0, 32), (-4, 32)):
            with self.subTest(shape=bad), self.assertRaisesRegex(ValueError, "latent_grid_shape entries"):
                engine.GAOTConfig(latent_grid_shape=bad)
        for bad in ((32.0, 32), (True, 32), (float("nan"), 32)):
            with self.subTest(shape=bad), self.assertRaisesRegex(TypeError, "latent_grid_shape entries"):
                engine.GAOTConfig(latent_grid_shape=bad)
        self.assertEqual(engine.GAOTConfig(latent_grid_shape=(np.int64(16), 16, 16)).dim(), 3)

    def test_gaot_radii_refuse_bool_and_non_real(self):
        for bad in ((0.08, 0.16, True), (0.08, 0.16, "0.32")):
            with self.subTest(radii=bad), self.assertRaisesRegex(TypeError, "ball_radii_relative entries"):
                engine.GAOTConfig(ball_radii_relative=bad)
        for bad in ((0.08, 0.16, float("nan")), (0.08, 0.16, float("inf")), (0.0, 0.16, 0.32)):
            with self.subTest(radii=bad), self.assertRaisesRegex(ValueError, "ball_radii_relative entries"):
                engine.GAOTConfig(ball_radii_relative=bad)

    def test_gaot_coords_with_non_finite_diameter_fail_closed(self):
        rng = np.random.default_rng(129)
        coords = rng.random((100, 2))
        context = dict(x=np.zeros((2, 100, 3)), shared_geometry=True, gaot_config=engine.GAOTConfig())
        engine.OperatorContext(coords=coords, **context).validate(engine.OperatorType.GAOT)  # positive control
        for bad in (float("nan"), float("inf"), float("-inf")):
            poisoned = coords.copy()
            poisoned[17, 1] = bad
            with self.subTest(coordinate=bad), self.assertRaisesRegex(ValueError, "non-finite domain diameter"):
                engine.OperatorContext(coords=poisoned, **context).validate(engine.OperatorType.GAOT)


class TestDocsContract(unittest.TestCase):
    def test_agents_quoted_hook_anchor_resolves(self):
        agents = (_ROOT / "AGENTS.md").read_text(encoding="utf-8")
        m = re.search(r"Shape-Validierung \(src/hexantk_v3\.py:(\d+)-(\d+)\)", agents)
        self.assertIsNotNone(m)
        lines = _ENGINE.read_text(encoding="utf-8").splitlines()
        a, b = int(m.group(1)), int(m.group(2))
        self.assertIn("This config is a FUTURE-EXTENSION HOOK", lines[a - 1])
        self.assertIn("GAOT-ready.", "\n".join(lines[a - 1:b]))

    def test_readme_toolkit_counts_current(self):
        readme = (_ROOT / "README.md").read_text(encoding="utf-8")
        m = re.search(r"(\d+) Module \+ (\d+) Testmodule", readme)
        self.assertIsNotNone(m)
        toolkit = _ROOT / "src" / "toolkit"
        tests = [p for p in toolkit.glob("test_*.py")]
        modules = [p for p in toolkit.glob("*.py")
                   if not p.name.startswith("test_") and p.name != "__init__.py"]
        self.assertEqual((int(m.group(1)), int(m.group(2))), (len(modules), len(tests)))

    def test_spec_contains_positivity_contract(self):
        spec = (_ROOT / "spec" / "HexaNTK_Review_Gehaertet.md").read_text(encoding="utf-8")
        self.assertIn("h²/(4Dᵥ)", spec)
        self.assertIn("hex_positivity_max_dt", spec)

    def test_readme_quoted_hook_anchor_resolves(self):
        readme = (_ROOT / "README.md").read_text(encoding="utf-8")
        m = re.search(r'GAOT-ready\." — `src/hexantk_v3\.py:(\d+)-(\d+)`', readme)
        self.assertIsNotNone(m)
        lines = _ENGINE.read_text(encoding="utf-8").splitlines()
        a, b = int(m.group(1)), int(m.group(2))
        block = "\n".join(lines[a - 1:b])
        self.assertIn("This config is a FUTURE-EXTENSION HOOK", lines[a - 1])
        self.assertIn("GAOT-ready.", block)

    # Codex review #46 (PRRT_kwDOSwvSC86m2eeU): after merging main the README
    # still said 378 unit tests while 409 ran. Every count the README states
    # about the current tree is pinned to the tree itself; a reworded or
    # removed statement fails here too (each must be found exactly once).

    def _readme_counts(self, pattern: str) -> list:
        readme = (_ROOT / "README.md").read_text(encoding="utf-8")
        found = re.findall(pattern, readme)
        self.assertEqual(len(found), 1, f"README: {pattern!r} found {len(found)}x")
        return [int(x) for x in (found[0] if isinstance(found[0], tuple) else (found[0],))]

    def test_readme_unit_test_count_current(self):
        n = _discovered_test_count(_ROOT / "src" / "toolkit")
        for pattern in (r"\| Toolkit-Tests \|[^\n]*\| (\d+) Tests, ",
                        r"# (\d+) Unit-Tests \(",
                        r"Toolkit-Unit-Tests \((\d+), Stand"):
            with self.subTest(pattern=pattern):
                self.assertEqual(self._readme_counts(pattern), [n])

    def test_readme_provenance_counts_current(self):
        toolkit = [p for p in (_ROOT / "src" / "toolkit").iterdir()
                   if p.is_file() and p.name != "__init__.py"]
        spec = [p for p in (_ROOT / "spec").iterdir() if p.is_file()]
        self.assertEqual(self._readme_counts(r"(\d+) Toolkit- \+ (\d+) Spec-Eintraege"),
                         [len(toolkit), len(spec)])

    def test_readme_doctest_count_current(self):
        n = sum(len(t.examples) for t in doctest.DocTestFinder().find(engine))
        self.assertEqual(self._readme_counts(r"\| (\d+)/\d+ Doctests"), [n])
        self.assertEqual(self._readme_counts(r"# (\d+) Doctests \+"), [n])

    def test_readme_mutant_count_current(self):
        path = _ROOT / "scripts" / "mutation_probe.py"
        spec = importlib.util.spec_from_file_location("mutation_probe_count", path)
        assert spec is not None and spec.loader is not None
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        self.assertEqual(self._readme_counts(r"\| \d+/(\d+) Mutanten getoetet"), [len(probe.MUTANTS)])
        self.assertEqual(self._readme_counts(r"optional: (\d+) Mutanten"), [len(probe.MUTANTS)])

    def _probe(self):
        path = _ROOT / "scripts" / "mutation_probe.py"
        spec = importlib.util.spec_from_file_location("mutation_probe_static", path)
        assert spec is not None and spec.loader is not None
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        return probe

    def test_every_mutant_is_statically_valid(self):
        # PR #102: 40ff255 removed _scaler_active() while a mutant still called it; the
        # full probe counted that AttributeError as a kill. Checked here in the unit gate,
        # without running a single mutant: each site occurs once, the mutated module
        # parses, and every self.<name> of a replacement exists in its module.
        probe = self._probe()
        problems = []
        for i, m in enumerate(probe.MUTANTS, 1):
            path = (_ROOT if "/" in m.module else _ROOT / "src" / "toolkit") / m.module
            text = path.read_text(encoding="utf-8")
            if probe.occurrences(text, m.original) != 1:
                problems.append(f"M{i:02d} {m.module}: site found {probe.occurrences(text, m.original)} times")
                continue
            reason = probe.static_invalid(text, m)
            if reason is not None:
                problems.append(f"M{i:02d} {m.module}: {reason}")
        self.assertEqual(problems, [])

    def test_static_invalid_catches_the_40ff255_case(self):
        probe = self._probe()
        module = "class R:\n    def _check(self):\n        if self._scaler_backoff:\n            return 1\n"
        stale = probe.Mutant("runner_hex_v3.py", "        if self._scaler_backoff:\n",
                             "        if self._scaler_active():\n", "t")
        self.assertIn("self._scaler_active", probe.static_invalid(module, stale))
        real = probe.Mutant("runner_hex_v3.py", "        if self._scaler_backoff:\n", "        if False:\n", "t")
        self.assertIsNone(probe.static_invalid(module, real))
        unparsable = probe.Mutant("runner_hex_v3.py", "            return 1\n", "", "t")
        self.assertIn("does not parse", probe.static_invalid(module, unparsable))
        defined = "class R:\n    def _a(self):\n        return self._b()\n    def _b(self):\n        return 0\n"
        call = probe.Mutant("runner_hex_v3.py", "        return self._b()\n", "        return self._a()\n", "t")
        self.assertIsNone(probe.static_invalid(defined, call))  # a def counts as defined

    def test_static_invalid_catches_a_removed_module_level_helper(self):
        # 2026-11-24: the self.<name> rule misses a stale FREE helper (the 40ff255 case without
        # "self."): its NameError would also have counted as a kill. Measured before adding the
        # rule: no mutant of main (267) or of #112 (289) introduces a new undefined name (ruff F821).
        probe = self._probe()
        module = ("import math\n\ndef _helper(x):\n    return x\n\n"
                  "def check(x, scale):\n    y = abs(x)\n    if y > 1:\n        return _helper(y)\n"
                  "    return _later(y) * scale\n\ndef _later(z):\n    return math.sqrt(z)\n")
        site = "        return _helper(y)\n"
        stale = probe.Mutant("runner_hex_v3.py", site, "        return _removed_helper(y)\n", "t")
        reason = probe.static_invalid(module, stale)
        self.assertIsNotNone(reason)
        self.assertIn("_removed_helper", reason)
        # negative controls: names that do resolve are no reason
        for ok in ("        return _later(y)\n",          # module-level def further down
                   "        return max(y, scale)\n",       # builtin and parameter
                   "        return math.floor(y)\n",       # imported module
                   "        return y\n"):                  # local
            with self.subTest(replacement=ok):
                self.assertIsNone(probe.static_invalid(module, probe.Mutant("runner_hex_v3.py", site, ok, "t")))
        # a name the module already leaves unresolved is not blamed on the mutant
        broken = module.replace("    return _later(y) * scale\n", "    return _absent(y) * scale\n")
        harmless = probe.Mutant("runner_hex_v3.py", site, "        return y\n", "t")
        self.assertIsNone(probe.static_invalid(broken, harmless))

    def test_run_mutant_reports_a_stale_mutant_invalid_without_running(self):
        # Merge of #103 onto main (killed_by/expect, 2026-11-10): run_mutant_detail returns
        # (verdict, killed_by); the static early exit must return the same shape, otherwise
        # run_mutant() yields "I" and main() cannot unpack it. Uses a real catalogue site
        # with a replacement that calls an undefined helper: no test may run, no byte changes.
        probe = self._probe()
        stale = path = None
        for site in probe.MUTANTS:  # first site where the replacement parses: the undefined-name rule decides
            path = (_ROOT if "/" in site.module else _ROOT / "src" / "toolkit") / site.module
            indent = site.original[: len(site.original) - len(site.original.lstrip())]
            candidate = probe.Mutant(site.module, site.original,
                                     f"{indent}self._no_such_helper_hx103()\n", "no.such.TestClass")
            reason = probe.static_invalid(path.read_text(encoding="utf-8"), candidate)
            if reason is not None and "self._no_such_helper_hx103" in reason:
                stale = candidate
                break
        self.assertIsNotNone(stale)
        before = path.read_bytes()
        self.assertEqual(probe.run_mutant_detail(stale), ("INVALID", []))
        self.assertEqual(probe.run_mutant(stale), "INVALID")
        self.assertEqual(path.read_bytes(), before)

    def test_readme_engine_line_count_current(self):
        readme = (_ROOT / "README.md").read_text(encoding="utf-8")
        m = re.search(r"`src/hexantk_v3\.py` \((\d+) Zeilen;", readme)
        self.assertIsNotNone(m)
        n = len(_ENGINE.read_text(encoding="utf-8").splitlines())
        self.assertEqual(int(m.group(1)), n)

    # Gesamtbericht 2026-10-27 (HXB-01): the README Phase-0 table said p = 1.997 for
    # hex-heat-torus while the bound PASS record holds 1.99648 (correctly rounded 1.996).
    # Every p and GCI_fine cell of the table is pinned to that record, per case name.
    _PHASE0_RECORD = "results/2026-10-12_phase0_reference_i1-v2.json"

    def test_readme_phase0_table_matches_bound_record(self):
        readme = (_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"`{self._PHASE0_RECORD}`", readme)
        studies = json.loads((_ROOT / self._PHASE0_RECORD).read_text(encoding="utf-8"))["studies"]
        cases = ("hex-heat-tri", "hex-heat-torus", "hex-mms-tri")
        self.assertEqual(sorted(studies), sorted(cases))
        for case in cases:
            with self.subTest(case=case):
                rows = re.findall(
                    r"^\| `" + re.escape(case) + r"` \|[^\n]*?\| (\d\.\d{3}) / (\d\.\d{3}) \| "
                    r"(\d\.\de-\d+) / [^|\n]+\|", readme, flags=re.MULTILINE)
                self.assertEqual(len(rows), 1, f"README Phase-0 row for {case}: {len(rows)} found")
                p_fine, p_coarse, gci_fine = rows[0]
                study = studies[case]
                self.assertEqual(p_fine, f"{study['celik_fine']['observed_order']:.3f}")
                self.assertEqual(p_coarse, f"{study['celik_coarse']['observed_order']:.3f}")
                self.assertEqual(gci_fine, f"{study['celik_fine']['gci_fine']:.1e}".replace("e-0", "e-"))

    # Gesamtbericht 2026-10-27 (HXB-09): the engine was kept out of the lint gate while
    # its canonical home was open (Issue #74). Issue #74 decided it: this repo is
    # canonical, edits land here first, so `ruff check src` must see the engine. Every
    # place ruff reads an exclusion from is checked, not only the one that held it.
    def test_engine_is_inside_the_lint_gate(self):
        import fnmatch
        import tomllib
        engine = "src/hexantk_v3.py"
        for name in ("ruff.toml", ".ruff.toml", "src/ruff.toml", "src/.ruff.toml", "src/pyproject.toml"):
            with self.subTest(config=name):
                self.assertFalse((_ROOT / name).exists(), f"{name} would override pyproject.toml for ruff")
        ruff = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8")).get("tool", {}).get("ruff", {})
        lint = ruff.get("lint", {})
        patterns = [*ruff.get("exclude", []), *ruff.get("extend-exclude", []),
                    *lint.get("exclude", []), *lint.get("extend-exclude", [])]
        for pattern in patterns:
            norm = pattern.replace("\\", "/").removeprefix("./")
            with self.subTest(pattern=pattern):
                self.assertFalse(fnmatch.fnmatch(engine, norm) or fnmatch.fnmatch("hexantk_v3.py", norm)
                                 or engine.startswith(norm.rstrip("/") + "/"), f"{pattern!r} excludes {engine}")
        for key, codes in {**lint.get("per-file-ignores", {}), **lint.get("extend-per-file-ignores", {})}.items():
            norm = key.replace("\\", "/").removeprefix("./")
            if fnmatch.fnmatch(engine, norm) or fnmatch.fnmatch("hexantk_v3.py", norm):
                with self.subTest(per_file_ignores=key):
                    self.assertFalse({"E", "F", "W", "ALL"} & set(codes), f"{key!r} ignores {codes} on the engine")
        ci = (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertRegex(ci, r"run: ruff check src scripts\b")

    # Issue #74: this repository is canonical, coworker-dde holds a byte copy. The copy was stale from 2026-09-28 to
    # 2026-10-20 and nobody noticed. coworker-dde is private, so the CI here cannot read it. It can refuse an engine
    # change that leaves the recorded state behind, and a recorded difference without an open task in the ROADMAP.
    @staticmethod
    def _engine_mirror_problems(engine: bytes, agents: str, roadmap: str) -> list[str]:
        data = engine.replace(b"\r\n", b"\n")
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
        lines = re.findall(r"^ *\*\*Engine-Spiegel \(vom Test geprueft\):\*\* hexa-ntk Blob `([0-9a-f]{40})`, "
                           r"coworker-dde Blob `([0-9a-f]{40})`", agents, re.M)
        if len(lines) != 1:
            return [f"AGENTS.md: {len(lines)} mirror lines instead of 1"]
        here, mirror = lines[0]
        problems = [] if here == blob else [f"AGENTS.md records blob {here}, the engine is {blob}"]
        if mirror != blob and not re.search(r"^- \[ \] \*\*Engine nach coworker-dde spiegeln", roadmap, re.M):
            problems.append("coworker-dde holds another blob and the ROADMAP has no open task to mirror the engine")
        return problems

    def test_the_recorded_engine_mirror_state_is_current(self):
        self.assertEqual(self._engine_mirror_problems(
            _ENGINE.read_bytes(), (_ROOT / "AGENTS.md").read_text(encoding="utf-8"),
            (_ROOT / "docs" / "ROADMAP.md").read_text(encoding="utf-8")), [])

    def test_an_engine_change_without_the_mirror_record_is_refused(self):
        # printf 'hello\n' | git hash-object --stdin
        hello, other = "ce013625030ba8dba906f756967f9e9ca394464a", "0" * 40
        line = "  **Engine-Spiegel (vom Test geprueft):** hexa-ntk Blob `{}`, coworker-dde Blob `{}` (x)\n"
        todo = "- [ ] **Engine nach coworker-dde spiegeln.** x\n"
        done = todo.replace("[ ]", "[x]")
        stale = [f"AGENTS.md records blob {other}, the engine is {hello}"]
        behind = ["coworker-dde holds another blob and the ROADMAP has no open task to mirror the engine"]
        for name, engine, agents, roadmap, expected in (
                ("mirrored", b"hello\n", line.format(hello, hello), done, []),
                ("mirrored, CRLF checkout", b"hello\r\n", line.format(hello, hello), "", []),
                ("engine changed", b"hello\n", line.format(other, hello), done, stale),
                ("behind with a task", b"hello\n", line.format(hello, other), todo, []),
                ("behind, task closed", b"hello\n", line.format(hello, other), done, behind),
                ("engine changed after a mirror", b"hello\n", line.format(other, other), done, stale + behind),
                ("no line", b"hello\n", "", todo, ["AGENTS.md: 0 mirror lines instead of 1"]),
                ("two lines", b"hello\n", line.format(hello, hello) * 2, todo,
                 ["AGENTS.md: 2 mirror lines instead of 1"])):
            with self.subTest(name):
                self.assertEqual(self._engine_mirror_problems(engine, agents, roadmap), expected)

    # Issue #123 (rest of #119): every workflow step that installs numpy pins the same version
    # inline; an unpinned numpy changed the CI without a commit (ROADMAP). #120 pinned only
    # "stacked tests"; the gate job (ci.yml) and gino-smoke still installed the latest numpy.
    # Codex P2 on 01f658d (2026-12-10): the guard read physical lines and only command-line tokens.
    # "pip install \" + "numpy" on the next line, and a numpy line inside a "-r" requirements file
    # (installed after the inline pin, so it would win), both passed. Now: shell continuations are
    # joined into logical commands, and every "-r"/"--requirement" file is read recursively.
    @staticmethod
    def _numpy_specs(workflow_dir: Path, root: Path) -> dict[str, str]:
        found: dict[str, str] = {}

        def record(where: str, token: str) -> None:
            name = token.strip("\"'")
            if re.match(r"numpy(?![\w-])", name, re.IGNORECASE):
                found[where] = name

        def read_requirements(path: Path, seen: set[Path], where: str) -> None:
            path = path.resolve()
            if path in seen:
                return
            seen.add(path)
            if not path.is_file():  # fail closed: a referenced file we cannot read is a finding
                found[f"{where} -> {path.name}"] = "MISSING"
                return
            for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                line = raw.split("#", 1)[0].strip()
                parts = line.split()
                if parts[:1] in (["-r"], ["--requirement"]) and len(parts) > 1:
                    read_requirements(path.parent / parts[1], seen, f"{path.name}:{number}")
                elif parts:
                    record(f"{path.name}:{number}", parts[0])

        # The joining of continuations lives in scripts/ci_local.py since 2026-12-10 (Quella Q3):
        # the CI parity guard (test_ci_parity.py) splits run blocks with the same function.
        for workflow in sorted(workflow_dir.glob("*.y*ml")):
            for number, command in _load_ci_local().logical_lines(workflow.read_text(encoding="utf-8")):
                if not re.search(r"\bpip install\b", command):
                    continue
                tokens = command.split()
                for i, token in enumerate(tokens):
                    if token in ("-r", "--requirement") and i + 1 < len(tokens):
                        read_requirements(root / tokens[i + 1].strip("\"'"), set(), f"{workflow.name}:{number}")
                    else:
                        record(f"{workflow.name}:{number}", token)
        return found

    def test_every_workflow_numpy_install_is_pinned_alike(self):
        found = self._numpy_specs(_ROOT / ".github" / "workflows", _ROOT)
        # positive control: the six numpy installs of 2026-12-09 (ci 2, gino-smoke 2, two evidence lanes)
        self.assertGreaterEqual(len(found), 6, found)
        self.assertEqual(set(found.values()), {"numpy==2.5.3"}, found)

    def test_numpy_pin_guard_sees_continuations_and_requirement_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wf = root / "wf"
            wf.mkdir()
            (root / "req-a.txt").write_text("-r req-b.txt\n", encoding="utf-8")
            (root / "req-b.txt").write_text("# numpy only in a comment\nnumpy==2.5.2\n", encoding="utf-8")
            (wf / "x.yml").write_text(
                "run: |\n  pip install \\\n    numpy\n  pip install -r req-a.txt\n  pip install \"numpy==2.5.3\"\n",
                encoding="utf-8")
            found = self._numpy_specs(wf, root)
            # both Codex reproductions must be seen: the continued bare "numpy" and the nested file pin
            self.assertIn("numpy", found.values(), found)
            self.assertIn("numpy==2.5.2", found.values(), found)
            self.assertIn("numpy==2.5.3", found.values(), found)
            # a comment-only mention is not an install
            self.assertEqual(sum(v == "numpy==2.5.2" for v in found.values()), 1, found)
            (wf / "y.yml").write_text("run: pip install -r missing.txt\n", encoding="utf-8")
            self.assertIn("MISSING", self._numpy_specs(wf, root).values())

    # Gesamtbericht 2026-10-27 (HXB-03): without torch, 16 test modules do not import and
    # the README count check failed as "971 != 336" -- a count mismatch that reads like a
    # stale README. Unimportable modules must be named as what they are.
    def test_unimportable_test_module_is_named_not_counted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "test_hxb03_probe_ok.py").write_text(
                "import unittest\n\nclass T(unittest.TestCase):\n    def test_a(self):\n        pass\n",
                encoding="utf-8")
            Path(tmp, "test_hxb03_probe_broken.py").write_text(
                "import hxb03_module_that_does_not_exist  # noqa: F401\n", encoding="utf-8")
            try:
                with self.assertRaises(AssertionError) as caught:
                    _discovered_test_count(Path(tmp))
            finally:
                for name in ("test_hxb03_probe_ok", "test_hxb03_probe_broken"):
                    sys.modules.pop(name, None)
                while tmp in sys.path:
                    sys.path.remove(tmp)
        message = str(caught.exception)
        self.assertIn("test_hxb03_probe_broken", message)
        self.assertNotIn("test_hxb03_probe_ok", message)
        self.assertIn("hxb03_module_that_does_not_exist", message)

    def test_importable_tree_is_counted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "test_hxb03_probe_two.py").write_text(
                "import unittest\n\nclass T(unittest.TestCase):\n    def test_a(self):\n        pass\n\n"
                "    def test_b(self):\n        pass\n", encoding="utf-8")
            try:
                self.assertEqual(_discovered_test_count(Path(tmp)), 2)
            finally:
                sys.modules.pop("test_hxb03_probe_two", None)
                while tmp in sys.path:
                    sys.path.remove(tmp)


def _load_mutation_probe():
    path = _ROOT / "scripts" / "mutation_probe.py"
    spec = importlib.util.spec_from_file_location("mutation_probe_judge", path)
    assert spec is not None and spec.loader is not None
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe


class TestMutationProbeKilledBy(unittest.TestCase):
    """killed_by / expect of scripts/mutation_probe.py (internal NR 2026-11-07: a red
    test class hid that the guard's own falsifier stayed green)."""

    _OUT = (
        "test_a (m.C.test_a) ... ok\n"
        "======================================================================\n"
        "FAIL: test_b (m.C.test_b) [scenario] (rank=1)\n"
        "----------------------------------------------------------------------\n"
        "ERROR: test_c (m.C.test_c)\n"
        "FAIL: test_b (m.C.test_b) [scenario] (rank=0)\n"
        "Ran 3 tests in 0.1s\n\nFAILED (failures=2, errors=1)\n"
    )

    def test_failed_tests_are_parsed_once_each_with_subtests(self) -> None:
        probe = _load_mutation_probe()
        self.assertEqual(probe.failed_tests(self._OUT), ["test_b", "test_c"])
        self.assertEqual(probe.failed_tests("Ran 2 tests\n\nOK\n"), [])

    def test_verdicts(self) -> None:
        probe = _load_mutation_probe()
        self.assertEqual(probe.judge(0, "Ran 3 tests\n\nOK\n"), ("SURVIVED", []))
        self.assertEqual(probe.judge(1, self._OUT), ("KILLED", ["test_b", "test_c"]))
        self.assertEqual(probe.judge(1, self._OUT, ("test_b",)), ("KILLED", ["test_b", "test_c"]))
        # red, but the test meant to pin the mutant stayed green
        self.assertEqual(probe.judge(1, self._OUT, ("test_a",)), ("KILLED_ELSEWHERE", ["test_b", "test_c"]))
        self.assertEqual(probe.judge(1, self._OUT, ("test_b", "test_a"))[0], "KILLED_ELSEWHERE")
        # no test ran (import error): never a kill, whatever was expected
        self.assertEqual(probe.judge(1, "ImportError: boom\n", ("test_b",))[0], "INVALID")

    def test_every_mutation_site_occurs_exactly_once(self) -> None:
        # 2026-11-11: a change to runner_hex_v3.py (R8.1) left one site STALE; the
        # full probe stopped there with exit 2 while every CI check stayed green,
        # because only the slow probe looked at the sites
        probe = _load_mutation_probe()
        for index, mutant in enumerate(probe.MUTANTS, 1):
            base = _ROOT if "/" in mutant.module else _ROOT / "src" / "toolkit"
            text = (base / mutant.module).read_text(encoding="utf-8")
            with self.subTest(mutant=f"M{index:02d}", site=mutant.original[:60]):
                self.assertEqual(probe.occurrences(text, mutant.original), 1)

    def test_every_expected_test_exists_in_its_target_class(self) -> None:
        # a misspelt name would only ever show up as KILLED_ELSEWHERE
        probe = _load_mutation_probe()
        checked = 0
        for mutant in probe.MUTANTS:
            if not mutant.expect:
                continue
            module_name, class_name = mutant.test.rsplit(".", 1)
            source = (_ROOT / "src" / "toolkit" / f"{module_name}.py").read_text(encoding="utf-8")
            body = source.split(f"class {class_name}(", 1)[1].split("\nclass ", 1)[0]
            for name in mutant.expect:
                with self.subTest(mutant=mutant.original[:40], test=name):
                    self.assertIn(f"    def {name}(self", body)
                    checked += 1
        self.assertGreater(checked, 0)


class TestMutationProbeBytecode(unittest.TestCase):
    """Each mutant run compiles its own source (2026-12-23, #138): CPython trusts a cached .pyc
    whose header matches the source's size and mtime second, so a second mutant with the same
    size change, written within the same second, ran the first mutant's code (M495 reported
    the failures of M494). Here every write gets the same mtime, which makes that certain."""

    _MODULE = "def f():\n    return 1  # site f\n\n\ndef g():\n    return 2  # site g\n"
    _TESTS = ("import unittest\n\nimport probe_target\n\n\n"
              "class C(unittest.TestCase):\n"
              "    def test_f(self):\n        self.assertEqual(probe_target.f(), 1)\n\n"
              "    def test_g(self):\n        self.assertEqual(probe_target.g(), 2)\n")

    def test_same_size_mutants_in_one_second_are_judged_on_their_own_code(self) -> None:
        probe = _load_mutation_probe()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder / "probe_target.py"
            target.write_text(self._MODULE, encoding="utf-8")
            (folder / "test_probe_target.py").write_text(self._TESTS, encoding="utf-8")
            run_tests = probe._run_tests
            pinned = 1_700_000_000 * 10**9

            def same_second(test: str):
                os.utime(target, ns=(pinned, pinned))  # every mutated source: one size, one mtime
                return run_tests(test)

            probe.TOOLKIT, probe._run_tests = folder, same_second
            first = probe.Mutant("probe_target.py", "    return 1  # site f\n", "    return 9  # site f\n",
                                 "test_probe_target.C", expect=("test_f",))
            second = probe.Mutant("probe_target.py", "    return 2  # site g\n", "    return 8  # site g\n",
                                  "test_probe_target.C", expect=("test_g",))
            self.assertEqual(probe.run_mutant_detail(first), ("KILLED", ["test_f"]))
            self.assertEqual(probe.run_mutant_detail(second), ("KILLED", ["test_g"]))
            self.assertEqual(target.read_text(encoding="utf-8"), self._MODULE)
            self.assertEqual(list((folder / "__pycache__").glob("probe_target.*.pyc")), [])


class TestMutationProbeEvidence(unittest.TestCase):
    """Six ways the probe could damage the tree or report a kill nobody saw (2026-12-23)."""

    _TEST = ("import unittest\n\nimport probe_target\n\n\n"
             "class C(unittest.TestCase):\n"
             "    def test_f(self):\n        self.assertEqual(probe_target.f(), 1)\n")

    def _probe_on(self, source: bytes, test: str = _TEST):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / "probe_target.py").write_bytes(source)
        (folder / "test_probe_target.py").write_text(test, encoding="utf-8")
        probe = _load_mutation_probe()
        probe.TOOLKIT = folder
        return probe, folder / "probe_target.py"

    @staticmethod
    def _mutant(probe, original: str, mutated: str):
        return probe.Mutant("probe_target.py", original, mutated, "test_probe_target.C")

    def test_the_file_is_restored_byte_for_byte(self) -> None:
        source = b"def f():\r\n    # \xc3\xa4\r\n    return 1\n"  # mixed line ends, as an editor may leave them
        probe, target = self._probe_on(source)
        # the site spans a line end: sites are written with LF and must match a CRLF checkout
        mutant = self._mutant(probe, "\u00e4\n    return 1", "\u00e4\n    return 2")
        self.assertEqual(probe.run_mutant(mutant), "KILLED")
        self.assertEqual(target.read_bytes(), source)

    def test_overlapping_sites_are_counted(self) -> None:
        probe, target = self._probe_on(b"aaa = 0\n\n\ndef f():\n    return 1\n")
        self.assertEqual([probe.occurrences("aaa", s) for s in ("aa", "aaa", "b", "a")], [2, 1, 0, 3])
        self.assertEqual(probe.occurrences("f(x) f.x) f(x)", "f(x)"), 2)  # plain text, no pattern
        with self.assertRaisesRegex(LookupError, "not found exactly once"):
            probe.run_mutant(self._mutant(probe, "aa", "ab"))

    def test_an_endless_mutant_is_stopped_with_its_children_and_is_no_kill(self) -> None:
        # Without process groups (Windows) the probe can stop only the test process itself, and a
        # surviving child would keep the temporary folder open: there the mutant hangs alone.
        body = ("    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
                "    open('child.pid', 'w').write(str(child.pid))\n    child.wait()\n"
                if hasattr(os, "killpg") else "    while True:\n        pass\n")
        endless = "import subprocess\nimport sys\n\n\ndef f():\n    return 1\n\n\ndef hang():\n" + body
        probe, target = self._probe_on(endless.encode())
        probe._TIME_LIMITS["test_probe_target.C"] = 6.0
        started = time.monotonic()
        verdict = probe.run_mutant_detail(self._mutant(probe, "    return 1\n", "    hang()\n"))
        self.assertEqual(verdict, ("TIMEOUT", []))
        self.assertLess(time.monotonic() - started, 60.0)
        self.assertEqual(target.read_text(encoding="utf-8"), endless)
        if hasattr(os, "killpg"):
            pid = int((target.parent / "child.pid").read_text())
            alive = self._alive(pid)
            if alive:
                os.kill(pid, signal.SIGKILL)
            self.assertFalse(alive, "the mutant's child process outlived the run")

    @staticmethod
    def _alive(pid: int) -> bool:
        for _ in range(100):  # an orphan is reaped by init, which may take a moment
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            stat = Path(f"/proc/{pid}/stat")
            if stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return False
            time.sleep(0.05)
        return True

    @unittest.skipUnless(hasattr(os, "killpg"), "POSIX signals")
    def test_sigterm_restores_the_file(self) -> None:
        source = "def f():\n    return 1\n"
        probe, target = self._probe_on(source.encode())
        script = _ROOT / "scripts" / "mutation_probe.py"
        # endless while its parent lives: without the handler under test nobody would stop it
        endless = ("import os\n    parent = os.getppid()\n    open('up', 'w').close()\n"
                   "    while os.getppid() == parent: pass")
        driver = ("import importlib.util, pathlib, sys\n"
                  f"spec = importlib.util.spec_from_file_location('p', {str(script)!r})\n"
                  "p = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(p)\n"
                  f"p.TOOLKIT = pathlib.Path({str(target.parent)!r})\n"
                  "p.check_baseline = lambda: []\n"
                  f"p.MUTANTS = (p.Mutant('probe_target.py', 'return 1', {endless!r}, 'test_probe_target.C'),)\n"
                  "sys.exit(p.main())\n")
        with subprocess.Popen([sys.executable, "-c", driver], stdout=subprocess.DEVNULL) as process:
            try:
                end = time.monotonic() + 60
                while not (target.parent / "up").exists() and process.poll() is None and time.monotonic() < end:
                    time.sleep(0.05)
                # the mutant is in place and running
                self.assertIn("while os.getppid()", target.read_text(encoding="utf-8"))
                process.terminate()
                self.assertEqual(process.wait(30), 128 + 15)
            finally:
                process.kill()
        self.assertEqual(target.read_text(encoding="utf-8"), source)

    def test_a_signal_during_the_restore_waits_for_its_end(self) -> None:
        # Defect (2026-12-24): SIGTERM between truncating and writing left the file empty.
        source = b"def f():\n    return 1\n"
        probe, target = self._probe_on(source)
        real_write = Path.write_bytes

        def interrupted(path: Path, data: bytes) -> int:
            with open(path, "wb"):
                probe._stop(15, None)
            return real_write(path, data)

        mutant = self._mutant(probe, "return 1", "return 2")
        with mock.patch.object(Path, "write_bytes", interrupted), self.assertRaises(SystemExit) as caught:
            probe.run_mutant(mutant)
        self.assertEqual(caught.exception.code, 128 + 15)
        self.assertEqual(target.read_bytes(), source)
        # At any other moment it ends the run at once, and a second one does not raise again.
        probe._SIGNAL.update(defer=False, pending=0)
        with self.assertRaises(SystemExit):
            probe._stop(2, None)
        probe._stop(2, None)

    def test_a_class_that_cannot_be_loaded_is_no_kill(self) -> None:
        # unittest reports its placeholder as "Ran 1 test ... FAILED (errors=1)"
        probe, _ = self._probe_on(b"from math import pi\n\n\ndef f():\n    return 1 if pi else 0\n")
        self.assertEqual(probe.run_mutant(self._mutant(probe, "import pi", "import pj as pi")), "INVALID")
        probe, _ = self._probe_on(b"NAME = 'C'\n\n\ndef f():\n    return 1\n",
                                  self._TEST.replace("class C(", "class _C(")
                                  + "\n\nglobals()[probe_target.NAME] = _C\n")
        self.assertEqual(probe.run_mutant(self._mutant(probe, "'C'", "'D'")), "INVALID")
        # a test that merely prints such a line in the middle of its message is judged as usual
        out = ("FAIL: test_a (m.C.test_a)\nx ERROR: C (unittest.loader._FailedTest.C)\n"
               "Ran 1 test\n\nFAILED (failures=1)\n")
        self.assertEqual(probe.judge(1, out), ("KILLED", ["test_a"]))

    def test_kills_by_a_crash_alone_are_marked(self) -> None:
        probe, _ = self._probe_on(b"def f():\n    return 1\n")
        for mutated, crash in (("return 2", False), ("return 1 // 0", True)):
            status, killed_by, output = probe.run_mutant_output(self._mutant(probe, "return 1", mutated))
            self.assertEqual((status, killed_by, probe.error_only(output)), ("KILLED", ["test_f"], crash))
        self.assertFalse(probe.error_only(TestMutationProbeKilledBy._OUT))  # a FAIL and an ERROR
        self.assertFalse(probe.error_only("Ran 1 test\n\nOK\n"))

    def test_a_crash_is_named_by_the_exception_that_ended_the_test(self) -> None:
        source = ("def f():\n    return 1\n\n\ndef chained():\n    try:\n        {}['a']\n"
                  "    except KeyError as exc:\n        raise OSError('first line\\nNot: a type') from exc\n")
        probe, _ = self._probe_on(source.encode())
        for mutated, types in (("return 1 // 0", ["ZeroDivisionError"]), ("return chained()", ["OSError"]),
                               ("return 2", [])):  # a FAIL is no crash
            output = probe.run_mutant_output(self._mutant(probe, "return 1", mutated))[2]
            self.assertEqual(probe.error_types(output), types, mutated)


class TestMutationProbeBaseline(unittest.TestCase):
    """Baseline of scripts/mutation_probe.py (2026-12-10): a skipped test passes, so a mutant
    whose expected test is skipped ended SURVIVED only after the whole probe (M418 without the
    optional neuraloperator backend). The baseline names such skips before the first mutant."""

    @staticmethod
    def _report(ran: int, ok: bool = True, skipped: tuple = (), xfail: tuple = ()) -> str:
        body = json.dumps({"ran": ran, "ok": ok, "skipped": [list(s) for s in skipped], "xfail": list(xfail)})
        return "output of a test without a newline\n" + body + "\n"

    def test_baseline_verdicts(self) -> None:
        red = _load_mutation_probe().baseline_red
        self.assertIsNone(red(0, self._report(3)))
        # a skip the mutants do not rely on leaves the baseline green
        self.assertIsNone(red(0, self._report(3, skipped=(("test_c", "no CUDA"),)), frozenset({"test_a"})))
        self.assertEqual(red(0, self._report(3, skipped=(("test_c", "no backend"),)), frozenset({"test_a", "test_c"})),
                         "expected tests skipped, their mutants could not be killed here: test_c (no backend)")
        self.assertEqual(red(0, self._report(2, skipped=(("test_a", "x"), ("test_b", "x")))), "all 2 tests skipped (x)")
        self.assertEqual(red(0, self._report(0)), "no test ran")
        self.assertEqual(red(0, self._report(3, ok=False)), "a test failed or errored")
        self.assertEqual(red(1, self._report(3)), "a test failed or errored")
        # an expected failure is no success, and it cannot kill a mutant either
        self.assertIsNone(red(0, self._report(3, xfail=("test_c",)), frozenset({"test_a"})))
        self.assertEqual(red(0, self._report(3, xfail=("test_c",)), frozenset({"test_a", "test_c"})),
                         "expected tests are marked expectedFailure, they cannot fail: test_c")
        self.assertEqual(red(0, self._report(2, skipped=(("test_a", "x"),), xfail=("test_b",))),
                         "none of 2 tests really passed (skipped or expected failures)")
        for crashed in ("Traceback (most recent call last):\nImportError: boom\n", ""):
            self.assertEqual(red(1, crashed), "no report: the run ended before its result")

    def test_a_hanging_baseline_is_stopped_and_red(self) -> None:
        # 2026-12-29: a deadlock in torch's gloo teardown held the whole probe; only mutant runs had a limit
        probe = _load_mutation_probe()
        probe.MUTANTS = (probe.Mutant("m.py", "a\n", "b\n", "hx_probe_hang.C"),)
        probe._DEFAULT_LIMIT = 5.0
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "hx_probe_hang.py").write_text(
                "import time\nimport unittest\n\n\nclass C(unittest.TestCase):\n"
                "    def test_hangs(self):\n        time.sleep(30)\n", encoding="utf-8")
            probe.TOOLKIT = Path(tmp)
            started = time.monotonic()
            self.assertEqual(probe.check_baseline(), ["hx_probe_hang.C: stopped at its time limit: a test hangs"])
        self.assertLess(time.monotonic() - started, 25.0)

    _FIXTURE = (
        "import unittest\n\n\n"
        "class C(unittest.TestCase):\n"
        "    def test_runs(self):\n"
        "        print('output without a newline', end='')\n\n"
        "    @unittest.skip('optional backend not installed')\n"
        "    def test_needs_backend(self):\n"
        "        pass\n\n"
        "    def test_one_subtest_skips(self):\n"
        "        for k in range(3):\n"
        "            with self.subTest(k=k):\n"
        "                if k:\n"
        "                    self.skipTest('only k = 0 here')\n\n\n"
        "class D(unittest.TestCase):\n"
        "    def test_fails(self):\n"
        "        self.fail('red')\n\n\n"
        "@unittest.skipUnless(False, 'class skipped')\n"
        "class E(unittest.TestCase):\n"
        "    def test_x(self):\n"
        "        pass\n\n"
        "    def test_y(self):\n"
        "        pass\n\n\n"
        "class F(unittest.TestCase):\n"
        "    @unittest.expectedFailure\n"
        "    def test_known_bug(self):\n"
        "        self.fail('known')\n\n"
        "    @unittest.expectedFailure\n"
        "    def test_known_bug_in_subtests(self):\n"
        "        for k in range(3):\n"
        "            with self.subTest(k=k):\n"
        "                self.fail('known')\n"
    )

    def test_the_baseline_run_names_whole_skips(self) -> None:
        # the real unittest run of the probe's baseline, on a fixture module
        probe = _load_mutation_probe()
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "hx_probe_baseline_fixture.py").write_text(self._FIXTURE, encoding="utf-8")

            def run(name: str, expect: frozenset[str] = frozenset()) -> str | None:
                result = probe._run_baseline(f"hx_probe_baseline_fixture.{name}", Path(tmp))
                return probe.baseline_red(result.returncode, result.stdout, expect)

            # skips inside subtests leave the test able to fail: not listed, and not counted
            # (two of them would else make the 1 skip of C look like all 3 tests skipped)
            self.assertIsNone(run("C", frozenset({"test_runs", "test_one_subtest_skips"})))
            self.assertEqual(run("C", frozenset({"test_runs", "test_needs_backend"})),
                             "expected tests skipped, their mutants could not be killed here: "
                             "test_needs_backend (optional backend not installed)")
            self.assertEqual(run("D"), "a test failed or errored")
            self.assertEqual(run("E"), "all 2 tests skipped (class skipped)")
            self.assertEqual(run("F"), "none of 2 tests really passed (skipped or expected failures)")
            self.assertEqual(run("F", frozenset({"test_known_bug", "test_known_bug_in_subtests"})),
                             "expected tests are marked expectedFailure, they cannot fail: "
                             "test_known_bug, test_known_bug_in_subtests")
            self.assertEqual(run("NoSuchClass"), "a test failed or errored")

    def test_check_baseline_reads_the_expected_tests_of_every_mutant_of_a_class(self) -> None:
        probe = _load_mutation_probe()
        report = self._report(3, skipped=(("test_c", "no backend"),))
        probe.MUTANTS = (probe.Mutant("m.py", "a\n", "b\n", "hx.C", expect=("test_a",)),
                         probe.Mutant("m.py", "c\n", "d\n", "hx.C", expect=("test_c",)),
                         probe.Mutant("m.py", "e\n", "f\n", "hx.D"))
        runs = []

        def fake_run(test: str) -> subprocess.CompletedProcess:
            runs.append(test)
            return subprocess.CompletedProcess([], 0, report, "")

        probe._run_baseline = fake_run
        self.assertEqual(probe.check_baseline(),
                         ["hx.C: expected tests skipped, their mutants could not be killed here: test_c (no backend)"])
        self.assertEqual(runs, ["hx.C", "hx.D"])
        for test in runs:  # ten baselines plus a minute; the fake runs take next to no time
            self.assertGreaterEqual(probe._TIME_LIMITS[test], 60.0)
            self.assertLess(probe._TIME_LIMITS[test], 70.0)

    def test_a_red_baseline_names_the_failed_tests(self) -> None:
        # a test that fails only now and then is not found by running the class again (2026-12-24)
        probe = _load_mutation_probe()
        probe.MUTANTS = (probe.Mutant("m.py", "a\n", "b\n", "hx.C"), probe.Mutant("m.py", "c\n", "d\n", "hx.D"))
        errors = "FAIL: test_b (hx.C.test_b) (k=1)\n...\nERROR: test_a (hx.C.test_a)\n"
        probe._run_baseline = lambda test: subprocess.CompletedProcess(
            [], 1, self._report(3, ok=False) if test == "hx.C" else "", errors if test == "hx.C" else "killed\n")
        self.assertEqual(probe.check_baseline(), ["hx.C: a test failed or errored: test_a, test_b",
                                                  "hx.D: no report: the run ended before its result"])


if __name__ == "__main__":
    unittest.main()
