"""Tests for scripts/operator_mutants.py: every operator class, what is left alone, the verdicts, one real run."""
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load():
    path = _ROOT / "scripts" / "operator_mutants.py"
    spec = importlib.util.spec_from_file_location("operator_mutants_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


om = _load()


def _mutants(source: str, kind: str | None = None) -> list[str]:
    return [om.apply(source, site) for site in om.sites(source) if kind in (None, site.kind)]


class TestSites(unittest.TestCase):
    def test_each_operator_class(self) -> None:
        for source, kind, expected in (
            ("x = a < b", "compare", ["x = (a <= b)", "x = (a >= b)"]),
            ("x = a <= b", "compare", ["x = (a < b)", "x = (a > b)"]),
            ("x = a > b", "compare", ["x = (a <= b)", "x = (a >= b)"]),
            ("x = a >= b", "compare", ["x = (a < b)", "x = (a > b)"]),
            ("x = a == b", "compare", ["x = (a != b)"]),
            ("x = a != b", "compare", ["x = (a == b)"]),
            ("x = a is b", "compare", ["x = (a is not b)"]),
            ("x = a is not b", "compare", ["x = (a is b)"]),
            ("x = a in b", "compare", ["x = (a not in b)"]),
            ("x = a not in b", "compare", ["x = (a in b)"]),
            ("x = a < b == c", "compare", ["x = (a < b != c)", "x = (a <= b == c)", "x = (a >= b == c)"]),
            ("x = a and b.c and f(d)", "boolean", ["x = (a or b.c or (f(d)))"]),
            ("x = a or b", "boolean", ["x = (a and b)"]),
            ("x = not a", "boolean", ["x = bool(a)"]),
            ("x = a + b", "arith", ["x = (a - b)"]),
            ("x = a - b", "arith", ["x = (a + b)"]),
            ("x = a * b", "arith", ["x = (a / b)"]),
            ("x = a / b", "arith", ["x = (a * b)"]),
            ("x = a // b", "arith", ["x = (a / b)"]),
            ("x = a % b", "arith", ["x = (a * b)"]),
            ("x = a ** b", "arith", ["x = (a * b)"]),
            ("x += a or b", "arith", ["x -= (a or b)"]),
            ("x[i] -= y", "arith", ["x[i] += y"]),
            ("x.a *= (1 +\n 2)", "arith", ["x.a /= (1 +\n 2)", "x.a *= ((1 - 2))"]),
            ("x = 3", "const", ["x = 4"]),
            ("x = 1.5", "const", ["x = 3.0"]),
            ("x = 0.0", "const", ["x = 1.0"]),
            ("x = True", "const", ["x = False"]),
            ("x = False", "const", ["x = True"]),
            ("if f(a):\n    x = b", "branch", ["if (not (f(a))):\n    x = b"]),
            ("while a:\n    x = b", "branch", ["while (not a):\n    x = b"]),
            ("x = b if a else c", "branch", ["x = b if (not a) else c"]),
            ("x = [i for i in a if i.b]", "branch", ["x = [i for i in a if (not i.b)]"]),
            ("raise E('a' + str(1 + n))", "raise", ["pass"]),
            ("check(a)", "call", ["pass"]),
            ("def f():\n    return a", "return", ["def f():\n    return None"]),
        ):
            with self.subTest(source=source, kind=kind):
                self.assertEqual(sorted(_mutants(source, kind)), sorted(expected))

    def test_a_negated_or_compared_condition_is_not_negated_twice(self) -> None:
        for source in ("if not a:\n    x = b", "if a < b:\n    x = b", "while True:\n    x = b"):
            with self.subTest(source=source):
                self.assertEqual(_mutants(source, "branch"), [])

    def test_what_cannot_change_behaviour_is_left_alone(self) -> None:
        for source in (
            '"""Doc 1 + 1."""',
            "x: Tuple[int, 3] = a", "def f(a: g(1)) -> g(2):\n    pass", "x = f'{a + 1}'", "x = 'a'",
            "print(a + 1)", "warnings.warn('a' + b, stacklevel=2)", "log.info(1 + 2)", "return_ = None",
            "def f():\n    return", "def f():\n    return None", "@d\ndef f():\n    pass",
            "if __name__ == '__main__':\n    main(1)", "x = a @ b", "x = -a",
        ):
            with self.subTest(source=source):
                self.assertEqual(_mutants(source), [])
        self.assertEqual(_mutants("raise E(1 + 2)"), ["pass"])  # the statement, never its message

    def test_offsets_are_bytes_and_precedence_survives(self) -> None:
        source = "s = 'äöü€'; x = (a + b) * c  # ä\r\ny = 'é' if n < 1 else 2\r\n"
        mutants = _mutants(source)
        self.assertIn("s = 'äöü€'; x = ((a - b)) * c  # ä\r\ny = 'é' if n < 1 else 2\r\n", mutants)
        self.assertIn("s = 'äöü€'; x = ((a + b) / c)  # ä\r\ny = 'é' if n < 1 else 2\r\n", mutants)
        self.assertIn("s = 'äöü€'; x = (a + b) * c  # ä\r\ny = 'é' if (n <= 1) else 2\r\n", mutants)

    def test_every_mutant_of_a_real_module_compiles_and_differs(self) -> None:
        source = (_ROOT / "src" / "toolkit" / "stress_hex_v3.py").read_text(encoding="utf-8")
        original = ast.dump(ast.parse(source))
        found = om.sites(source)
        self.assertGreater(len(found), 100)
        self.assertEqual(found, sorted(set(found)))
        for site in found:
            with self.subTest(line=site.line, kind=site.kind):
                self.assertNotEqual(ast.dump(ast.parse(om.apply(source, site))), original)


class TestShape(unittest.TestCase):
    """What ``--explain`` compares: equal for equal results, different for different ones, no address."""

    def _same(self, a: object, b: object) -> bool:
        return json.dumps(om.shape(a)) == json.dumps(om.shape(b))

    def test_values_that_compare_equal_and_are_not_the_same_stay_apart(self) -> None:
        nan = float("nan")
        for a, b in ((0.0, -0.0), (1, 1.0), (True, 1), (0.1 + 0.2, 0.3), ([1, 2], (1, 2)),
                     ({"a": 1, "b": 2}, {"b": 2, "a": 1}), (b"a", "a"), (1 + 0j, 1.0),
                     (ValueError("x"), ValueError("y")), (ValueError("x"), TypeError("x")),
                     (range(3), range(4)), (pathlib.Path("a"), pathlib.Path("b")), (None, 0), ("", None)):
            with self.subTest(a=a, b=b):
                self.assertFalse(self._same(a, b))
        for a, b in ((nan, nan), ({1, 2, 3}, {3, 2, 1}), (ValueError("x", 1), ValueError("x", 1)),
                     (float("inf"), float("inf")), (frozenset("ab"), frozenset("ba"))):
            with self.subTest(a=a, b=b):
                self.assertTrue(self._same(a, b))

    def test_an_object_is_its_class_and_its_attributes_not_its_address(self) -> None:
        class Plain:
            def __init__(self, value: object) -> None:
                self.value = value

            def __repr__(self) -> str:  # never called: it could run the code under test
                raise AssertionError("repr was called")

            __str__ = __eq__ = __repr__

        class Slotted:
            __slots__ = ("value", "unset")

            def __init__(self, value: object) -> None:
                self.value = value

        for kind in (Plain, Slotted):
            with self.subTest(kind=kind.__name__):
                self.assertTrue(self._same(kind([1.5]), kind([1.5])))
                self.assertFalse(self._same(kind([1.5]), kind([2.5])))
                self.assertIn(kind.__qualname__, json.dumps(om.shape(kind(1))))
        self.assertFalse(self._same(Plain(1), Slotted(1)))
        self.assertTrue(self._same(object(), object()))
        self.assertTrue(self._same(lambda: 1, lambda: 2))       # a function is its name: closures are not read
        self.assertNotIn("0x", json.dumps(om.shape([object(), Plain(object()), (n for n in ())])))

    def test_arrays_are_their_dtype_shape_and_bytes(self) -> None:
        import numpy as np
        import torch
        for make in (np.array, torch.tensor):
            with self.subTest(make=make.__module__):
                self.assertTrue(self._same(make([1.0, 2.0]), make([1.0, 2.0])))
                self.assertFalse(self._same(make([1.0, 2.0]), make([1.0, 2.5])))
                self.assertFalse(self._same(make([0.0]), make([-0.0])))
                self.assertFalse(self._same(make([1.0, 2.0]), make([[1.0, 2.0]])))
                self.assertFalse(self._same(make([1, 2]), make([1.0, 2.0])))
                self.assertFalse(self._same(make([1.0, 2.0]), [1.0, 2.0]))
                self.assertTrue(self._same(make([float("nan")]), make([float("nan")])))
        big, other = np.arange(1000.0), np.arange(1000.0)
        other[999] = np.nextafter(999.0, 1000.0)
        self.assertTrue(self._same(big, np.arange(1000.0)))
        self.assertFalse(self._same(big, other))
        self.assertLess(len(json.dumps(om.shape(big))), 200)          # a digest, not a thousand numbers
        self.assertFalse(self._same(np.float64(1.0), np.float32(1.0)))
        self.assertFalse(self._same(np.float64(1.0), 1.0))
        self.assertTrue(self._same(np.array([[1], "a"], dtype=object), np.array([[1], "a"], dtype=object)))
        self.assertFalse(self._same(np.array([[1], "a"], dtype=object), np.array([[2], "a"], dtype=object)))
        half = [torch.tensor([value], dtype=torch.bfloat16) for value in (1.0, 1.0, 2.0)]   # numpy has no bfloat16
        self.assertTrue(self._same(half[0], half[1]))
        self.assertFalse(self._same(half[0], half[2]))
        self.assertTrue(self._same(torch.ones(2, requires_grad=True), torch.ones(2, requires_grad=True)))
        self.assertFalse(self._same(torch.ones(2, requires_grad=True), torch.ones(2)))

    def test_what_a_caller_can_tell_apart_stays_apart(self) -> None:
        import collections
        import enum

        import torch

        class Refused(Exception):
            def __init__(self, message: str, code: int) -> None:
                super().__init__(message)
                self.code = code

        class Level(enum.IntEnum):
            LOW, HIGH = 1, 2

        class Metres(float):
            pass

        class Private:
            __slots__ = ("__secret",)

            def __init__(self, secret: int) -> None:
                self.__secret = secret

        def chained(cause: BaseException) -> ValueError:
            error = ValueError("x")
            error.__cause__ = cause
            return error

        def nested(weight: float) -> torch.nn.Module:
            model: torch.nn.Module = torch.nn.Linear(1, 1)
            with torch.no_grad():
                model.weight.fill_(weight)
                model.bias.zero_()
            for _ in range(8):
                model = torch.nn.Sequential(model)
            return model

        for a, b in ((torch.ones(2, requires_grad=True), torch.ones(2)), (Refused("m", 1), Refused("m", 2)),
                     (FileNotFoundError(2, "No such file", "a"), FileNotFoundError(2, "No such file", "b")),
                     (chained(KeyError()), chained(OSError())), (Level.LOW, Level.HIGH), (Level.LOW, 1),
                     (Metres(1.0), Metres(2.0)), (Metres(1.0), 1.0), (torch.float32, torch.float64),
                     (torch.device("cpu"), torch.device("meta")), (collections.deque([1]), collections.deque([2])),
                     (Private(1), Private(2)), (nested(1.0), nested(2.0)), ({"m": nested(1.0)}, {"m": nested(2.0)})):
            with self.subTest(a=type(a).__name__):
                self.assertFalse(self._same(a, b))
        self.assertTrue(self._same(nested(1.0), nested(1.0)))
        self.assertTrue(self._same(Refused("m", 1), Refused("m", 1)))

    def test_what_backward_left_and_where_the_entries_are_stored(self) -> None:
        import warnings

        import torch

        def after(factor: float | None) -> torch.Tensor:
            weight = torch.ones(2, requires_grad=True)
            if factor is not None:
                (weight * factor).sum().backward()
            return weight

        self.assertFalse(self._same(after(None), after(2.0)))
        self.assertFalse(self._same(after(2.0), after(0.5)))
        self.assertTrue(self._same(after(2.0), after(2.0)))
        leaf = torch.ones(2, requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # .grad of a tensor that is no leaf warns: it is not asked
            self.assertFalse(self._same(leaf * 1.0, leaf.detach().clone().requires_grad_()))
        sparse = [torch.sparse_coo_tensor([[0, 2]], [1.0, last], (4,)) for last in (2.0, 2.0, 3.0)]
        self.assertNotIn("unreadable", json.dumps(om.shape(sparse[0])))
        self.assertTrue(self._same(sparse[0], sparse[1]))
        self.assertFalse(self._same(sparse[0], sparse[2]))
        self.assertFalse(self._same(sparse[0], sparse[0].to_dense()))

    def test_a_class_with_a_dtype_and_a_shape_is_an_object_like_any_other(self) -> None:
        import dataclasses

        calls = []

        @dataclasses.dataclass
        class Spec:
            shape: tuple = (2, 3)
            dtype: str = "float32"
            scale: float = 1.0

        class Lazy:
            @property
            def shape(self):
                calls.append("shape")
                return (1,)

            @property
            def dtype(self):
                calls.append("dtype")
                return "float32"

        self.assertEqual(om.shape(Spec())[1], "attributes")
        self.assertFalse(self._same(Spec(scale=1.0), Spec(scale=2.0)))
        self.assertFalse(self._same(Spec(), Spec(shape=(3, 3))))
        om.shape(Lazy())
        self.assertEqual(calls, [])     # code of the module under test: not run by the recording

    def test_it_leaves_the_value_as_it_was(self) -> None:
        mocked = mock.MagicMock()
        self.assertEqual(om.shape([mocked, mock.Mock()]), ["builtins.list", [["unittest.mock.MagicMock", "mock"],
                                                                             ["unittest.mock.Mock", "mock"]]])
        self.assertEqual(mocked.mock_calls, [])          # a mock is a path, a tensor, anything it is asked for
        numbers = iter([1, 2])
        pairs = zip([1], [2])
        om.shape([numbers, pairs, (n for n in ())])
        self.assertEqual((list(numbers), list(pairs)), ([1, 2], [(1, 2)]))

        class Counting(list):
            walked = 0

            def __iter__(self):  # code of the module under test: not run by the recording
                type(self).walked += 1
                return super().__iter__()

        class Keyed(dict):
            def items(self):
                raise AssertionError("items was called")

        self.assertEqual(om.shape(Counting([1]))[1], [1])
        self.assertEqual(Counting.walked, 0)
        self.assertEqual(om.shape(Keyed(a=1))[1:], ["items", [["a", 1]]])

    def test_it_calls_no_function_that_a_test_may_have_replaced(self) -> None:
        import numpy as np
        values = [{1.5, "a"}, pathlib.Path("a"), np.arange(100.0), len, {"k": [1]}]
        expected = json.dumps(om.shape(values))
        trap = AssertionError("called while the test ran")
        with mock.patch("json.dumps", side_effect=trap), mock.patch("hashlib.sha256", side_effect=trap), \
                mock.patch("os.fspath", side_effect=trap), mock.patch("types.FunctionType", None):
            got = om.shape(values)
        self.assertEqual(json.dumps(got), expected)
        self.assertNotIn("unreadable", expected)

    def test_what_cannot_be_read_ends_and_raises_nothing(self) -> None:
        loop: list = []
        loop.append(loop)
        self.assertEqual(om.shape(loop), ["builtins.list", [["builtins.list", "cycle"]]])
        twice = [1]
        self.assertEqual(om.shape([twice, twice]), om.shape([[1], [1]]))     # met twice, not inside itself
        deep: list = []
        for _ in range(60):
            deep = [deep]
        self.assertIn('"..."', json.dumps(om.shape(deep)))
        wide = om.shape([[n] for n in range(200100)])                          # more parts than it follows
        self.assertEqual((wide[1][0], wide[1][199000], wide[1][-1]),
                         (["builtins.list", [0]], ["builtins.list", [199000]], ["builtins.list", "..."]))

        import numpy as np

        class Broken(np.ndarray):
            def tobytes(self, *args: object) -> bytes:
                raise RuntimeError("no bytes")

        self.assertEqual(om.shape(np.zeros(2).view(Broken))[1], "unreadable: RuntimeError")


def _record(value: object, how: str = "returned", name: str = "f", arguments: dict | None = None) -> list:
    """A record as the fork server writes it."""
    text = json.dumps(om.shape(value))
    left = json.dumps(["arguments", "items", [[key, om.shape(item)] for key, item in arguments.items()]]) \
        if arguments else ""
    digest = [hashlib.sha256(part.encode()).hexdigest()[:16] if part else "" for part in (text, left)]
    return [name, how, *digest, text, left]


def _differences(first: dict, second: dict, mutant: dict) -> dict:
    return om.differences((first, second), mutant)


class TestDifferences(unittest.TestCase):
    A = _record(1)
    B = _record(2)
    R = _record(ValueError("x"), "raised")

    def test_another_value_at_a_position_that_is_stable_without_the_mutant(self) -> None:
        once = {"t": [self.A, self.A]}
        self.assertEqual(_differences(once, once, {"t": [self.A, self.A]}), {})
        self.assertEqual(_differences(once, once, {"t": [self.A, self.B]}),
                         {("t", 1): "t: f returned 1, with the mutant 2"})
        self.assertEqual(_differences(once, once, {"t": [self.R, self.A]}), {("t", 0): (
            't: f returned 1, with the mutant f raised ["builtins.ValueError", "attributes", '
            '[["args", ["builtins.tuple", ["x"]]]]]')})
        self.assertEqual(_differences(once, once, {"t": [_record(1, name="g"), self.A]}),
                         {("t", 0): "t: f returned 1, with the mutant g returned 1"})
        # a part is never shown as if it were the whole value where the function or the way out differs
        self.assertEqual(_differences({"t": [_record((4, 6))]}, {"t": [_record((4, 6))]},
                                        {"t": [_record((4, 1.5), name="g")]}),
                         {("t", 0): 't: f returned ["builtins.tuple", [4, 6]], with the mutant g returned '
                                    '["builtins.tuple", [4, ["builtins.float", "0x1.8000000000000p+0"]]]'})

    def test_what_differs_without_the_mutant_says_nothing(self) -> None:
        first, second = {"t": [self.A, self.A]}, {"t": [self.A, self.B]}        # a clock at position 1
        self.assertEqual(_differences(first, second, {"t": [self.A, _record(3)]}), {})
        self.assertEqual(_differences(first, second, {"t": [self.A, self.B]}), {})
        self.assertEqual(list(_differences(first, second, {"t": [self.B, self.A]})), [("t", 0)])
        # there the function and the way out still count: they did not differ
        self.assertEqual(list(_differences(first, second, {"t": [self.A, self.R]})), [("t", 1)])
        self.assertEqual(_differences(first, {"t": [self.A, self.R]}, {"t": [self.A, _record(3, name="g")]}), {})
        # another number of values without the mutant: the whole test says nothing
        self.assertEqual(_differences(first, {"t": [self.A]}, {"t": [self.B, self.B]}), {})
        self.assertEqual(_differences(first, {}, {"t": [self.B, self.B]}), {})
        self.assertEqual(_differences({}, first, {"t": [self.B, self.B]}), {})

    def test_only_the_part_that_differs_without_the_mutant_says_nothing(self) -> None:
        def report(seconds: float, value: object) -> list:
            return _record(({"seconds": seconds, "value": value}, [value]))

        first, second = {"t": [report(1.5, 6)]}, {"t": [report(2.5, 6)]}
        self.assertEqual(_differences(first, second, {"t": [report(3.5, 6)]}), {})
        self.assertEqual(_differences(first, second, {"t": [report(3.5, 7)]}),
                         {("t", 0): 't: f returned at [0]["value"] 6, with the mutant 7'})
        self.assertEqual(_differences(first, second, {"t": [report(1.5, 7)]}),
                         {("t", 0): 't: f returned at [0]["value"] 6, with the mutant 7'})
        # inside the part that differs nothing is said, around it the value still is one
        nested = [{"t": [_record({"clock": [seconds, 1]})]} for seconds in (1.5, 2.5)]
        self.assertEqual(_differences(*nested, {"t": [_record({"clock": [3.5, 1]})]}), {})
        self.assertEqual(list(_differences(*nested, {"t": [_record({"clock": [3.5, 2]})]})), [("t", 0)])
        self.assertEqual(list(_differences(*nested, {"t": [_record({"clock": None})]})), [("t", 0)])
        self.assertEqual(_differences(*nested, {"t": [_record({"clock": [3.5, 1]}, name="g")]}),
                         {("t", 0): 't: f returned ["builtins.dict", "items", [["clock", ["builtins.list", '
                                    '[["builtins.float", "0x1.8000000000000p+0"], 1]]]]], with the mutant g returned '
                                    '["builtins.dict", "items", [["clock", ["builtins.list", [["builtins.float", '
                                    '"0x1.c000000000000p+1"], 1]]]]]'})

    def test_what_the_function_wrote_into_its_arguments_counts_too(self) -> None:
        def call(box: list, clock: float = 0.0) -> list:
            return _record(None, arguments={"self": {"clock": clock}, "box": box})

        once = {"t": [call([6])]}
        self.assertEqual(_differences(once, once, {"t": [call([6])]}), {})
        self.assertEqual(_differences(once, once, {"t": [call([1.5])]}),
                         {("t", 0): "t: f left its argument box[0] as 6, with the mutant 1.5"})
        # given nothing with the mutant (a generator that was started inside the module then)
        self.assertEqual(_differences(once, once, {"t": [_record(None)]}), {("t", 0): (
            't: f left its arguments ["arguments", "items", [["self", ["builtins.dict", "items", [["clock", '
            '["builtins.float", "0x0.0p+0"]]]]], ["box", ["builtins.list", [6]]]]], with the mutant null')})
        noisy = ({"t": [call([6], 1.0)]}, {"t": [call([6], 2.0)]})
        self.assertEqual(_differences(*noisy, {"t": [call([6], 3.0)]}), {})
        self.assertEqual(_differences(*noisy, {"t": [call([7], 3.0)]}),
                         {("t", 0): "t: f left its argument box[0] as 6, with the mutant 7"})

    def test_a_value_too_large_to_show_is_compared_by_its_digest(self) -> None:
        def large(digest: str) -> list:
            return ["f", "returned", digest, "", None, ""]

        once = {"t": [large("d1")]}
        self.assertEqual(_differences(once, once, {"t": [large("d1")]}), {})
        self.assertEqual(_differences(once, once, {"t": [large("d2")]}),
                         {("t", 0): "t: f returned another value (too large to show)"})
        # which part of it differs from run to run cannot be said, so it says nothing as a whole
        self.assertEqual(_differences(once, {"t": [large("d3")]}, {"t": [large("d2")]}), {})

    def test_another_number_of_values_and_what_happens_outside_the_tests(self) -> None:
        once = {"": [self.A], "t": [self.A, self.A]}
        self.assertEqual(_differences(once, once, {"": [self.A], "t": [self.A]}),
                         {("t", 1): "t: 2 values left the module, with the mutant 1"})
        self.assertEqual(_differences(once, once, {"": [self.A], "t": [self.A] * 3}),
                         {("t", 2): "t: 2 values left the module, with the mutant 3"})
        self.assertEqual(_differences(once, once, {"": [self.B], "t": [self.A, self.A]}),
                         {("", 0): "outside the tests: f returned 1, with the mutant 2"})
        # a test without a value has none: with the mutant, or without it
        self.assertEqual(_differences(once, once, {"": [self.A]}),
                         {("t", 0): "t: 2 values left the module, with the mutant 0"})
        self.assertEqual(_differences(once, once, {**once, "new": [self.A]}),
                         {("new", 0): "new: 0 values left the module, with the mutant 1"})
        # the first other value of a test is told; after it the positions may be shifted
        self.assertEqual(_differences(once, once, {"": [self.A], "t": [self.B, self.A, self.A]}),
                         {("t", 0): "t: f returned 1, with the mutant 2"})


class TestThreeRecordings(unittest.TestCase):
    """A third recording, made when a survivor shows a difference: what has changed since the first two."""

    def test_what_a_run_without_the_mutant_shows_by_now_is_not_the_mutant(self) -> None:
        monday, tuesday, six, seven = (_record(value) for value in ("Monday", "Tuesday", 6, 7))
        twice = ({"t": [monday], "u": [six]}, {"t": [monday], "u": [six]})   # both recorded on the same day
        mutant = {"t": [tuesday], "u": [seven]}
        self.assertEqual(sorted(om.differences(twice, mutant)), [("t", 0), ("u", 0)])
        self.assertEqual(sorted(om.differences((*twice, {"t": [tuesday], "u": [six]}), mutant)), [("u", 0)])
        self.assertEqual(sorted(om.differences((*twice, {"t": [monday], "u": [six]}), mutant)), [("t", 0), ("u", 0)])
        self.assertEqual(om.differences((*twice, {"t": [tuesday], "u": [seven]}), mutant), {})
        self.assertEqual(om.differences((*twice, {"t": [tuesday, tuesday], "u": [six]}), mutant),
                         {("u", 0): "u: f returned 6, with the mutant 7"})   # another number of values there

    def test_the_new_day_hides_its_own_place_and_not_the_value_next_to_it(self) -> None:
        def report(day: str, value: int) -> list:
            return _record({"day": day, "value": value})

        twice = ({"t": [report("Monday", 6)]}, {"t": [report("Monday", 6)]})
        today = {"t": [report("Tuesday", 6)]}
        self.assertEqual(om.differences((*twice, today), {"t": [report("Tuesday", 6)]}), {})
        self.assertEqual(om.differences((*twice, today), {"t": [report("Tuesday", 7)]}),
                         {("t", 0): 't: f returned at ["value"] 6, with the mutant 7'})
        # each recording adds the places where it differs from the first: a clock in the second, the day in the third
        clocks = [{"t": [_record({"day": day, "seconds": seconds, "value": 6})]}
                  for day, seconds in (("Monday", 1.5), ("Monday", 2.5), ("Tuesday", 3.5))]
        self.assertEqual(om.differences(clocks, {"t": [_record({"day": "Tuesday", "seconds": 4.5, "value": 6})]}), {})
        self.assertEqual(om.differences(clocks, {"t": [_record({"day": "Tuesday", "seconds": 4.5, "value": 7})]}),
                         {("t", 0): 't: f returned at ["value"] 6, with the mutant 7'})
        # a first record of the test that only the day has changed does not end the look at the next one
        twice = tuple({"t": [_record("Monday"), _record(6)]} for _ in range(2))
        self.assertEqual(om.differences((*twice, {"t": [_record("Tuesday"), _record(6)]}),
                                        {"t": [_record("Tuesday"), _record(7)]}),
                         {("t", 1): "t: f returned 6, with the mutant 7"})


class TestWhere(unittest.TestCase):
    """The place where two values part, in words a reader can follow into the object."""

    class Model:
        def __init__(self, alpha: float, weights: list) -> None:
            self.config = {"alpha": alpha, 3: "three"}
            self.weights = weights

    def _where(self, a: object, b: object) -> tuple[str, str, str]:
        path, one, two = om.where(om.shape(a), om.shape(b))
        return path, om._plain(one), om._plain(two)

    def test_the_path_names_attributes_keys_and_items(self) -> None:
        model = self.Model
        self.assertEqual(self._where(model(1.0, [1, 2]), model(float("inf"), [1, 2])),
                         ('.config["alpha"]', "1.0", "inf"))
        self.assertEqual(self._where(model(1.0, [1, 2]), model(1.0, [1, 5])), (".weights[1]", "2", "5"))
        self.assertEqual(self._where([0, (1, {"a": [2, 3]})], [0, (1, {"a": [2, 4]})]), ('[1][1]["a"][1]', "3", "4"))
        self.assertEqual(self._where({3: "three"}, {3: "four"}), ("[3]", '"three"', '"four"'))
        self.assertEqual(self._where({1.5: [1]}, {1.5: [2]}), ("[1.5][0]", "1", "2"))
        self.assertEqual(self._where({"layer.weight": 1}, {"layer.weight": 2}), ('["layer.weight"]', "1", "2"))
        self.assertEqual(self._where(6, 1.5), ("", "6", "1.5"))
        self.assertEqual(self._where(0.0, -0.0), ("", "0.0", "-0.0"))
        self.assertEqual(self._where(ValueError("negative"), ValueError("below one")),
                         (".args[0]", '"negative"', '"below one"'))
        self.assertEqual(self._where(ValueError("x", [1, 2]), ValueError("x", [1, 3])), (".args[1][1]", "2", "3"))
        self.assertEqual(self._where(1, 1), ("", "1", "1"))
        # a list of floats is no object with an attribute "builtins.float", a mapping no list of pairs
        self.assertEqual(self._where([1.0, 2.0], [1.0, 2.5]), ("[1]", "2.0", "2.5"))
        self.assertEqual(self._where([["a", 1]], [["a", 2]]), ("[0][1]", "1", "2"))

    def test_values_of_another_kind_or_length_are_shown_whole(self) -> None:
        self.assertEqual(self._where([1, 2], [1, 2, 3])[0], "")
        self.assertEqual(self._where({"a": [1, 2]}, {"a": [1, 2, 3]})[0], '["a"]')
        self.assertEqual(self._where({"a": 1}, {"b": 1})[0], "")                 # another key, not another value
        self.assertEqual(self._where({"a": 1, "c": 3}, {"b": 2, "c": 3})[0], "")
        self.assertEqual(self._where({"a": 1}, self.Model(1.0, []))[0], "")
        self.assertEqual(self._where(ValueError("x"), TypeError("x"))[0], "")
        self.assertEqual(self._where(1 + 2j, 1 + 3j)[0], "")
        import numpy as np
        path, one, two = self._where(self.Model(1.0, np.zeros(3)), self.Model(1.0, np.ones(3)))
        self.assertEqual(path, ".weights")
        self.assertIn("float64", one)
        self.assertNotEqual(one, two)
        self.assertEqual(len(om._plain("x" * 400)), 160)

    def test_every_place_where_two_values_part(self) -> None:
        model = self.Model
        # after the way through JSON, as the records take it: 0.0 and -0.0 part, nan and nan do not
        zero, minus, nan = (json.loads(json.dumps(om.shape([value]))) for value in (0.0, -0.0, float("nan")))
        self.assertEqual([path for path, _, _ in om.parted(zero, minus)], ["[0]"])
        self.assertEqual(om.parted(nan, json.loads(json.dumps(nan))), [])
        places = om.parted(om.shape(model(1.0, [1, 2, 3])), om.shape(model(2.0, [1, 5, 4])))
        self.assertEqual([(path, om._plain(one), om._plain(two)) for path, one, two in places],
                         [('.config["alpha"]', "1.0", "2.0"), (".weights[1]", "2", "5"), (".weights[2]", "3", "4")])
        self.assertEqual(om.parted(om.shape(model(1.0, [1])), om.shape(model(1.0, [1]))), [])
        self.assertEqual([path for path, _, _ in om.parted(om.shape([1, [2]]), om.shape([1, [2, 3]]))], ["[1]"])
        self.assertEqual((om._under("[1]", ["[1]"]), om._under("[1][0]", ["[1]"]), om._under("[1].a", ["[1]"])),
                         (True, True, True))
        self.assertEqual((om._under(".ab", [".a"]), om._under("[1]", ["[1][0]"]), om._under("", [".a"])),
                         (False, False, False))
        self.assertTrue(om._under(".ab", [".a", ".ab"]))


class TestJudge(unittest.TestCase):
    def test_verdicts(self) -> None:
        failed = "FAIL: test_a (test_m.TestA.test_a)\nERROR: test_b (test_m.TestA.test_b)\n"
        placeholder = "ERROR: test_m (unittest.loader._FailedTest.test_m)\n"
        for code, output, expected in (
            (0, "OK", ("SURVIVED", "")),
            (None, "", ("TIMEOUT", "")),
            (1, failed, ("KILLED", "FAIL test_a")),
            (1, "E.\nERROR: setUpClass (test_m.TestA)\n", ("KILLED", "ERROR setUpClass")),
            (1, placeholder, ("UNLOADED", "")),
            (1, failed + placeholder, ("UNLOADED", "")),
            (1, "Traceback ...\nSyntaxError", ("UNLOADED", "")),  # died before any test
        ):
            with self.subTest(code=code, output=output[:30]):
                self.assertEqual(om.judge(code, output), expected)


class TestOrder(unittest.TestCase):
    SOURCE = textwrap.dedent("""\
        LIMIT = 60 * 60


        def f(a,
              b=1):
            if (a and
                    b > 2):
                return 5
            while True:
                a += [b,
                      3]
            return [x for x in a if x]
        """)

    def test_the_lines_that_show_a_site_was_reached(self) -> None:
        found = om.sites(self.SOURCE)
        lines = {(site.line, site.kind, site.replacement): near
                 for site, near in zip(found, om.site_lines(self.SOURCE, found))}
        self.assertEqual(lines[1, "arith", "(60 / 60)"], {1})
        self.assertEqual(lines[5, "const", "2"], {5})                      # a default: the def runs it
        self.assertEqual(lines[6, "boolean", "(a or (b > 2))"], {6, 7})  # over two lines: either shows it
        self.assertEqual(lines[7, "const", "3"], {7})
        self.assertEqual(lines[9, "const", "False"], {9})
        self.assertEqual(lines[11, "const", "4"], {11})
        self.assertEqual(lines[12, "return", "return None"], set())      # behind "while True": not compiled

    def test_a_line_without_bytecode_belongs_to_its_statement(self) -> None:
        source = "def f(a):\n    x = 1\n    return a + (60 *\n                60)\n"
        found = om.sites(source)
        lines = {site.line: near for site, near in zip(found, om.site_lines(source, found))}
        self.assertEqual((lines[2], lines[4]), ({2}, {3}))  # 3600 is folded: no instruction on line 4

    def test_a_statement_without_bytecode_has_no_line_to_go_by(self) -> None:
        source = "def f(a):\n    if False:\n        a = 1\n    return a\n"
        found = om.sites(source)
        lines = {site.line: near for site, near in zip(found, om.site_lines(source, found))}
        self.assertEqual(lines[3], set())  # the compiler drops the block

    def test_the_quickest_class_that_reaches_the_line_goes_first(self) -> None:
        profile = {"": (0.0, [1], False), "m.Slow.a": (0.1, [7], False), "m.Slow.b": (9.0, [3, 7], False),
                   "m.Quick.z": (0.2, [7], False), "m.Quick.y": (0.3, [7, 8], False), "m.Quick.x": (0.0, [8], False),
                   "m.Other.a": (0.0, [2], False)}
        self.assertEqual(om.tests_for(profile, {7}), ["m.Quick.z", "m.Quick.y", "m.Slow.a", "m.Slow.b"])
        self.assertEqual(om.tests_for(profile, {3, 8}), ["m.Quick.x", "m.Quick.y", "m.Slow.b"])
        self.assertEqual(om.tests_for(profile, {99}), [])

    def test_whatever_could_notice_a_change_is_kept(self) -> None:
        profile = {"": (0.0, [1], False), "m.A.opaque": (0.0, [], True), "m.A.other": (0.0, [2], False),
                   "m.A.slow": (9.0, [7], True)}
        self.assertEqual(om.tests_for(profile, {7}), ["m.A.slow", "m.A.opaque"])
        self.assertEqual(om.tests_for(profile, {99}), ["m.A.opaque", "m.A.slow"])
        self.assertEqual(om.tests_for(profile, {1, 7}), ["m.A.slow", "m.A.opaque", "m.A.other"])  # also runs on import
        self.assertEqual(om.tests_for(profile, set()), ["m.A.opaque", "m.A.other", "m.A.slow"])  # no line known


class TestRun(unittest.TestCase):
    """The whole script on a throw-away repo whose module has one mutant of every verdict."""

    # without fork every mutant starts an interpreter: on a busy Windows machine that alone took over 3 s
    SECONDS = (3.0, 0.0) if hasattr(os, "fork") else (20.0, 0.0)
    MODULE = """\
        LIMIT = 3
        TABLE = [0][:LIMIT] or [][0]


        def total(n):
            value = 0
            while value < n:
                value = value + 1
            unpinned = 7
            return value
        """
    TESTS = """\
        import unittest

        import mini


        class TestMini(unittest.TestCase):
            def test_total(self):
                self.assertEqual(mini.total(3), 3)


        if __name__ == "__main__":
            unittest.main()
        """

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = pathlib.Path(folder.name)
        toolkit = self.repo / "src" / "toolkit"
        toolkit.mkdir(parents=True)
        (toolkit / "mini.py").write_text(textwrap.dedent(self.MODULE), encoding="utf-8")
        (toolkit / "test_mini.py").write_text(textwrap.dedent(self.TESTS), encoding="utf-8")
        (self.repo / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
        (self.repo / "ignored.txt").write_text("not copied\n", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=self.repo, check=True)
        # the module here needs neither numpy nor torch: the fork server need not import them
        light = om._FORK_SERVER.replace('for name in ("numpy", "torch"):', "for name in ():")
        self.assertNotEqual(light, om._FORK_SERVER)
        for name, value in (("REPO", self.repo), ("_FORK_SERVER", light)):
            patcher = mock.patch.object(om, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _main(self, *args: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = om.main(["mini", *args])
        return code, out.getvalue()

    def _statuses(self, *args: str) -> dict[tuple[int, str], str]:
        report = self.repo / "out.json"
        before = {p: p.read_bytes() for p in (self.repo / "src").rglob("*.py")}
        with mock.patch.object(om, "_LIMIT", self.SECONDS):
            code, out = self._main("--jobs", "2", "--json", str(report), *args)
        self.assertEqual(code, 0, out)
        self.assertEqual({p: p.read_bytes() for p in (self.repo / "src").rglob("*.py")}, before)
        data = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(data["tests"], ["test_mini"])
        self.assertEqual(sum(data["counts"].values()), len(data["mutants"]))
        self.assertIn(f"{len(data['mutants'])} mutants | KILLED {data['counts']['KILLED']} | ", out)
        return {(m["line"], m["mutated"]): m["status"] for m in data["mutants"]}

    def _check(self, statuses: dict[tuple[int, str], str]) -> None:
        self.assertEqual(statuses[7, "(value <= n)"], "KILLED")
        self.assertEqual(statuses[8, "(value - 1)"], "TIMEOUT")       # value runs to minus infinity
        self.assertEqual(statuses[9, "8"], "SURVIVED")
        self.assertEqual(statuses[2, "(([0][:LIMIT]) and ([][0]))"], "UNLOADED")  # IndexError on import
        self.assertEqual(statuses[10, "return None"], "KILLED")

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_forked_run(self) -> None:
        self._check(self._statuses())

    def test_fresh_interpreter_run(self) -> None:
        self._check(self._statuses("--fresh"))

    # Two functions; the test of the second one runs last. Every test notes its process and its name.
    TWO = """\
        def first(n):
            return n + 1


        def second(n):
            return n - 1


        def never(n):
            return n * 2
        """
    TWO_TESTS = """\
        import os
        import unittest

        import mini


        class TestTwo(unittest.TestCase):
            ready = False

            def setUp(self):
                with open(os.environ["MINI_LOG"], "a") as log:
                    log.write(f"{os.getpid()} {self._testMethodName}\\n")

            def test_a(self):
                type(self).ready = True
                self.assertEqual(mini.first(3), 4)

            def test_b(self):
                self.assertTrue(self.ready or not NEEDS_A)

            def test_c(self):
                self.assertEqual(mini.second(3), 2)
        """

    def _two(self, needs_a: bool, *args: str) -> tuple[dict, list[list[str]], str]:
        """(the report, the tests of every process in their order, the printed text) with one worker."""
        toolkit, log, report = self.repo / "src" / "toolkit", self.repo / "log.txt", self.repo / "out.json"
        (toolkit / "mini.py").write_text(textwrap.dedent(self.TWO), encoding="utf-8")
        tests = textwrap.dedent(self.TWO_TESTS).replace("NEEDS_A", str(needs_a))
        (toolkit / "test_mini.py").write_text(tests, encoding="utf-8")
        log.write_text("")
        with mock.patch.dict(os.environ, {"MINI_LOG": str(log)}):
            code, out = self._main("--jobs", "1", "--json", str(report), *args)
        self.assertEqual(code, 0, out)
        runs: dict[str, list[str]] = {}
        for line in log.read_text().splitlines():
            runs.setdefault(line.split()[0], []).append(line.split()[1])
        return json.loads(report.read_text(encoding="utf-8")), list(runs.values()), out

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_the_tests_that_reach_the_mutant_go_first_and_the_others_are_left_out(self) -> None:
        everything = ["test_a", "test_b", "test_c"]
        for options, never in (((), []), (("--all-tests",), [everything] * 3)):
            with self.subTest(options=options):
                report, runs, out = self._two(False, *options)
                self.assertEqual(runs[:3], [everything, everything, everything[::-1]])  # baseline, profile, reversed
                lines = [row["line"] for row in report["mutants"]]
                # one run more than mutants: the first kill of a list is checked without the mutant
                self.assertEqual(runs[3:], [["test_a"]] * (lines.count(2) + 1) + [["test_c"]] * (lines.count(6) + 1)
                                 + never)
                self.assertEqual({(row["status"], row["executed"]) for row in report["mutants"] if row["line"] != 10},
                                 {("KILLED", True)})
                self.assertEqual({(row["status"], row["executed"]) for row in report["mutants"] if row["line"] == 10},
                                 {("SURVIVED", False)})
                self.assertIn("mini.py:10:12 [arith] 'n * 2' -> '(n / 2)' (never executed)", out)
                self.assertNotIn("reversed order", out)

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_no_test_that_could_notice_the_mutant_is_left_out(self) -> None:
        """A constant read on import, a child process of either kind, the module's text, a module that fails to load."""
        module = """
            import sys
            LIMIT = 5


            def child(n):
                return n + 1


            def spawned(n):
                sys.exit(n + 1)


            def text(n):
                return n + 1


            def late(n):
                return n + 1
            """
        header = "import inspect, multiprocessing, subprocess, sys, unittest\nimport mini\n\n\n"
        tests = header + textwrap.dedent("""
            class TestAll(unittest.TestCase):
                def test_idle(self):
                    pass

                def test_constant(self):
                    self.assertEqual(mini.LIMIT, 5)

                def test_child(self):
                    subprocess.run([sys.executable, "-c", "import mini; assert mini.child(1) == 2"], check=True)

                def test_spawned(self):
                    process = multiprocessing.get_context("spawn").Process(target=mini.spawned, args=(1,))
                    process.start()
                    process.join()
                    self.assertEqual(process.exitcode, 2)

                def test_text(self):  # fills the cache of linecache, from which the next one could read
                    inspect.getsource(mini.text)

                def test_text_again(self):
                    self.assertIn("return n + 1", inspect.getsource(mini.text))
            """)
        toolkit = self.repo / "src" / "toolkit"
        (toolkit / "mini.py").write_text(textwrap.dedent(module), encoding="utf-8")
        (toolkit / "test_mini.py").write_text(tests, encoding="utf-8")
        guard = "import mini\nif mini.late(1) != 2:\n    raise ImportError('late')\n"
        idle = "class TestIdle(unittest.TestCase):\n    def test_idle(self):\n        pass\n"
        (toolkit / "test_other.py").write_text(guard + header + idle, encoding="utf-8")
        report = self.repo / "out.json"
        code, out = self._main("--tests", "test_mini", "test_other", "--jobs", "2", "--json", str(report))
        self.assertEqual(code, 0, out)
        status = {(row["original"], row["mutated"], row["line"]): (row["status"], row["by"])
                  for row in json.loads(report.read_text(encoding="utf-8"))["mutants"]}
        self.assertEqual(status["5", "6", 3], ("KILLED", "FAIL test_constant"))
        self.assertEqual(status["n + 1", "(n - 1)", 7], ("KILLED", "ERROR test_child"))
        self.assertEqual(status["n + 1", "(n - 1)", 11], ("KILLED", "FAIL test_spawned"))
        self.assertEqual(status["n + 1", "(n - 1)", 15], ("KILLED", "FAIL test_text_again"))
        self.assertEqual(status["n + 1", "(n - 1)", 19], ("UNLOADED", ""))

    def _by_mutant(self, tests: str, *args: str) -> dict[tuple[int, str], str]:
        (self.repo / "src" / "toolkit" / "mini.py").write_text(textwrap.dedent(self.TWO), encoding="utf-8")
        (self.repo / "src" / "toolkit" / "test_mini.py").write_text(textwrap.dedent(tests), encoding="utf-8")
        report = self.repo / "out.json"
        code, out = self._main("--jobs", "1", "--json", str(report), *args)
        self.assertEqual(code, 0, out)
        self.assertNotIn("reversed order", out)
        return {(row["line"], row["mutated"]): row["status"]
                for row in json.loads(report.read_text(encoding="utf-8"))["mutants"]}

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_a_process_started_outside_the_tests_counts_for_them(self) -> None:
        """In a class set-up, in a module set-up, while the test module is loaded (review 2026-12-24)."""
        header = """
            import subprocess
            import sys
            import unittest

            import mini


            def answer(call):
                code = f"import mini; print(mini.{call})"
                return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()


            """
        cases = {
            "class": """
                class TestFirst(unittest.TestCase):
                    def test_direct(self):
                        self.assertEqual(mini.second(3), 2)


                class TestChild(unittest.TestCase):
                    @classmethod
                    def setUpClass(cls):
                        cls.seen = answer("first(1)")

                    def test_child(self):
                        self.assertEqual(self.seen, "2")
                """,
            "module": """
                def setUpModule():
                    global seen
                    seen = answer("first(1)")


                class TestDirect(unittest.TestCase):
                    def test_direct(self):
                        self.assertEqual(mini.second(3), 2)


                class TestLater(unittest.TestCase):
                    def test_child(self):
                        self.assertEqual(seen, "2")
                """,
            "import": """
                seen = answer("first(1)")


                class TestLater(unittest.TestCase):
                    def test_direct(self):
                        self.assertEqual(mini.second(3), 2)

                    def test_child(self):
                        self.assertEqual(seen, "2")
                """}
        for where, body in cases.items():
            with self.subTest(where=where):
                status = self._by_mutant(textwrap.dedent(header) + textwrap.dedent(body))
                self.assertEqual({status[key] for key in status if key[0] == 2}, {"KILLED"})
                self.assertEqual({status[key] for key in status if key[0] == 10}, {"SURVIVED"})

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_a_kill_needs_the_same_tests_to_pass_without_the_mutant(self) -> None:
        """test_2 calls first() and ignores the answer, but fails if it runs alone (review 2026-12-24)."""
        tests = """
            import unittest

            import mini

            ready = []


            class TestReady(unittest.TestCase):
                def test_1(self):
                    ready.append(1)

                def test_2(self):
                    mini.first(1)
                    self.assertTrue(ready)

                def test_3(self):
                    ready.append(3)
                    self.assertEqual(mini.second(3), 2)
            """
        for options in ((), ("--all-tests",), ("--fresh",)):
            with self.subTest(options=options):
                status = self._by_mutant(tests, *options)
                self.assertEqual({status[key] for key in status if key[0] == 2}, {"SURVIVED"})
                self.assertEqual({status[key] for key in status if key[0] == 6}, {"KILLED"})

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_tests_that_depend_on_their_order_keep_it(self) -> None:
        report, runs, out = self._two(True)
        self.assertIn("not green in reversed order", out)
        self.assertEqual(runs[3:], [["test_a", "test_b", "test_c"][:3 if row["line"] != 2 else 1]
                                    for row in report["mutants"]])
        self.assertEqual({row["line"] for row in report["mutants"] if row["status"] == "SURVIVED"}, {10})

    def test_the_verdicts_are_those_of_fresh_interpreters(self) -> None:
        for needs_a in (False, True):
            with self.subTest(needs_a=needs_a):
                fresh, runs, _ = self._two(needs_a, "--fresh")
                self.assertEqual({row["executed"] for row in fresh["mutants"]}, {None})
                self.assertEqual(max(map(len, runs)), 3)
                if hasattr(os, "fork"):
                    forked, _, _ = self._two(needs_a)
                    self.assertEqual([row["status"] for row in forked["mutants"]],
                                     [row["status"] for row in fresh["mutants"]])

    def test_recheck_runs_the_survivors_and_keeps_the_other_verdicts(self) -> None:
        before, _, _ = self._two(False)
        toolkit, report = self.repo / "src" / "toolkit", self.repo / "out.json"
        old = self.repo / "old.json"
        shutil.move(report, old)
        extra = """
            import unittest

            import mini


            class TestNever(unittest.TestCase):
                def test_never(self):
                    self.assertEqual(mini.never(3), 6)
            """
        (toolkit / "test_extra.py").write_text(textwrap.dedent(extra), encoding="utf-8")
        with mock.patch.object(om, "apply", wraps=om.apply) as applied:
            code, out = self._main("--jobs", "1", "--tests", "test_extra", "--recheck", str(old), "--json", str(report))
        self.assertEqual(code, 0, out)
        after = json.loads(report.read_text(encoding="utf-8"))
        survivors = [row["line"] for row in before["mutants"] if row["status"] == "SURVIVED"]
        self.assertEqual(survivors, [10] * len(survivors))
        self.assertEqual(applied.call_count, len(survivors))
        self.assertEqual({row["status"] for row in after["mutants"]}, {"KILLED"})
        self.assertEqual(after["counts"]["KILLED"], len(before["mutants"]))
        self.assertEqual(after["tests"], ["test_mini", "test_extra"])
        self.assertEqual([row for row in after["mutants"] if row["line"] != 10],
                         [row for row in before["mutants"] if row["line"] != 10])
        # a report about other bytes or other mutants is refused
        data = json.loads(old.read_text(encoding="utf-8"))
        (toolkit / "mini.py").write_text(textwrap.dedent(self.TWO) + "# changed\n", encoding="utf-8")
        self._refused(old)
        (toolkit / "mini.py").write_text(textwrap.dedent(self.TWO), encoding="utf-8")
        old.write_text(json.dumps({**data, "mutants": data["mutants"][1:]}), encoding="utf-8")
        self._refused(old)
        # so is what is no report: the format before 2026-12-24, another file, none
        old.write_text(json.dumps({"module": "mini", "mutants": []}), encoding="utf-8")
        self._refused(old)
        old.write_text("no JSON", encoding="utf-8")
        self._refused(old)
        self._refused(self.repo / "absent.json")

    # --explain: each function has one kind of survivor.
    EXPLAIN = """\
        import time

        _CALLS = []


        def pair(n):
            return n + 1, n * 2


        def count(n):
            _CALLS.append(n)
            return len(_CALLS)


        def quiet(n):
            unused = n + 1
            return n


        def refuse(n):
            if n < 0:
                raise ValueError("negative")
            if n < 1:
                raise ValueError("below one")
            return n


        def clock(n):
            return time.perf_counter() - n


        def steps(n):
            for step in range(n):
                yield step * 2


        def inner(n):
            return n * 2


        def outer(n):
            return inner(n) > 0


        def own_bytes():
            with open(__file__, "rb") as source:
                return len(source.read())


        def never(n):
            return n * 2


        def anchor():
            _CALLS.append("anchored")


        def stamp(n):
            unused = n + 1
            return 0 if "anchored" in _CALLS else time.perf_counter()


        def mark():
            _CALLS.append(100)


        def marks():
            return max(call for call in [0] + _CALLS if isinstance(call, int))


        def fill(box, n):
            box.append(n * 2)


        def report(n):
            return {"seconds": time.perf_counter(), "value": n * 2}


        def more(n):
            for step in range(n + 0):
                yield step


        def trapped(n):
            return n * 2


        def rebound(box, n):
            box = [n * 2]
            return len(box)


        def drain(box, n):
            yield 0
            box.append(n * 2)
            yield 1


        class Thing:
            pass


        def release(obj, n):
            import weakref
            ref = weakref.ref(obj)
            del obj
            return ref() is None


        def configure(**options):
            options.setdefault("retries", 3)
            return sorted(options)


        def chunks(items, size=100, edge=(1, 2)):
            return list(items)


        def extend(**lists):
            for values in lists.values():
                values.append(7)


        def spill(box, n):
            box.append(n * 2)
            raise ValueError("full")


        def _fed(box, n):
            yield 0
            box.append(n * 2)
            yield 1


        def primed(box, n):
            feed = _fed(box, n)
            next(feed)
            return feed


        def guarded(n):
            try:
                yield n * 2
            except KeyError:
                yield n + 1


        def late(n):
            return n * 2


        def aside(n):
            return n * 2


        def bulk(n):
            return [n * 2] * 9000
        """
    EXPLAIN_TESTS = """\
        import cProfile
        import threading
        import unittest
        from unittest import mock

        import mini


        class TestExplain(unittest.TestCase):
            @classmethod
            def tearDownClass(cls):
                mini.late(3)

            def test_a_throw_into_a_generator(self):
                steps = mini.guarded(3)
                self.assertGreater(next(steps), 0)
                self.assertGreater(steps.throw(KeyError), 0)

            def test_a_trap_for_the_code_under_test_is_not_sprung_by_the_recording(self):
                trap = AssertionError("called while the test ran")
                with mock.patch("json.dumps", side_effect=trap), mock.patch("os.path.realpath", side_effect=trap), \
                        mock.patch("hashlib.sha256", side_effect=trap), mock.patch("os.fspath", side_effect=trap):
                    self.assertGreater(mini.own_bytes(), 0)             # opens a file: the audit hook
                    self.assertIsInstance(mini.clock(1), float)
                    self.assertGreater(mini.trapped(3), 0)
                    import colorsys                                      # a file whose code was not seen before:
                    self.assertEqual(colorsys.rgb_to_hsv(0, 0, 0)[2], 0)  # asked whether it is the module's

            def test_anchor(self):
                mini.anchor()

            def test_stamp(self):
                self.assertIsNotNone(mini.stamp(1))

            def test_pair(self):
                self.assertEqual(mini.pair(3)[0], 4)

            def test_count(self):
                self.assertGreater(mini.count(1), 0)

            def test_quiet(self):
                self.assertEqual(mini.quiet(3), 3)
                self.assertGreater(mini.count(0), 0)

            def test_refuse(self):
                with self.assertRaises(ValueError):
                    mini.refuse(-1)
                self.assertEqual(mini.refuse(2), 2)

            def test_clock(self):
                self.assertIsInstance(mini.clock(1), float)

            def test_steps(self):
                self.assertEqual(len(list(mini.steps(3))), 3)

            def test_outer(self):
                self.assertTrue(mini.outer(3))

            def test_own_bytes(self):
                self.assertGreater(mini.own_bytes(), 0)

            def test_mark(self):
                mini.mark()

            def test_marks_after(self):
                self.assertLess(mini.marks(), 101)

            def test_fill(self):
                box = []
                mini.fill(box, 3)
                self.assertEqual(len(box), 1)

            def test_report(self):
                self.assertIn("value", mini.report(3))

            def test_more(self):
                self.assertGreater(len(list(mini.more(3))), 2)

            def test_rebound(self):
                self.assertEqual(mini.rebound([], 3), 1)

            def test_drain(self):
                box = []
                self.assertEqual(list(mini.drain(box, 3)), [0, 1])
                self.assertEqual(len(box), 1)

            def test_release(self):
                self.assertTrue(mini.release(mini.Thing(), 1))

            def test_configure(self):
                self.assertEqual(mini.configure(a=1), ["a", "retries"])

            def test_chunks(self):
                self.assertEqual(mini.chunks([1]), [1])

            def test_extend(self):
                values = []
                mini.extend(a=values)
                self.assertEqual(len(values), 1)

            def test_spill(self):
                box = []
                with self.assertRaises(ValueError):
                    mini.spill(box, 3)
                self.assertEqual(len(box), 1)

            def test_primed(self):
                box = []
                self.assertEqual(next(mini.primed(box, 3)), 1)
                self.assertEqual(len(box), 1)

            def test_aside(self):
                worker = threading.Thread(target=mini.aside, args=(3,))
                worker.start()
                worker.join()

            def test_bulk(self):
                self.assertEqual(len(mini.bulk(3)), 9000)

            def test_profiled(self):
                profiler = cProfile.Profile()
                profiler.enable()
                try:
                    self.assertGreater(mini.own_bytes(), 0)
                finally:
                    profiler.disable()
        """

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_explain_says_whether_a_test_received_another_value(self) -> None:
        toolkit, report = self.repo / "src" / "toolkit", self.repo / "out.json"
        (toolkit / "mini.py").write_text(textwrap.dedent(self.EXPLAIN), encoding="utf-8")
        (toolkit / "test_mini.py").write_text(textwrap.dedent(self.EXPLAIN_TESTS), encoding="utf-8")
        code, out = self._main("--jobs", "2", "--explain", "--json", str(report))
        self.assertEqual(code, 0, out)
        rows = {(row["line"], row["mutated"]): row for row in json.loads(report.read_text(encoding="utf-8"))["mutants"]}
        answers = {key: (row["status"], row.get("received")) for key, row in rows.items()}
        # the test looks at the first value only: the second one arrives changed and nobody asserts it
        self.assertEqual(answers[7, "(n / 2)"], ("SURVIVED", "other"))
        self.assertEqual(rows[7, "(n / 2)"]["difference"],
                         "test_mini.TestExplain.test_pair: pair returned at [1] 6, with the mutant 1.5")
        self.assertEqual(answers[7, "(n - 1)"], ("KILLED", None))
        # A value that never leaves the function. test_own_bytes receives another length with every mutant, which
        # follows the bytes of the mutant and not what it does: no difference.
        self.assertEqual(answers[16, "(n - 1)"], ("SURVIVED", "same"))
        self.assertNotIn("difference", rows[16, "(n - 1)"])
        # the test asks for the class of the error only: another check answers in its place
        self.assertEqual(answers[22, "pass"], ("SURVIVED", "other"))
        self.assertEqual(rows[22, "pass"]["difference"], 'test_mini.TestExplain.test_refuse: refuse raised at '
                         '.args[0] "negative", with the mutant "below one"')
        self.assertEqual(answers[21, "(n <= 0)"], ("SURVIVED", "same"))      # no test has the input 0
        # what differs from run to run without the mutant says nothing
        self.assertEqual(answers[29, "((time.perf_counter()) + n)"], ("SURVIVED", "same"))
        # a generator: every value it yields leaves the module
        self.assertEqual(answers[34, "(step / 2)"], ("SURVIVED", "other"))
        self.assertEqual(rows[34, "(step / 2)"]["difference"],
                         "test_mini.TestExplain.test_steps: steps yielded 0, with the mutant 0.0")
        # only what reaches a caller outside counts: inner() returns another number, outer() the same answer
        self.assertEqual(answers[38, "(n / 2)"], ("SURVIVED", "same"))
        # nothing executes it: there is nothing to compare
        self.assertEqual(answers[51, "(n / 2)"], ("SURVIVED", None))
        # stamp() answers 0 where all tests run (test_anchor comes first) and a clock where only its own test
        # does, as for a mutant of its lines: the answer comes from the whole suite, not from the part of it
        self.assertEqual(answers[59, "(n - 1)"], ("SURVIVED", "same"))
        self.assertEqual(answers[60, "1"], ("SURVIVED", "other"))
        self.assertEqual(rows[60, "1"]["difference"],
                         "test_mini.TestExplain.test_stamp: stamp returned 0, with the mutant 1")
        self.assertEqual(answers[60, '(("anchored") not in _CALLS)'], ("SURVIVED", "other"))
        # and what a mutant leaves behind reaches a test that never executes its line
        self.assertEqual(answers[55, "pass"], ("SURVIVED", "other"))
        self.assertEqual(rows[55, "pass"]["difference"],
                         "test_mini.TestExplain.test_count: count returned 2, with the mutant 1")
        self.assertRegex(rows[60, '(("anchored") not in _CALLS)']["difference"],
                         r"^test_mini\.TestExplain\.test_stamp: stamp returned 0, with the mutant \d+\.\d+$")
        # test_marks_after fails with this one, in this order and in no other: it never executes the line, so
        # the mutant was not run with it. Said, not passed over as "the same values".
        self.assertEqual(answers[64, "101"], ("SURVIVED", None))
        self.assertEqual(rows[64, "101"]["difference"], om._NOT_GREEN)
        self.assertIn("NOT GREEN mini.py:64:19 [const] '101': all tests in their order do not pass", out)
        # what a function writes into an object it was given leaves the module as well
        self.assertEqual(answers[72, "(n / 2)"], ("SURVIVED", "other"))
        self.assertEqual(rows[72, "(n / 2)"]["difference"],
                         "test_mini.TestExplain.test_fill: fill left its argument box[0] as 6, with the mutant 1.5")
        # a clock inside the value hides itself, not the number next to it
        self.assertEqual(answers[76, "(n / 2)"], ("SURVIVED", "other"))
        self.assertEqual(rows[76, "(n / 2)"]["difference"],
                         'test_mini.TestExplain.test_report: report returned at ["value"] 6, with the mutant 1.5')
        # one value more than without the mutant
        self.assertEqual(answers[80, "1"], ("SURVIVED", "other"))
        self.assertEqual(rows[80, "1"]["difference"],
                         "test_mini.TestExplain.test_more: more returned null, with the mutant more yielded 3")
        self.assertEqual(answers[80, "(n - 0)"], ("SURVIVED", "same"))
        # a value that leaves the module while a test has replaced json.dumps by a trap is still read
        self.assertEqual(answers[85, "(n / 2)"], ("SURVIVED", "other"))
        self.assertEqual(rows[85, "(n / 2)"]["difference"], "test_mini.TestExplain.test_a_trap_for_the_code_under_test"
                         "_is_not_sprung_by_the_recording: trapped returned 6, with the mutant 1.5")
        # a name the function binds anew is not what the caller gave it
        self.assertEqual(answers[89, "(n / 2)"], ("SURVIVED", "same"))
        # the objects a generator was given are looked at again each time it hands over
        self.assertEqual(answers[95, "(n / 2)"], ("SURVIVED", "other"))
        self.assertEqual(rows[95, "(n / 2)"]["difference"],
                         "test_mini.TestExplain.test_drain: drain left its argument box[0] as 6, with the mutant 1.5")
        # the dict of **names is new with every call: what the function puts into it, no caller sees
        self.assertEqual(answers[111, "4"], ("SURVIVED", "same"))
        # a default is an argument too, but no caller receives it
        self.assertEqual((answers[115, "101"], answers[115, "3"]), (("SURVIVED", "same"),) * 2)
        # the objects behind **names are the caller's
        self.assertEqual(rows[121, "8"]["difference"],
                         'test_mini.TestExplain.test_extend: extend left its argument lists["a"][0] as 7, '
                         'with the mutant 8')
        # what a function wrote into an object before it raised
        self.assertEqual(rows[125, "(n / 2)"]["difference"],
                         "test_mini.TestExplain.test_spill: spill left its argument box[0] as 6, with the mutant 1.5")
        # a generator that the module itself has started and a test drives on
        self.assertEqual(rows[131, "(n / 2)"]["difference"],
                         "test_mini.TestExplain.test_primed: _fed left its argument box[0] as 6, with the mutant 1.5")
        # a generator entered by throw()
        self.assertEqual(rows[145, "(n - 1)"]["difference"],
                         "test_mini.TestExplain.test_a_throw_into_a_generator: guarded yielded 4, with the mutant 2")
        # after the last test
        self.assertEqual(rows[149, "(n / 2)"]["difference"], "outside the tests: late returned 6, with the mutant 1.5")
        # another thread is not recorded (and does not disturb the count of the main one)
        self.assertEqual(answers[153, "(n / 2)"], ("SURVIVED", "same"))
        # a value too long to keep is compared by its digest
        self.assertEqual(rows[157, "(n / 2)"]["difference"],
                         "test_mini.TestExplain.test_bulk: bulk returned another value (too large to show)")
        survivors = [row for row in rows.values() if row["status"] == "SURVIVED"]
        other, same = (sum(row.get("received") == answer for row in survivors) for answer in ("other", "same"))
        self.assertIn(f"of {len(survivors)} survivors: {other} a test received another value and passed "
                      f"(no assertion on it) | {same} the same values in every test | "
                      f"{len(survivors) - other - same} not measured", out)
        self.assertIn("RECEIVED mini.py:7:", out)
        self.assertEqual(out.count("RECEIVED "), other)
        self.assertEqual((other, len(survivors) - other - same), (32, 5), sorted(answers.items()))
        self.assertEqual(om._ENV["PYTHONHASHSEED"], "0")   # else a set of strings has another order in every server
        # a later report without --explain does not keep the answers of this one
        old = self.repo / "old.json"
        shutil.move(report, old)
        code, out = self._main("--jobs", "1", "--recheck", str(old), "--json", str(report))
        self.assertEqual(code, 0, out)
        again = json.loads(report.read_text(encoding="utf-8"))["mutants"]
        self.assertEqual([row["status"] for row in again], [row["status"] for row in rows.values()])
        self.assertFalse(any("received" in row or "difference" in row for row in again))
        self.assertNotIn("RECEIVED", out)

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_explain_does_not_need_to_know_which_test_executes_which_line(self) -> None:
        toolkit, report = self.repo / "src" / "toolkit", self.repo / "out.json"
        (toolkit / "mini.py").write_text("def pair(n):\n    return n + 1, n * 2\n", encoding="utf-8")
        (toolkit / "test_mini.py").write_text(textwrap.dedent("""\
            import sys
            import unittest

            import mini


            class TestMini(unittest.TestCase):
                def test_nobody_counts_the_lines(self):
                    self.assertIsNone(sys.monitoring.get_tool(sys.monitoring.COVERAGE_ID))

                def test_pair(self):
                    self.assertEqual(mini.pair(3)[0], 4)
            """), encoding="utf-8")
        code, out = self._main("--jobs", "1", "--explain", "--json", str(report))
        self.assertEqual(code, 0, out)
        self.assertIn("not green while it was recorded which test executes which line", out)
        rows = {row["mutated"]: row for row in json.loads(report.read_text(encoding="utf-8"))["mutants"]}
        self.assertEqual({name: (row["status"], row["executed"], row.get("received")) for name, row in rows.items()},
                         {"(n - 1)": ("KILLED", None, None), "2": ("KILLED", None, None),
                          "return None": ("KILLED", None, None), "(n / 2)": ("SURVIVED", None, "other"),
                          "3": ("SURVIVED", None, "other")})
        self.assertEqual(rows["3"]["difference"],
                         "test_mini.TestMini.test_pair: pair returned at [1] 6, with the mutant 9")

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_explain_knows_what_has_changed_for_every_run_since_it_recorded(self) -> None:
        toolkit, report = self.repo / "src" / "toolkit", self.repo / "out.json"
        runs = pathlib.Path(tempfile.mkdtemp()) / "runs"
        self.addCleanup(shutil.rmtree, runs.parent, True)
        (toolkit / "mini.py").write_text(textwrap.dedent(f"""\
            import os
            import pathlib
            import sys

            RUNS = pathlib.Path({str(runs)!r})


            def day():
                recorded = sys.monitoring.get_tool(4) is not None
                done = len(RUNS.read_text()) if RUNS.exists() else 0
                return "Tuesday" if recorded and done > 1 else "Monday"


            def dated(n):
                return {{"day": day(), "value": n * 2}}


            def quiet(n):
                unused = n + 1
                return n


            def parent():
                return os.getppid()
            """), encoding="utf-8")
        (toolkit / "test_mini.py").write_text(textwrap.dedent("""\
            import sys
            import unittest

            import mini


            class TestMini(unittest.TestCase):
                @classmethod
                def tearDownClass(cls):
                    if sys.monitoring.get_tool(4) is not None:  # one more recorded run has ended
                        with open(mini.RUNS, "a") as runs:
                            runs.write("x")

                def test_dated(self):
                    self.assertIn("value", mini.dated(3))

                def test_parent(self):
                    self.assertGreater(mini.parent(), 0)

                def test_quiet(self):
                    self.assertEqual(mini.quiet(3), 3)
            """), encoding="utf-8")
        with mock.patch.object(om, "differences", wraps=om.differences) as compared:
            code, out = self._main("--jobs", "1", "--explain", "--json", str(report))
        self.assertEqual(code, 0, out)
        rows = {(row["line"], row["mutated"]): row for row in json.loads(report.read_text(encoding="utf-8"))["mutants"]}
        # with the day of the two recordings every survivor would show a difference; it is the day's, not theirs
        self.assertEqual((rows[19, "(n - 1)"]["status"], rows[19, "(n - 1)"]["received"]), ("SURVIVED", "same"))
        # and the new day hides its own place, not the number next to it
        self.assertEqual(rows[15, "(n / 2)"]["difference"],
                         'test_mini.TestMini.test_dated: dated returned at ["value"] 6, with the mutant 1.5')
        # the two recordings come from two server processes, also where one runner does all the work: what
        # follows the addresses of objects is the same in every run of one server
        first, second = compared.call_args_list[0].args[0]
        servers = [json.loads(recording["test_mini.TestMini.test_parent"][0][4]) for recording in (first, second)]
        self.assertNotEqual(*servers)

    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_a_run_that_ends_before_its_record_does_not_get_the_one_before(self) -> None:
        toolkit = self.repo / "src" / "toolkit"
        (toolkit / "mini.py").write_text("def double(n):\n    return n * 2\n", encoding="utf-8")
        (toolkit / "test_mini.py").write_text(textwrap.dedent("""\
            import os
            import pathlib
            import unittest

            import mini


            class TestMini(unittest.TestCase):
                def test_double(self):
                    self.assertEqual(mini.double(3), 6)
                    if pathlib.Path(__file__).with_name("leave").exists():
                        os._exit(0)  # as a mutated branch may do: no failure, and nothing written
            """), encoding="utf-8")
        runner = om.Runner(self.repo, ["test_mini"], False)
        try:
            self.assertEqual(runner.run(30.0, None, observe=str(toolkit / "mini.py"))[0], 0)
            self.assertEqual([record[:2] for record in runner.seen()["test_mini.TestMini.test_double"]],
                             [["double", "returned"]])
            (toolkit / "leave").write_text("", encoding="utf-8")
            self.assertEqual(runner.run(30.0, None, observe=str(toolkit / "mini.py"))[0], 0)
            self.assertIsNone(runner.seen())
        finally:
            runner.stop()
            runner.close()

    def test_explain_needs_the_fork(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            self._main("--explain", "--fresh")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("not with --fresh", err.getvalue())

    def _refused(self, report: pathlib.Path) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            self._main("--recheck", str(report))
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("measure it again", err.getvalue())

    def test_a_red_baseline_ends_the_run(self) -> None:
        path = self.repo / "src" / "toolkit" / "test_mini.py"
        path.write_text(path.read_text(encoding="utf-8").replace("(3), 3)", "(3), 4)"), encoding="utf-8")
        code, out = self._main("--fresh", "--jobs", "1")
        self.assertEqual(code, 3)
        self.assertIn("baseline not green", out)
        self.assertNotIn("mutants |", out)

    def test_list_runs_nothing(self) -> None:
        with mock.patch.object(om, "Runner", side_effect=AssertionError):
            code, out = self._main("--list")
        self.assertEqual(code, 0)
        self.assertIn("9: const: unpinned = 7 -> 8", out)

    def test_the_copy_is_a_repository_without_ignored_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            target = pathlib.Path(folder)
            om._copy_repo(target)
            self.assertFalse((target / "ignored.txt").exists())
            head = subprocess.run(["git", "status", "--porcelain"], cwd=target, check=True, capture_output=True)
            self.assertEqual(head.stdout, b"")
            subprocess.run(["git", "rev-parse", "HEAD"], cwd=target, check=True, stdout=subprocess.DEVNULL)

    # The first mutant (LOOP = True) starts a child process and never ends; both ids are noted.
    ENDLESS = """\
        import os
        import subprocess
        import sys

        LOOP = False


        def total(n):
            if LOOP:
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
                with open(os.environ["MINI_PIDS"], "a") as notes:
                    notes.write(f"{os.getpid()} {child.pid}\\n")
                while True:
                    pass
            return n
        """

    def _endless(self) -> pathlib.Path:
        path = self.repo / "src" / "toolkit" / "mini.py"
        path.write_text(textwrap.dedent(self.ENDLESS), encoding="utf-8")
        notes = self.repo / "pids.txt"
        self._kill_noted(notes)  # what a failed subtest left behind, before its ids are forgotten
        notes.unlink(missing_ok=True)
        self.addCleanup(self._kill_noted, notes)
        return notes

    @staticmethod
    def _noted(notes: pathlib.Path) -> list[int]:
        return [int(pid) for pid in notes.read_text().split()] if notes.exists() else []

    def _kill_noted(self, notes: pathlib.Path) -> None:
        for pid in self._noted(notes):
            if self._alive(pid, patience=0.0):
                os.kill(pid, signal.SIGKILL)

    @staticmethod
    def _alive(pid: int, patience: float = 10.0) -> bool:
        end = time.monotonic() + patience
        while True:  # an orphan is reaped by init, which may take a moment
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            stat = pathlib.Path(f"/proc/{pid}/stat")
            if stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return False
            if time.monotonic() >= end:
                return True
            time.sleep(0.05)

    @unittest.skipUnless(hasattr(os, "killpg"), "POSIX process groups")
    def test_a_timeout_leaves_no_process_behind(self) -> None:
        for mode in ([], ["--fresh"]):
            with self.subTest(mode=mode):
                notes = self._endless()
                with mock.patch.dict(os.environ, {"MINI_PIDS": str(notes)}):
                    self.assertEqual(self._statuses(*mode)[5, "True"], "TIMEOUT")
                pids = self._noted(notes)
                self.assertGreaterEqual(len(pids), 2)
                self.assertEqual([pid for pid in pids if self._alive(pid)], [])

    @unittest.skipUnless(hasattr(os, "killpg"), "POSIX signals")
    def test_a_stopped_run_leaves_no_process_and_no_copy_behind(self) -> None:
        # Defects (2026-12-24): Ctrl+C left the endless mutant running, SIGTERM left the copies.
        script = self.repo / "scripts" / "operator_mutants.py"
        script.parent.mkdir()
        shutil.copyfile(_ROOT / "scripts" / "operator_mutants.py", script)
        for mode in ([], ["--fresh"]):
            for number, whole_group in ((signal.SIGINT, True), (signal.SIGTERM, False)):
                with self.subTest(mode=mode, signal=number.name), tempfile.TemporaryDirectory() as temporary:
                    notes = self._endless()
                    with subprocess.Popen(
                            [sys.executable, str(script), "mini", "--jobs", "1", *mode], start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env={**os.environ, "MINI_PIDS": str(notes), "TMPDIR": temporary}) as process:
                        try:
                            end = time.monotonic() + 60
                            while len(self._noted(notes)) < 2 and process.poll() is None and time.monotonic() < end:
                                time.sleep(0.05)
                            pids = self._noted(notes)
                            self.assertEqual(len(pids), 2)
                            self.assertTrue(os.listdir(temporary))
                            os.killpg(process.pid, number) if whole_group else process.send_signal(number)
                            self.assertEqual(process.wait(9), 128 + number)  # sooner than the mutant's time limit
                        finally:
                            process.kill()
                    self.assertEqual([pid for pid in pids if self._alive(pid)], [])
                    self.assertEqual(os.listdir(temporary), [])

    def test_a_stopped_run_has_named_the_survivors_so_far(self) -> None:
        seen, out = [], io.StringIO()

        def second_one_stops(source: str, site: om.Site) -> str:
            seen.append(site)
            if len(seen) > 1:
                raise KeyboardInterrupt
            return source  # unchanged, so it survives

        with mock.patch.object(om, "apply", second_one_stops), contextlib.redirect_stdout(out), \
                self.assertRaises(KeyboardInterrupt):
            om.main(["mini", "--jobs", "1"])
        self.assertRegex(out.getvalue(), r"^SURVIVED mini\.py:1:9 ")

    def test_a_script_outside_the_toolkit_is_measured_by_the_tests_named(self) -> None:
        (self.repo / "scripts").mkdir()
        toolkit, script = self.repo / "src" / "toolkit", self.repo / "scripts" / "gate.py"
        (toolkit / "mini.py").rename(script)
        text = (toolkit / "test_mini.py").read_text(encoding="utf-8")
        loaded = ("import importlib.util, pathlib\n"
                  "spec = importlib.util.spec_from_file_location(\"gate\", pathlib.Path(__file__).resolve()"
                  ".parents[2] / \"scripts\" / \"gate.py\")\n"
                  "mini = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(mini)\n")
        self.assertIn("import mini\n", text)
        (toolkit / "test_gate_script.py").write_text(text.replace("import mini\n", loaded), encoding="utf-8")
        before, report = script.read_bytes(), self.repo / "out.json"
        with mock.patch.object(om, "_LIMIT", self.SECONDS), contextlib.redirect_stdout(io.StringIO()) as out:
            code = om.main(["scripts/gate", "--tests", "test_gate_script", "--jobs", "2", "--json", str(report)])
        self.assertEqual(code, 0, out.getvalue())
        self.assertEqual(script.read_bytes(), before)
        rows = json.loads(report.read_text(encoding="utf-8"))["mutants"]
        self._check({(m["line"], m["mutated"]): m["status"] for m in rows})
        # the lines each test executes were recorded for this file too; only the forked process records them
        recorded = True if hasattr(os, "fork") else None
        self.assertEqual({m["executed"] for m in rows if m["line"] == 9}, {recorded})
        self.assertIn("SURVIVED scripts/gate.py:9:", out.getvalue())

    def test_bad_calls(self) -> None:
        # a path that leaves the repository is refused although it names a file: the copy would not hold it
        inside = str(self.repo / "src" / "toolkit" / "mini")
        climbing = f"src/../../{self.repo.name}/src/toolkit/mini"
        self.assertTrue(pathlib.Path(inside + ".py").is_file() and (self.repo / f"{climbing}.py").is_file())
        for args in (["no_such_module"], ["mini", "--jobs", "0"], [inside], [climbing], ["scripts/none"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as caught:
                om.main(args)
            self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
