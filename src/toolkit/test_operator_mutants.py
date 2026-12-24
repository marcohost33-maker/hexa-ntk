"""Tests for scripts/operator_mutants.py: every operator class, what is left alone, the verdicts, one real run."""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import textwrap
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


class TestRun(unittest.TestCase):
    """The whole script on a throw-away repo whose module has one mutant of every verdict."""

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
        patcher = mock.patch.object(om, "REPO", self.repo)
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
        with mock.patch.object(om, "_LIMIT", (1.0, 0.0)):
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

    def test_bad_calls(self) -> None:
        for args in (["no_such_module"], ["mini", "--jobs", "0"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as caught:
                om.main(args)
            self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
