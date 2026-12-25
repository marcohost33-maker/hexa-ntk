"""Tests for scripts/operator_mutants.py: every operator class, what is left alone, the verdicts, one real run."""
from __future__ import annotations

import ast
import contextlib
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
        with mock.patch.object(om, "_LIMIT", (3.0, 0.0)):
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
        with mock.patch.object(om, "_LIMIT", (3.0, 0.0)), contextlib.redirect_stdout(io.StringIO()) as out:
            code = om.main(["scripts/gate", "--tests", "test_gate_script", "--jobs", "2", "--json", str(report)])
        self.assertEqual(code, 0, out.getvalue())
        self.assertEqual(script.read_bytes(), before)
        rows = json.loads(report.read_text(encoding="utf-8"))["mutants"]
        self._check({(m["line"], m["mutated"]): m["status"] for m in rows})
        # the lines each test executes were recorded for this file too
        self.assertEqual({m["executed"] for m in rows if m["line"] == 9}, {True})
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
