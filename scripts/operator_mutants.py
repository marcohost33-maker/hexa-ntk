#!/usr/bin/env python3
"""operator_mutants.py - systematic operator mutants, independent of the hand-written catalogue.

Why (2026-12-23, lesson from Digi PR #67-72, "Eigene Mutanten messen nur die eigene
Vorstellung"): every mutant in ``scripts/mutation_probe.py`` was written by whoever
wrote the fix and its test, so 545/545 killed says that the known fixes stay pinned,
not that the tests see an arbitrary small fault. This script derives mutants from the
syntax tree alone, with the usual operator classes of mutation testing tools:

    compare   < <= > >= == != is in: boundary shifted, or negated
    boolean   and <-> or; ``not x`` -> ``x``
    arith     + <-> -, * <-> /, // -> /, % -> *, ** -> *; also in ``x += y``
    const     int n -> n + 1, float x -> 2 x (0.0 -> 1.0), True <-> False
    branch    the condition of if / while / a ternary / a comprehension filter negated
    raise     ``raise ...`` -> ``pass`` (a guard that no longer refuses)
    call      a call used as a statement -> ``pass`` (a check that is never made)
    return    ``return x`` -> ``return None``

Not mutated: annotations, strings, everything inside a ``raise`` statement or a
``warnings.warn``/logger/print call (message text), and ``if __name__ == ...`` blocks.

Each worker owns a throw-away copy of the repo's tracked files, so the working tree is
never touched, whatever kills the run. Ctrl+C and SIGTERM stop the test processes with
their children and remove the copies. A mutant is

    KILLED    a test failed or errored
    UNLOADED  the test module could not be imported: no test looked at the mutant
    TIMEOUT   the run exceeded the limit (detected, as in Stryker's metrics; listed apart)
    SURVIVED  no test noticed it: a gap in the tests, or an equivalent mutant

Which tests run is decided per mutant: the baseline records which lines of the module each
test executes (``sys.monitoring``), how long it takes, and whether it (or the set-up of its
class) starts a process or opens the module's own file, which the recording cannot follow.
The tests that execute the mutated line go first, the quickest class first, then those that
start a process or open the file. The rest cannot notice the mutant and is left out, unless
the line also runs outside any test (import, ``setUpClass``): then every test runs. What this
can miss is a test that sees the fault only through something an earlier test left behind (a
filled cache) or in a code object it never calls: a survivor too many. ``--all-tests`` leaves
nothing out. A kill too many could come from tests that need another one before them, so a
kill counts only if the same tests, in the same order, pass without the mutant; if they do
not, the mutant runs all tests in their own order. The baseline must also be green in
reversed order, else every mutant does that, as with ``--fresh``. A survivor that no test
executes in its own process is marked "never executed": that gap needs a test, the others
need a sharper assertion.

A survivor is a question, not a verdict: read it. An equivalent mutant (same behaviour
for every input) cannot be killed, so no threshold is enforced and no score is a gate.

    python scripts/operator_mutants.py ema_hex_v3                      # its test_<module>
    python scripts/operator_mutants.py ema_hex_v3 --tests test_ema_hex_v3 test_runner_hex_v3
    python scripts/operator_mutants.py ema_hex_v3 --list               # sites only
    python scripts/operator_mutants.py ema_hex_v3 --jobs 4 --json out.json
    python scripts/operator_mutants.py ema_hex_v3 --recheck out.json --json out2.json
    python scripts/operator_mutants.py scripts/verify_sources --tests test_verify_sources_gate

A name with a slash is a path from the repository root without ``.py``: the gate scripts
and the engine decide what counts as evidence, so their tests are worth the same question.

``--recheck`` runs only the survivors of an earlier report of the same module bytes and
takes over its other verdicts: for new tests, or for slower test modules after the quick
ones. It is right only while no test was removed or weakened in between.

Exit codes: 0 the run finished (survivors are printed); 2 bad call; 3 baseline not green;
130 Ctrl+C; 143 SIGTERM.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import pathlib
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from typing import Iterator, NamedTuple

REPO = pathlib.Path(__file__).resolve().parent.parent
TOOLKIT = pathlib.PurePosixPath("src/toolkit")

_COMPARE = {ast.Lt: ("<=", ">="), ast.LtE: ("<", ">"), ast.Gt: (">=", "<="), ast.GtE: (">", "<"),
            ast.Eq: ("!=",), ast.NotEq: ("==",), ast.Is: ("is not",), ast.IsNot: ("is",),
            ast.In: ("not in",), ast.NotIn: ("in",)}
_ARITH = {ast.Add: "-", ast.Sub: "+", ast.Mult: "/", ast.Div: "*", ast.FloorDiv: "/", ast.Mod: "*", ast.Pow: "*"}
_LIMIT = (10.0, 5.0)  # seconds, plus this multiple of the unmutated run
_MESSAGE_CALLS = frozenset({"print", "warn", "debug", "info", "warning", "error", "exception", "critical"})


class Site(NamedTuple):
    start: int      # byte offsets into the UTF-8 source
    end: int
    replacement: str
    kind: str
    line: int


def _call_name(node: ast.AST) -> str:
    if not isinstance(node, ast.Call):
        return ""
    return node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")


def _is_main_guard(node: ast.AST) -> bool:
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and getattr(node.test.left, "id", "") == "__name__")


def _mutable_nodes(tree: ast.Module) -> Iterator[ast.AST]:
    """Every node whose change can alter behaviour (see "Not mutated" in the module docstring)."""
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, ast.Raise) or _call_name(node) in _MESSAGE_CALLS or _is_main_guard(node):
            continue
        for field, value in ast.iter_fields(node):
            if field in ("annotation", "returns", "type_params"):
                continue
            children = value if isinstance(value, list) else [value]
            stack.extend(child for child in children if isinstance(child, ast.AST)
                         and not isinstance(child, (ast.JoinedStr, ast.expr_context)))


def sites(source: str) -> list[Site]:
    """All mutants of ``source``, in source order, each one replacement of one span."""
    data = source.encode("utf-8")
    starts = [0]
    for text in data.splitlines(keepends=True):
        starts.append(starts[-1] + len(text))

    def span(node: ast.AST) -> tuple[int, int]:
        return starts[node.lineno - 1] + node.col_offset, starts[node.end_lineno - 1] + node.end_col_offset

    def text_of(node: ast.AST) -> str:
        begin, end = span(node)
        return data[begin:end].decode("utf-8")

    found: list[Site] = []

    def add(node: ast.AST, replacement: str, kind: str) -> None:
        begin, end = span(node)
        if data[begin:end].decode("utf-8") != replacement:
            found.append(Site(begin, end, replacement, kind, node.lineno))

    for node in _mutable_nodes(ast.parse(source)):
        if isinstance(node, ast.Compare):
            terms = [node.left, *node.comparators]
            for i, op in enumerate(node.ops):
                for new in _COMPARE[type(op)]:
                    ops = [_OP_TEXT[type(o)] for o in node.ops]
                    ops[i] = new
                    add(node, "(" + _paren(text_of(terms[0]))
                        + "".join(f" {o} {_paren(text_of(t))}" for o, t in zip(ops, terms[1:])) + ")", "compare")
        elif isinstance(node, ast.BoolOp):
            word = " or " if isinstance(node.op, ast.And) else " and "
            add(node, "(" + word.join(_paren(text_of(v)) for v in node.values) + ")", "boolean")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            add(node, f"bool({text_of(node.operand)})", "boolean")
        elif isinstance(node, ast.BinOp) and type(node.op) in _ARITH:
            add(node, f"({_paren(text_of(node.left))} {_ARITH[type(node.op)]} {_paren(text_of(node.right))})", "arith")
        elif isinstance(node, ast.AugAssign) and type(node.op) in _ARITH:
            add(node, f"{text_of(node.target)} {_ARITH[type(node.op)]}= {_paren(text_of(node.value))}", "arith")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                add(node, str(not node.value), "const")
            elif isinstance(node.value, int):
                add(node, str(node.value + 1), "const")
            elif isinstance(node.value, float):
                add(node, repr(node.value * 2 if node.value else 1.0), "const")
        elif isinstance(node, ast.Raise):
            add(node, "pass", "raise")
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if _call_name(node.value) not in _MESSAGE_CALLS:
                add(node, "pass", "call")
        elif isinstance(node, ast.Return) and node.value is not None:
            add(node, "return None", "return")
        tests = []
        if isinstance(node, (ast.If, ast.While, ast.IfExp)) and not _is_main_guard(node):
            tests = [node.test]
        elif isinstance(node, ast.comprehension):
            tests = node.ifs
        for test in tests:
            if not isinstance(test, (ast.Compare, ast.Constant)) and not (
                    isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)):  # those are negated above
                add(test, f"(not {_paren(text_of(test))})", "branch")
    return sorted(set(found))


_OP_TEXT = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
            ast.Is: "is", ast.IsNot: "is not", ast.In: "in", ast.NotIn: "not in"}


def _paren(text: str) -> str:
    return text if re.fullmatch(r"[\w.]+", text) else f"({text})"


def apply(source: str, site: Site) -> str:
    data = source.encode("utf-8")
    return (data[:site.start] + site.replacement.encode("utf-8") + data[site.end:]).decode("utf-8")


def _row(source: str, site: Site) -> dict:
    """What a report says about a mutant before it is run."""
    data = source.encode("utf-8")
    return {"line": site.line, "column": site.start - data.rfind(b"\n", 0, site.start), "kind": site.kind,
            "original": data[site.start:site.end].decode("utf-8"), "mutated": site.replacement}


def _copy_repo(target: pathlib.Path) -> None:
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=REPO,
                            check=True, capture_output=True).stdout.decode("utf-8").split("\0")
    for name in filter(None, listed):
        if (REPO / name).is_file():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, target / name)
    # some tests ask git for the revision they run on
    for command in (["init", "-q"], ["add", "-A"], ["-c", "user.name=probe", "-c", "user.email=probe@localhost", "-c",
                                                    "commit.gpgsign=false", "commit", "-q", "-m", "copy"]):
        subprocess.run(["git", *command], cwd=target, check=True, stdout=subprocess.DEVNULL)


_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

# One long-lived process per tree: it imports the slow third-party packages once and forks a
# child per run, which then imports the (mutated) toolkit modules itself. Protocol: one JSON
# object per line in, {"limit": seconds, "tests": [test ids] or null, "profile": path or null,
# "reverse": bool}, one exit code (or "timeout") per line out; the output goes to argv[1], the
# profile (test id -> [seconds, lines, opaque]; "" = outside any test) to argv[1] + ".json".
_FORK_SERVER = """
import json, os, signal, sys, time
def stop(signum, frame):
    raise SystemExit(128 + signum)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
for name in ("numpy", "torch"):
    try:
        __import__(name)
    except ImportError:
        pass

def run_tests(job):
    import linecache, unittest
    seen, profile, mon, opaque = set(), {"": [0.0, set(), False]}, sys.monitoring, []
    if job["profile"]:
        target, known = os.path.realpath(job["profile"]), {}
        def line_event(code, line):
            name = code.co_filename
            if name not in known:
                known[name] = os.path.realpath(name) == target
            if known[name]:
                seen.add(line)
            return mon.DISABLE
        mon.use_tool_id(mon.COVERAGE_ID, "operator_mutants")
        mon.register_callback(mon.COVERAGE_ID, mon.events.LINE, line_event)
        mon.set_events(mon.COVERAGE_ID, mon.events.LINE)

        stem = os.path.basename(target).removesuffix(".py")
        def audit(event, args):
            if event in ("subprocess.Popen", "os.fork", "os.forkpty", "os.posix_spawn", "os.system"):
                opaque.append(event)
            elif event == "open" and isinstance(args[0], str) and stem in os.path.basename(args[0]):
                opaque.append(os.path.basename(args[0]))
        sys.addaudithook(audit)
        import _posixsubprocess  # multiprocessing starts its children with it, without an audit event
        start = _posixsubprocess.fork_exec
        def fork_exec(*args):
            opaque.append("fork_exec")
            return start(*args)
        _posixsubprocess.fork_exec = fork_exec

    # A class set-up or clean-up that starts a process: its class. The first test of a module may
    # follow the set-up of the module, the last one its clean-up: the module.
    shared, last = set(), [""]
    def between(name):
        if opaque:
            sides = [last[0].rsplit(".", 2), name.rsplit(".", 2)]
            depth = 2 if sides[0][0] == sides[1][0] else 1
            shared.update(".".join(side[:depth]) + "." for side in sides if len(side) == 3)
        last[0] = name
        opaque.clear()

    class Result(unittest.TextTestResult):
        def startTest(self, test):
            profile[""][1].update(seen)
            seen.clear()
            between(test.id())
            linecache.clearcache()  # so that every test that reads the source opens the file
            mon.restart_events()
            self.began = time.perf_counter()
            super().startTest(test)

        def stopTest(self, test):
            super().stopTest(test)
            entry = profile.setdefault(test.id(), [0.0, set(), False])
            entry[0] += time.perf_counter() - self.began
            entry[1].update(seen)
            entry[2] = entry[2] or bool(opaque)
            seen.clear()
            opaque.clear()

    def flat(suite):
        for test in suite:
            if isinstance(test, unittest.TestSuite):
                yield from flat(test)
            else:
                yield test

    tests = list(flat(unittest.defaultTestLoader.loadTestsFromNames(sys.argv[2:])))
    if job["profile"]:  # the import itself opens the file once; a second time, or a process, is a test module's doing
        names = [event for event in opaque if not event.endswith(".py")]
        profile[""][2] = opaque.count(stem + ".py") > 1 or any(not name.endswith(".pyc") for name in names)
        opaque.clear()
    if job["tests"] is not None:  # and the placeholder of a test module that no longer loads
        rank = {name: index for index, name in enumerate(job["tests"])}
        tests = [test for test in tests if test.id() in rank or type(test).__name__ == "_FailedTest"]
        tests.sort(key=lambda test: rank.get(test.id(), -1))
    if job["reverse"]:
        tests.reverse()
    runner = unittest.TextTestRunner(failfast=True, resultclass=Result if job["profile"] else None)
    result = runner.run(unittest.TestSuite(tests))
    if job["profile"]:
        mon.set_events(mon.COVERAGE_ID, 0)
        profile[""][1].update(seen)
        between("")
        for name in profile:
            profile[name][2] = profile[name][2] or name.startswith(tuple(shared))
        with open(sys.argv[1] + ".json", "w", encoding="utf-8") as report:
            json.dump({name: [entry[0], sorted(entry[1]), entry[2]] for name, entry in profile.items()}, report)
    raise SystemExit(0 if result.wasSuccessful() and result.testsRun else 1)

for line in iter(sys.stdin.readline, ""):
    job = json.loads(line)
    pid = os.fork()
    if pid == 0:
        os.setsid()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        out = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        os.dup2(out, 1), os.dup2(out, 2), os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        run_tests(job)
    end, done = time.monotonic() + job["limit"], 0
    try:
        while not done and time.monotonic() < end:
            done, status = os.waitpid(pid, os.WNOHANG)
            if not done:
                time.sleep(0.005)
    finally:  # time limit, Ctrl+C or SIGTERM: the child leads its own group, nobody else stops it
        if not done:
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:  # it had not reached setsid yet
                os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
    print(os.waitstatus_to_exitcode(status) if done else "timeout", flush=True)
"""


class Runner:
    """Runs the test modules in one tree; ``fresh`` starts a new interpreter for every run."""

    def __init__(self, tree: pathlib.Path, tests: list[str], fresh: bool) -> None:
        self.tree, self.tests = tree, tests
        self._stopped = False
        self._process: subprocess.Popen | None = None  # the current run of a fresh interpreter
        self._server = None if fresh else subprocess.Popen(
            [sys.executable, "-c", _FORK_SERVER, str(tree / "output.txt"), *tests], cwd=tree / TOOLKIT,
            env={**os.environ, **_ENV}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def run(self, timeout: float, tests: list[str] | None = None, profile: str | None = None,
            reverse: bool = False) -> tuple[int | None, str]:
        """(exit code, output) of these tests in this order, None = all; exit code None = over the time limit.

        A fresh interpreter always runs all.
        """
        if self._server is None:
            with subprocess.Popen([sys.executable, "-m", "unittest", "-f", *self.tests], cwd=self.tree / TOOLKIT,
                                  env={**os.environ, **_ENV}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, start_new_session=True) as self._process:
                if self._stopped:
                    _kill_group(self._process)
                try:
                    output, _ = self._process.communicate(timeout=timeout)
                except subprocess.TimeoutExpired:
                    _kill_group(self._process)
                    return None, ""
                return self._process.returncode, output.decode("utf-8", "replace")
        assert self._server.stdin is not None and self._server.stdout is not None
        self._server.stdin.write(json.dumps({"limit": timeout, "tests": tests, "profile": profile,
                                             "reverse": reverse}) + "\n")
        self._server.stdin.flush()
        answer = self._server.stdout.readline().strip()
        if not answer:
            raise RuntimeError("the fork server ended")
        output = (self.tree / "output.txt").read_text(encoding="utf-8", errors="replace")
        return (None if answer == "timeout" else int(answer)), output

    def profile(self) -> "Profile":
        """What the last run with ``profile`` recorded."""
        return json.loads((self.tree / "output.txt.json").read_text(encoding="utf-8"))

    def stop(self) -> None:
        """End the current run from another thread; it then fails or reports a killed process."""
        self._stopped = True
        if self._server is not None:
            self._server.terminate()  # the fork server stops its child on the way out
        elif self._process is not None and self._process.poll() is None:
            _kill_group(self._process)

    def close(self) -> None:
        if self._server is not None:
            self._server.communicate()


def _kill_group(process: subprocess.Popen) -> None:
    """Kill a process started with ``start_new_session`` and its children (Windows: only itself)."""
    if hasattr(os, "killpg"):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # it ended by itself in the meantime
    else:
        process.kill()


# test id -> seconds, executed lines, does it (or its class set-up) start a process or open the module's file;
# "" = import and set-up
Profile = dict[str, tuple[float, list[int], bool]]


def site_lines(source: str, found: list[Site]) -> list[set[int]]:
    """The lines whose execution shows that a site was reached, per site.

    Those of its own lines that carry bytecode, else (a folded constant, a continuation line)
    the first line of the smallest statement around it, else none.
    """
    with_code: set[int] = set()
    stack: list[types.CodeType] = [compile(source, "<module>", "exec", dont_inherit=True)]
    while stack:
        code = stack.pop()
        with_code.update(line for _, _, line in code.co_lines() if line)
        stack.extend(constant for constant in code.co_consts if isinstance(constant, types.CodeType))
    statements = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.stmt)]
    data = source.encode("utf-8")
    result = []
    for site in found:
        own = set(range(site.line, site.line + data[site.start:site.end].count(b"\n") + 1)) & with_code
        around = [node for node in statements if node.lineno <= site.line <= (node.end_lineno or node.lineno)]
        result.append(own or {max(around, key=lambda node: node.lineno).lineno} & with_code)
    return result


def tests_for(profile: Profile, lines: set[int]) -> list[str]:
    """The tests that can notice a change in ``lines``, in the order in which they should run.

    First those that execute one of them, the quickest class first and in it the quickest
    test first; then those the recording cannot follow; and all others if a line also runs
    outside any test, or if there is no line to go by.
    """
    reached = {name: profile[name][0] for name in profile if name and lines.intersection(profile[name][1])}
    group = {name: name.rpartition(".")[0] for name in reached}  # together, so that setUpClass runs once
    total: dict[str, float] = {}
    for name, seconds in reached.items():
        total[group[name]] = total.get(group[name], 0.0) + seconds
    ordered = sorted(reached, key=lambda name: (total[group[name]], group[name], reached[name], name))
    every = not lines or profile[""][2] or bool(lines.intersection(profile[""][1]))
    return ordered + [name for name in profile if name and name not in reached and (every or profile[name][2])]


# The placeholder unittest runs when it cannot load a test module.
_LOAD_FAILED = re.compile(r"^ERROR: \S+ \(unittest\.loader\._FailedTest", re.MULTILINE)


def judge(returncode: int | None, output: str) -> tuple[str, str]:
    """(status, first failing test) of one mutant run."""
    if returncode is None:
        return "TIMEOUT", ""
    if returncode == 0:
        return "SURVIVED", ""
    first = re.search(r"^(FAIL|ERROR): (\w+)", output, re.MULTILINE)
    if first is None or _LOAD_FAILED.search(output):
        return "UNLOADED", ""
    return "KILLED", f"{first[1]} {first[2]}"


def up_to_the_failure(tests: list[str], output: str) -> list[str]:
    """The tests of a run up to the one that failed first (all, if that was a class set-up)."""
    first = re.search(r"^(?:FAIL|ERROR): \w+ \(([\w.]+)\)", output, re.MULTILINE)
    return tests[:tests.index(first[1]) + 1] if first and first[1] in tests else tests


def _profile(pool: concurrent.futures.Executor, runners: list[Runner],
             relative: pathlib.Path) -> tuple[Profile, bool]:
    """(what each test executes of the module, is the suite also green in reversed order).

    Two runs, at the same time if there are two trees (else ``pool`` has one worker).
    """
    recorded = pool.submit(runners[0].run, 1200.0, profile=str(runners[0].tree / relative))
    reversed_ = pool.submit(runners[-1].run, 1200.0, reverse=True)
    if recorded.result()[0] != 0:
        return {}, False
    return runners[0].profile(), reversed_.result()[0] == 0


def module_path(name: str) -> pathlib.Path:
    """``ema_hex_v3`` -> ``src/toolkit/ema_hex_v3.py``; ``scripts/verify_sources`` -> that file from the root."""
    return pathlib.Path(f"{name}.py") if "/" in name else TOOLKIT / f"{name}.py"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("module", help="toolkit module without .py, e.g. ema_hex_v3, or a path "
                        "from the repository root, e.g. scripts/verify_sources")
    parser.add_argument("--tests", nargs="+", help="test modules (default: test_<file name>)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--fresh", action="store_true", default=not hasattr(os, "fork"),
                        help="a new interpreter per mutant instead of a fork (slower; the only way on Windows)")
    parser.add_argument("--all-tests", action="store_true", help="leave out no test (slower; see above)")
    parser.add_argument("--list", action="store_true", help="print the sites, run nothing")
    parser.add_argument("--json", type=pathlib.Path, help="write every result here")
    parser.add_argument("--recheck", type=pathlib.Path, help="an earlier --json report: run only its survivors")
    args = parser.parse_args(argv)
    relative = module_path(args.module)
    # a path that leaves the repository would leave the throw-away copy too: the original would be mutated
    outside = relative.is_absolute() or ".." in relative.parts
    if outside or not (REPO / relative).is_file() or args.jobs < 1:
        parser.error(f"no such module: {relative}" if args.jobs >= 1 else "--jobs must be >= 1")
    source = (REPO / relative).read_bytes().decode("utf-8")
    found = sites(source)
    lines = source.splitlines()
    if args.list:
        for site in found:
            print(f"{site.line}: {site.kind}: {lines[site.line - 1].strip()[:90]} -> {site.replacement[:90]}")
        return 0
    tests = args.tests or [f"test_{relative.stem}"]
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    rows = [_row(source, site) for site in found]
    tests_before: list[str] = []
    if args.recheck:
        try:
            report = json.loads(args.recheck.read_text(encoding="utf-8"))
            same = (report["module"], report["module_sha256"]) == (args.module, digest)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"{args.recheck} is no report of this script ({type(exc).__name__}: {exc}): measure it again")
        if not same or [{key: row[key] for key in rows[0]} for row in report["mutants"]] != rows:
            parser.error(f"{args.recheck} is about other bytes of {args.module} or other mutants: measure it again")
        rows, tests_before = report["mutants"], report["tests"]
        found = [site for site, row in zip(found, rows) if row["status"] == "SURVIVED"]
    open_rows = [row for row in rows if row.get("status", "SURVIVED") == "SURVIVED"]
    with tempfile.TemporaryDirectory(prefix="operator_mutants_") as folder:
        runners: queue.Queue[Runner] = queue.Queue()
        every: list[Runner] = []

        green: list[list[str]] = []  # lists of tests that pass, in this order, without a mutant

        def run(site: Site | None, limit: float, chosen: list[str] | None = None) -> tuple[int | None, str]:
            if chosen == []:
                return 0, ""  # nothing executes the line, so nothing can fail
            runner = runners.get()

            def go(text: str, tests: list[str] | None) -> tuple[int | None, str]:
                (runner.tree / relative).write_bytes(text.encode("utf-8"))
                return runner.run(limit, tests)

            try:
                mutated = source if site is None else apply(source, site)
                code, output = go(mutated, chosen)
                if chosen is None or judge(code, output)[0] != "KILLED":
                    return code, output
                needed = up_to_the_failure(chosen, output)
                if not any(tests[:len(needed)] == needed for tests in green):
                    if go(source, needed)[0] != 0:  # they need another test before them: all, in their own order
                        return go(mutated, None)
                    green.append(needed)
                return code, output
            finally:
                runners.put(runner)

        try:
            for index in range(args.jobs):
                _copy_repo(pathlib.Path(folder, str(index)))
                every.append(Runner(pathlib.Path(folder, str(index)), tests, args.fresh))
                runners.put(every[-1])
            with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
                try:
                    started = time.monotonic()
                    code, output = max(pool.map(run, [None] * args.jobs, [600.0] * args.jobs), key=lambda r: r[0] != 0)
                    if code != 0:
                        print(output[-3000:])
                        print("[OPERATOR-MUTANTS] baseline not green - no result is valid")
                        return 3
                    limit = _LIMIT[0] + _LIMIT[1] * (time.monotonic() - started)
                    profile, ordered = ({}, False) if args.fresh else _profile(pool, every, relative)
                    if profile and not ordered:
                        print("[OPERATOR-MUTANTS] not green in reversed order: the tests depend on their order, "
                              "so every mutant runs all of them in the original one")
                    lines_of = site_lines(source, found)
                    chosen: list[list[str] | None] = [None] * len(found)
                    if profile and ordered:
                        chosen = [tests_for(profile, near) for near in lines_of]
                        if args.all_tests:
                            chosen = [list(dict.fromkeys(some + [name for name in profile if name]))
                                      for some in chosen]
                    executed = {line for _, seen, _ in profile.values() for line in seen}
                    outcomes = pool.map(run, found, [limit] * len(found), chosen)
                    survived = 0
                    for done, (row, near, outcome) in enumerate(zip(open_rows, lines_of, outcomes), 1):
                        status, by = judge(*outcome)
                        row.update(status=status, by=by, executed=bool(near & executed) if profile and near else None)
                        survived += status == "SURVIVED"
                        if status != "KILLED":  # at once: a stopped run keeps what it has found
                            never = " (never executed)" if row["executed"] is False else ""
                            print(f"{status:<8} {args.module}.py:{row['line']}:{row['column']} [{row['kind']}] "
                                  f"{row['original'][:110]!r} -> {row['mutated'][:110]!r}{never}", flush=True)
                        if done % 50 == 0:
                            print(f"[OPERATOR-MUTANTS] {done}/{len(found)} run, {survived} survived, "
                                  f"{time.monotonic() - started:.0f} s", file=sys.stderr, flush=True)
                except BaseException:  # Ctrl+C or SIGTERM: do not wait for the mutants still queued or running
                    pool.shutdown(wait=False, cancel_futures=True)
                    for runner in every:
                        runner.stop()
                    raise
        finally:
            for runner in every:
                runner.close()
    counts = {status: sum(r["status"] == status for r in rows)
              for status in ("KILLED", "UNLOADED", "TIMEOUT", "SURVIVED")}
    if args.json:
        report = {"module": args.module, "module_sha256": digest, "tests": list(dict.fromkeys(tests_before + tests)),
                  "counts": counts, "mutants": rows}
        args.json.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    summary = " | ".join(f"{status} {count}" for status, count in counts.items())
    print(f"[OPERATOR-MUTANTS] {args.module}: {len(rows)} mutants | {summary}")
    return 0


def _stop(signum: int, frame: object) -> None:
    signal.signal(signum, signal.SIG_IGN)  # a second one does not disturb the way out
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    sys.exit(main())
