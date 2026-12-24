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
    SURVIVED  every test passed: a gap in the tests, or an equivalent mutant

A survivor is a question, not a verdict: read it. An equivalent mutant (same behaviour
for every input) cannot be killed, so no threshold is enforced and no score is a gate.

    python scripts/operator_mutants.py ema_hex_v3                      # its test_<module>
    python scripts/operator_mutants.py ema_hex_v3 --tests test_ema_hex_v3 test_runner_hex_v3
    python scripts/operator_mutants.py ema_hex_v3 --list               # sites only
    python scripts/operator_mutants.py ema_hex_v3 --jobs 4 --json out.json

Exit codes: 0 the run finished (survivors are printed); 2 bad call; 3 baseline not green;
130 Ctrl+C; 143 SIGTERM.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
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
# child per run, which then imports the (mutated) toolkit modules itself. Protocol: one time
# limit per line in, one exit code (or "timeout") per line out; the output goes to argv[1].
_FORK_SERVER = """
import os, signal, sys, time
def stop(signum, frame):
    raise SystemExit(128 + signum)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
for name in ("numpy", "torch"):
    try:
        __import__(name)
    except ImportError:
        pass
for line in iter(sys.stdin.readline, ""):
    pid = os.fork()
    if pid == 0:
        os.setsid()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        out = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        os.dup2(out, 1), os.dup2(out, 2), os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        import unittest
        unittest.main(module=None, argv=["python -m unittest", "-f", *sys.argv[2:]])
    end, done = time.monotonic() + float(line), 0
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

    def run(self, timeout: float) -> tuple[int | None, str]:
        """(exit code, output); exit code None = over the time limit."""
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
        self._server.stdin.write(f"{timeout}\n")
        self._server.stdin.flush()
        answer = self._server.stdout.readline().strip()
        if not answer:
            raise RuntimeError("the fork server ended")
        output = (self.tree / "output.txt").read_text(encoding="utf-8", errors="replace")
        return (None if answer == "timeout" else int(answer)), output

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("module", help="toolkit module without .py, e.g. ema_hex_v3")
    parser.add_argument("--tests", nargs="+", help="test modules (default: test_<module>)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--fresh", action="store_true", default=not hasattr(os, "fork"),
                        help="a new interpreter per mutant instead of a fork (slower; the only way on Windows)")
    parser.add_argument("--list", action="store_true", help="print the sites, run nothing")
    parser.add_argument("--json", type=pathlib.Path, help="write every result here")
    args = parser.parse_args(argv)
    relative = TOOLKIT / f"{args.module}.py"
    if not (REPO / relative).is_file() or args.jobs < 1:
        parser.error(f"no such module: {relative}" if args.jobs >= 1 else "--jobs must be >= 1")
    source = (REPO / relative).read_bytes().decode("utf-8")
    found = sites(source)
    lines = source.splitlines()
    if args.list:
        for site in found:
            print(f"{site.line}: {site.kind}: {lines[site.line - 1].strip()[:90]} -> {site.replacement[:90]}")
        return 0
    tests = args.tests or [f"test_{args.module}"]
    with tempfile.TemporaryDirectory(prefix="operator_mutants_") as folder:
        runners: queue.Queue[Runner] = queue.Queue()
        every: list[Runner] = []

        def run(site: Site | None, limit: float) -> tuple[int | None, str]:
            runner = runners.get()
            try:
                mutated = source if site is None else apply(source, site)
                (runner.tree / relative).write_bytes(mutated.encode("utf-8"))
                return runner.run(limit)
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
                    results = [judge(*r) for r in pool.map(run, found, [limit] * len(found))]
                except BaseException:  # Ctrl+C or SIGTERM: do not wait for the mutants still queued or running
                    pool.shutdown(wait=False, cancel_futures=True)
                    for runner in every:
                        runner.stop()
                    raise
        finally:
            for runner in every:
                runner.close()
    rows = []
    for site, (status, by) in zip(found, results):
        original = source.encode("utf-8")[site.start:site.end].decode("utf-8")
        rows.append({"line": site.line, "kind": site.kind, "original": original, "mutated": site.replacement,
                     "status": status, "by": by})
        if status != "KILLED":
            print(f"{status:<8} {args.module}.py:{site.line} [{site.kind}] "
                  f"{original[:110]!r} -> {site.replacement[:110]!r}")
    counts = {status: sum(r["status"] == status for r in rows)
              for status in ("KILLED", "UNLOADED", "TIMEOUT", "SURVIVED")}
    if args.json:
        args.json.write_text(json.dumps({"module": args.module, "tests": tests, "counts": counts, "mutants": rows},
                                        indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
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
