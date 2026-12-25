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

``--explain`` answers the first half of that question by measurement. For every survivor that
is executed it records what the code outside the module receives from it while the tests run:
every value returned, yielded or raised to a caller in another file, and the objects that call
was given as they are then (what the function wrote into one of them, ``self`` included; not
numbers and strings, nothing can be written into them).
It compares that with two recordings without the mutant, one of them with a comment added to
the module:

    other   a test received another value and passed: the input is there, the assertion
            is not (a weak oracle). The line names the test, the function, the place
            inside the value where the two part (``.attribute``, ``[key]``, ``[index]``)
            and what stands there. Read it: the last digits of a float, or the wording
            of a message, may be nothing a test should pin.
    same    every value that left the module was the same: no input of the tests shows a
            difference. The mutant is equivalent, or the input that tells it apart is missing.

In the words of the literature on mutants (reach, infect, propagate, reveal): "other" has
propagated to the caller and was not revealed, "same" has not propagated as far as these
records go, and "never executed" was not reached.

What differs between the two recordings without the mutant is left out, and only that part
of a value: a clock, a temporary path, an address (each recording comes from another server
process), and whatever follows the bytes of the module and not its behaviour (a digest of its
own source). Where a survivor shows a difference, a third recording without the mutant is
made then, so that a date that has changed since the first two is not taken for it. Every
survivor runs with all tests in their order, as the recordings do, not only with those that
execute its line: what it leaves behind reaches other tests too. A value whose record is
longer than 20000 letters is compared as a whole: if it differs between the recordings, it
says nothing. A value of more than 200000 parts is compared up to there.

"same" is a statement about these records, not about everything. Not seen: what the module
hands to a function it calls (a callback), what a test reads from the module without calling
it (a constant, an attribute of an object it got earlier), what the module writes to a file
or prints, what happens in another process or thread, an object that keeps its state where
``shape`` cannot read it (a compiled pattern, a random generator), and a generator or
coroutine that another one of the module drives with ``throw`` (its values are then recorded
although they stay inside). ``**names`` are read as the caller passed them.

The recording runs inside the tests. It holds the objects a call was given until the call
ends, by a weak reference where their class has one; a test that watches the lifetime of a
list or a tuple it passed, one that leaves no room on the stack for two more frames, or one
that takes every tool id of ``sys.monitoring``, does not pass while it is recorded. The tool
says so ("the recording run was not green") and explains nothing then.

    python scripts/operator_mutants.py ema_hex_v3                      # its test_<module>
    python scripts/operator_mutants.py ema_hex_v3 --tests test_ema_hex_v3 test_runner_hex_v3
    python scripts/operator_mutants.py ema_hex_v3 --list               # sites only
    python scripts/operator_mutants.py ema_hex_v3 --jobs 4 --json out.json
    python scripts/operator_mutants.py ema_hex_v3 --recheck out.json --json out2.json
    python scripts/operator_mutants.py ema_hex_v3 --recheck out.json --explain --json out3.json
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
import inspect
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
from typing import Iterator, NamedTuple, Sequence

REPO = pathlib.Path(__file__).resolve().parent.parent
TOOLKIT = pathlib.PurePosixPath("src/toolkit")

_COMPARE = {ast.Lt: ("<=", ">="), ast.LtE: ("<", ">"), ast.Gt: (">=", "<="), ast.GtE: (">", "<"),
            ast.Eq: ("!=",), ast.NotEq: ("==",), ast.Is: ("is not",), ast.IsNot: ("is",),
            ast.In: ("not in",), ast.NotIn: ("in",)}
_ARITH = {ast.Add: "-", ast.Sub: "+", ast.Mult: "/", ast.Div: "*", ast.FloorDiv: "/", ast.Mod: "*", ast.Pow: "*"}
_LIMIT = (10.0, 5.0)  # seconds, plus this multiple of the unmutated run
_LIMIT_SEEN = 20  # --explain: so many limits of a run for the two recordings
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


def shape(value: object, level: int = 0, state: list | None = None, *, _dumps=json.dumps,
          _sha256=hashlib.sha256, _path=pathlib.PurePath,
          _kinds=(types.FunctionType, types.BuiltinFunctionType, types.MethodType, type, types.ModuleType)) -> object:
    """A JSON value that is equal for equal results, for ``--explain``.

    It runs inside the tests, between two lines of the code under test, so it calls no ``repr``,
    ``==``, ``str`` or ``__iter__`` of a foreign class: they could show an address, run the
    module itself or change the object (a mock records every call). An object is the name of
    its class and its attributes, an array its dtype, shape and bytes, a float its exact hex
    digits (0.0 and -0.0, 1 and 1.0, True and 1 stay apart).

    ``[class, [item, ...]]`` is a sequence, ``[class, "items", [[key, value], ...]]`` a mapping and
    ``[class, "attributes", [[name, value], ...]]`` any other object: ``parted`` walks these three.
    An object that contains itself ends in ``"cycle"``, one with more than 200000 parts or 40
    levels in ``"..."``: equal there, whatever follows.

    The functions it needs are bound when it is defined: a test may replace ``json.dumps`` by a
    trap for the code under test, and this runs inside that test.
    """
    kind = type(value)
    name = f"{kind.__module__}.{kind.__qualname__}"
    if value is None or kind in (bool, int, str):
        return value
    if kind is complex:
        return [name, value.real.hex(), value.imag.hex()]
    if kind in (bytes, bytearray):
        return [name, value.hex()]
    if state is None:
        state = [200000, set()]  # parts left, the objects on the way down to this one
    deeper = level + 1
    try:
        # numpy array or scalar, torch tensor: no parts. By its base class: any class may have a "dtype".
        if any(base.__module__ in ("numpy", "torch") and base.__name__ in ("ndarray", "generic", "Tensor")
               for base in kind.__mro__):
            dims, word = [int(n) for n in value.shape], str(value.dtype)
            if hasattr(value, "detach"):
                word += " requires_grad" if value.requires_grad else ""
                word += " grad_fn" if value.grad_fn is not None else ""
                word += "" if value.device.type == "cpu" else f" {value.device}"
                if value.is_leaf or value.retains_grad:  # asked of any other tensor, .grad warns
                    grad = value.grad
                    if grad is not None:  # what backward() left for the caller
                        word += " grad " + _sha256(_dumps(shape(grad, deeper, state)).encode()).hexdigest()[:16]
                value = value.detach().cpu()
                if str(value.layout) != "torch.strided":  # sparse: its entries, wherever they are stored
                    word += f" {value.layout}"
                    value = value.to_dense()
                try:
                    value = value.contiguous().numpy()
                except (TypeError, RuntimeError):  # a dtype numpy does not have: its values as a list
                    pass
            if hasattr(value, "tobytes") and not value.dtype.hasobject:
                if value.size > 16:
                    return [name, word, dims, _sha256(value.tobytes()).hexdigest()[:16]]
                return [name, word, dims, value.tobytes().hex()]
            return [name, word, dims, shape(value.tolist(), deeper, state)]
        if isinstance(value, int):  # a subclass (an IntEnum): its class and its number
            return [name, int.__index__(value)]
        if isinstance(value, float):  # 0.0 and -0.0, and every bit of the last place
            return [name, float.hex(value)]
        if isinstance(value, str):
            return [name, str.__str__(value)]
        if isinstance(value, (bytes, bytearray)):
            return [name, bytes(value).hex()]
        if isinstance(value, _kinds):
            return [name, getattr(value, "__qualname__", getattr(value, "__name__", ""))]
        if isinstance(value, _path):
            return [name, _path.__str__(value)]
        if kind in (range, slice) or kind.__module__ in ("decimal", "fractions", "datetime", "uuid") \
                or (kind.__module__, kind.__name__) in (("torch", "dtype"), ("torch", "device")):
            return [name, str(value)]
        if kind.__module__ == "unittest.mock":  # every attribute of a mock is a new mock
            return [name, "mock"]
        if level > 40 or state[0] <= 0:
            return [name, "..."]
        if id(value) in state[1]:
            return [name, "cycle"]
        state[0] -= 1
        state[1].add(id(value))
        try:
            if isinstance(value, (list, tuple)):
                items = list.__iter__(value) if isinstance(value, list) else tuple.__iter__(value)
                return [name, [shape(item, deeper, state) for item in items]]
            if (kind.__module__, kind.__name__) == ("collections", "deque"):
                return [name, [shape(item, deeper, state) for item in value]]
            if isinstance(value, dict):
                return [name, "items", [[shape(key, deeper, state), shape(item, deeper, state)]
                                        for key, item in dict.items(value)]]
            if isinstance(value, (set, frozenset)):
                items = set.__iter__(value) if isinstance(value, set) else frozenset.__iter__(value)
                return [name, sorted(_dumps(shape(item, deeper, state), sort_keys=True) for item in items)]
            parts: list = []
            if isinstance(value, BaseException):  # its message, and what a caller may read besides
                parts.append(("args", BaseException.args.__get__(value)))
                if isinstance(value, OSError):
                    parts.append(("filename", OSError.filename.__get__(value)))
                if value.__cause__ is not None:
                    parts.append(("__cause__", type(value.__cause__)))
            try:
                parts.extend(object.__getattribute__(value, "__dict__").items())
            except AttributeError:
                pass
            for base in kind.__mro__:
                slots = base.__dict__.get("__slots__", ())
                for key in (slots,) if isinstance(slots, str) else slots:
                    mangled = key.startswith("__") and not key.endswith("__")
                    member = base.__dict__.get(f"_{base.__name__.lstrip('_')}{key}" if mangled else key)
                    if key not in ("__dict__", "__weakref__") and hasattr(member, "__get__"):
                        try:
                            parts.append((key, member.__get__(value, kind)))
                        except AttributeError:  # a slot nothing was stored in
                            pass
            return [name, "attributes", [[key, shape(item, deeper, state)] for key, item in parts]]
        finally:
            state[1].discard(id(value))
    except Exception as exc:  # an object that cannot be read is its class; never an error inside a test
        return [name, f"unreadable: {type(exc).__name__}"]


_NOT_GREEN = ("all tests in their order do not pass with this mutant (or not in time), those that execute its "
              "line do: a test depends on what another one leaves behind")

# test id ("" = outside any test) -> one record for every time a frame of the file handed over to code
# outside: [function, "returned" | "yielded" | "raised", digest of the value, digest of the arguments as they
# were then, the value's shape as JSON, the arguments' shape as JSON]; a shape of more than _SHOWN letters is
# null (only its digest is compared then), no arguments are "".
Seen = dict[str, list[list]]
_SHOWN = 20000


def parted(one: object, two: object, path: str = "") -> list[tuple[str, object, object]]:
    """Every place where two shapes part: (path, part of ``one``, part of ``two``).

    ``.name`` steps into an attribute, ``[key]`` into a mapping, ``[n]`` into a sequence. Two
    values of another class, another length or with other keys are one place as a whole, as are a
    float and an array.
    """
    if one == two:
        return []
    if isinstance(one, list) and isinstance(two, list) and one[:-1] == two[:-1]:
        a, b, pairs = one[-1], two[-1], len(one) == 3  # with a list at its end: a mapping or an object
        if (pairs or len(one) == 2) and isinstance(a, list) and isinstance(b, list) and len(a) == len(b) \
                and (not pairs or all(x[0] == y[0] for x, y in zip(a, b))):
            places = []
            for index, (x, y) in enumerate(zip(a, b)):
                if not pairs:
                    places += parted(x, y, f"{path}[{index}]")
                else:
                    places += parted(x[1], y[1], path + (f".{x[0]}" if one[1] == "attributes" else f"[{_plain(x[0])}]"))
            return places
    return [(path, one, two)]


def where(one: object, two: object, path: str = "") -> tuple[str, object, object]:
    """The first place of ``parted``; the two values themselves if they are equal."""
    return (parted(one, two, path) or [(path, one, two)])[0]


def _plain(part: object) -> str:
    if isinstance(part, list) and len(part) == 2 and part[0] == "builtins.float":
        return repr(float.fromhex(part[1]))
    text = json.dumps(part)
    return text if len(text) <= 160 else text[:157] + "..."


def _under(path: str, places: list[str]) -> bool:
    """Is ``path`` one of ``places`` or inside one of them?"""
    return any(path == place or (path.startswith(place) and path[len(place)] in ".[") for place in places)


def _told_apart(test: str, without: Sequence[list], mutant: list) -> str:
    """"" if the record with the mutant tells nothing that those without it do not, else one line.

    Where the recordings differ from each other (a clock, a temporary path), only that place
    inside the value says nothing; the rest of it still counts.
    """
    label, first = test or "outside the tests", without[0]
    if any(record[:2] != first[:2] for record in without):  # another function or another way out from run to run
        return ""
    if mutant[:2] != first[:2]:
        shown = [_plain(json.loads(record[4])) if record[4] else "a value too large to show"
                 for record in (first, mutant)]
        return f"{label}: {first[0]} {first[1]} {shown[0]}, with the mutant {mutant[0]} {mutant[1]} {shown[1]}"
    for digest, text, said in ((2, 4, f"{first[0]} {first[1]}"), (3, 5, f"{first[0]} left its argument")):
        if mutant[digest] == first[digest]:
            continue
        others = [record for record in without if record[digest] != first[digest]]
        if first[text] is None or mutant[text] is None or any(record[text] is None for record in others):
            if not others:
                return f"{label}: {said} another value (too large to show)"
            continue  # too large to say which part of it differs from run to run
        one, with_mutant = (json.loads(record[text]) if record[text] else None
                            for record in (first, mutant))  # "": the frame was given nothing
        noise = [path for record in others
                 for path, _, _ in parted(one, json.loads(record[text]) if record[text] else None)]
        for path, a, b in parted(one, with_mutant):
            if not _under(path, noise):
                if text == 5 and path:  # ["arguments", "items", [[name, shape], ...]]: it starts with ["name"]
                    name, _, rest = path[2:].partition('"]')
                    return f"{label}: {said} {name}{rest} as {_plain(a)}, with the mutant {_plain(b)}"
                return f"{label}: {said}{'s' * (text == 5)}{' at ' + path if path else ''} {_plain(a)}, " \
                       f"with the mutant {_plain(b)}"
    return ""


def differences(without: Sequence[Seen], mutant: Seen) -> dict[tuple[str, int], str]:
    """What the callers of the module received with the mutant and not without it, per (test, position).

    ``without`` are two or more recordings without the mutant: what differs between any two of
    them says nothing. That is a test whose number of values differs, and inside a value the
    places that differ. A test without a value in one of them has none there: that is a number too.
    """
    found: dict[tuple[str, int], str] = {}
    for test in sorted({*mutant}.union(*without)):
        runs, records = [recording.get(test, []) for recording in without], mutant.get(test, [])
        if len({len(run) for run in runs}) > 1:
            continue
        for index, (record, *same_place) in enumerate(zip(records, *runs)):
            text = _told_apart(test, same_place, record)
            if text:
                found[test, index] = text
                break  # after the first one the positions may be shifted
        else:
            if len(records) != len(runs[0]):
                found[test, min(len(records), len(runs[0]))] = (
                    f"{test or 'outside the tests'}: {len(runs[0])} values left the module, "
                    f"with the mutant {len(records)}")
    return found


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


# PYTHONHASHSEED: the order of a set of strings is then the same in every tree, as --explain needs it
_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}

# One long-lived process per tree: it imports the slow third-party packages once and forks a
# child per run, which then imports the (mutated) toolkit modules itself. Protocol: one JSON
# object per line in, {"limit": seconds, "tests": [test ids] or null, "profile": path or null,
# "reverse": bool, "observe": path or null}, one exit code (or "timeout") per line out; the output
# goes to argv[1], the profile (test id -> [seconds, lines, opaque]; "" = outside any test) to
# argv[1] + ".json", what left the observed file (``Seen``) to argv[1] + ".seen.json". The source
# of ``shape`` stands before this text.
_FORK_SERVER = """
import signal, sys, time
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

    # What follows runs inside the tests, between two lines of the code under test. So it calls no
    # function a test may have replaced by a trap (json.dumps, os.fspath and with it all of
    # os.path) where it can do without, and lets no error of its own into the test.
    def same_file(name, target, known, realpath=os.path.realpath):
        if name not in known:
            try:
                known[name] = realpath(name) == target
            except Exception:  # replaced for the length of a test: asked again after it
                return False
        return known[name]

    if job["profile"]:
        target, known = os.path.realpath(job["profile"]), {}
        def line_event(code, line):
            if same_file(code.co_filename, target, known):
                seen.add(line)
            return mon.DISABLE
        mon.use_tool_id(mon.COVERAGE_ID, "operator_mutants")
        mon.register_callback(mon.COVERAGE_ID, mon.events.LINE, line_event)
        mon.set_events(mon.COVERAGE_ID, mon.events.LINE)

        stem = os.path.basename(target).removesuffix(".py")
        def audit(event, args):
            if event in ("subprocess.Popen", "os.fork", "os.forkpty", "os.posix_spawn", "os.system"):
                opaque.append(event)
            elif event == "open" and type(args[0]) is str:
                name = args[0].replace(os.sep, "/").rsplit("/", 1)[-1]
                if stem in name:
                    opaque.append(name)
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

    # --explain: every value that leaves the file for a caller in another file, in the main thread.
    # Frames of the file that are running: +1 where one starts or resumes, -1 where it returns,
    # yields or is left by an exception; at 0 the value goes to code outside.
    # What ``shape`` itself calls in the file is not counted.
    received, current, depth, busy = {"": []}, [""], [0], [False]
    if job.get("observe"):
        import threading
        dumps, sha256, ident, shown = json.dumps, hashlib.sha256, threading.get_ident, job["shown"]
        home, mine, main_thread = os.path.realpath(job["observe"]), {}, ident()

        def inside(code):
            return same_file(code.co_filename, home, mine) and not busy[0] and ident() == main_thread

        import weakref
        new_ref = weakref.ref
        # id of a frame that can hand over to code outside -> [name, reference or object, is a reference] for
        # the objects it was given. A weak reference where the class has one: the function may let go of the
        # object, and a test may ask whether it is gone.
        held = {}
        scalars = (type(None), bool, int, float, complex, str, bytes)

        def fixed(item):  # nothing can be written into it: a default of the function, which no caller sees
            return type(item) in scalars or type(item) is tuple and all(map(fixed, item))

        def given(code, frame):
            count = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 4) + bool(code.co_flags & 8)
            if not count or not code.co_flags & 1:  # a class body or a module: its names are no arguments
                return None
            local, objects = frame.f_locals, []
            for index, name in enumerate(code.co_varnames[:count]):
                if name not in local:  # a cell: read by an inner function
                    continue
                item = local[name]
                if code.co_flags & 8 and index == count - 1:  # **names: the dict is new, the caller sees its values
                    item = {key: one for key, one in item.items() if not fixed(one)}
                    objects.extend([[name, item, False]] if item else [])
                    continue
                if fixed(item):
                    continue
                try:
                    objects.append([name, new_ref(item), True])
                except TypeError:
                    objects.append([name, item, False])
            if type(local) is dict:
                local.clear()  # the frame keeps this copy of its names, and with it every object in it
            return objects

        def note(code, how, value, objects):
            busy[0] = True
            try:
                try:
                    text = dumps(shape(value))
                except Exception as exc:  # RecursionError at the limit, a value json has no word for
                    text = dumps(["unreadable", type(exc).__name__])
                left = ""
                if objects:  # as they are now: what the function wrote into them leaves the file too
                    try:
                        left = dumps(["arguments", "items", [
                            [name, shape(item() if weak else item)] for name, item, weak in objects]])
                    except Exception as exc:
                        left = dumps(["unreadable", type(exc).__name__])
            finally:
                busy[0] = False
            received.setdefault(current[0], []).append(
                [code.co_qualname, how, sha256(text.encode()).hexdigest()[:16],
                 sha256(left.encode()).hexdigest()[:16] if left else "",
                 text if len(text) <= shown else None, left if len(left) <= shown else None])

        def enter(code, offset):
            if not inside(code):
                return mon.DISABLE if mine.get(code.co_filename) is False else None
            # From outside, or a generator or coroutine: that one can hand over to outside later.
            if depth[0] == 0 or code.co_flags & 0x2A0:
                frame = sys._getframe(1)
                held.pop(id(frame), None)  # of an earlier frame at this address
                if frame.f_code is code:
                    objects = given(code, frame)
                    if objects:
                        held[id(frame)] = objects
            depth[0] += 1

        def resume(code, offset):
            if not inside(code):
                return mon.DISABLE if mine.get(code.co_filename) is False else None
            depth[0] += 1

        def leave(how, last):
            def event(code, offset, value):
                if not inside(code):
                    return mon.DISABLE if mine.get(code.co_filename) is False else None
                depth[0] -= 1
                if depth[0] == 0:
                    frame = id(sys._getframe(1))
                    note(code, how, value, held.pop(frame, None) if last else held.get(frame))
                elif last and code.co_flags & 0x2A0:
                    held.pop(id(sys._getframe(1)), None)
            return event

        def thrown(code, offset, exception):  # a generator resumed by throw(); cannot be disabled
            if inside(code):
                depth[0] += 1

        def unwound(code, offset, exception):
            if inside(code):
                depth[0] -= 1
                if depth[0] == 0 or code.co_flags & 0x2A0:
                    trace = exception.__traceback__  # the frame has left the stack: it is the newest entry here
                    objects = None
                    if trace is not None and trace.tb_frame.f_code is code:
                        objects = held.pop(id(trace.tb_frame), None)
                    if depth[0] == 0:
                        note(code, "raised", exception, objects)

        events = mon.events
        # Not the profiler's or the coverage tool's id: a test may start one of them.
        tool = next((number for number in (4, 3) if mon.get_tool(number) is None), None)
        if tool is None:
            raise RuntimeError("--explain: sys.monitoring has no free tool id in this test process")
        mon.use_tool_id(tool, "operator_mutants_explain")
        for event, callback in ((events.PY_START, enter), (events.PY_RESUME, resume), (events.PY_THROW, thrown),
                                (events.PY_RETURN, leave("returned", True)),
                                (events.PY_YIELD, leave("yielded", False)), (events.PY_UNWIND, unwound)):
            mon.register_callback(tool, event, callback)
        mon.set_events(tool, events.PY_START | events.PY_RESUME | events.PY_THROW | events.PY_RETURN
                       | events.PY_YIELD | events.PY_UNWIND)

    class Watch(unittest.TextTestResult):
        def startTest(self, test):
            current[0] = test.id()
            super().startTest(test)

        def stopTest(self, test):
            super().stopTest(test)
            current[0] = ""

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
    resultclass = Result if job["profile"] else Watch if job.get("observe") else None
    runner = unittest.TextTestRunner(failfast=True, resultclass=resultclass)
    result = runner.run(unittest.TestSuite(tests))
    if job.get("observe"):
        mon.set_events(tool, 0)
        with open(sys.argv[1] + ".seen.json", "w", encoding="utf-8") as report:
            json.dump(received, report)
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
            [sys.executable, "-c",
             "import hashlib, json, os, pathlib, types\n" + inspect.getsource(shape) + _FORK_SERVER,
             str(tree / "output.txt"), *tests],
            cwd=tree / TOOLKIT,
            env={**os.environ, **_ENV}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def run(self, timeout: float, tests: list[str] | None = None, profile: str | None = None,
            reverse: bool = False, observe: str | None = None) -> tuple[int | None, str]:
        """(exit code, output) of these tests in this order, None = all; exit code None = over the time limit.

        A fresh interpreter always runs all, and records nothing.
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
        (self.tree / "output.txt.seen.json").unlink(missing_ok=True)  # never the record of an earlier run
        self._server.stdin.write(json.dumps({"limit": timeout, "tests": tests, "profile": profile,
                                             "reverse": reverse, "observe": observe, "shown": _SHOWN}) + "\n")
        self._server.stdin.flush()
        answer = self._server.stdout.readline().strip()
        if not answer:
            raise RuntimeError("the fork server ended")
        output = (self.tree / "output.txt").read_text(encoding="utf-8", errors="replace")
        return (None if answer == "timeout" else int(answer)), output

    def profile(self) -> "Profile":
        """What the last run with ``profile`` recorded."""
        return json.loads((self.tree / "output.txt.json").read_text(encoding="utf-8"))

    def seen(self) -> Seen | None:
        """What the last run with ``observe`` recorded; None if it ended before it had written that."""
        try:
            return json.loads((self.tree / "output.txt.seen.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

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
    parser.add_argument("--explain", action="store_true",
                        help="per survivor: did a test receive another value and pass (see above; needs the fork)")
    args = parser.parse_args(argv)
    if args.explain and args.fresh:
        parser.error("--explain records inside the forked test process: not with --fresh")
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

        def record(runner: Runner, text: str, limit: float) -> Seen | None:
            (runner.tree / relative).write_bytes(text.encode("utf-8"))
            code, _ = runner.run(limit, None, observe=str(runner.tree / relative))
            return runner.seen() if code == 0 else None

        def watch(text: str, limit: float) -> Seen | None:
            """What left the module with this text while all tests ran in their order; None if they did not pass."""
            runner = runners.get()
            try:
                return record(runner, text, limit)
            finally:
                runners.put(runner)

        def recordings(limit: float) -> tuple[Seen | None, Seen | None]:
            """Two recordings without the mutant, each from another server process.

            The second with other bytes and the same behaviour: what follows the bytes alone (a digest of the
            module's own source) differs there too. Another process, so that what follows the addresses of
            objects differs as well: the runs of one server start from the same memory.
            """
            neutral = source + ("" if source.endswith("\n") else "\n") + "# operator_mutants\n"
            one = runners.get()
            twin = Runner(one.tree, tests, False) if runners.empty() else None
            two = twin or runners.get()
            if twin:
                every.append(twin)  # so that a stop reaches it
            try:
                if twin:  # one tree: one after the other
                    return record(one, source, limit), record(two, neutral, limit)
                first, second = pool.submit(record, one, source, limit), pool.submit(record, two, neutral, limit)
                return first.result(), second.result()
            finally:
                runners.put(one)
                if twin:
                    twin.stop()
                else:
                    runners.put(two)

        def explain(site: Site, limit: float, twice: tuple[Seen, Seen]) -> str | None:
            """"" = the same values, a text = the first other one, None = the tests do not pass with it.

            All tests in their order, as in the two recordings, and not only those that execute the line: a
            value another test left behind arrives otherwise where a part of them runs alone, and what the
            mutant leaves behind reaches tests that never execute its line.
            """
            with_mutant = watch(apply(source, site), limit)
            if with_mutant is None:
                return None
            if not differences(twice, with_mutant):
                return ""
            # The recordings are minutes old by now. A third one, of this moment: what has changed since then
            # for every run (a date, a counter in a file) is not the mutant's doing.
            today = watch(source, limit)
            if today is None:
                return None
            found = differences((*twice, today), with_mutant)
            return found[min(found)] if found else ""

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
                    if not profile and not args.fresh:
                        print("[OPERATOR-MUTANTS] not green while it was recorded which test executes which line "
                              "(a test that notices the recording?): every mutant runs all tests")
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
                        row.pop("received", None), row.pop("difference", None)  # of an earlier report
                        survived += status == "SURVIVED"
                        if status != "KILLED":  # at once: a stopped run keeps what it has found
                            never = " (never executed)" if row["executed"] is False else ""
                            print(f"{status:<8} {args.module}.py:{row['line']}:{row['column']} [{row['kind']}] "
                                  f"{row['original'][:110]!r} -> {row['mutated'][:110]!r}{never}", flush=True)
                        if done % 50 == 0:
                            print(f"[OPERATOR-MUTANTS] {done}/{len(found)} run, {survived} survived, "
                                  f"{time.monotonic() - started:.0f} s", file=sys.stderr, flush=True)
                    if args.explain:
                        asked = [(site, row) for site, row in zip(found, open_rows)  # None: not known, so measured
                                 if row["status"] == "SURVIVED" and row["executed"] is not False]
                        if asked:
                            # Recording costs time, the more the larger the values are: its own limit, from
                            # its own duration.
                            began, patience = time.monotonic(), _LIMIT_SEEN * limit
                            twice = recordings(patience)
                            limit = max(limit, _LIMIT[0] + _LIMIT[1] * (time.monotonic() - began))
                            if None in twice:
                                print("[OPERATOR-MUTANTS] the recording run was not green (or not in "
                                      f"{patience:.0f} s): nothing explained")
                                asked = []
                            answers = pool.map(explain, *zip(*((site, limit, twice)
                                                               for site, _ in asked))) if asked else []
                            for (site, row), answer in zip(asked, answers):
                                row["received"] = None if answer is None else "other" if answer else "same"
                                place = f"{args.module}.py:{row['line']}:{row['column']} [{row['kind']}]"
                                if answer:
                                    row["difference"] = answer
                                    print(f"RECEIVED {place} {row['mutated'][:60]!r}: {answer}", flush=True)
                                elif answer is None:
                                    row["difference"] = _NOT_GREEN
                                    print(f"NOT GREEN {place} {row['mutated'][:60]!r}: {_NOT_GREEN}", flush=True)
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
    if args.explain:
        left = [row for row in rows if row["status"] == "SURVIVED"]
        other, same = (sum(row.get("received") == answer for row in left) for answer in ("other", "same"))
        print(f"[OPERATOR-MUTANTS] of {len(left)} survivors: {other} a test received another value and passed "
              f"(no assertion on it) | {same} the same values in every test | {len(left) - other - same} not measured "
              "(never executed in the test process, or the run did not pass)")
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
