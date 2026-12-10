#!/usr/bin/env python3
"""ci_local.py -- die eine Quelle der lokalen CI-Kette, mit Paritaetswaechter.

Warum (2026-12-10, Quella Q3, Owner-Freigabe E1210-16): ein Inline-Schritt in
ci.yml fehlte in der lokalen Kette; die CI fing es, nicht wir. Eine von Hand
gefuehrte Befehlsliste altert still. Deshalb steht die lokale Kette HIER als Daten
(``CHAIN``), und ``parity_report`` vergleicht jede ``run:``-Zeile aller Workflows
unter ``.github/workflows`` mit ihr: jede Zeile steht in der Kette (gleiches
Arbeitsverzeichnis, gleiche Umgebung) oder in ``EXCEPTIONS`` mit Begruendung. Eine
neue, unbekannte run-Zeile macht den Waechter rot
(``test_ci_parity.TestParity``), ebenso eine Kettenzeile, die in keinem Workflow
mehr vorkommt, und eine Ausnahme, die nichts mehr trifft.

act/actionlint belegen keine Paritaet (Quella Q3: act ignoriert u.a.
``continue-on-error``, ``timeout-minutes``, ``concurrency``; actionlint prueft
Korrektheit, nicht Vollstaendigkeit). Dieser Waechter prueft nur die Vollstaendigkeit
der Befehle, nicht die Laufumgebung (Runner-Image, CPU, Netz).

Workflows werden mit einem kleinen YAML-Teilmengen-Leser gelesen (Block-Mappings,
Block-Sequenzen, Skalare in einer Zeile, Block-Skalare ``|``/``>``, flache
``[a, b]``). Alles andere -- Flow-Mappings, Anker, Tags, mehrzeilige Plain-Skalare,
``defaults:``, ``shell:``, ``if:`` und ``continue-on-error:`` an run-Schritten --
ist ein ``WorkflowParseError``: der Waechter wird rot, statt eine Zeile zu
uebersehen oder ihre Semantik falsch zu lesen. PyYAML ist in der CI nicht
installiert; wo es lokal da ist, vergleicht ein Test den Leser mit ihm.

Zeilen: mehrzeilige ``run: |``-Bloecke werden in logische Befehle zerlegt
(``logical_lines``: Kommentar weg, ``\\``-Fortsetzungen verbunden; dieselbe Funktion
nutzt der numpy-Pin-Waechter in test_hex_timestep_contract.py). Verglichen wird
``shell_key``: Kommentar nur, wo bash ihn sieht (``#`` am Wortanfang ausserhalb von
Anfuehrungszeichen), Leerraum ausserhalb von Anfuehrungszeichen zusammengefasst.
Zum Schluessel gehoeren Arbeitsverzeichnis, Umgebung und die Werte der
Matrix-Variablen, die der Befehl benutzt. Nicht modelliert und darum abgelehnt:
lokale Actions (``uses: ./...``, deren eigene run-Zeilen) und die Kanaele
``GITHUB_ENV``/``GITHUB_PATH``/``GITHUB_OUTPUT``/``GITHUB_STEP_SUMMARY``.

Ausfuehren (Repo-Root, Interpreter mit den CI-Pins)::

    python scripts/ci_local.py                  # Gruppe "required" = ci.yml (gate + tests)
    python scripts/ci_local.py --group all      # dazu GINO-Lane und Evidence-Lanes
    python scripts/ci_local.py --check-parity   # nur der Waechter
    python scripts/ci_local.py --list           # Schritte zeigen

Jeder Schritt laeuft als ``bash --noprofile --norc -e -c <run-Text>`` (GitHubs
Vorgabe ohne ``shell:`` ist ``bash -e {0}``) im Arbeitsverzeichnis und mit der Umgebung
des Workflows; der Ordner des Interpreters steht vorn im PATH. Installations-Befehle
(``pip install ...``, ``python -m pip install ...``) werden ohne ``--install`` NICHT
ausgefuehrt, sondern gegen die installierten Versionen geprueft
(``--verify-pins``): ein abweichender oder fehlender Pin ist rot. Mit ``--install``
laufen sie wie in der CI (nur in einer Wegwerf-Umgebung).

Exit: 0 = Paritaet und alle gewaehlten Schritte gruen; 1 = Paritaetsbruch oder ein
Schritt rot; 2 = Aufruf-/Lesefehler.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import itertools
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


# ---------------------------------------------------------------------------
# logische Zeilen (geteilt mit dem numpy-Pin-Waechter)
# ---------------------------------------------------------------------------


def _cut_at_hash(raw: str) -> str:
    return raw.split("#", 1)[0]


def logical_lines(text: str, strip: Callable[[str], str] = _cut_at_hash) -> List[Tuple[int, str]]:
    """(Startzeile, Befehl): Kommentar entfernt (``strip``), ``\\``-Fortsetzungen verbunden.

    Uebernommen aus TestDocsContract._numpy_specs (Codex P2 auf #127, 01f658d):
    ``pip install \\`` + ``numpy`` in der Folgezeile ist EIN Befehl. Vorgabe wie dort:
    alles ab dem ersten ``#`` weg. Der Paritaetswaechter nimmt ``shell_key``, das ein
    ``#`` in Anfuehrungszeichen stehen laesst (sonst waeren ``echo "#1"; a`` und
    ``echo "#2"; b`` derselbe Befehl).
    """
    logical: List[Tuple[int, str]] = []
    pending, start = "", 0
    for number, raw in enumerate(text.splitlines(), 1):
        line = strip(raw).rstrip()
        if not pending:
            start = number
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        logical.append((start, pending + line))
        pending = ""
    if pending:
        logical.append((start, pending))
    return logical


def shell_key(line: str) -> str:
    """The line as bash reads its words: a ``#`` that starts a word outside quotes ends it,
    whitespace runs outside quotes count as one blank, quoted text stays byte for byte."""
    out: List[str] = []
    quote: Optional[str] = None
    word_start = True
    i = 0
    while i < len(line):
        ch = line[i]
        if quote is not None:
            out.append(ch)
            if ch == "\\" and quote == '"' and i + 1 < len(line):
                out.append(line[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
            word_start = False
        elif ch in " \t":
            if not word_start:
                out.append(" ")
            word_start = True
        elif ch == "#" and word_start:
            break
        else:
            if ch == "\\" and i + 1 < len(line):
                out.extend((ch, line[i + 1]))
                i += 2
                word_start = False
                continue
            if ch in "'\"":
                quote = ch
            out.append(ch)
            word_start = False
        i += 1
    return "".join(out).strip()


# ---------------------------------------------------------------------------
# YAML-Teilmenge (fail-closed)
# ---------------------------------------------------------------------------


class WorkflowParseError(ValueError):
    pass


_KEY = re.compile(r"""^(?P<key>[A-Za-z0-9_][A-Za-z0-9_.-]*|"[^"\\]*"|'[^']*')\s*:(?:\s+(?P<rest>.*)|\s*)$""")
_BLOCK_HEADER = re.compile(r"^(?P<style>[|>])(?P<chomp>[+-]?)\s*(?:#.*)?$")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


class _Reader:
    def __init__(self, text: str, name: str) -> None:
        self.lines = text.splitlines()
        self.name = name
        self.i = 0
        self.key_lines: Dict[int, Dict[str, int]] = {}

    def fail(self, why: str, line: Optional[int] = None) -> WorkflowParseError:
        return WorkflowParseError(f"{self.name}:{(self.i if line is None else line) + 1}: {why}")

    def skip(self) -> bool:
        """Advance to the next content line; False at the end."""
        while self.i < len(self.lines):
            raw = self.lines[self.i]
            stripped = raw.strip()
            if raw[:len(raw) - len(raw.lstrip())].count("\t"):
                raise self.fail("tab in indentation")
            if stripped and not stripped.startswith("#"):
                return True
            self.i += 1
        return False

    def node(self, min_indent: int):
        if not self.skip():
            return None
        line = self.lines[self.i]
        ind = _indent(line)
        if ind < min_indent:
            return None
        content = line.strip()
        if content == "-" or content.startswith("- "):
            return self.sequence(ind)
        return self.mapping(ind)

    def mapping(self, ind: int) -> dict:
        out: dict = {}
        lines: Dict[str, int] = {}
        while self.skip():
            line = self.lines[self.i]
            here = _indent(line)
            if here < ind:
                break
            if here > ind:
                raise self.fail("unexpected indentation")
            content = line.strip()
            if content == "-" or content.startswith("- "):
                raise self.fail("sequence item where a mapping key was expected")
            m = _KEY.match(content)
            if not m:
                raise self.fail(f"not a 'key: value' line: {content!r}")
            key = m.group("key")
            if key[0] in "\"'":
                key = key[1:-1]
            if key in out:
                raise self.fail(f"duplicate key {key!r}")
            lines[key] = self.i
            rest = (m.group("rest") or "").strip()
            self.i += 1
            if rest == "" or rest.startswith("#"):
                out[key] = self.node(ind + 1)
            elif _BLOCK_HEADER.match(rest):
                out[key] = self.block_scalar(ind, _BLOCK_HEADER.match(rest))
            else:
                out[key] = self.inline_value(rest, ind)
        self.key_lines[id(out)] = lines
        return out

    def sequence(self, ind: int) -> list:
        out: list = []
        while self.skip():
            line = self.lines[self.i]
            here = _indent(line)
            if here < ind:
                break
            if here > ind:
                raise self.fail("unexpected indentation")
            content = line.strip()
            if not (content == "-" or content.startswith("- ")):
                break
            item = content[1:].lstrip(" ")
            if item == "" or item.startswith("#"):
                self.i += 1
                out.append(self.node(ind + 1))
                continue
            column = len(line) - len(item)
            if _KEY.match(item):
                # "- key: value": the item is a mapping whose first key starts at `column`
                self.lines[self.i] = " " * column + item
                out.append(self.mapping(column))
            else:
                self.i += 1
                out.append(self.inline_value(item, ind))
        return out

    def inline_value(self, rest: str, ind: int):
        if re.split(r"\s+#", rest, maxsplit=1)[0].strip() == "{}":
            return {}  # "permissions: {}" is the only flow mapping these workflows use
        if rest[0] in "{&*!?|>%@`":
            raise self.fail(f"unsupported YAML construct {rest[:20]!r}", self.i - 1)
        if rest[0] == "[":
            body = rest.split(" #", 1)[0].rstrip()
            if not body.endswith("]") or "[" in body[1:] or "{" in body:
                raise self.fail("flow sequence must be flat and on one line", self.i - 1)
            value: object = [self.scalar(x.strip()) for x in body[1:-1].split(",") if x.strip()]
        else:
            value = self.scalar(rest)
        # a plain scalar continued on more-indented lines would be read as one line here
        save = self.i
        if self.skip() and _indent(self.lines[self.i]) > ind and not self.lines[self.i].strip().startswith("- "):
            raise self.fail("multi-line plain scalar", self.i)
        self.i = save
        return value

    def scalar(self, text: str) -> str:
        if text[:1] in "\"'":
            quote = text[0]
            end = text.find(quote, 1)
            while quote == "'" and end != -1 and text[end + 1:end + 2] == "'":
                end = text.find(quote, end + 2)
            if end == -1:
                raise self.fail("unterminated quoted scalar", self.i - 1)
            tail = text[end + 1:].strip()
            if tail and not tail.startswith("#"):
                raise self.fail(f"text after quoted scalar: {tail!r}", self.i - 1)
            body = text[1:end]
            if quote == '"' and "\\" in body:
                raise self.fail("escape sequences in double-quoted scalars are not supported", self.i - 1)
            return body.replace("''", "'") if quote == "'" else body
        return re.split(r"\s+#", text, maxsplit=1)[0].rstrip()

    def block_scalar(self, ind: int, header: re.Match) -> str:
        body: List[str] = []
        content_indent: Optional[int] = None
        while self.i < len(self.lines):
            raw = self.lines[self.i]
            if raw.strip() == "":
                body.append("")
                self.i += 1
                continue
            here = _indent(raw)
            if here <= ind:
                break
            if content_indent is None:
                content_indent = here
            if here < content_indent:
                raise self.fail("block scalar line less indented than its first line")
            body.append(raw[content_indent:])
            self.i += 1
        trailing = 0
        while body and body[-1] == "":
            body.pop()
            trailing += 1
        if header.group("style") == ">":
            if any(line == "" or line.startswith(" ") for line in body):
                raise self.fail("folded scalar with blank or more-indented lines is not supported")
            text = " ".join(body)
        else:
            text = "\n".join(body)
        chomp = header.group("chomp")
        if chomp == "-" or not body:
            return text
        if chomp == "+":
            return text + "\n" * (1 + trailing)
        return text + "\n"


def parse_yaml(text: str, name: str = "<yaml>") -> Tuple[object, Dict[int, Dict[str, int]]]:
    reader = _Reader(text, name)
    doc = reader.node(0)
    if reader.skip():
        raise reader.fail("content after the document")
    return doc, reader.key_lines


@dataclass(frozen=True)
class RunBlock:
    workflow: str
    job: str
    line: int  # 1-based line of the run: key
    script: str
    working_directory: str
    env: Tuple[Tuple[str, str], ...]
    matrix: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()


_UNSUPPORTED_STEP_KEYS = ("shell", "if", "continue-on-error")
# Values one step hands to the next through files GitHub provides: a local step-by-step run
# has no such channel, so a textual match would hide a behaviour difference.
_CROSS_STEP_CHANNEL = re.compile(r"\$\{?GITHUB_(?:ENV|PATH|OUTPUT|STEP_SUMMARY)\b")


def _matrix(job: dict, where: str) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    strategy = job.get("strategy") or {}
    if not isinstance(strategy, dict):
        raise WorkflowParseError(f"{where}: strategy is not a mapping")
    matrix = strategy.get("matrix") or {}
    if not isinstance(matrix, dict) or {"include", "exclude"} & set(matrix):
        raise WorkflowParseError(f"{where}: only a plain matrix of value lists is supported")
    out = []
    for name, values in matrix.items():
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise WorkflowParseError(f"{where}: matrix.{name} is not a list of scalars")
        out.append((name, tuple(values)))
    return tuple(sorted(out))


def _env(value, where: str) -> Dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        raise WorkflowParseError(f"{where}: env must be a mapping of scalars")
    return dict(value)


def run_blocks(workflow: Path) -> List[RunBlock]:
    doc, key_lines = parse_yaml(workflow.read_text(encoding="utf-8"), workflow.name)
    if not isinstance(doc, dict):
        raise WorkflowParseError(f"{workflow.name}: top level is not a mapping")
    if "defaults" in doc:
        raise WorkflowParseError(f"{workflow.name}: top-level defaults: is not supported")
    wf_env = _env(doc.get("env"), workflow.name)
    jobs = doc.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        raise WorkflowParseError(f"{workflow.name}: no jobs mapping")
    blocks: List[RunBlock] = []
    for job_id, job in jobs.items():
        where = f"{workflow.name} job {job_id}"
        if not isinstance(job, dict):
            raise WorkflowParseError(f"{where}: not a mapping")
        if "defaults" in job:
            raise WorkflowParseError(f"{where}: defaults: is not supported")
        job_env = _env(job.get("env"), where)
        matrix = _matrix(job, where)
        steps = job.get("steps") or []
        if not isinstance(steps, list):
            raise WorkflowParseError(f"{where}: steps is not a list")
        for step in steps:
            if not isinstance(step, dict):
                raise WorkflowParseError(f"{where}: a step is not a mapping")
            uses = step.get("uses")
            if isinstance(uses, str) and uses.startswith("./"):
                # a local composite action carries run lines of its own that this guard does not read
                raise WorkflowParseError(f"{where}: local action {uses} is not supported")
            if "run" not in step:
                continue
            for key in _UNSUPPORTED_STEP_KEYS:
                if key in step:
                    raise WorkflowParseError(f"{where}: run step with {key}: is not supported")
            script = step["run"]
            if not isinstance(script, str):
                raise WorkflowParseError(f"{where}: run is not a string")
            if _CROSS_STEP_CHANNEL.search(script):
                raise WorkflowParseError(f"{where}: GITHUB_ENV/PATH/OUTPUT/STEP_SUMMARY is not supported")
            unknown = sorted(set(_MATRIX_REF.findall(script)) - {name for name, _ in matrix})
            if unknown:
                raise WorkflowParseError(f"{where}: run uses matrix.{unknown[0]}, which the job does not define")
            wd = step.get("working-directory") or "."
            env = {**wf_env, **job_env, **_env(step.get("env"), where)}
            blocks.append(RunBlock(workflow.name, str(job_id), key_lines[id(step)]["run"] + 1, script,
                                   str(wd), tuple(sorted(env.items())), matrix))
    return blocks


# ---------------------------------------------------------------------------
# die lokale Kette
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    name: str
    group: str  # "required" (ci.yml), "gino" (gino-smoke.yml), "evidence" (evidence lanes)
    run: str  # the run text of the workflow, verbatim up to comments
    working_directory: str = "."
    env: Tuple[Tuple[str, str], ...] = ()
    matrix: Tuple[Tuple[str, Tuple[str, ...]], ...] = field(default=())


_INSTALL_DEV = """\
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
"""
_INSTALL_CPU = _INSTALL_DEV + """\
pip install "numpy==2.5.3"
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
"""

CHAIN: Tuple[Step, ...] = (
    # ci.yml job "gate"
    Step("gate: install", "required", _INSTALL_DEV),
    Step("gate: ruff", "required", "ruff check src scripts"),
    Step("gate: compile", "required", "python -m compileall src"),
    Step("gate: provenance (SOURCES.md)", "required", "python scripts/verify_sources.py"),
    Step("gate: required GINO smoke when the adapter is present", "required", """\
if [ -f src/toolkit/gino_adapter_hex_v3.py ]; then
  pip install "numpy==2.5.3"
  pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements-operator.txt
  python -c "import importlib.metadata; assert importlib.metadata.version('neuraloperator') == '2.0.0'"
  python -c "import neuralop.models; assert hasattr(neuralop.models, 'GINO')"
  python -m unittest discover -s src/toolkit -t src/toolkit -p "test_gino_*_hex_v3.py" -v
fi
"""),
    # ci.yml job "tests (cpu)"
    Step("tests: install (cpu-only torch)", "required", _INSTALL_CPU),
    Step("tests: engine doctests + selftests", "required", "python scripts/engine_gate.py"),
    Step("tests: toolkit unit tests + coverage", "required", """\
python -m coverage run -m unittest discover -s src/toolkit -t src/toolkit -p "test_*.py" -v
python -m coverage report
"""),
    Step("tests: FV solver + reference case across OpenBLAS kernels", "required", """\
kernels="Prescott Sandybridge Haswell Zen"
if grep -qw avx512f /proc/cpuinfo && grep -qw avx512bw /proc/cpuinfo \\
   && grep -qw avx512dq /proc/cpuinfo && grep -qw avx512vl /proc/cpuinfo; then
  kernels="$kernels SkylakeX"
fi
for kernel in $kernels; do
  echo "== OPENBLAS_CORETYPE=$kernel"
  OPENBLAS_CORETYPE="$kernel" python -m unittest test_hex_fv_solver_hex_v3 test_reference_case_hex_v3
done
""", working_directory="src/toolkit"),
    Step("tests: multi-rank jobs under collective-consistency checks", "required",
         "python -m unittest test_ddp_hex_v3.TestWorldSizeOne test_ddp_hex_v3.TestTwoRanks"
         " test_ddp_hex_v3.TestThreeRanks test_ddp_hex_v3.TestCollectiveOrderCheck"
         " test_ddp_hex_v3.TestCollectiveOrderCheckThreeRanks",
         working_directory="src/toolkit", env=(("TORCH_DISTRIBUTED_DEBUG", "DETAIL"),)),
    # gino-smoke.yml job "gino-smoke" (its test command is the one of the gate step above;
    # "stacked gate"/"stacked tests" repeat ci.yml commands and are covered by them)
    Step("gino-smoke: install optional backend", "gino", """\
python -m pip install --upgrade pip
pip install "numpy==2.5.3"
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-operator.txt
"""),
    # distributed-checkpoint-evidence.yml (install lines = the cpu install above)
    Step("dcp: 2-rank DDP DCP next-step differential", "evidence", "python scripts/oracles/dcp_2rank_gloo_oracle.py"),
    Step("dcp: topology-change control", "evidence", "python scripts/oracles/dcp_worldsize_change_oracle.py"),
    Step("dcp: bundle commit and digest protocol", "evidence", "python scripts/oracles/dcp_bundle_2rank_oracle.py"),
    # stateful-loader-evidence.yml
    Step("stateful-loader: install pinned recovery stack", "evidence", """\
python -m pip install --upgrade pip
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
pip install "numpy==2.5.3" "torchdata==0.11.0"
"""),
    Step("stateful-loader: environment evidence", "evidence", """\
python --version
python - <<'PY'
import numpy
import torch
import torchdata
print("numpy", numpy.__version__)
print("torch", torch.__version__)
print("torchdata", torchdata.__version__)
PY
"""),
    Step("stateful-loader: StatefulDataLoader differential oracle", "evidence", """\
timeout --kill-after=30s 660s python scripts/oracles/stateful_loader_resume_oracle.py \\
  --num-workers ${{ matrix.num-workers }} \\
  --batch-timeout-s 60 --total-timeout-s 600 \\
  --output stateful-loader-${{ matrix.num-workers }}.json
""", matrix=(("num-workers", ("0", "2")),)),
)

# run-Zeilen, die bewusst NICHT lokal laufen: normalisierter Befehl -> Begruendung.
# Leer am 2026-12-10: jede run-Zeile der Workflows hat ein lokales Gegenstueck.
EXCEPTIONS: Dict[str, str] = {}

GROUPS = ("required", "gino", "evidence")

# (command, working directory, env, values of the matrix variables the command uses)
_Key = Tuple[str, str, Tuple[Tuple[str, str], ...], Tuple[Tuple[str, Tuple[str, ...]], ...]]
_MATRIX_REF = re.compile(r"\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}")


def _keys(script: str, wd: str, env: Tuple[Tuple[str, str], ...],
          matrix: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()) -> Iterable[Tuple[int, _Key]]:
    values = dict(matrix)
    for number, command in logical_lines(script, strip=shell_key):
        cmd = shell_key(command)
        if not cmd:
            continue
        used = sorted(set(_MATRIX_REF.findall(cmd)))
        unknown = [name for name in used if name not in values]
        if unknown:
            raise WorkflowParseError(f"{cmd!r} uses matrix.{unknown[0]}, which its job does not define")
        yield number, (cmd, os.path.normpath(wd).replace("\\", "/"), env,
                       tuple((name, values[name]) for name in used))


def _show(key: _Key) -> str:
    matrix = f", matrix {dict(key[3])}" if key[3] else ""
    return f"{key[0]!r} (cwd {key[1]}, env {dict(key[2])}{matrix})"


def workflow_commands(workflow_dir: Path = WORKFLOWS) -> List[Tuple[str, _Key]]:
    found: List[Tuple[str, _Key]] = []
    workflows = sorted(workflow_dir.glob("*.y*ml"))
    if not workflows:
        raise WorkflowParseError(f"no workflow under {workflow_dir}")
    for workflow in workflows:
        for block in run_blocks(workflow):
            for number, key in _keys(block.script, block.working_directory, block.env, block.matrix):
                found.append((f"{block.workflow}:{block.line + number} ({block.job})", key))
    return found


def parity_report(workflow_dir: Path = WORKFLOWS, chain: Iterable[Step] = CHAIN,
                  exceptions: Optional[Dict[str, str]] = None) -> Dict[str, list]:
    exceptions = EXCEPTIONS if exceptions is None else exceptions
    commands = workflow_commands(workflow_dir)
    chain_keys = {key for step in chain
                  for _, key in _keys(step.run, step.working_directory, step.env, step.matrix)}
    seen = {key for _, key in commands}
    missing = [f"{where}: {_show(key)}"
               for where, key in commands if key not in chain_keys and key[0] not in exceptions]
    stale = sorted(_show(key) for key in chain_keys - seen)
    unused = sorted(cmd for cmd in exceptions if cmd not in {key[0] for key in seen})
    unreasoned = sorted(cmd for cmd, why in exceptions.items() if not str(why).strip())
    return {"missing": missing, "stale": stale, "unused_exceptions": unused,
            "unreasoned_exceptions": unreasoned}


# ---------------------------------------------------------------------------
# Pin-Pruefung statt Installation
# ---------------------------------------------------------------------------

_SKIP_WITH_VALUE = {"--index-url", "-i", "--extra-index-url", "--find-links", "-f"}
_SKIP_FLAGS = {"--upgrade", "-U", "--quiet", "-q", "--no-cache-dir", "--disable-pip-version-check"}
_SPEC = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?(?:==(?P<version>[^\s;,]+))?$")


def _requirement_specs(path: Path, seen: set) -> List[str]:
    path = path.resolve()
    if path in seen:
        return []
    seen.add(path)
    if not path.is_file():
        raise FileNotFoundError(f"requirements file {path} does not exist")
    specs: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].split(";", 1)[0].strip()
        parts = line.split()
        if not parts:
            continue
        if parts[0] in ("-r", "--requirement") and len(parts) > 1:
            specs += _requirement_specs(path.parent / parts[1], seen)
        else:
            specs.append(line)
    return specs


def verify_pins(args: List[str], installed: Callable[[str], Optional[str]], cwd: Path) -> Tuple[List[str], List[str]]:
    """(report lines, problems) for the arguments of one ``pip install``."""
    specs: List[str] = []
    problems: List[str] = []
    report: List[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in _SKIP_WITH_VALUE:
            i += 2
            continue
        if arg in _SKIP_FLAGS or any(arg.startswith(f + "=") for f in _SKIP_WITH_VALUE):
            i += 1
            continue
        if arg in ("-r", "--requirement"):
            if i + 1 >= len(args):
                problems.append("-r without a file")
                break
            try:
                specs += _requirement_specs(cwd / args[i + 1], set())
            except FileNotFoundError as exc:
                problems.append(str(exc))
            i += 2
            continue
        if arg.startswith("-"):
            problems.append(f"unknown pip option {arg!r}: cannot tell what it installs")
        else:
            specs.append(arg)
        i += 1
    if not specs and not problems:
        problems.append("pip install without a package")
    for spec in specs:
        m = _SPEC.match(spec.strip())
        if not m:
            problems.append(f"not a name==version pin: {spec!r}")
            continue
        name, version = m.group("name"), m.group("version")
        if version is None:
            if name.lower() == "pip":
                report.append("NOT VERIFIED pip (self-upgrade, not a pin)")
            else:
                problems.append(f"unpinned {name!r}: a local run cannot match what CI would install")
            continue
        have = installed(name)
        if have is None:
            problems.append(f"{name}=={version} required, not installed")
        elif have.split("+", 1)[0] != version:
            problems.append(f"{name}=={version} required, installed {have}")
        else:
            report.append(f"PIN OK {name}=={version} (installed {have})")
    return report, problems


def _installed(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


# ---------------------------------------------------------------------------
# Ausfuehrung
# ---------------------------------------------------------------------------

_PREAMBLE_VERIFY = """\
__ci_local_pins() { "$CI_LOCAL_PY" "$CI_LOCAL_SELF" --verify-pins "$@"; }
pip() { if [ "${1-}" = install ]; then shift; __ci_local_pins "$@"; else "$CI_LOCAL_PY" -m pip "$@"; fi; }
python() {
  if [ "${1-}" = -m ] && [ "${2-}" = pip ] && [ "${3-}" = install ]; then shift 3; __ci_local_pins "$@";
  else "$CI_LOCAL_PY" "$@"; fi
}
"""
_PREAMBLE_RUFF = """\
if ! command -v ruff >/dev/null 2>&1; then ruff() { uvx "ruff@$CI_LOCAL_RUFF" "$@"; }; fi
"""


def _bash() -> str:
    override = os.environ.get("CI_LOCAL_BASH")
    if override:
        return override
    if os.name == "nt":
        # C:\Windows\System32\bash.exe is WSL, a different machine; take Git's bash
        git = shutil.which("git")
        if git:
            for candidate in (Path(git).parent.parent / "bin" / "bash.exe",
                              Path(git).parent.parent / "usr" / "bin" / "bash.exe"):
                if candidate.is_file():
                    return str(candidate)
    found = shutil.which("bash")
    if not found:
        raise FileNotFoundError("no bash found (set CI_LOCAL_BASH)")
    return found


def _ruff_pin() -> str:
    for line in (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^ruff==(\S+)", line.strip())
        if m:
            return m.group(1)
    raise ValueError("requirements-dev.txt pins no ruff version")


def expand(step: Step) -> List[Tuple[str, str]]:
    """(label, script) per matrix combination; a leftover ${{ }} is refused."""
    names = [name for name, _ in step.matrix]
    out: List[Tuple[str, str]] = []
    for values in itertools.product(*(vals for _, vals in step.matrix)) if step.matrix else [()]:
        script = step.run
        for name, value in zip(names, values):
            script = re.sub(r"\$\{\{\s*matrix\." + re.escape(name) + r"\s*\}\}", value, script)
        if "${{" in script:
            raise ValueError(f"{step.name}: unresolved GitHub expression in {script!r}")
        label = step.name + (" [" + ", ".join(f"{n}={v}" for n, v in zip(names, values)) + "]" if names else "")
        out.append((label, script))
    return out


def run_chain(groups: Iterable[str], install: bool, python: str, only: Optional[str] = None) -> int:
    report = parity_report()
    drift = [line for kind in report.values() for line in kind]
    if drift:
        print("[ci_local] PARITY BROKEN -- fix the chain before trusting a local run:", file=sys.stderr)
        for kind, lines in report.items():
            for line in lines:
                print(f"  {kind}: {line}", file=sys.stderr)
        return 1
    selected = [s for s in CHAIN if s.group in set(groups) and (only is None or only in s.name)]
    bash = _bash()
    py = str(Path(python).resolve()).replace("\\", "/")
    env_base = dict(os.environ)
    env_base["PATH"] = str(Path(python).resolve().parent) + os.pathsep + env_base.get("PATH", "")
    env_base.update(CI_LOCAL_PY=py, CI_LOCAL_SELF=str(Path(__file__).resolve()).replace("\\", "/"),
                    CI_LOCAL_RUFF=_ruff_pin())
    preamble = ("" if install else _PREAMBLE_VERIFY) + _PREAMBLE_RUFF
    results: List[Tuple[str, int, float]] = []
    for step in selected:
        for label, script in expand(step):
            env = dict(env_base)
            env.update(dict(step.env))
            print(f"[ci_local] >>> {label}", flush=True)
            started = time.monotonic()
            rc = subprocess.run([bash, "--noprofile", "--norc", "-e", "-c", preamble + script],
                                cwd=ROOT / step.working_directory, env=env, check=False).returncode
            results.append((label, rc, time.monotonic() - started))
            print(f"[ci_local] <<< {label}: rc={rc} ({results[-1][2]:.1f} s)", flush=True)
    failed = [r for r in results if r[1] != 0]
    mode = "install" if install else "verify-pins"
    subset = f", ONLY steps matching {only!r} (not the whole chain)" if only is not None else ""
    print(f"[ci_local] {len(results) - len(failed)}/{len(results)} steps green, groups {sorted(set(groups))}, "
          f"mode {mode}, python {py}{subset}", flush=True)
    for label, rc, _ in failed:
        print(f"[ci_local] RED: {label} (rc={rc})", flush=True)
    return 1 if failed or not results else 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--verify-pins"]:
        report, problems = verify_pins(argv[1:], _installed, Path.cwd())
        for line in report:
            print(f"[ci_local] {line}")
        for line in problems:
            print(f"[ci_local] PIN PROBLEM {line}", file=sys.stderr)
        return 1 if problems else 0
    parser = argparse.ArgumentParser(description="local CI chain (single source) and its parity guard")
    parser.add_argument("--group", action="append", choices=GROUPS + ("all",),
                        help="step group(s) to run (default: required)")
    parser.add_argument("--install", action="store_true",
                        help="run the pip installs instead of verifying the pins (throwaway env only)")
    parser.add_argument("--python", default=sys.executable, help="interpreter of the chain (default: this one)")
    parser.add_argument("--check-parity", action="store_true", help="only compare workflows and chain")
    parser.add_argument("--list", action="store_true", help="list the steps")
    parser.add_argument("--only", metavar="TEXT", help="iteration aid: run only steps whose name contains TEXT")
    args = parser.parse_args(argv)
    groups = set(args.group or ["required"])
    if "all" in groups:
        groups = set(GROUPS)
    try:
        if args.list:
            for step in CHAIN:
                print(f"{step.group:9} {step.working_directory:12} {step.name}")
            return 0
        if args.check_parity:
            report = parity_report()
            total = len(workflow_commands())
            for kind, lines in report.items():
                for line in lines:
                    print(f"{kind}: {line}")
            bad = sum(len(v) for v in report.values())
            print(f"[ci_local] parity: {total} workflow commands, {bad} finding(s)", file=sys.stderr)
            return 1 if bad else 0
        return run_chain(groups, args.install, args.python, args.only)
    except (WorkflowParseError, OSError, ValueError) as exc:
        print(f"[ci_local] ERROR {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
