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

Befehle: ``shell_units`` zerlegt jeden run-Text so, wie bash ihn liest -- Kommentar
nur, wo bash ihn sieht (``#`` am Wortanfang ausserhalb von Anfuehrungszeichen),
``\\``-Fortsetzungen verbunden, Leerraum ausserhalb von Anfuehrungszeichen
zusammengefasst. Text in Anfuehrungszeichen (auch mehrzeilig, ``python -c "..."``) und
Heredoc-Inhalte bleiben byte-treu; was der Leser nicht sicher zerlegen kann, ist ein
``WorkflowParseError`` (Codex P2 auf #128). Zum Schluessel gehoeren Arbeitsverzeichnis,
Umgebung und die Werte der Matrix-Variablen, die der Befehl benutzt.

Gruppen (Codex P2 auf #128): jeder Job gehoert in ``JOB_GROUPS`` genau einer Gruppe,
und jeder seiner Befehle muss in einem Schritt DIESER Gruppe stehen -- jede Gruppe
traegt sich allein (``--group gino`` laeuft den GINO-Test selbst, statt sich auf die
required-Gruppe zu verlassen). Ein Job ohne Gruppe ist ein Befund. Nicht modelliert und darum abgelehnt:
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
    alles ab dem ersten ``#`` weg. Der Paritaetswaechter nimmt NICHT diese Funktion,
    sondern ``shell_units`` (Anfuehrungszeichen und Heredocs byte-treu).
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


_HEREDOC = re.compile(r"""<<(?P<dash>-?)[ \t]*(?P<q>['"]?)(?P<word>[A-Za-z_][A-Za-z0-9_]*)(?P=q)""")
# what may follow a heredoc delimiter word; anything else (``<<EOF"x"``) changes the word
_AFTER_DELIMITER = " \t;&|<>)"


def shell_units(script: str) -> List[Tuple[int, str]]:
    """(Startzeile, Einheit) eines run-Textes, so wie bash ihn in Befehle zerlegt.

    Ausserhalb von Anfuehrungszeichen: ``#`` am Wortanfang beginnt einen Kommentar,
    Leerraum zaehlt als ein Blank, ``\\`` + Zeilenende verbindet die Zeilen (beide
    entfernt, wie bash). Wo Leerraum Bedeutung traegt, bleibt der Text BYTE-TREU
    (Codex P2 auf #128, c4c8dd8): Text in Anfuehrungszeichen, auch ueber Zeilen hinweg
    (``python -c "..."`` mit Einrueckung), und der Inhalt jedes Heredocs
    (``python - <<'PY'`` ... ``PY``), der samt Endmarke an seinen Befehl angehaengt
    wird. Was dieser Leser nicht sicher zerlegen kann, ist ein ``WorkflowParseError``
    statt einer stillen Normalisierung: ``$'...'``; ``$(``, Backtick oder ``${...}`` mit
    Anfuehrungszeichen innerhalb doppelter Anfuehrungszeichen (verschachtelte Quotes);
    ein Heredoc ohne einfache Endmarke oder ohne Endzeile; ein offenes
    Anfuehrungszeichen am Textende.
    """
    lines = script.split("\n")
    units: List[Tuple[int, str]] = []
    i = 0
    while i < len(lines):
        start = i + 1
        out: List[str] = []
        quote: Optional[str] = None
        word_start = True
        heredocs: List[Tuple[str, bool]] = []
        while True:  # the physical lines of one command
            line = lines[i]
            i += 1
            j = 0
            continued = False
            while j < len(line):
                ch = line[j]
                if quote is not None:
                    if quote == '"':
                        if ch == "`" or line.startswith("$(", j):
                            raise WorkflowParseError(f"command substitution inside double quotes: {line!r}")
                        if line.startswith("${", j) and not line.startswith("${{", j):
                            end = line.find("}", j)
                            if any(q in line[j:end if end != -1 else len(line)] for q in "'\""):
                                raise WorkflowParseError(f"quotes inside a quoted ${{...}}: {line!r}")
                    out.append(ch)
                    if ch == "\\" and quote == '"' and j + 1 < len(line):
                        out.append(line[j + 1])
                        j += 2
                        continue
                    if ch == quote:
                        quote = None
                    j += 1
                    continue
                if ch in " \t":
                    if not word_start:
                        out.append(" ")
                    word_start = True
                    j += 1
                    continue
                if ch == "#" and word_start:
                    break  # comment up to the end of this physical line
                if ch == "\\" and j + 1 == len(line):
                    continued = True  # word state carries over: "a \" + "  b" is "a b"
                    break
                word_start = False
                if ch == "\\":
                    out.append(line[j:j + 2])
                    j += 2
                    continue
                if ch == "$" and line.startswith("'", j + 1):
                    raise WorkflowParseError(f"ANSI-C quoting $'...' is not supported: {line!r}")
                if line.startswith("<<<", j):
                    out.append("<<<")  # here-string: no heredoc body follows
                    j += 3
                    continue
                if line.startswith("<<", j):
                    m = _HEREDOC.match(line, j)
                    if not m or (m.end() < len(line) and line[m.end()] not in _AFTER_DELIMITER):
                        raise WorkflowParseError(f"heredoc without a plain delimiter word: {line!r}")
                    heredocs.append((m.group("word"), bool(m.group("dash"))))
                    out.append(m.group(0))
                    j = m.end()
                    continue
                if ch in "'\"":
                    quote = ch
                out.append(ch)
                j += 1
            if quote is not None:
                if i >= len(lines):
                    raise WorkflowParseError(f"unterminated {quote} quote in {script!r}")
                out.append("\n")  # a line break inside quotes is part of the text
                continue
            if continued and i < len(lines):
                continue  # backslash-newline: bash drops both and reads on
            break
        unit = "".join(out).strip()
        for word, dash in heredocs:
            body: List[str] = []
            while True:
                if i >= len(lines):
                    raise WorkflowParseError(f"heredoc {word!r} has no end line in {script!r}")
                raw = lines[i]
                i += 1
                if (raw.lstrip("\t") if dash else raw) == word:
                    break
                body.append(raw)
            unit += "\n" + "\n".join(body + [word])  # payload byte for byte, then its end marker
        if unit:
            units.append((start, unit))
    return units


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
        # str.splitlines also breaks at \v, \f, \x1c-\x1e, \x85, U+2028/9: YAML (and bash) see
        # those inside a line, so splitting there would rewrite a run text -- fail closed
        odd = sorted({ch for ch in text if ch in "\v\f\x1c\x1d\x1e\x85  "})
        if odd:
            raise WorkflowParseError(f"{name}: line separator {odd[0]!r} other than \\n/\\r\\n")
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
        leading_blank = 0  # widest whitespace-only line before the first content line
        while self.i < len(self.lines):
            raw = self.lines[self.i]
            if raw.strip() == "":
                # spaces beyond the block's indentation are CONTENT in YAML (a heredoc line of
                # blanks stays one); a tab there is not modelled -- fail closed (Codex P2, #128)
                if "\t" in raw:
                    raise self.fail("tab in a whitespace-only block scalar line")
                if content_indent is None:
                    leading_blank = max(leading_blank, len(raw))
                    body.append("")
                else:
                    body.append(raw[content_indent:])
                self.i += 1
                continue
            here = _indent(raw)
            if here <= ind:
                break
            if content_indent is None:
                if leading_blank > here:
                    raise self.fail("leading whitespace-only line wider than the block's indentation")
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
    group: str  # "required" (ci.yml), "gino" (gino-smoke.yml, phase1-windows.yml), "evidence" (evidence lanes)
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
    # PR #91 was squash-merged: only refs/pull/91/head reaches its pinned commit, so no clone
    # carries it; the toolkit suite requires it (HEXANTK_REQUIRE_PR91_COMMIT=1). No --depth:
    # on a full local clone it would graft the commit and make the clone shallow.
    Step("tests: fetch the real PR #91 commit for the R5 replay", "required",
         "git fetch --no-tags origin 1a54cd8d9326e762ee493d3fc8d9a80202174304"),
    Step("tests: toolkit unit tests + coverage", "required", """\
python -m coverage run -m unittest discover -s src/toolkit -t src/toolkit -p "test_*.py" -v
python -m coverage report
""", env=(("HEXANTK_REQUIRE_PR91_COMMIT", "1"),)),
    Step("tests: FV solver + reference case across OpenBLAS kernels", "required", """\
kernels="Prescott Sandybridge Haswell Zen"
if grep -qw avx512f /proc/cpuinfo && grep -qw avx512bw /proc/cpuinfo \\
   && grep -qw avx512dq /proc/cpuinfo && grep -qw avx512vl /proc/cpuinfo; then
  kernels="$kernels SkylakeX"
fi
for kernel in $kernels; do
  echo "== OPENBLAS_CORETYPE=$kernel"
  OPENBLAS_CORETYPE="$kernel" python -m unittest test_hex_fv_solver_hex_v3 test_reference_case_hex_v3 \
    test_hex_neumann_hex_v3
done
""", working_directory="src/toolkit"),
    Step("tests: multi-rank jobs under collective-consistency checks", "required",
         "python -m unittest test_ddp_hex_v3.TestWorldSizeOne test_ddp_hex_v3.TestTwoRanks"
         " test_ddp_hex_v3.TestThreeRanks test_ddp_hex_v3.TestCollectiveOrderCheck"
         " test_ddp_hex_v3.TestCollectiveOrderCheckThreeRanks",
         working_directory="src/toolkit", env=(("TORCH_DISTRIBUTED_DEBUG", "DETAIL"),)),
    # gino-smoke.yml job "gino-smoke". Its jobs "gate"/"tests" ("stacked gate"/"stacked tests")
    # repeat ci.yml commands and belong to the required group (JOB_GROUPS). The GINO test runs
    # here AND in the required gate step: every group carries its own commands (Codex P2 on
    # #128 -- "--group gino" alone must run the smoke), so "--group all" runs it twice.
    Step("gino-smoke: install optional backend", "gino", """\
python -m pip install --upgrade pip
pip install "numpy==2.5.3"
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-operator.txt
"""),
    Step("gino-smoke: real GINO forward and synthetic backward optimizer smoke", "gino",
         'python -m unittest discover -s src/toolkit -t src/toolkit -p "test_gino_*_hex_v3.py" -v'),
    # phase1-windows.yml: the same commands on Windows, the registered machine's system
    Step("phase1-windows: tests of the Phase 1 program, its rules, the training and the adapter", "gino",
         "python -m unittest -v test_gino_phase1_run_hex_v3 test_phase1_protocol_hex_v3"
         " test_gino_training_hex_v3 test_gino_adapter_hex_v3", working_directory="src/toolkit"),
    Step("phase1-windows: does GINO repeat bit for bit here (a measurement, no gate)", "gino",
         "python scripts/oracles/gino_repeatability_oracle.py"),
    Step("phase1-windows: rehearsal through the command line", "gino",
         "python scripts/run_phase1.py --mode rehearsal"),
    # distributed-checkpoint-evidence.yml: its own install step, so "--group evidence" checks
    # the pins of this job, too, not only those of the stateful-loader job
    Step("dcp: install canonical torch", "evidence", """\
python -m pip install --upgrade pip
pip install "numpy==2.5.3"
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
"""),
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

# (workflow file, job id) -> the group that has to run every command of that job by itself
JOB_GROUPS: Dict[Tuple[str, str], str] = {
    ("ci.yml", "gate"): "required",
    ("ci.yml", "tests"): "required",
    ("gino-smoke.yml", "gate"): "required",
    ("gino-smoke.yml", "tests"): "required",
    ("gino-smoke.yml", "gino-smoke"): "gino",
    ("phase1-windows.yml", "phase1-windows"): "gino",
    ("distributed-checkpoint-evidence.yml", "distributed-checkpoint-cpu"): "evidence",
    ("stateful-loader-evidence.yml", "stateful-loader-cpu"): "evidence",
}

# (command, working directory, env, values of the matrix variables the command uses)
_Key = Tuple[str, str, Tuple[Tuple[str, str], ...], Tuple[Tuple[str, Tuple[str, ...]], ...]]
_MATRIX_REF = re.compile(r"\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}")


def _keys(script: str, wd: str, env: Tuple[Tuple[str, str], ...],
          matrix: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()) -> Iterable[Tuple[int, _Key]]:
    values = dict(matrix)
    for number, cmd in shell_units(script):
        used = sorted(set(_MATRIX_REF.findall(cmd)))
        unknown = [name for name in used if name not in values]
        if unknown:
            raise WorkflowParseError(f"{cmd!r} uses matrix.{unknown[0]}, which its job does not define")
        yield number, (cmd, os.path.normpath(wd).replace("\\", "/"), env,
                       tuple((name, values[name]) for name in used))


def _show(key: _Key) -> str:
    matrix = f", matrix {dict(key[3])}" if key[3] else ""
    return f"{key[0]!r} (cwd {key[1]}, env {dict(key[2])}{matrix})"


def _workflow_entries(workflow_dir: Path) -> List[Tuple[str, _Key, Tuple[str, str]]]:
    found: List[Tuple[str, _Key, Tuple[str, str]]] = []
    workflows = sorted(workflow_dir.glob("*.y*ml"))
    if not workflows:
        raise WorkflowParseError(f"no workflow under {workflow_dir}")
    for workflow in workflows:
        for block in run_blocks(workflow):
            for number, key in _keys(block.script, block.working_directory, block.env, block.matrix):
                found.append((f"{block.workflow}:{block.line + number} ({block.job})", key,
                              (block.workflow, block.job)))
    return found


def workflow_commands(workflow_dir: Path = WORKFLOWS) -> List[Tuple[str, _Key]]:
    return [(where, key) for where, key, _ in _workflow_entries(workflow_dir)]


def parity_report(workflow_dir: Path = WORKFLOWS, chain: Iterable[Step] = CHAIN,
                  exceptions: Optional[Dict[str, str]] = None,
                  job_groups: Optional[Dict[Tuple[str, str], str]] = None) -> Dict[str, list]:
    """Findings per kind; all lists empty = parity.

    ``missing``: a workflow command that no step OF ITS JOB'S GROUP runs (and no exception
    names) -- also when another group has it, because then the group alone would skip it.
    ``stale``: a chain command no job of its group has. ``unattributed_jobs``: a job with run
    lines but no entry in ``job_groups``; ``stale_attributions``: an entry without such a job.
    """
    exceptions = EXCEPTIONS if exceptions is None else exceptions
    job_groups = JOB_GROUPS if job_groups is None else job_groups
    bad_groups = sorted({group for group in job_groups.values() if group not in GROUPS})
    if bad_groups:
        raise ValueError(f"job_groups names unknown group(s) {bad_groups}; known: {GROUPS}")
    entries = _workflow_entries(workflow_dir)
    by_group: Dict[str, set] = {}
    for step in chain:
        if step.group not in GROUPS:
            raise ValueError(f"step {step.name!r} has unknown group {step.group!r}")
        by_group.setdefault(step.group, set()).update(
            key for _, key in _keys(step.run, step.working_directory, step.env, step.matrix))
    jobs = {job for _, _, job in entries}
    unattributed = sorted(f"{wf} job {job}" for wf, job in jobs - set(job_groups))
    stale_attr = sorted(f"{wf} job {job} -> {group}" for (wf, job), group in job_groups.items()
                        if (wf, job) not in jobs)
    missing: List[str] = []
    seen: Dict[str, set] = {}
    for where, key, job in entries:
        group = job_groups.get(job)
        if group is None:
            continue  # reported once as unattributed_jobs
        seen.setdefault(group, set()).add(key)
        if key in by_group.get(group, set()) or key[0] in exceptions:
            continue
        elsewhere = sorted(g for g, keys in by_group.items() if key in keys)
        hint = f" -- only in group(s) {', '.join(elsewhere)}" if elsewhere else ""
        missing.append(f"{where} [group {group}]: {_show(key)}{hint}")
    stale = sorted(f"[group {group}] {_show(key)}" for group, keys in by_group.items()
                   for key in keys - seen.get(group, set()))
    all_seen = {key[0] for _, key, _ in entries}
    unused = sorted(cmd for cmd in exceptions if cmd not in all_seen)
    unreasoned = sorted(cmd for cmd, why in exceptions.items() if not str(why).strip())
    return {"missing": missing, "stale": stale, "unused_exceptions": unused,
            "unreasoned_exceptions": unreasoned, "unattributed_jobs": unattributed,
            "stale_attributions": stale_attr}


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


def chain_interpreter(python: str) -> Tuple[str, str]:
    """Interpreter path and its directory for the chain, absolute but NOT link-resolved.

    A venv's ``bin/python`` is a symlink to the base interpreter; resolving it would run
    pin checks, tests and ``pip install`` in the base installation instead of the venv
    (Codex P2 on #128). ``abspath`` keeps the caller's spelling of the path.
    """
    path = os.path.abspath(python)
    return path.replace("\\", "/"), os.path.dirname(path)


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
    py, py_dir = chain_interpreter(python)
    env_base = dict(os.environ)
    env_base["PATH"] = py_dir + os.pathsep + env_base.get("PATH", "")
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
    parser.add_argument("--workflows", type=Path, default=WORKFLOWS, metavar="DIR",
                        help="workflow directory for --check-parity (default: this repo's)")
    parser.add_argument("--list", action="store_true", help="list the steps")
    parser.add_argument("--only", metavar="TEXT", help="iteration aid: run only steps whose name contains TEXT")
    args = parser.parse_args(argv)
    if args.workflows != WORKFLOWS and not args.check_parity:
        parser.error("--workflows only applies to --check-parity (a run always checks this repo)")
    groups = set(args.group or ["required"])
    if "all" in groups:
        groups = set(GROUPS)
    try:
        if args.list:
            for step in CHAIN:
                print(f"{step.group:9} {step.working_directory:12} {step.name}")
            return 0
        if args.check_parity:
            report = parity_report(args.workflows)
            total = len(workflow_commands(args.workflows))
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
