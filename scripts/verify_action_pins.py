#!/usr/bin/env python3
"""verify_action_pins.py -- Tag == SHA fuer jede gepinnte GitHub Action.

Jede ``uses: owner/repo@<40-hex-sha>  # vX.Y.Z`` Zeile unter ``.github/workflows``
nennt zwei Dinge: den ausgefuehrten Commit (SHA) und die Version, die ein Mensch
im Review liest (Kommentar). Dependabot schreibt beide; geprueft wird der
Zusammenhang sonst nirgends. Dieses Skript loest den Tag des Kommentars ueber die
GitHub-API auf und vergleicht den Commit mit dem Pin.

Warum (Quella Q2, 2026-12-10; Primaerquellen dort): tj-actions/changed-files
(CVE-2025-30066) zeigte umgehaengte Tags; ein SHA-Pin schuetzt die Ausfuehrung,
aber nur, wenn der Review-Leser dem Kommentar trauen kann. zizmor prueft dasselbe
als ``ref-version-mismatch`` (docs.zizmor.sh/audits); dieses Skript ist der
lokale, kostenlose Zweitweg mit eigenem Beleg je Zeile.

Annotierte Tags: ``git/ref/tags/<tag>`` liefert dann ein Objekt vom Typ ``tag``,
nicht den Commit. Es wird ueber ``git/tags/<sha>`` dereferenziert, bis ein
``commit`` erreicht ist (hoechstens ``MAX_TAG_DEPTH`` Stufen; tiefer = Befund).
Abgefragt wird ``git/ref`` (Einzahl): exakte Referenz oder 404. ``git/refs``
(Mehrzahl) wuerde Praefix-Treffer als Liste liefern.

Netz: nur im Live-Modus (``gh api``, lesend). ``--offline FIXTURE.json`` nimmt die
API-Antworten aus einer Datei ``{"<api-pfad>": <json-antwort>}``; derselbe
Aufloesungs-Code laeuft in beiden Modi. Die Tests laufen nur offline.

Urteile je Zeile: OK, MISMATCH, UNRESOLVED (API-Fehler, 404, Kette zu tief,
unerwarteter Objekttyp), UNPINNED (Ref ist kein voller SHA), NO_COMMENT (SHA ohne
lesbaren Versionskommentar), UNPARSED (uses-Zeile nicht lesbar), LOCAL (``./``,
nicht geprueft, kein Befund).

Exit: 0 = jede entfernte Action OK; 1 = mindestens ein Befund oder keine einzige
uses-Zeile gefunden; 2 = Aufruf- oder Fixture-Fehler.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.parse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
MAX_TAG_DEPTH = 5

# Wide on purpose: any spelling of a uses key ("uses":, {uses: ...}) is seen here, and
# whatever _USES_LINE cannot read becomes UNPARSED, never silently skipped.
_USES_ANYWHERE = re.compile(r"""(?:^|[\s{,"'-])uses["']?\s*:""")
_USES_LINE = re.compile(
    r"""^\s*(?:-\s+)?uses:\s*(?P<q>["']?)(?P<ref>[^\s"'#]+)(?P=q)\s*(?:\#\s*(?P<comment>.*?))?\s*$"""
)
_REMOTE = re.compile(r"^(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)(?:/[^@\s]+)?@(?P<ref>[^@\s]+)$")
_SHA = re.compile(r"^[0-9a-f]{40}$")
_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+/-]*$")

Fetch = Callable[[str], dict]


class Unresolved(Exception):
    """The tag could not be resolved to a commit (API error, 404, bad object)."""


@dataclass(frozen=True)
class PinCheck:
    file: str
    line: int
    uses: str
    tag: Optional[str]
    pinned: Optional[str]
    resolved: Optional[str]
    verdict: str
    detail: str = ""


def _sha(value: object, what: str) -> str:
    if not isinstance(value, str) or not _SHA.match(value):
        raise Unresolved(f"{what} is not a 40-hex sha: {value!r}")
    return value


def resolve_tag(fetch: Fetch, owner: str, repo: str, tag: str) -> str:
    """Commit sha the tag points to, dereferencing annotated tags."""
    if not _TAG.match(tag) or ".." in tag.split("/"):
        raise Unresolved(f"not a plain tag name: {tag!r}")
    path = f"repos/{owner}/{repo}/git/ref/tags/{urllib.parse.quote(tag, safe='/')}"
    try:
        obj = fetch(path)["object"]
        for _ in range(MAX_TAG_DEPTH + 1):
            kind = obj["type"]
            sha = _sha(obj["sha"], f"{path} object")
            if kind == "commit":
                return sha
            if kind != "tag":
                raise Unresolved(f"{owner}/{repo} tag {tag} points to a {kind!r}, not a commit")
            path = f"repos/{owner}/{repo}/git/tags/{sha}"
            obj = fetch(path)["object"]
    except (KeyError, TypeError) as exc:
        raise Unresolved(f"unexpected API answer for {path}: {exc!r}") from exc
    raise Unresolved(f"{owner}/{repo} tag {tag}: more than {MAX_TAG_DEPTH} annotated tag levels")


def scan(workflow_dir: Path) -> List[PinCheck]:
    """Every uses-line of every workflow, classified before any network access."""
    found: List[PinCheck] = []
    for workflow in sorted(workflow_dir.glob("*.y*ml")):
        rel = workflow.name
        for number, raw in enumerate(workflow.read_text(encoding="utf-8").splitlines(), 1):
            code = raw.split("#", 1)[0]
            if not _USES_ANYWHERE.search(code):
                continue
            m = _USES_LINE.match(raw)
            if not m:
                found.append(PinCheck(rel, number, raw.strip(), None, None, None, "UNPARSED"))
                continue
            uses = m.group("ref")
            comment = (m.group("comment") or "").split()
            tag = comment[0] if comment else None
            if uses.startswith("./"):
                found.append(PinCheck(rel, number, uses, tag, None, None, "LOCAL"))
                continue
            remote = _REMOTE.match(uses)
            if not remote:
                found.append(PinCheck(rel, number, uses, tag, None, None, "UNPINNED",
                                      "not owner/repo@ref (docker:// or malformed)"))
                continue
            ref = remote.group("ref")
            if not _SHA.match(ref):
                found.append(PinCheck(rel, number, uses, tag, None, None, "UNPINNED", f"ref {ref!r} is not a sha"))
            elif tag is None or not _TAG.match(tag):
                found.append(PinCheck(rel, number, uses, tag, ref, None, "NO_COMMENT"))
            else:
                found.append(PinCheck(rel, number, uses, tag, ref, None, "PENDING"))
    return found


def verify(checks: List[PinCheck], fetch: Fetch) -> List[PinCheck]:
    cache: Dict[tuple, object] = {}
    out: List[PinCheck] = []
    for check in checks:
        if check.verdict != "PENDING":
            out.append(check)
            continue
        remote = _REMOTE.match(check.uses)
        assert remote is not None and check.tag is not None and check.pinned is not None
        key = (remote.group("owner"), remote.group("repo"), check.tag)
        if key not in cache:
            try:
                cache[key] = resolve_tag(fetch, *key)
            except Unresolved as exc:
                cache[key] = exc
        result = cache[key]
        if isinstance(result, Unresolved):
            out.append(PinCheck(**{**asdict(check), "verdict": "UNRESOLVED", "detail": str(result)}))
        elif result == check.pinned:
            out.append(PinCheck(**{**asdict(check), "resolved": result, "verdict": "OK"}))
        else:
            out.append(PinCheck(**{**asdict(check), "resolved": result, "verdict": "MISMATCH",
                                   "detail": f"tag {check.tag} -> {result}, pinned {check.pinned}"}))
    return out


def gh_fetch(path: str) -> dict:
    """Live: one read-only ``gh api`` call. Any failure is Unresolved, never a pass."""
    try:
        proc = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github+json", path],
                              capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Unresolved(f"gh api {path}: {exc!r}") from exc
    if proc.returncode != 0:
        first = (proc.stderr or proc.stdout).strip().splitlines()[:1]
        raise Unresolved(f"gh api {path}: exit {proc.returncode} {first}")
    try:
        answer = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise Unresolved(f"gh api {path}: no JSON") from exc
    if not isinstance(answer, dict):
        raise Unresolved(f"gh api {path}: expected an object, got {type(answer).__name__}")
    return answer


def fixture_fetch(fixture: Dict[str, object]) -> Fetch:
    def fetch(path: str) -> dict:
        answer = fixture.get(path)
        if not isinstance(answer, dict):
            raise Unresolved(f"offline fixture has no object for {path}")
        return answer
    return fetch


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--workflows", type=Path, default=ROOT / ".github" / "workflows")
    parser.add_argument("--offline", type=Path, metavar="FIXTURE.json",
                        help="API answers from a file instead of gh api (no network)")
    parser.add_argument("--json", action="store_true", help="one JSON object per line")
    args = parser.parse_args(argv)
    if not args.workflows.is_dir():
        print(f"ERROR: no workflow directory {args.workflows}", file=sys.stderr)
        return 2
    if args.offline is not None:
        try:
            fixture = json.loads(args.offline.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: offline fixture {args.offline}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(fixture, dict):
            print(f"ERROR: offline fixture {args.offline} must be a JSON object", file=sys.stderr)
            return 2
        fetch = fixture_fetch(fixture)
    else:
        fetch = gh_fetch
    results = verify(scan(args.workflows), fetch)
    for r in results:
        if args.json:
            print(json.dumps(asdict(r), sort_keys=True))
        else:
            print(f"{r.verdict:10} {r.file}:{r.line} {r.uses} # {r.tag} {r.detail}".rstrip())
    remote = [r for r in results if r.verdict != "LOCAL"]
    bad = [r for r in remote if r.verdict != "OK"]
    if not remote:
        print("FAIL: no remote uses-line found (wrong directory?)", file=sys.stderr)
        return 1
    # The mode is part of the verdict: an offline fixture run is no evidence about the live tags.
    mode = f"OFFLINE fixture {args.offline}" if args.offline is not None else "live gh api"
    print(f"[verify_action_pins] {len(remote) - len(bad)}/{len(remote)} OK, {len(bad)} finding(s) ({mode})",
          file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
