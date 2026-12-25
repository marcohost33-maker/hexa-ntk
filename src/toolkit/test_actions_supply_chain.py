"""Supply-chain guards for .github (Quella Q2, owner decision E1210-16, 2026-12-10).

* scripts/verify_action_pins.py: the tag in the version comment of every SHA-pinned
  action resolves to the pinned commit (annotated tags dereferenced). Only the
  offline fixture path runs here; the live run (gh api) is evidence in the PR.
* Every remote ``uses:`` in this repo's workflows is a full SHA with a version
  comment (structural, no network).
* .github/dependabot.yml: at most 2 open version-update PRs per ecosystem, a
  cooldown of at least 7 days and a group in every ecosystem.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "verify_action_pins.py"


def _load_pins():
    spec = importlib.util.spec_from_file_location("verify_action_pins_under_test", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module via sys.modules
    spec.loader.exec_module(module)
    return module


pins = _load_pins()

_C1 = "1" * 40  # the commit every tag below should point to
_C2 = "2" * 40  # some other commit
_T1 = "a" * 40  # annotated tag object
_T2 = "b" * 40  # second annotated tag object (tag of a tag)


def _commit(sha):
    return {"object": {"type": "commit", "sha": sha}}


def _tag(sha):
    return {"object": {"type": "tag", "sha": sha}}


_FIXTURE = {
    "repos/o/light/git/ref/tags/v1.0.0": _commit(_C1),
    "repos/o/annot/git/ref/tags/v2.0.0": _tag(_T1),
    "repos/o/annot/git/tags/" + _T1: _commit(_C1),
    "repos/o/nested/git/ref/tags/v3.0.0": _tag(_T1),
    "repos/o/nested/git/tags/" + _T1: _tag(_T2),
    "repos/o/nested/git/tags/" + _T2: _commit(_C1),
    "repos/o/moved/git/ref/tags/v4.0.0": _commit(_C2),
    "repos/o/loop/git/ref/tags/v5.0.0": _tag(_T1),
    "repos/o/loop/git/tags/" + _T1: _tag(_T1),
    "repos/o/tree/git/ref/tags/v6.0.0": {"object": {"type": "tree", "sha": _C1}},
    # reachable only if a non-tag object were dereferenced like a tag: the refusal must come from the type check
    "repos/o/tree/git/tags/" + _C1: _commit(_C1),
    # would resolve if the traversal guard let the path through: the refusal must come from the guard
    "repos/o/light/git/ref/tags/v1/../../x": _commit(_C1),
}


def _check(uses_lines, fixture=_FIXTURE):
    with tempfile.TemporaryDirectory() as tmp:
        wf = Path(tmp)
        body = "jobs:\n  a:\n    steps:\n" + "".join(f"      - {u}\n" for u in uses_lines)
        (wf / "w.yml").write_text(body, encoding="utf-8")
        return pins.verify(pins.scan(wf), pins.fixture_fetch(fixture))


class TestVerifyActionPinsOffline(unittest.TestCase):
    def verdicts(self, *lines):
        return [c.verdict for c in _check(lines)]

    def test_lightweight_tag_matches(self):
        self.assertEqual(self.verdicts(f"uses: o/light@{_C1}  # v1.0.0"), ["OK"])

    def test_annotated_tag_is_dereferenced(self):
        # the tag object sha differs from the commit: without dereferencing this is a MISMATCH
        self.assertEqual(self.verdicts(f"uses: o/annot@{_C1} # v2.0.0"), ["OK"])

    def test_tag_object_sha_is_not_the_commit(self):
        self.assertEqual(self.verdicts(f"uses: o/annot@{_T1} # v2.0.0"), ["MISMATCH"])

    def test_tag_of_a_tag_is_dereferenced_to_the_commit(self):
        self.assertEqual(self.verdicts(f"uses: o/nested/sub/path@{_C1} # v3.0.0"), ["OK"])

    def test_moved_tag_is_a_mismatch(self):
        [check] = _check([f"uses: o/moved@{_C1} # v4.0.0"])
        self.assertEqual((check.verdict, check.resolved), ("MISMATCH", _C2))

    def test_unresolvable_cases_fail_closed(self):
        self.assertEqual(
            self.verdicts(f"uses: o/missing@{_C1} # v9.9.9",       # 404 / not in fixture
                          f"uses: o/loop@{_C1} # v5.0.0",          # cyclic annotated tag
                          f"uses: o/tree@{_C1} # v6.0.0",          # tag on a tree, not a commit
                          f"uses: o/light@{_C1} # v1/../../x"),    # path traversal in the comment
            ["UNRESOLVED"] * 4)

    def test_the_tag_chain_limit_and_malformed_answers(self):
        # Gaps found by scripts/operator_mutants.py (2026-12-25).
        depth = pins.MAX_TAG_DEPTH

        def chain(levels):
            """A tag that needs ``levels`` dereferences to reach the commit."""
            shas = [f"{i:040x}" for i in range(1, levels + 1)]
            steps = ["ref/tags/v1.0.0", *(f"tags/{sha}" for sha in shas)]
            answers = [*map(_tag, shas), _commit(_C1)]
            return {f"repos/o/deep/git/{step}": answer for step, answer in zip(steps, answers)}

        line = [f"uses: o/deep@{_C1} # v1.0.0"]
        self.assertEqual(depth, 5)
        for levels, verdict in ((0, "OK"), (depth, "OK"), (depth + 1, "UNRESOLVED")):
            with self.subTest(levels=levels):
                [check] = _check(line, chain(levels))
                self.assertEqual(check.verdict, verdict)
        self.assertIn(f"more than {depth} annotated tag levels", check.detail)
        for answer, detail in (({"object": {"type": "commit", "sha": _C1[:39]}}, "not a 40-hex sha"),
                               ({"object": {"type": "commit", "sha": 7}}, "not a 40-hex sha"),
                               ({"object": {"type": "commit"}}, "unexpected API answer"),
                               ({"object": None}, "unexpected API answer"),
                               ({"message": "moved"}, "unexpected API answer")):
            with self.subTest(answer=answer):
                [check] = _check(line, {"repos/o/deep/git/ref/tags/v1.0.0": answer})
                self.assertEqual(check.verdict, "UNRESOLVED")
                self.assertIn(detail, check.detail)

    def test_a_finding_names_its_line_and_what_it_compared(self):
        checks = _check([f"uses: o/light@{_C1} # v1.0.0 pinned by hand", f"uses: o/moved@{_C1} # v4.0.0"])
        self.assertEqual([(c.file, c.line, c.tag) for c in checks], [("w.yml", 4, "v1.0.0"), ("w.yml", 5, "v4.0.0")])
        self.assertEqual(checks[1].detail, f"tag v4.0.0 -> {_C2}, pinned {_C1}")

    def test_the_live_call_never_turns_a_failure_into_an_answer(self):
        # The live path runs in no test above: gh itself is replaced here, no network.
        def gh(returncode=0, stdout="", stderr=""):
            return subprocess.CompletedProcess(["gh"], returncode, stdout, stderr)

        good = json.dumps(_commit(_C1))
        with mock.patch.object(pins.subprocess, "run", return_value=gh(stdout=good)) as run:
            self.assertEqual(pins.gh_fetch("repos/o/r"), _commit(_C1))
        args, kwargs = run.call_args
        self.assertEqual((args[0][:2], args[0][-1]), (["gh", "api"], "repos/o/r"))
        self.assertNotIn("-X", args[0])  # read-only
        self.assertGreater(kwargs["timeout"], 0)
        self.assertEqual((kwargs["capture_output"], kwargs["text"], kwargs["check"]), (True, True, False))
        for outcome, detail in ((gh(1, good, "HTTP 404: Not Found\nsecond line"), "exit 1 ['HTTP 404: Not Found']"),
                                (gh(1, "only stdout"), "exit 1 ['only stdout']"),
                                (gh(stdout="<html>"), "no JSON"),
                                (gh(stdout="[1]"), "expected an object, got list"),
                                (OSError("no gh"), "no gh"),
                                (subprocess.TimeoutExpired("gh", 60), "TimeoutExpired")):
            with self.subTest(outcome=outcome), mock.patch.object(pins.subprocess, "run", side_effect=[outcome]), \
                    self.assertRaises(pins.Unresolved) as caught:
                pins.gh_fetch("repos/o/r")
            self.assertIn(detail, str(caught.exception))

    def test_the_defaults_read_this_repository_and_the_fixture_names_what_it_lacks(self):
        self.assertEqual(pins.ROOT, _ROOT)  # one level higher there is no workflow to check
        for fixture in ({}, {"repos/o/r": [1]}):
            with self.subTest(fixture=fixture), \
                    self.assertRaisesRegex(pins.Unresolved, "^offline fixture has no object for repos/o/r$"):
                pins.fixture_fetch(fixture)("repos/o/r")

    def test_structural_findings(self):
        self.assertEqual(
            self.verdicts("uses: o/light@v1.0.0",                  # tag, not a sha
                          f"uses: o/light@{_C1}",                  # sha without comment
                          f"uses: o/light@{_C1[:39]} # v1.0.0",    # 39 hex
                          "uses: docker://alpine:3",               # container, unpinned
                          "uses: ./.github/actions/local",          # local: not a finding
                          "{uses: o/light@x}",                      # flow mapping: unreadable
                          f"\"uses\": o/light@{_C1} # v1.0.0",     # quoted key: unreadable, not skipped
                          "uses:"),                                 # value on the next line
            ["UNPINNED", "NO_COMMENT", "UNPINNED", "UNPINNED", "LOCAL", "UNPARSED", "UNPARSED", "UNPARSED"])

    def test_quoted_uses_is_read(self):
        self.assertEqual(self.verdicts(f"uses: \"o/light@{_C1}\" # v1.0.0"), ["OK"])

    def test_cli_offline_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wf = root / "wf"
            wf.mkdir()
            fixture = root / "fixture.json"
            fixture.write_text(json.dumps(_FIXTURE), encoding="utf-8")

            def run(*extra):
                return subprocess.run([sys.executable, str(_SCRIPT), "--workflows", str(wf), *extra],
                                      capture_output=True, text=True, timeout=120, check=False)

            (wf / "a.yml").write_text(f"- uses: o/annot@{_C1} # v2.0.0\n", encoding="utf-8")
            ok = run("--offline", str(fixture), "--json")
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout.splitlines()[0])["verdict"], "OK")
            self.assertIn("OFFLINE fixture", ok.stderr)  # never readable as a live result
            (wf / "b.yml").write_text(f"- uses: o/moved@{_C1} # v4.0.0\n", encoding="utf-8")
            self.assertEqual(run("--offline", str(fixture)).returncode, 1)
            for text in ("[1]", "{"):
                fixture.write_text(text, encoding="utf-8")
                self.assertEqual(run("--offline", str(fixture)).returncode, 2)
            self.assertEqual(run("--offline", str(root / "absent.json")).returncode, 2)
            for f in wf.iterdir():
                f.unlink()
            (wf / "c.yml").write_text("on: push\n", encoding="utf-8")
            fixture.write_text("{}", encoding="utf-8")
            self.assertEqual(run("--offline", str(fixture)).returncode, 1)  # nothing checked is no pass
            self.assertEqual(run("--workflows", str(root / "absent")).returncode, 2)


class TestRepoWorkflowPins(unittest.TestCase):
    def test_every_remote_action_is_sha_pinned_with_a_version_comment(self):
        checks = pins.scan(_ROOT / ".github" / "workflows")
        remote = [c for c in checks if c.verdict != "LOCAL"]
        # positive control: 16 remote uses-lines on 2026-12-10 (d2d4880)
        self.assertGreaterEqual(len(remote), 16, checks)
        self.assertEqual({c.verdict for c in remote}, {"PENDING"},
                         [c for c in remote if c.verdict != "PENDING"])


def dependabot_policy_violations(text: str) -> list:
    """Each ecosystem entry: open-pull-requests-limit 1..2, cooldown default-days >= 7, a group."""
    lines = [raw.split("#", 1)[0].rstrip() for raw in text.splitlines()]
    entries, current = [], None
    for line in lines:
        if re.match(r"^\s*-\s+package-ecosystem:", line):
            current = [line]
            entries.append(current)
        elif current is not None and line.strip():
            if not line.startswith(" ") and not line.startswith("-"):
                current = None  # a new top-level key ends the updates list
            else:
                current.append(line)
    problems = []
    if not entries:
        problems.append("no package-ecosystem entry")
    for entry in entries:
        name = entry[0].split(":", 1)[1].strip().strip("\"'")
        body = "\n".join(entry)
        limits = re.findall(r"^\s*open-pull-requests-limit:\s*(\S+)\s*$", body, re.MULTILINE)
        days = re.findall(r"^\s*default-days:\s*(\S+)\s*$", body, re.MULTILINE)
        if len(limits) != 1 or not limits[0].isdigit() or not 1 <= int(limits[0]) <= 2:
            problems.append(f"{name}: open-pull-requests-limit {limits}")
        if len(days) != 1 or not days[0].isdigit() or int(days[0]) < 7:
            problems.append(f"{name}: cooldown default-days {days}")
        if not re.search(r"^\s*groups:\s*$", body, re.MULTILINE):
            problems.append(f"{name}: no groups")
    return problems


class TestDependabotPolicy(unittest.TestCase):
    def test_repo_config_follows_the_policy(self):
        text = (_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
        self.assertEqual(dependabot_policy_violations(text), [])
        # positive control: the three ecosystems of 2026-12-10 are all seen
        self.assertEqual(len(re.findall(r"^\s*-\s+package-ecosystem:", text, re.MULTILINE)), 3)

    def test_policy_check_sees_each_violation(self):
        good = ("version: 2\nupdates:\n  - package-ecosystem: \"pip\"\n    open-pull-requests-limit: 2\n"
                "    cooldown:\n      default-days: 7\n    groups:\n      g:\n        patterns: [\"*\"]\n")
        self.assertEqual(dependabot_policy_violations(good), [])
        for old, new, expected in (
                ("open-pull-requests-limit: 2", "open-pull-requests-limit: 5", "open-pull-requests-limit"),
                ("open-pull-requests-limit: 2", "open-pull-requests-limit: 0", "open-pull-requests-limit"),
                ("    open-pull-requests-limit: 2\n", "", "open-pull-requests-limit"),
                ("default-days: 7", "default-days: 3", "default-days"),
                ("    groups:\n", "    labels:\n", "no groups")):
            with self.subTest(new=new):
                problems = dependabot_policy_violations(good.replace(old, new))
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(expected, problems[0])
        # a commented-out limit is not a limit
        self.assertTrue(dependabot_policy_violations(
            good.replace("open-pull-requests-limit: 2", "# open-pull-requests-limit: 2")))
        self.assertEqual(dependabot_policy_violations("version: 2\n"), ["no package-ecosystem entry"])


if __name__ == "__main__":
    unittest.main()
