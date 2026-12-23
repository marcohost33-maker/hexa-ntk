"""CI parity guard (Quella Q3, owner decision E1210-16, 2026-12-10).

On 2026-12-10 an inline ci.yml step was missing from the local chain; CI caught it,
not we. scripts/ci_local.py now holds the local chain as data, and this module checks
that every run line of every workflow is in it (same working directory, same env) or
in its reasoned exception list. Negative controls: a copy of the workflows with one
more run line, a changed line, a moved working directory or env turns the guard red.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = _ROOT / ".github" / "workflows"


def _load_ci_local():
    spec = importlib.util.spec_from_file_location("ci_local_under_test", _ROOT / "scripts" / "ci_local.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module via sys.modules
    spec.loader.exec_module(module)
    return module


ci = _load_ci_local()

_EMPTY = {"missing": [], "stale": [], "unused_exceptions": [], "unreasoned_exceptions": [],
          "unattributed_jobs": [], "stale_attributions": []}
_ONE_JOB = {("w.yml", "j"): "required"}  # attribution of the synthetic single-job workflows


def _cli_parity(workflows: Path) -> subprocess.CompletedProcess:
    """The public entrance: ``ci_local.py --check-parity --workflows DIR``."""
    return subprocess.run([sys.executable, str(_ROOT / "scripts" / "ci_local.py"), "--check-parity",
                           "--workflows", str(workflows)],
                          capture_output=True, text=True, timeout=300, check=False)


class _WorkflowCopy:
    """The repo's workflows in a temp dir, so a test can change one without touching the tree."""

    def __enter__(self) -> Path:
        self._tmp = tempfile.TemporaryDirectory()
        target = Path(self._tmp.name) / "workflows"
        shutil.copytree(_WORKFLOWS, target)
        return target

    def __exit__(self, *exc) -> None:
        self._tmp.cleanup()


def _replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path.name, old)
    path.write_text(text.replace(old, new), encoding="utf-8")


class TestParity(unittest.TestCase):
    def test_every_workflow_run_line_is_in_the_local_chain(self):
        self.assertEqual(ci.parity_report(), _EMPTY)
        # positive control: 58 shell commands in the 5 workflow files on 2026-12-10 (c4c8dd8;
        # 65 before the heredoc of stateful-loader-evidence.yml counted as ONE command with its payload)
        self.assertGreaterEqual(len(ci.workflow_commands()), 58)

    def test_ci_yml_is_covered_by_the_required_group_alone(self):
        # a ci.yml line covered only by an optional lane would not run in the default local chain
        with tempfile.TemporaryDirectory() as tmp:
            only_ci = Path(tmp)
            shutil.copy(_WORKFLOWS / "ci.yml", only_ci / "ci.yml")
            required = [s for s in ci.CHAIN if s.group == "required"]
            report = ci.parity_report(only_ci, required)
        self.assertEqual(report["missing"], [])

    def test_a_new_run_step_turns_the_guard_red(self):
        with _WorkflowCopy() as wf:
            _replace_once(wf / "ci.yml", "      - name: engine doctests + selftests\n",
                          "      - name: new check\n        run: python scripts/new_check.py\n"
                          "      - name: engine doctests + selftests\n")
            report = ci.parity_report(wf)
        self.assertEqual(len(report["missing"]), 1, report)
        self.assertIn("python scripts/new_check.py", report["missing"][0])

    def test_a_new_line_inside_a_block_turns_the_guard_red(self):
        with _WorkflowCopy() as wf:
            _replace_once(wf / "ci.yml", "          python -m coverage report   # blocking",
                          "          python -m coverage xml\n          python -m coverage report   # blocking")
            report = ci.parity_report(wf)
        self.assertEqual([m.split(": ", 1)[1] for m in report["missing"]],
                         ["'python -m coverage xml' (cwd ., env {'HEXANTK_REQUIRE_PR91_COMMIT': '1'})"])

    def test_a_changed_line_turns_the_guard_red_and_its_old_text_stale(self):
        with _WorkflowCopy() as wf:
            # a line only ci.yml has (compileall also runs in gino-smoke.yml and would not go stale)
            _replace_once(wf / "ci.yml", "hasattr(neuralop.models, 'GINO')", "hasattr(neuralop.models, 'GINOT')")
            report = ci.parity_report(wf)
        self.assertEqual(len(report["missing"]), 1, report)
        self.assertIn("GINOT", report["missing"][0])
        self.assertEqual(len(report["stale"]), 1, report)
        self.assertIn("hasattr(neuralop.models", report["stale"][0])
        self.assertNotIn("GINOT", report["stale"][0])

    def test_working_directory_and_env_are_part_of_the_line(self):
        self.assertEqual(ci.parity_report(), _EMPTY)  # baseline: the unchanged tree is clean
        for label, old, new, expected in (
                ("env", "          TORCH_DISTRIBUTED_DEBUG: DETAIL", "          TORCH_DISTRIBUTED_DEBUG: INFO",
                 "env {'TORCH_DISTRIBUTED_DEBUG': 'INFO'}"),
                ("cwd", "        working-directory: src/toolkit\n        env:",
                 "        working-directory: src\n        env:",
                 "(cwd src, env {'TORCH_DISTRIBUTED_DEBUG': 'DETAIL'}")):
            with self.subTest(label), _WorkflowCopy() as wf:
                _replace_once(wf / "ci.yml", old, new)
                report = ci.parity_report(wf)
                self.assertEqual(len(report["missing"]), 1, report)
                self.assertIn("test_ddp_hex_v3.TestWorldSizeOne", report["missing"][0])
                # the finding carries the changed value (a key without cwd/env would also miss the line)
                self.assertIn(expected, report["missing"][0])

    def test_continued_line_is_one_command(self):
        # "\" continuations are joined: a new argument on a continuation line is a changed command
        with _WorkflowCopy() as wf:
            _replace_once(wf / "stateful-loader-evidence.yml", "--batch-timeout-s 60 --total-timeout-s 600 \\",
                          "--batch-timeout-s 60 --total-timeout-s 600 --seed 1 \\")
            report = ci.parity_report(wf)
        self.assertEqual(len(report["missing"]), 1, report)
        # the finding is the whole joined command, from "timeout" on the first line to "--seed 1"
        self.assertIn("timeout --kill-after=30s 660s python scripts/oracles/stateful_loader_resume_oracle.py "
                      "--num-workers ${{ matrix.num-workers }} --batch-timeout-s 60 --total-timeout-s 600 --seed 1",
                      report["missing"][0])

    def test_matrix_values_are_part_of_the_line(self):
        with _WorkflowCopy() as wf:
            _replace_once(wf / "stateful-loader-evidence.yml", "num-workers: [0, 2]", "num-workers: [0, 4]")
            report = ci.parity_report(wf)
        self.assertEqual(len(report["missing"]), 1, report)
        self.assertIn("'num-workers': ('0', '4')", report["missing"][0])
        self.assertEqual(len(report["stale"]), 1, report)

    def test_a_hash_inside_quotes_is_not_a_comment(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf = Path(tmp)
            (wf / "w.yml").write_text("jobs:\n  j:\n    steps:\n      - run: echo \"#1\"; python a.py  # c\n",
                                      encoding="utf-8")
            same = ci.Step("s", "required", "echo \"#1\";   python a.py")
            other = ci.Step("s", "required", "echo \"#2\"; python b.py")
            self.assertEqual(ci.parity_report(wf, (same,), job_groups=_ONE_JOB), _EMPTY)
            self.assertEqual(len(ci.parity_report(wf, (other,), job_groups=_ONE_JOB)["missing"]), 1)

    def test_shell_units(self):
        cases = (
            ("comment", "pip install x   # comment", [(1, "pip install x")]),
            ("whole-line comment", "# whole line\n", []),
            ("hash inside a word", "echo a#b", [(1, "echo a#b")]),
            ("quoted blanks kept", "echo \"a  #  b\"  'c  d'", [(1, "echo \"a  #  b\" 'c  d'")]),
            ("escaped quote", "echo \"q\\\" # still quoted\" x", [(1, "echo \"q\\\" # still quoted\" x")]),
            ("escaped hash", "echo \\# not a comment", [(1, "echo \\# not a comment")]),
            ("continuation", "pip install \\\n    numpy\necho b", [(1, "pip install numpy"), (3, "echo b")]),
            ("continuation glues", "a\\\nb", [(1, "ab")]),
            ("multi-line -c", "python -c \"\nimport x\n  y  # kept\n\"",
             [(1, "python -c \"\nimport x\n  y  # kept\n\"")]),
            ("heredoc", "cat <<'E'\n  x  # c\nE\necho z", [(1, "cat <<'E'\n  x  # c\nE"), (4, "echo z")]),
            ("dash heredoc", "cat <<-E\n\t x\n\tE", [(1, "cat <<-E\n\t x\nE")]),
            ("here-string", "cat <<<'a  b'", [(1, "cat <<<'a  b'")]),
            ("expression in quotes", "echo \"${{ matrix.n }}\" \"${x}\"", [(1, "echo \"${{ matrix.n }}\" \"${x}\"")]),
        )
        for label, script, units in cases:
            with self.subTest(label):
                self.assertEqual(ci.shell_units(script), units)

    def test_shell_units_fail_closed(self):
        for label, script in (("ansi-c quote", "echo $'a\\tb'"), ("subst in quotes", "echo \"$(date)\""),
                              ("backtick in quotes", "echo \"`date`\""), ("nested quotes", "echo \"${x:-\"a\"}\""),
                              ("glued delimiter", "cat <<EOF\"x\"\nEOFx"), ("escaped delimiter", "cat <<\\EOF\nEOF"),
                              ("open quote", "echo \"open"), ("heredoc without end", "cat <<EOF\nx"),
                              ("arithmetic shift", "echo $(( 1 << 2 ))")):
            with self.subTest(label):
                with self.assertRaises(ci.WorkflowParseError, msg=f"accepted: {label}"):
                    ci.shell_units(script)

    def test_exceptions_must_match_and_carry_a_reason(self):
        with _WorkflowCopy() as wf:
            _replace_once(wf / "ci.yml", "      - name: engine doctests + selftests\n",
                          "      - name: upload\n        run: echo upload-only-in-ci\n"
                          "      - name: engine doctests + selftests\n")
            self.assertEqual(ci.parity_report(wf, exceptions={"echo upload-only-in-ci": "CI-only upload"}), _EMPTY)
            report = ci.parity_report(wf, exceptions={"echo upload-only-in-ci": " "})
            self.assertEqual(report["unreasoned_exceptions"], ["echo upload-only-in-ci"])
        report = ci.parity_report(exceptions={"echo upload-only-in-ci": "CI-only upload"})
        self.assertEqual(report["unused_exceptions"], ["echo upload-only-in-ci"])

    def test_a_chain_line_no_workflow_has_is_stale(self):
        chain = ci.CHAIN + (ci.Step("extra", "required", "python scripts/only_local.py"),)
        self.assertEqual(ci.parity_report(chain=chain)["stale"],
                         ["[group required] 'python scripts/only_local.py' (cwd ., env {})"])

    def test_no_workflow_is_an_error_not_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ci.WorkflowParseError):
                ci.parity_report(Path(tmp))


class TestGroupsSelfContained(unittest.TestCase):
    """Codex P2 on #128 (c4c8dd8): "--group gino" ran only the install step, because the GINO
    test was credited to the required group. Invariant: each group runs every command of the
    jobs attributed to it by itself."""

    def test_cli_unchanged_copy_is_clean(self):  # positive control of the CLI tests below
        with _WorkflowCopy() as wf:
            proc = _cli_parity(wf)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn(" 0 finding(s)", proc.stderr)

    def test_the_reported_gap_gino_test_credited_to_required(self):
        self.assertEqual(ci.parity_report(), _EMPTY)
        chain = tuple(s for s in ci.CHAIN if not (s.group == "gino" and "test_gino_" in s.run))
        self.assertEqual(len(chain), len(ci.CHAIN) - 1)  # the mutation removed exactly one step
        report = ci.parity_report(chain=chain)
        self.assertEqual(len(report["missing"]), 1, report)
        self.assertIn("gino-smoke.yml", report["missing"][0])
        self.assertIn("[group gino]", report["missing"][0])
        self.assertIn("only in group(s) required", report["missing"][0])

    def test_evidence_group_carries_its_own_install(self):
        chain = tuple(s for s in ci.CHAIN if s.name != "dcp: install canonical torch")
        self.assertEqual(len(chain), len(ci.CHAIN) - 1)
        report = ci.parity_report(chain=chain)
        self.assertEqual(len(report["missing"]), 1, report)
        self.assertIn("distributed-checkpoint-evidence.yml", report["missing"][0])
        self.assertIn("[group evidence]", report["missing"][0])
        self.assertIn("'pip install \"numpy==2.5.3\"'", report["missing"][0])

    def test_cli_a_required_command_in_an_optional_job_is_a_gap(self):
        extra = "      - name: extra\n        run: python -m compileall src\n"
        for label, name, anchor in (
                ("gino", "gino-smoke.yml",
                 '        run: python -m unittest discover -s src/toolkit -t src/toolkit'
                 ' -p "test_gino_*_hex_v3.py" -v\n'),
                ("evidence", "distributed-checkpoint-evidence.yml",
                 "        run: python scripts/oracles/dcp_bundle_2rank_oracle.py\n")):
            with self.subTest(label), _WorkflowCopy() as wf:
                _replace_once(wf / name, anchor, anchor + extra)
                proc = _cli_parity(wf)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertIn(f"[group {label}]: 'python -m compileall src'", proc.stdout)
                self.assertIn("only in group(s) required", proc.stdout)
                self.assertIn(" 1 finding(s)", proc.stderr)

    def test_cli_a_job_without_group_is_a_finding(self):
        with _WorkflowCopy() as wf:
            text = (wf / "ci.yml").read_text(encoding="utf-8")
            (wf / "ci.yml").write_text(text + "  extra:\n    runs-on: ubuntu-latest\n    steps:\n"
                                       "      - run: python -m compileall src\n", encoding="utf-8")
            proc = _cli_parity(wf)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("unattributed_jobs: ci.yml job extra", proc.stdout)
        self.assertIn(" 1 finding(s)", proc.stderr)

    def test_attributions_must_match_a_job_and_a_group(self):
        report = ci.parity_report(job_groups={**ci.JOB_GROUPS, ("ci.yml", "gone"): "required"})
        self.assertEqual(report["stale_attributions"], ["ci.yml job gone -> required"])
        with self.assertRaises(ValueError):
            ci.parity_report(job_groups={**ci.JOB_GROUPS, ("ci.yml", "gate"): "nightly"})


class TestByteFaithful(unittest.TestCase):
    """Codex P2 on #128 (c4c8dd8): heredoc payload lines were compared as independent,
    whitespace-normalized commands, so an IndentationError in CI matched a clean local chain.
    Invariant: wherever whitespace carries meaning the comparison is byte for byte, or the
    reader fails closed."""

    _HEREDOC_LINE = "          import numpy\n"  # payload line of the heredoc in stateful-loader-evidence.yml

    def test_cli_heredoc_changes_are_findings(self):
        # the finding shows the payload as repr(): a line break reads as the two characters \n
        for label, new, shown in (("indent", "            import numpy\n", "\\n  import numpy\\n"),
                                  ("comment", "          import numpy  # pinned\n", "\\nimport numpy  # pinned\\n"),
                                  ("blank line with spaces", "          import numpy\n            \n",
                                   "\\nimport numpy\\n  \\nimport torch")):
            with self.subTest(label), _WorkflowCopy() as wf:
                _replace_once(wf / "stateful-loader-evidence.yml", self._HEREDOC_LINE, new)
                proc = _cli_parity(wf)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                missing = [line for line in proc.stdout.splitlines() if line.startswith("missing: ")]
                self.assertEqual(len(missing), 1, proc.stdout)
                self.assertIn("stateful-loader-evidence.yml", missing[0])
                self.assertIn(shown, missing[0])
                self.assertIn(" 2 finding(s)", proc.stderr)  # the changed text missing, the old one stale

    def test_cli_whitespace_outside_quotes_still_normalized(self):
        # positive control: the guard did not become a byte diff of the whole file
        with _WorkflowCopy() as wf:
            _replace_once(wf / "stateful-loader-evidence.yml", "          python --version\n",
                          "          python    --version   # same command\n")
            proc = _cli_parity(wf)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_cli_heredoc_without_end_line_fails_closed(self):
        with _WorkflowCopy() as wf:
            _replace_once(wf / "stateful-loader-evidence.yml", "          PY\n", "          PY_END\n")
            proc = _cli_parity(wf)
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn("heredoc 'PY' has no end line", proc.stderr)

    def test_multi_line_quoted_script_is_byte_faithful(self):
        workflow = ("jobs:\n  j:\n    steps:\n      - run: |\n          python -c \"\n          import sys\n"
                    "          if sys:\n              print(1)\n          \"\n")
        same = ci.Step("s", "required", "python -c \"\nimport sys\nif sys:\n    print(1)\n\"\n")
        shifted = ci.Step("s", "required", "python -c \"\nimport sys\nif sys:\n  print(1)\n\"\n")
        with tempfile.TemporaryDirectory() as tmp:
            wf = Path(tmp)
            (wf / "w.yml").write_text(workflow, encoding="utf-8")
            self.assertEqual(ci.parity_report(wf, (same,), job_groups=_ONE_JOB), _EMPTY)
            report = ci.parity_report(wf, (shifted,), job_groups=_ONE_JOB)
        self.assertEqual((len(report["missing"]), len(report["stale"])), (1, 1), report)


class TestReader(unittest.TestCase):
    def blocks(self, text: str):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.yml"
            path.write_text(text, encoding="utf-8")
            return ci.run_blocks(path)

    def test_block_scalars_and_quoting(self):
        text = ("on: push\npermissions: {}\nenv:\n  A: \"1\"\njobs:\n  j:\n    env:\n      B: two  # c\n"
                "    steps:\n      - uses: x/y@abc  # v1\n"
                "      - run: |\n          echo a  # comment\n          pip install \\\n            numpy\n\n"
                "          echo b\n"
                "      - name: folded\n        run: >-\n          python -m x\n          --flag\n"
                "      - run: 'echo ''q'''\n        working-directory: src\n        env:\n          B: three\n"
                "      - run: \"echo d\"  # trailing comment\n")
        blocks = self.blocks(text)
        self.assertEqual([b.script for b in blocks],
                         ["echo a  # comment\npip install \\\n  numpy\n\necho b\n", "python -m x --flag",
                          "echo 'q'", "echo d"])
        self.assertEqual([b.working_directory for b in blocks], [".", ".", "src", "."])
        self.assertEqual(blocks[0].env, (("A", "1"), ("B", "two")))
        self.assertEqual(blocks[2].env, (("A", "1"), ("B", "three")))
        self.assertEqual([b.line for b in blocks], [11, 18, 21, 25])
        self.assertEqual([c for _, c in ci.logical_lines(blocks[0].script)],
                         ["echo a", "pip install    numpy", "", "echo b"])

    def test_chomping(self):
        base = "jobs:\n  j:\n    steps:\n      - run: {}\n          a\n          b\n\n      - uses: x\n"
        self.assertEqual(self.blocks(base.format("|"))[0].script, "a\nb\n")
        self.assertEqual(self.blocks(base.format("|-"))[0].script, "a\nb")
        self.assertEqual(self.blocks(base.format("|+"))[0].script, "a\nb\n\n")
        self.assertEqual(self.blocks(base.format(">"))[0].script, "a b\n")

    def test_whitespace_only_lines_follow_yaml(self):
        # spaces beyond the block indentation are content (expected values: PyYAML 6 safe_load of
        # the same text, measured 2026-12-10); the old reader made every such line empty
        head = "jobs:\n  j:\n    steps:\n      - run: |\n          a\n"
        for label, tail, script in (("inner, wider", "            \n          b\n", "a\n  \nb\n"),
                                    ("inner, equal", "          \n          b\n", "a\n\nb\n"),
                                    ("inner, narrower", "     \n          b\n", "a\n\nb\n"),
                                    ("trailing, wider", "            \n      - uses: x\n", "a\n  \n")):
            with self.subTest(label):
                self.assertEqual(self.blocks(head + tail)[0].script, script)

    def test_unsupported_constructs_fail_closed(self):
        # short labels: the YAML of a case is not a readable subtest id
        head = "jobs:\n  j:\n    steps:\n"
        cases = {
            "step shell": head + "      - run: echo a\n        shell: pwsh\n",
            "step if": head + "      - run: echo a\n        if: always()\n",
            "step continue-on-error": head + "      - run: echo a\n        continue-on-error: true\n",
            "top defaults": "defaults:\n  run:\n    working-directory: src\n" + head + "      - run: echo a\n",
            "job defaults": "jobs:\n  j:\n    defaults:\n      run:\n        shell: bash\n"
                            "    steps:\n      - run: echo a\n",
            "flow mapping": head + "      - {run: echo a}\n",
            "anchor": head + "      - run: &a echo a\n",
            "multi-line plain scalar": head + "      - run: echo a\n          echo b\n",
            "folded with blank line": head + "      - run: >\n          a\n\n          b\n",
            "escape in double quotes": head + "      - run: \"echo \\\"a\\\"\"\n",
            "tab indentation": head + "\t  - run: echo a\n",
            "duplicate key": head + "      - run: echo a\n      - run: echo b\n        run: echo c\n",
            "sequence under mapping": head + "- run: echo a\n",
            "local action": head + "      - uses: ./.github/actions/x\n",
            "GITHUB_ENV": head + "      - run: echo X=1 >> \"$GITHUB_ENV\"\n",
            "GITHUB_STEP_SUMMARY": head + "      - run: echo ok >> ${GITHUB_STEP_SUMMARY}\n",
            "matrix include": "jobs:\n  j:\n    strategy:\n      matrix:\n        include:\n          - a: 1\n"
                              "    steps:\n      - run: echo a\n",
            "undefined matrix variable": head + "      - run: echo ${{ matrix.n }}\n",
            "tab in a blank block line": head + "      - run: |\n          a\n          \t\n          b\n",
            "wider leading blank line": head + "      - run: |\n              \n          a\n",
            "form feed": head + "      - run: echo a\fb\n",
            "line separator U+2028": head + "      - run: echo a b\n",
            "empty jobs": "jobs: {}\n",
            "no jobs": "on: push\n",
        }
        for label, case in cases.items():
            with self.subTest(label):
                with self.assertRaises(ci.WorkflowParseError, msg=f"accepted: {label}"):
                    self.blocks(case)

    def test_every_repo_workflow_is_readable(self):
        names = sorted(p.name for p in _WORKFLOWS.glob("*.y*ml"))
        self.assertGreaterEqual(len(names), 5)  # 5 workflow files on 2026-12-10
        for path in sorted(_WORKFLOWS.glob("*.y*ml")):
            with self.subTest(workflow=path.name):
                ci.run_blocks(path)

    def test_reader_agrees_with_pyyaml(self):
        # differential oracle where PyYAML is installed (not in the CI test job: skipped there,
        # the guard itself does not depend on it)
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed (differential oracle only)")
        compared = 0
        for path in sorted(_WORKFLOWS.glob("*.y*ml")):
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            expected = []
            for job_id, job in doc["jobs"].items():
                for step in job.get("steps", []):
                    if "run" in step:
                        env = {**(doc.get("env") or {}), **(job.get("env") or {}), **(step.get("env") or {})}
                        expected.append((str(job_id), step["run"], str(step.get("working-directory") or "."),
                                         tuple(sorted((k, str(v)) for k, v in env.items()))))
            got = [(b.job, b.script, b.working_directory, b.env) for b in ci.run_blocks(path)]
            with self.subTest(workflow=path.name):
                self.assertEqual(got, expected)
            compared += len(got)
        self.assertGreaterEqual(compared, 25)


class TestVerifyPins(unittest.TestCase):
    installed = {"numpy": "2.5.3", "torch": "2.6.0+cpu", "ruff": "0.17.6", "coverage": "7.18.0"}.get

    def check(self, *args, cwd=_ROOT):
        return ci.verify_pins(list(args), self.installed, cwd)

    def test_pins_match(self):
        report, problems = self.check("numpy==2.5.3", "torch==2.6.0", "--index-url", "https://example.invalid/cpu")
        self.assertEqual(problems, [])
        self.assertEqual(len(report), 2)

    def test_pin_problems(self):
        for args, needle in ((("numpy==2.5.2",), "installed 2.5.3"),
                             (("torchdata==0.11.0",), "not installed"),
                             (("numpy",), "unpinned"),
                             (("numpy>=2",), "not a name==version"),
                             (("--pre", "numpy==2.5.3"), "unknown pip option"),
                             (("-r", "no-such-requirements.txt"), "does not exist"),
                             (("-r",), "-r without a file"),
                             ((), "without a package")):
            with self.subTest(args=args):
                _, problems = self.check(*args)
                self.assertTrue(problems, args)
                self.assertIn(needle, " ".join(problems))

    def test_pip_self_upgrade_is_reported_not_verified(self):
        report, problems = self.check("--upgrade", "pip")
        self.assertEqual(problems, [])
        self.assertEqual(report, ["NOT VERIFIED pip (self-upgrade, not a pin)"])

    def test_requirement_files_are_read_recursively(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("# dev\n-r b.txt\nruff==0.17.6  # pinned\n", encoding="utf-8")
            (root / "b.txt").write_text("coverage==7.17.0 ; python_version >= '3'\n", encoding="utf-8")
            report, problems = self.check("-r", "a.txt", cwd=root)
        self.assertEqual(report, ["PIN OK ruff==0.17.6 (installed 0.17.6)"])
        self.assertEqual(problems, ["coverage==7.17.0 required, installed 7.18.0"])

    def test_repo_requirement_files_are_pins(self):
        for name in ("requirements-dev.txt", "requirements-operator.txt"):
            with self.subTest(name=name):
                _, problems = ci.verify_pins(["-r", name], lambda _n: "0", _ROOT)
                self.assertTrue(problems)  # every entry is a name==version pin, so each mismatches "0"
                self.assertTrue(all("required, installed 0" in p for p in problems), problems)


class TestChainExecution(unittest.TestCase):
    def test_chain_interpreter_keeps_the_link_path(self):
        # Codex P2 on #128: venv/bin/python is a link to the base interpreter; the chain must
        # stay in the venv. A directory link reproduces the class on Linux (symlink) and on
        # Windows (junction, needs no privilege).
        real_dir = os.path.dirname(os.path.abspath(sys.executable))
        exe = os.path.basename(sys.executable)
        with tempfile.TemporaryDirectory() as tmp:
            link_dir = os.path.join(tmp, "venv-bin")
            try:
                os.symlink(real_dir, link_dir, target_is_directory=True)
            except OSError:
                if sys.platform != "win32":
                    raise
                import _winapi
                _winapi.CreateJunction(real_dir, link_dir)
            through_link = os.path.join(link_dir, exe)
            self.assertNotEqual(os.path.realpath(through_link), os.path.abspath(through_link))
            py, py_dir = ci.chain_interpreter(through_link)
            self.assertEqual(py, os.path.abspath(through_link).replace("\\", "/"))
            self.assertEqual(os.path.normcase(py_dir), os.path.normcase(link_dir))

    def test_matrix_expansion(self):
        step = ci.Step("s", "evidence", "x --n ${{ matrix.num-workers }} -o out-${{matrix.num-workers}}.json",
                       matrix=(("num-workers", ("0", "2")),))
        self.assertEqual(ci.expand(step), [("s [num-workers=0]", "x --n 0 -o out-0.json"),
                                           ("s [num-workers=2]", "x --n 2 -o out-2.json")])
        with self.assertRaises(ValueError):
            ci.expand(ci.Step("s", "evidence", "x ${{ github.sha }}"))

    def test_install_lines_are_verified_not_run(self):
        # the shim turns "pip install" into a pin check in this interpreter; nothing is installed
        numpy_version = importlib.metadata.version("numpy")
        env = {**os.environ, "CI_LOCAL_PY": sys.executable.replace("\\", "/"),
               "CI_LOCAL_SELF": str(_ROOT / "scripts" / "ci_local.py").replace("\\", "/")}

        def run(script: str) -> subprocess.CompletedProcess:
            return subprocess.run([ci._bash(), "--noprofile", "--norc", "-e", "-c", ci._PREAMBLE_VERIFY + script],
                                  cwd=_ROOT, env=env, capture_output=True, text=True, timeout=300, check=False)

        ok = run(f'pip install "numpy=={numpy_version}"\npython -m pip install --upgrade pip\n')
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn(f"PIN OK numpy=={numpy_version}", ok.stdout)
        bad = run('python -m pip install "numpy==0.0.0"\necho not-reached\n')
        self.assertEqual(bad.returncode, 1, bad.stdout + bad.stderr)
        self.assertIn("PIN PROBLEM numpy==0.0.0", bad.stderr)
        self.assertNotIn("not-reached", bad.stdout)  # bash -e stops at the failed pin

    def test_cli_parity_exit_code(self):
        proc = subprocess.run([sys.executable, str(_ROOT / "scripts" / "ci_local.py"), "--check-parity"],
                              capture_output=True, text=True, timeout=300, check=False)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("0 finding(s)", proc.stderr)


if __name__ == "__main__":
    unittest.main()
