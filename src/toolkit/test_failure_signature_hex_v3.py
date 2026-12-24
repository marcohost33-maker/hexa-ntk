"""Tests for failure_signature_hex_v3.py (2026-12-24): until then only the runner's tests touched it.

6 of its 14 operator mutants survived every test (scripts/operator_mutants.py).
"""
import dataclasses
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from failure_signature_hex_v3 import FailureSignature


def _signature(**changes) -> FailureSignature:
    return FailureSignature(**{"kind": "Loss_Spike", "step": 7, "locus": "somewhere", "observable": "loss=4.0",
                               **changes})


class TestFailureSignature(unittest.TestCase):
    def test_the_record_is_immutable(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            _signature().step = 8

    def test_the_time_is_utc_and_now(self) -> None:
        stamp = datetime.fromisoformat(_signature().timestamp)
        self.assertEqual(stamp.utcoffset(), timedelta(0))
        self.assertLess(abs(datetime.now(timezone.utc) - stamp), timedelta(minutes=1))

    def test_register_writes_readable_json_and_from_json_reads_it_back(self) -> None:
        signature = _signature(observable="Verlust \u2192 \u221e", replay_capsule="c.pt",
                               extra={"path": Path("a"), "n": 1})
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir) / "new" / "failures"
            path = signature.register(str(folder))
            self.assertEqual(path, str(folder / "failure_step7_Loss_Spike.json"))
            text = Path(path).read_text(encoding="utf-8")
            loaded = FailureSignature.from_json(path)
        # what a person sees in an editor: two spaces, umlauts and signs as they are
        self.assertEqual(text.splitlines()[:2], ["{", '  "kind": "Loss_Spike",'])
        self.assertIn("Verlust \u2192 \u221e", text)
        self.assertEqual(json.loads(text), {**signature.to_dict(), "extra": {"path": "a", "n": 1}})
        self.assertEqual(loaded, dataclasses.replace(signature, extra={"path": "a", "n": 1}))

    def test_an_existing_folder_is_used_and_unknown_keys_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _signature().register(tmpdir)
            path = Path(_signature(step=8).register(tmpdir))
            data = {**json.loads(path.read_text(encoding="utf-8")), "written_by_a_later_version": 1}
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(FailureSignature.from_json(path).step, 8)
            self.assertEqual(len(list(Path(tmpdir).iterdir())), 2)

    def test_the_kind_becomes_a_file_name(self) -> None:
        for kind, name in (("a/b c", "a_b_c"), ("x" * 40, "x" * 40), ("y" * 39 + "zz", "y" * 39 + "z")):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmpdir:
                path = _signature(kind=kind).register(tmpdir)
                self.assertEqual(Path(path).name, f"failure_step7_{name}.json")
                self.assertEqual(FailureSignature.from_json(path).kind, kind)

    def test_a_failed_write_is_logged_and_raised(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "failure_step7_Loss_Spike.json").mkdir()  # open() of a folder fails, for root too
            with self.assertLogs("failure_signature_hex_v3", "ERROR") as logs, self.assertRaises(OSError):
                _signature().register(tmpdir)
        self.assertIn("Failed to write FailureSignature", logs.output[0])


if __name__ == "__main__":
    unittest.main()
