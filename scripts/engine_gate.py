#!/usr/bin/env python3
"""engine_gate.py — exit-korrektes Gate fuer die v3-Engine.

Importiert die Engine als Modul und wertet Doctests und Selftests aus, ohne die
Engine-Datei zu editieren (Spiegel-Regel, AGENTS.md §Project). Seit #77 beendet
sich auch ``python src/hexantk_v3.py`` bei einem Fehler mit != 0; dieses Gate
prueft zusaetzlich, dass ueberhaupt etwas geprueft wurde: ``python -O`` entfernt
jedes ``assert`` der Selftests und ``-OO`` auch die Doctests, beide Laeufe
meldeten bis 2026-12-25 PASS (0/0 Doctests).

Lauf: python scripts/engine_gate.py   (aus dem Repo-Root)
"""
from __future__ import annotations

import doctest
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> int:
    if sys.flags.optimize:
        print("[ENGINE-GATE] python -O/PYTHONOPTIMIZE strips the asserts the selftests consist of | overall=FAIL")
        return 1
    sys.path.insert(0, str(ROOT / "src"))
    import hexantk_v3 as engine  # der Pfad muss vor dem Import gesetzt sein

    doctest_result = doctest.testmod(engine, verbose=False)
    selftests_ok = engine.run_all_tests()
    attempted = doctest_result.attempted
    passed = attempted - doctest_result.failed
    overall_ok = selftests_ok and attempted > 0 and passed == attempted
    print(
        f"\n[ENGINE-GATE] doctests {passed}/{attempted} | "
        f"selftests_ok={selftests_ok} | overall={'PASS' if overall_ok else 'FAIL'}"
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
