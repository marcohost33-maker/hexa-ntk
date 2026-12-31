---
format: agents.md
version: "1.0"
project: HexaNTK
---

# AGENTS.md — HexaNTK

KI-Coding-Agent-Anweisungen. Reihenfolge: §1 Working agreements > §2 Conventions > §3 Don't > §4 When stuck.

## Project
- **Was:** Trainings-/Experiment-Infrastruktur fuer Neural-Operator-Laeufe auf hexagonalen Gittern: Checkpoint/EMA/DDP-Integration, Dataset-Split, Failure-Signatures, Benchmark. **Kein Operator ist hier selbst implementiert.** GINOT/GAOT: nur Config-Vertrag + Shape-Validierung (src/hexantk_v3.py:1142-1145). GINO: das externe `neuraloperator==2.0.0` ist angebunden (Adapter `src/toolkit/gino_adapter_hex_v3.py`, Training `src/toolkit/gino_training_hex_v3.py`, Phase-1-Programm `scripts/run_phase1.py`), bisher nur mit Zufallsgewichten gelaufen (synthetische Tensoren, dazu Latenzmessung auf Piloteingaben); der registrierte Lauf ist gesperrt, solange die Vorregistrierung ein DRAFT ist. Kein trainiertes Modell, keine Paper-Ergebnisse nachgemessen. (Praezisiert 2026-12-31: der Satz galt vorher auch fuer GINO.)
- **Stack:** Python >= 3.12 (py3.10/3.11 gedroppt, Commit 7e06ad9; CI faehrt 3.12 mit torch==2.6.0 CPU-Wheel).
- **Provenance:** `SOURCES.md` ist der Provenance-/Integritaets-Index — Quelle + mtime + ein
  16-hex **SHA-256-Prefix** (64 bit, LF-normalisiert) der **aktuellen Repo-Bytes** jeder
  Datei unter `src/toolkit/`, `spec/`, `scripts/` und `scripts/oracles/` (scripts seit
  2026-10-05, E5) — jede Endung, gezaehlt per `git ls-files`
  (getrackt + ungetrackt-nicht-ignoriert); einzige Ausnahmen `src/toolkit/__init__.py` und
  `__pycache__/`. `scripts/verify_sources.py` (CI-Job `gate`) prueft ihn fail-closed: Drift,
  Luecke, Unterordner, Symlink oder nicht ausdrueckbarer Dateiname -> exit != 0. Append-only: eine
  In-Repo-Aenderung haengt eine neue Zeile an (massgeblich ist die letzte Zeile je
  Dateiname), Zeilen auf `main` werden nie geaendert und bleiben als Lineage stehen.
  Zeilen mit Ziel `src` (Engine) und `results` bleiben Import-Locatoren des Originals und
  werden nicht gate-geprueft. (Praezisiert 2026-09-23, PR #32: der Text beschrieb vorher
  einen reinen Original-Locator [u6 Option A / k-theory #13], das Gate (Skript seit
  PR #5, LF-Normalisierung PR #6, CI-blocking seit 2026-07-03 laut `docs/ROADMAP.md`) prueft
  die aktuellen Bytes — der Text folgt jetzt der gelebten Praxis.)
  Eine weitere v3-Engine-Kopie lebt in `coworker-dde/src` als Byte-Mirror. **Dieses Repo ist
  kanonisch** (Issue #74): Aenderungen entstehen hier und werden nach coworker-dde gespiegelt,
  nie umgekehrt. Stand 2026-10-20 ist die Gleichheit wieder per git-Blob belegt: beide `main`
  tragen `src/hexantk_v3.py` als Blob 7b2c475 (hexa-ntk c074ac8, coworker-dde 16344ae nach
  coworker-dde #53). Zwischen 2026-09-28 (#47) und dem 2026-10-20 waren die Kopien
  auseinandergelaufen (coworker-dde 3a64658 == hexa-ntk vor #47). Gleichheit gilt nur fuer den
  gemessenen Commit-Stand; nach jeder Aenderung hier erneut messen und spiegeln.
  Mit #131 (Issue #129, NaN-Gates der Engine, 2026-12-17) wurde der Blob c22affb; Stand 2026-12-18
  ist die Gleichheit wieder per git-Blob belegt: beide `main` tragen c22affb (hexa-ntk 81d980d,
  coworker-dde 1d2e5a0 nach coworker-dde #58); zwischen den beiden Merges trug coworker-dde noch 7b2c475.
  Mit #143 (Engine-Runde 2026-12-25: `_raw`-Checkpoints, `load_raw`, `OperatorContext`) aendert sich der Blob
  erneut; ab dessen Merge sind die Kopien ungleich, bis die Datei nach coworker-dde gespiegelt ist.
  **Engine-Spiegel (vom Test geprueft):** hexa-ntk Blob `5d1ebda43d2e1fe75d051313c08280e0b03a5826`, coworker-dde Blob `5d1ebda43d2e1fe75d051313c08280e0b03a5826` (gemessen 2026-12-28: hexa-ntk main 28e9f85, coworker-dde main ef3a0a4 nach coworker-dde #66; gleich).
  Bei jeder Engine-Aenderung diese Zeile nachziehen (`git hash-object src/hexantk_v3.py`) und in `docs/ROADMAP.md` die Aufgabe
  „Engine nach coworker-dde spiegeln“ offen lassen, bis beide Blobs gleich sind.

## Working agreements
1. **Reality-Anchor.** "Tests N/N PASS (verified <date>)" statt "sollte gehen". Gate-Logs in `results/` sind die Evidenz.
2. **Lineage ehrlich.** Vorgaenger nach `archive/`, RETRACTED-Material klar markieren, nie still ersetzen.
3. **SHA-First.** Neue Quelldateien nur mit SOURCES.md-Eintrag (Quelle + SHA-256 + mtime).

## Conventions
- Specs in `spec/` sind Vertrags-Quelle; Code folgt der Spec.
- Negativ-Results (NEG*/NR*) sind Buerger erster Klasse — nie loeschen.

## Branch & PR conventions (agents)
- **One agent = one branch prefix:** `claude/<task>` (Claude Code), `codex/<task>` (OpenAI Codex), `bot/<task>` (CI/automation). Human-led: `feat|fix|docs/<task>`.
- **Agent output opens as a Draft PR**; ready erst nach verifizierter Definition-of-Done.
- **Label agent PRs:** `agent:claude` / `agent:codex` / `agent:bot`.
- **Auto-merge over manual merge** (`gh pr merge --auto --squash`); zweiter paralleler PR rebased.
- **No concurrent agent pushes** auf dieses Repo — sequenziell ordnen.

## Don't
- Don't merge mit rotem `compile`-Gate.
- Don't commit or leak secrets, tokens, `.env` files or credentials — auch nicht in Logs, Commit-Messages oder Test-Fixtures.
- Don't claim physics results without a gate-log in `results/`.
- Don't delete or rewrite `SOURCES.md`-Eintraege (append-only Lineage).

## When stuck
- `README.md` (Struktur/Status) -> `SOURCES.md` (Herkunft) -> Engine-Header (Selftest-Anleitung).
- Eskalation nach 3 Fehlversuchen am selben Schritt: Draft-PR/Issue statt Loop.
