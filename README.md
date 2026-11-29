# HexaNTK

> **Status:** Forschungs-Repo (Coworker Research / Coworkerz). **Reifegrad: gehaertete
> Trainings-Infrastruktur mit gruenen Gates — kein publiziertes wissenschaftliches
> Ergebnis, kein Produkt, kein trainiertes Modell.**
> **Lizenz:** Apache-2.0 | **Provenance:** `SOURCES.md` (SHA-256 je Datei, fail-closed Gate)

## Was das hier ist

Trainings- und Experiment-**Infrastruktur** in PyTorch fuer Neural-Operator-Laeufe auf
hexagonalen Gittern: atomare Checkpoints, Resume/Warmstart, EMA, DDP-Integration des Runners (2- und 3-Rank-gloo getestet),
Dataset-Split, Failure-Signatures, Benchmark-Harness — plus **Konfigurations- und
Shape-Validierung** fuer die Operator-Familien GINO / GINOT / GAOT.

Die Operator-Familien selbst sind **fremde, publizierte Verfahren** (Referenzen unten).
Dieses Repo implementiert sie **nicht**; es haelt den Vertrag (`OperatorType`,
`GAOTConfig`, `OperatorContext`) und validiert Shapes, damit die Infrastruktur fuer sie
vorbereitet ist. Der Engine-Header sagt das woertlich:

> "This config is a FUTURE-EXTENSION HOOK. The actual PyTorch implementation is kept in a
> separate training-adapter session; here we declare the contract and validate shapes so
> the rest of our infrastructure (dataset split, checkpoint semantics, OperatorAdapter) is
> GAOT-ready." — `src/hexantk_v3.py:857-860`

Hex-spezifisch im engeren Sinn sind drei getrennte numerische Aussagen implementiert:
`hex_laplacian_stencil_weight` (7-Punkt-FV-Gewicht `2/(3h^2)`),
`hex_cfl_max_dt` (scharfe spektrale/L2-Forward-Euler-Grenze
`dt <= h^2/(3 D)`) und `hex_positivity_max_dt` (scharfe
Positivitaets-/DMP-/Monotonie-Grenze dieses regulaeren linearen Schemas
`dt <= h^2/(4 D)`). Der historische `hex_cfl_max_dt`-Default
`safety=0.85` bleibt aus Kompatibilitaetsgruenden erhalten, ist aber fuer
nichtnegative Zustaende nicht als Positivitaetsgarantie zu verwenden.

## Was das ausdruecklich NICHT ist

- **Keine interne GINO-/GINOT-/GAOT-Modellimplementierung, kein Training-Loop.**
  Phase 1 bietet einen optionalen Adapter zum externen GINO 2.0.0 samt echtem
  Forward-Smoke auf synthetischen Daten (`gino_adapter_hex_v3.py`). Seit 2026-11-19 laeuft
  dieses GINO durch den Runner (`gino_training_hex_v3.py`, `spec/GINO_TRAINING_PHASE1_v1.md`),
  getestet nur auf synthetischen Tensoren. Kein
  trainiertes Modell und kein T1-Training/Tuning vor Praeregistrierung.
- **Keine Reproduktion der Paper-Ergebnisse.** Aussagen wie "schlaegt X auf 28 Benchmarks"
  stehen im Engine-Header als **Zitat der jeweiligen Autoren** (`[GAOT25]`), nicht als
  Ergebnis dieses Repos. Hier wurde **nichts davon nachgemessen**.
- **Keine trainierten Gewichte, keine Datensaetze, kein Benchmark-Resultat.**
- **Kein betriebener Dienst, keine Bibliothek mit stabiler API.** Kein PyPI-Paket, kein
  SemVer-Versprechen; Import-Pfade koennen sich aendern.
- **Kein Nachweis physikalischer Korrektheit** einer PDE-Loesung (keine Validierung). Die Gates
  pruefen Software-Integritaet (Determinismus, Round-Trips, Shapes). Einzige Verifikation einer
  Diskretisierung sind die Phase-0-Referenzfaelle (unten): Code- und Loesungsverifikation gegen
  exakte bzw. hergestellte Loesungen, eng begrenzte Contexts of Use, keine Physik-Aussage.

## Reifegrad / Evidenz (Lauf 2026-10-15: #61-Stapel #62..#66, #70, #72 + Spektral-Audit #71 + Haertungen; lokal Windows, Exit-Codes gesehen)

> **Phase 0b I1: V1 BLOCKED (historisch), V2 erfuellt (E1012-07 = A, 2026-10-12).**
> - **V1** (`rtol = 1e-13` auf dem **wahren** Residuum `||b - A x||`, `spec/HEX_FV_SOLVER_v1.md`
>   Abschnitt 5) bleibt rot und als Negativ-Befund stehen: N=192 stagniert bei 2.344e-13 > 1e-13
>   (die eps-Untergrenze `eps * || |A| |x| || / ||b||` liegt dort bei 1.11e-12). Ein Test nagelt
>   dieses Rot fest (`TestMmsI1V1Historical`).
> - **V2** (`spec/HEX_FV_SOLVER_v2.md`): Annahme bei `||b - A x|| <= tol_eff ||b||`,
>   `tol_eff = max(rtol, 8 u (|| |A| |x| || + ||b||) / ||b||)`, `u = 2^-53`, aber erst, wo V1
>   aufgibt. Ergebnis @d4acb27 (`results/2026-10-12_phase0_reference_i1-v2.json`, exit 0):
>   N=24/48/96 `converged` (7.19e-14 / 5.19e-14 / 9.29e-14 <= 1e-13); **N=192
>   `at_rounding_floor`**: 2.344e-13 > 1e-13, <= tol_eff 4.437e-12, Rueckwaertsfehler 4.69e-17.
>   Auf N=192 ist 1e-13 **nicht** erreicht. Loeser-Decke von `hex-mms-tri` wieder
>   `verified_numerical_reference`, jetzt unter I1 V2.

| Gate | Kommando | Ergebnis |
|---|---|---|
| Lint | `ruff check src scripts` | 0 Befunde, exit 0; die Engine `src/hexantk_v3.py` ist seit 2026-10-27 im Gate |
| Engine | `python scripts/engine_gate.py` | 49/49 Doctests + 26/26 Selftests, exit 0 |
| Engine-Abdeckung | `coverage run --include=src/hexantk_v3.py` (eigene rcfile, nicht `[tool.coverage]`) | kein Gate, nur Messung: Branch-Coverage der Engine 86 % aus dem Engine-Gate allein, 87 % mit den Toolkit-Tests, die sie per Pfad laden (2026-10-27 @733961a, Windows; `results/2026-10-27_gesamtbericht_local-gate.log`). Die 95 % der Coverage-Zeile gelten nur fuer `src/toolkit/` |
| Provenance | `python scripts/verify_sources.py` | 53 Toolkit- + 19 Spec-Eintraege + 16 Script-Eintraege, exit 0 |
| Toolkit-Tests | `python -m unittest discover -s src/toolkit -t src/toolkit -p "test_*.py"` | 1237 Tests, Codex P2 auf #112 2026-11-29 (`Phase1TrainingRecipe` speichert die geprueften Ganzzahl-Einstellungen als Python-int: eine NumPy-Ganzzahl gab den Digest des Python-int, der Build verweigerte sie -- `RunnerConfig`, `DataLoader`, `torch.manual_seed`; 1 Test, rot ohne den Fix; Linux-Container, Python 3.12.3, torch 2.6.0, neuraloperator 2.0.0); davor 1236 Tests, Owner-Entscheid 2026-11-27 (GINO nie datenparallel, `spec/GINO_TRAINING_PHASE1_v1.md` 8a v1.4 und `spec/DDP_RUNNER_v1.md` v1.7: der Runner verweigert ein GINO-Modell mit `distributed=True` oder in DDP mit `DataParallelRefusedError`, Code `HEXANTK-DDP-REFUSED`, statt der rohen gloo-Ausnahme; 6 Tests mehr, Negativkontrollen Nicht-GINO und Einzelprozess; Windows, Python 3.12.10, torch 2.6.0+cpu, neuraloperator 2.0.0); davor 1230 Tests, main 2ebe471 (#113: statische Mutanten-Gueltigkeit inkl. freier Namen) nachgezogen (2026-11-27; Konflikte nur README/SOURCES); davor 1226 Tests, Selbstpruefung 2026-11-23 (G4-Budgetformel gegen die echten Spektralgewichte des Backends, n_modes 3-6: exakt fuer gerade, obere Schranke fuer ungerade Modenzahl; `spec/GINO_ADAPTER_PHASE1_v2.md` Amendment 2026-11-23); davor 1225 Tests, GINO unter DDP auf gloo (2026-11-23, `spec/GINO_TRAINING_PHASE1_v1.md` Abschnitt 8a: `DDP(GinoRunnerModule)` scheitert auf torch 2.6.0/gloo schon bei der Konstruktion, weil gloo die `complex64`-Spektralgewichte nicht broadcastet; 1 Praemissen-Test mit Negativkontrolle, Orakel `scripts/oracles/gino_ddp_gloo_oracle.py`); davor 1224 Tests, Zusammenfuehrung von #111 mit main 75fdc57 (2026-11-23, Linux-Container, Python 3.12.3, torch 2.6.0, neuraloperator 2.0.0; Konflikte nur in README, SOURCES, ROADMAP und im Mutantenkatalog, beide Seiten behalten) -- GINO durch den Runner (`spec/GINO_TRAINING_PHASE1_v1.md`, Modul `gino_training_hex_v3.py`: gemessen an main 18ab389 gab es keinen Aufrufpfad vom Runner zum externen GINO, mit EMA brach der Lauf am ersten Checkpoint ab, ohne EMA liessen sich `best.pt`/`last.pt` nicht mit `weights_only=True` lesen, ein Resume scheiterte an `_metadata`; jetzt Zustand nur aus Tensoren und an die Config gebunden, relativer L2-Loss, Datensatz-Bruecke, Trainingsrezept mit Digest, Auswahlstatistik `mean_rel_l2`; unterbrochen == ununterbrochen bitgleich an der Epochengrenze und mitten in der Epoche, mit und ohne EMA; nur synthetische Tensoren, kein T1-Fit; 34 Tests mehr, davon 7 mit dem echten Backend; Linux-Container, Python 3.12.3, torch 2.6.0, neuraloperator 2.0.0), Gate-Log `results/2026-11-19_gino-training_local-gate.log`; davor 1190 Tests, DDP_RUNNER v1.6 (2026-11-16, Linux-Container, Python 3.12.3, torch 2.6.0: WP3 -- Traeger `functools.partial`/`partialmethod`/`lru_cache`-Wrapper werden mit ihren Teilen gehalten, unbekannte Traeger-Arten verweigern jede Zulassung; 11 Tests, alle rot an 347abaf; dazu der Resume-Abgleich an den Resume-Zeitpunkt gebunden, Befund der vollen Mutationsprobe M193); davor 1179 Tests, 007acc2 R14 P1 Collective-Order (2 Tests, 2 und 3 gloo-Ranks: der CI-Schritt unter `TORCH_DISTRIBUTED_DEBUG=DETAIL` muss die Reihenfolgepruefung wirklich aktiv haben -- Backend `_ProcessGroupWrapper`, abweichendes All-Reduce auf jedem Rank sofort verweigert, Gruppe danach nutzbar; ohne DETAIL uebersprungen; Gate-Log `results/2026-11-16_r14-ddp-detail-isolation.log`); davor 1177 Tests, DDP_RUNNER v1.5 (WP1 Zustandsabgleich an jedem Epochenende und vor jedem Mid-Epoch-Save, WP2 Wrapper-Regel bindet `__builtins__`; 3 Tests) und Codex-P2 auf aac364f (nicht-str-Feldtitel verweigert -- `repr()` eines frozenset folgt PYTHONHASHSEED; Puffer-Aliase per `named_buffers(remove_duplicate=False)` ausgenommen; 2 Tests, beide rot an aac364f; Linux-Container, Python 3.12.3, torch 2.6.0); davor 1172 Tests, R12 Phase 2 Selbstpruefung (Skip-Entscheid im selben Vor-Schritt-All-Reduce abgestimmt -- an 3b11876 schritt Rank 0 bei einem Split noch; ein Ausfall dieses Kollektivs wird sofort geworfen statt gehalten -- an 3b11876 gehalten; GradScaler-Pruefung beim Skip und 3-Rank-Verweigerung des mittleren Ranks festgenagelt; Mehr-Rank-Jobs zusaetzlich unter `TORCH_DISTRIBUTED_DEBUG=DETAIL` in der CI; 3 Tests mehr); davor 1169 Tests, R12 Phase 2 (DDP_RUNNER v1.4, 007acc2 R11: NumPy-Dtypes per vollem Schema digestiert -- an 4e6bcf0 kollidierten `[(x,i4),(y,i4)]` und `[(u,i4),(v,i4)]`, beide `|V8` --, Dtype-Metadaten verweigert, Schema-ID; Verhaltenspruefung VOR dem Schritt kollektiv abgestimmt, kein Rank schreitet -- an 4e6bcf0 schritt Rank 0, waehrend Rank 1 verweigerte; Pruefung vor `scheduler.step()`; 5 Tests mehr, alle neuen/geaenderten rot gegen 4e6bcf0; Linux-Container, Python 3.12.3, torch 2.6.0; Gate-Log `results/2026-11-12_r12-phase2_local-gate.log`); davor 1164 Tests, R12 (007acc2 R10.1/R11, Issue #106: Verhaltensgraph statt Methodenliste -- ganze MRO, Code/Globals/Defaults/Closure/geladene Modul-Globals ohne Tiefengrenze; torchs Wrapper nur per Code+Globals+Zelle, torch.compile zugelassen; Step-Hooks verweigert; Pruefung auch direkt vor jedem verteilten Optimizer-Schritt; 16 Tests mehr; Windows, Python 3.12.10, torch 2.6.0+cpu); davor 1148 Tests, Linux-Nachpruefung von 51c03c0 (2026-11-11: Schnelltest, dass jede Mutationsstelle genau einmal vorkommt -- an 51c03c0 war M226 STALE und die volle Probe brach mit exit 2 ab, ohne dass ein CI-Check rot wurde); davor 1147 Tests, Gate-Log `results/2026-11-11_r8-1-method-snapshot_local-gate.log`, R8.1 (Quella F2-A: eine prozessweit ersetzte Methode der festgehaltenen Klasse -- `SGD.step = ...` -- und load_state_dict-Hooks werden verweigert; Methoden beim Import festgehalten, torchs eigener step-Wrapper nur mit festgehaltener Funktion im Closure), R8 (Cross-Family GPT-6 R8-01/A7-R2: Optimizer, Scheduler und GradScaler werden zwischen Ranks nur verglichen, wenn ihre Klasse per Objektidentitaet eine festgehaltene eingebaute ist -- Namens-Faelschung, Unterklasse, Metaklassen-`__eq__`, `__class__`-Property, instanzweise ueberschriebenes `state_dict`/`get_lr`/`step`, `state_dict`-Hooks, LambdaLR/MultiplicativeLR/CyclicLR verweigert; Digest-Werte nur per exaktem Typ, Typnamen-Rueckfall entfernt; extra_state im Gewichts-Digest; 11 Tests mehr, davon 2 im echten 2-Rank-gloo-Job; Windows, Python 3.12.10, torch 2.6.0+cpu); davor 1134 Tests, Gate-Log `results/2026-11-10_ddp-resume-state_local-gate.log`, NR-Transfer (interne Negativ-Resultate auf hexa-ntk angewandt: Mutationsprobe bindet Mutanten an ihren Killer-Test `expect`/`killed_by` mit Urteil `KILLED_ELSEWHERE`; fail-open-Sweep: `predict_gino` lehnt ein Modell ohne Config-Bindung ab ausser mit `allow_unbound=True`, `validate_bundle` verlangt die Quellbindung ausdruecklich; 5 neue Tests, lokal mit neuraloperator 2.0.0); davor 1129 Tests, dritte Runde (Digest-Fehler auf nur einem Rank wird abgestimmt statt die anderen bis zum Timeout warten zu lassen -- rot: Rank 0 hing 30,1 s; Sparse-Tensoren im Digest per Wert statt Absturz; Abweichung und Digest-Fehler auf dem mittleren von 3 Ranks; 3 neue Tests); davor 1126 Tests, Review-Runde (Selbstpruefung von 5c9d753: derselbe Zustandsabgleich jetzt auch bei der Konstruktion -- Rank 1 mit anderer Lernrate oder anderem Scheduler lief vorher bis zum Ende; Digest verlor Werte von NumPy-Skalaren/-Arrays, bytes, Mengen und komplexen Zahlen; Mengen sortiert, weil die String-Hash-Reihenfolge je Prozess anders ist; kein Falsch-Positiv ueber 6 Optimizer x 11 Scheduler; 4 neue Tests, dazu ein Fall fuer strukturierte NumPy-Skalare mit Objekt-Feld, deren Bytes Speicheradressen sind); davor 1122 Tests (DDP v1.3, `spec/DDP_RUNNER_v1.md` Abschnitt 6: nach einem verteilten Resume muessen neben den Gewichten auch Optimizer-, Scheduler-, GradScaler- und EMA-Zustand Rank 0 gleichen, komponentenweise benannt, ohne zusaetzlichen Kollektiv-Aufruf; rot gegen 22e6308: Rank 1 mit gleichen Gewichten, aber anderem Momentum, halbierter Loss-Skala oder anderem EMA-Mittel lief bis zum Ende, die Gewichte der Ranks liefen auseinander; erste AMP-unter-DDP-Evidenz mit CPU-`GradScaler` im 2-Rank-gloo-Job; 8 neue Tests; Linux-Container, Python 3.12.3, torch 2.6.0); davor 1114 Tests, dritte Runde HX102-03 (Owner-Entscheid E1109-06a: `RunnerConfig.max_consecutive_skips`, Abbruch nach N uebersprungenen Schritten in Folge mit `ConsecutiveSkipsError`, Zaehler in beiden Resume-Checkpoints, unter DDP abgestimmt; 9 neue Tests; lokal Windows, Python 3.14.4, torch 2.12.1+cpu: `test_runner_hex_v3` + `test_mid_epoch_resume_hex_v3` 102 OK, `test_ddp_hex_v3` 76 OK); davor 1105 Tests, Gate-Log `results/2026-11-09_non-finite-gradient_local-gate.log` (zweite Runde, Selbstpruefung von 1f06120: GradScaler-Skip ueberspringt jetzt auch das EMA-Update und zaehlt als Skip, exakte ueberlauffreie Parameterpruefung per Max-Abs-Norm mit Opt-out `check_finite_params`, Resume ueber einen Gradienten-Skip bitgleich, deaktivierter GradScaler nimmt den Pfad ohne Scaler; 7 neue Tests; erste Runde: nicht-endlicher Gradient bei endlichem Loss, `spec/DDP_RUNNER_v1.md` 3.7 v1.2: Update + EMA uebersprungen statt NaN-Gewichte und NaN-Checkpoints, nicht-endlicher Parameter nach dem Schritt stoppt vor jedem Checkpoint, Skip-Entscheid ueber 2 und 3 gloo-Ranks abgeglichen; 6 neue Tests, alle rot gegen cd5f6dc; Linux-Container, Python 3.12.3, torch 2.6.0; davor 1088 Tests, Gate-Log `results/2026-11-02_ddp-post-step_local-gate.log`: Codex P2 auf #97: die Rank-Identifikation laeuft selbst unter `keeping`, 1 neuer Test, rot gegen d2e7e9e; davor 1087 Tests, Nachpruefung PR #97: `unscale_` gehalten, gescheiterte Ranks benannt und geloggt, eigene Ausnahme ueberlebt eine gescheiterte Abstimmung; 4 neue Tests, alle neuen/verschaerften Pruefungen rot gegen 8448003; davor 1083 Tests mit DDP v1.1, `spec/DDP_RUNNER_v1.md` Abschnitt 3.6: Fehler nach `backward` auf einem Rank wird gehalten und auf allen Ranks geworfen, 3-Rank-gloo-Job; 8 neue Tests, die 7 betroffenen rot gegen f414a98 mit gloo-Timeout statt `PeerRankError`; Linux-Container, Python 3.12, torch 2.6.0); Vorlaeufer 1075 Tests, davon 1071 im Gate-Log plus 4 aus Codex-P2 auf #96 (EIO beim gepinnten Lesen von `best.pt` ist die kontrollierte Ablehnung `best_checkpoint_unreadable`; tief verschachteltes Manifest ist `generation_manifest_invalid`; ein nach dem lstat eingetauschtes FIFO blockiert nicht, der FIFO-Test laeuft nur auf POSIX); Ergebnis und Exit-Code im Gate-Log `results/2026-11-02_nr03-best-generation_local-gate.log` (NR-03 / NR-R8-03: `best.pt` beim Resume nur aus einmal gelesenen, gegen `checkpoint_generation.json` gepinnten Bytes; 14 neue Tests in `TestBestGenerationPin`, Windows, Python 3.12, torch 2.6.0+cpu, Symlink-Test dort skipped); Vorlaeufer `results/2026-10-30_mid-epoch-resume_local-gate.log` (1057 Tests; Mid-Epoch-Resume, `spec/MID_EPOCH_RESUME_v1.md`: 17 neue Tests, unterbrochen == ununterbrochen bitgleich mit Workern, Dropout, Python/NumPy-Stroemen, NaN-Skip vor dem Save, Sampler-eigenem Generator und 2 DDP-Ranks auch mit `broadcast_buffers=False`; die 4 Befunde des Reviews vor dem Merge (rank-eigene Buffer, Loader-Form, Anomalie-Historie je Rank, Waechter-Tests), der Codex-Befund Sampler-Generator und die falsche `persistent_workers`-Annahme je rot reproduziert); Vorlaeufer `results/2026-10-30_issue82_local-gate.log` (1040 Tests; Issue #82: endliche Daten liefern nie `inf`, Manifest-Slot `worktree_dirty`, Break-even an die Gleich-Genauigkeits-Regel gebunden, Pigeonhole-Zitat; 10 neue Tests, 8 davon rot gegen a19c992, dazu zwei Codex-Befunde auf #93 rot reproduziert und behoben); Vorlaeufer `results/2026-10-30_ddp-runner_local-gate.log` (1030 Tests; DDP-Integration des Runners, `spec/DDP_RUNNER_v1.md`: 55 neue Tests, davon 22 aus einem echten 2-Rank-gloo-Lauf; Linux-Container, Python 3.12, torch 2.6.0); Vorlaeufer `results/2026-10-27_gesamtbericht_local-gate.log` (975 Tests; Gesamtbericht 2026-10-27: README-Phase-0-Tabelle an `results/2026-10-12_phase0_reference_i1-v2.json` gebunden (Torus p 1.997 -> 1.996), Engine im Lint-Gate, nicht importierbare Testmodule werden benannt statt gezaehlt; jeder neue Befund-Test gegen c5f5072 rot); Vorlaeufer `results/2026-10-26_xf-r88-r98_local-gate.log` (971 Tests; Cross-Family GPT-6 R88..R98: XF-R88-M2 Callable nur unter einem Namen, der zu ihm fuehrt; XF-R34 geladene Kopie muss den Checkpoint-Digest zurueckgeben; Windows, Python 3.12, torch 2.6.0+cpu, neuraloperator-Lane lokal mitgefahren); Vorlaeufer `results/2026-10-23_r87-metadata-budget_local-gate.log` (961 Tests; Codex-Runde #80 @426c97f: obere Fehlerschranke 0 wird entschieden, result_digests-Werte als SHA-256 geprueft; jeder neue Befund-Test gegen 426c97f rot); Vorlaeufer `results/2026-10-23_phase1-r86_local-gate.log` (895 Tests, HNT-R86-03 ganze Digest-Strings, HNT-R86-04 Break-even jenseits des Float-Bereichs, Issue #82, Cross-Family GPT-6 R86/R87; jeder neue Befund-Test gegen den alten Code rot); Vorlaeufer `results/2026-10-21_phase1-equalita-r5_local-gate.log` (891 Tests; Equalita R5-F1: jeder Baseline-Punkt traegt auch seine Einstellungen kappa/t_final/Task-Konfig-Digest/rtol/warmup/repeats/Timing-Digest/clock und wird daran geprueft, R5-F3 einmaliges Lesen, R5-F4 Plausibilitaet; 46/46 Mutanten rot); Vorlaeufer `results/2026-10-21_phase1-equalita-r4_local-gate.log` (888 Tests; Equalita R4-F1: jeder Baseline-Punkt traegt seine Mess-Koordinaten steps/n/domain/sample_count und wird daran geprueft, Record aus den Punkten, API-Bruch `baseline_curve`; R4-F3 AMP; 17 Mutanten rot); Vorlaeufer `results/2026-10-21_phase1-equalita-r3_local-gate.log` (882 Tests; Windows, Python 3.12, torch 2.6.0+cpu, ohne neuraloperator; Equalita R3: Baseline-Kurve an das vorregistrierte `steps`-Gitter gebunden, Manifest-Inhalt an die Vorregistrierung, Float-Budget-Widerspruch abgelehnt, 13/13 Mutanten rot); Vorlaeufer `results/2026-10-21_phase1-hexa-tim-01_local-gate.log` (877 Tests; GPT-6 HEXA-TIM-01: Latenz nur mit den vorregistrierten 10 Wiederholungen je Sample, 4/4 Mutanten rot), `results/2026-10-21_phase1-protocol_crossfamily_local-gate.log` (875 Tests; GPT-6 HEX-P1-01 Entscheidung aus Rohfehlern, HEX-P2-02 Float-Budget-Werkzeug, Paarung per `sample_id`, 12/12 Mutanten rot), `results/2026-10-20_phase1-protocol_r2_local-gate.log` (863 Tests; zweite Review-Runde: Seed-/Sample-Bindung, NEP 50, `low >= 0`, TOCTOU, 5/5 Mutanten rot), `results/2026-10-20_phase1-protocol_fix_local-gate.log` (862 Tests; Review-Fixes F-E1, D4/D5/D10, F-S4, E3, Mutanten per `diskriminierung.py` rot), `results/2026-10-19_phase1-protocol_local-gate.log` (856 Tests, Linux-Container; Phase-1-Protokoll-Instrumente, 12/12 Mutanten des neuen Moduls rot), `results/2026-10-17_issue76-codex-followup_local-gate.log` (819 Tests, Windows; Codex-Folgebefunde #76, jeder neue Test gegen den alten Code rot), `results/2026-10-17_pr71-fd-kernel-rows_local-gate.log` (809 Tests, FD-Pruefung auf den Kernel-Zeilen), `results/2026-10-16_pr71-codex-round_local-gate.log` (808 Tests, @59693d8; #61-Stapel + Spektral-Audit + Haertungen 2026-10-15, mit Negativ-zuerst- und Mutanten-Beleg), `results/2026-10-13_spectral-audit_local-gate.log` (@80a91d3) und 701 Tests im Gate-Log `results/2026-10-12_pr61-i1-v2_local-gate.log` (I1 nach V2; das V1-Rot ist ein erwarteter Befund im Test `TestMmsI1V1Historical`, kein roter Test); Skips je Plattform: Gate-Log |
| Coverage | `python -m coverage run ... && python -m coverage report` | Branch-Coverage ueber `fail_under = 87`, exit 0; Ist-Wert nur im Gate-Log (O2: eine ungepinnte Prozentzahl im README veraltet mit jedem Merge) |
| Mutation | `python scripts/mutation_probe.py` | 296/296 Mutanten getoetet, volle Probe 2026-11-29 unter Linux (Container, Python 3.12.3, torch 2.6.0, neuraloperator 2.0.0) im git-Worktree an 4034914 (Baum f07d203; 1 neuer Mutant, Codex P2 auf #112: Rezept-Ganzzahlen geprueft, aber nicht gespeichert, KILLED durch `test_numpy_integer_settings_build_the_run_of_their_python_ints`; kein Mutant INVALID), Baseline gruen, exit 0, `results/2026-11-29_full-probe-codex-112.log`. Dazu beide DDP-Orakel unter dem Owner-Entscheid neu gemessen, exit 0, an 4034914 gebunden: `results/2026-11-29_gino_ddp_gloo_r3.json` (Teile A-F, F: Ablehnung auf 2 gloo-Ranks), `results/2026-11-29_gino_ddp_realview_r2.json`. Davor 295/295 Mutanten getoetet, volle Probe 2026-11-29 unter Linux (Container, Python 3.12.3, torch 2.6.0, neuraloperator 2.0.0) im git-Worktree an Baum 9b195e9 (= 32ae2d3 bis auf diese README-Zeile; 6 neue Mutanten der Ablehnung "nie datenparallel", Owner-Frage 7 = a: Markierungs-Suche in `refuse_data_parallel`, drei Runner-Stellen, `build_gino`-Markierung, Klassenattribut von `GinoRunnerModule`; je einer aus, jeder KILLED durch seinen benannten Test; kein Mutant INVALID), Baseline gruen, exit 0, `results/2026-11-29_full-probe-q7.log`. Davor 289/289 Mutanten getoetet, volle Probe 2026-11-27 an b18f865 (nach dem Nachziehen von main 2ebe471 mit der statischen Pruefung aus #113; kein Mutant INVALID), Baseline gruen, exit 0, `results/2026-11-27_full-probe-b18f865.log`; davor: volle Probe 2026-11-23 unter Linux (Container, Python 3.12.3, torch 2.6.0, neuraloperator 2.0.0) am Merge-Stand von #111 mit main 75fdc57 im git-Worktree (Baum fe800d8 = 42a377d bis auf diese README-Zeile; 267 Mutanten von main + 22 der GINO-Runner-Anbindung, jeder KILLED durch seine benannten Tests), Baseline gruen, exit 0, `results/2026-11-23_full-probe-merge-111.log`. Vorher getrennt: #111 257/257 an 6a74ea9 im git-Worktree: 22 neue Mutanten der GINO-Runner-Anbindung (`gino_training_hex_v3.py`, je ein Waechter aus, jeder von seinem benannten Test getoetet), Baseline gruen, exit 0; Log `results/2026-11-19_gino-training_local-gate.log`. Ein erster Lauf in einer Kopie ohne `.git` brach mit roter Baseline ab (exit 3, `TestIssue82Residuals` braucht git) und zaehlt nicht. Davor main 267/267 Mutanten getoetet, volle Probe 2026-11-16 unter Linux (Container, Python 3.12.3, torch 2.6.0) an 748326d (DDP_RUNNER v1.6: 11 neue WP3-Mutanten und M193, jeder KILLED durch seine benannten Tests), Baseline gruen, exit 0, `results/2026-11-16_full-probe-748326d.log`. Volle Probe am Vorgaengerstand 347abaf (256 Mutanten, 2026-11-16, `results/2026-11-16_full-probe-347abaf.log`): 255/256, exit 1 -- M193 (Abgleich nach dem Resume entfernt) KILLED_ELSEWHERE, weil seit v1.5 der Epochenend-Abgleich denselben Lauf eine Epoche spaeter stoppt und der Test beide Meldungen annahm; der Test verlangt jetzt die Meldung des Resume. Davor: 7/256 Mutanten -- NUR eine Teilmenge (2026-11-13, Linux-Container, Python 3.12.3, torch 2.6.0): die 3 an aac364f STALE gewordenen Stellen (M107/M190/M198, durch WP1 geaenderte Zeilen) und M252 umgezielt, 3 neue fuer Codex P2 (Feldtitel, Puffer-Aliase Modell/EMA), alle KILLED durch ihre benannten Tests; WP2-Mutant M253 hier nicht nachgemessen, die volle Probe mit 256 Mutanten steht aus. Vorher: 248/248 Mutanten getoetet, volle Probe 2026-11-12 unter Linux (Container, Python 3.12.3, torch 2.6.0) an 3e1d48a (R12 Phase 2 + Selbstpruefung: 13 neue Mutanten, 6 umgezielt statt STALE; jeder KILLED durch seinen benannten Test), Baseline gruen, exit 0; Log `results/2026-11-12_r12-phase2-full-probe.log`. Vorher: 15/245 Mutanten getoetet als Teilprobe (R12 Phase 2, 2026-11-12, Linux-Container, Python 3.12.3, torch 2.6.0): die 10 neuen Mutanten (Schema-Zweig, Feldname, Offset, Metadaten, Schema-ID, Vor-Schritt-All-Reduce, Abstimmungsaufruf, kein Halten des abgestimmten Fehlers, Optimizer-Pruefung, Scheduler-Pruefung) und 5 auf geaenderte Zeilen umgezielte (sonst STALE), alle KILLED durch ihre benannten Tests; die volle Probe mit 245 Mutanten steht aus. Vorher: 235/235 Mutanten getoetet, volle Probe 2026-11-11 unter Linux (Container, Python 3.12.3, torch 2.6.0, neuraloperator 2.0.0) an der Nachpruefung von 51c03c0: M226 (Export-Hook-Tupel) war seit R8.1 STALE und ist umgezielt, ein Mutant fuer die Load-State-Hooks neu, Baseline gruen, exit 0; Log `results/2026-11-11_r8-1-linux-probe_local-gate.log`. Vorher: 25/234 Mutanten getoetet -- NUR eine Teilmenge, die volle Probe mit 234 Mutanten ist nach R8 (2026-11-11) NICHT gelaufen: die 23 neuen R8-Mutanten (je Vergleich entfernt / isinstance / Name / Mengen-Mitgliedschaft / verengt, je Aufrufstelle) und die 2 durch R8 verschobenen Stellen (Optimizer-/GradScaler-Digest) einzeln per `diskriminierung.py` rot gegen genau ihren Test und gruen nach Rueckbau (Laeufe DK-20261111T000131-234afbc6d829, DK-20261111T000753-ac677743b21f, DK-20261111T001603-2ccbf4a57801; Windows, Python 3.12.10, torch 2.6.0+cpu); statisch greift jede der 234 Mutationsstellen genau einmal. Davor 212/212, volle Probe 2026-11-10 unter Linux (Container, Python 3.12.3, torch 2.6.0, neuraloperator 2.0.0) nach dem NR-Transfer: 26 Mutanten mit `expect` werden nur noch als getoetet gezaehlt, wenn genau ihr Test rot wird (sonst `KILLED_ELSEWHERE`); 5 neue Mutanten (Probe-Urteil selbst, drei GINO-Bindungswaechter, Quellbindung des Bundle-Orakels), Baseline gruen, exit 0; Log `results/2026-11-10_ddp-resume-state_local-gate.log`. Vorlauf: 207/207 nach der dritten Runde zu DDP v1.3 (4 neue Mutanten: Digest ohne Abstimmung, Sparse ohne Koaleszieren, Sparse-Kopf, Sparse-Werte; der Tensor-Kopf-Mutant folgt dem gemeinsamen Tensor-Encoder), Baseline gruen, exit 0; Log `results/2026-11-10_ddp-resume-state_local-gate.log`. Vorlauf: 203/203 nach der Review-Runde (8 neue Mutanten: Abgleich bei Konstruktion und nach Resume je aus, Array-dtype/-Shape, NumPy-Skalar, komplexer Imaginaerteil, Mengen-Sortierung, Objekt-Arrays, strukturierter Skalar mit Objekt-Feld), Baseline gruen, exit 0; Log `results/2026-11-10_ddp-resume-state_local-gate.log`. Vorlauf: 195/195 nach DDP v1.3 (8 neue Mutanten: je eine Resume-Komponente Optimizer/GradScaler/EMA aus, Abbruch aus, Float exakt, Schluessel sortiert, Typname statt `repr`, dtype/Shape im Tensor-Digest; ein Kandidat fuer den bool-Zweig war aequivalent und ist nicht im Katalog; der alte Mutant des Gewichts-Checks zielt jetzt auf die Komponente `model weights`), Baseline gruen, exit 0; Log `results/2026-11-10_ddp-resume-state_local-gate.log`. Vorlauf: 186/187 Mutanten getoetet, volle Probe 2026-11-09 unter Windows (Python 3.14.4, torch 2.12.1+cpu) nach HX102-03 (12 neue Mutanten: Zaehler-Reset, Grenzkante, beide Skip-Pfade, Backoff-Ausnahme, Restore, beide Saves, DDP-Halten; der `_scaler_backoff`-Mutant, dessen Ersatz die entfernte Methode `_scaler_active()` aufrief und so an einem AttributeError statt an einem Test starb, ersetzt jetzt durch `self.grad_scaler is not None`), Baseline gruen, exit 1: einzig M02 ueberlebt (Testklasse POSIX-only, unter Windows nicht messbar, wie 2026-10-23/-26 und 2026-11-02). Vorlauf: 175/175 Mutanten getoetet (dritte Runde HX102: 3 neue/2 neu gezielte Mutanten; der `is_enabled()`-Mutant aus Runde 2b war aequivalent und ist mit seinem Guard entfernt), vorher 173/173, volle Probe 2026-11-09 unter Linux (Python 3.12.3), zweite Runde DDP v1.2: 6 neue Mutanten (Scale-Backoff, Leer-Tensor-Filter, inf-Norm, Opt-out, deaktivierter Scaler), ein INVALID gewordener Mutant neu gezielt, exit 0. Vorlauf: 167/167 mit 7 neuen Mutanten fuer DDP v1.2 (Gradienten-Skip, Parameter-Pruefung, FailureSignature, Skip-Abgleich an beiden Abstimmungspunkten), exit 0. Vorlauf: 160/160, volle Probe 2026-11-03 unter Linux nach Codex P2 auf #97 (1 neuer Mutant: Rank-Identifikation ohne `keeping`), exit 0. Vorlauf: 159/159 (Nachpruefung PR #97: 5 neue Mutanten fuer Rank-Benennung, eigene Ausnahme bei gescheiterter Abstimmung, Fehler-Logs, `unscale_` im gehaltenen Bereich; 5 Mutationsstellen nachgezogen), exit 0. Vorlauf: 154/154 Mutanten getoetet, volle Probe 2026-11-02 unter Linux (Container, Python 3.12, torch 2.6.0) nach DDP v1.1 (4 neue Mutanten: gehaltener Fehler vor dem naechsten Batch und vor dem Mid-Epoch-Save geworfen, Fehler nach backward gehalten statt allein geworfen, OOM-Rettung vor dem Halten; zwei Mutationsstellen an die neue Einrueckung angepasst), Baseline gruen, exit 0; Log `results/2026-11-02_ddp-post-step_local-gate.log`. Vorlauf: 149/150 Mutanten getoetet, volle Probe 2026-11-02 @ae047a0 unter Windows (Python 3.12, torch 2.6.0+cpu) nach NR-03 (4 neue Mutanten: Digest/Groesse des Pins, Manifest-run_id, zweites `torch.load(path)`, Publish nach best.pt; der Payload-run_id-Mutant zielt jetzt auf `TestBestGenerationPin`), Baseline gruen, exit 1: einzig M02 ueberlebt (Testklasse POSIX-only, unter Windows nicht messbar, wie 2026-10-23/-26); Log `results/2026-11-02_nr03-best-generation_local-gate.log`. Vorlauf: 146/146 Mutanten getoetet, volle Probe 2026-10-30 unter Linux (Container, Python 3.12, torch 2.6.0) nach Mid-Epoch-Resume (21 neue Mutanten: RNG der Unterbrechung, Epochen-Start-RNG und -Generatoren, Sampler- und Batch-Sampler-Generatoren je Objekt einmal, Generator-Namen, Teilsummen, Skip-Zahl, Anomalie-Historie einzeln und je Rank, Fast-Forward, Record-Pruefungen, Loader-Form, rank-eigene Buffer speichern/zurueckschreiben/pruefen, abgestimmte Position, Ablehnung persistenter Worker bei Konstruktion und Resume), Baseline gruen, exit 0; Log `results/2026-10-30_mid-epoch-resume_local-gate.log`. Vorlauf: 125/125 nach Issue #82 (5 neue Mutanten: Ueberlauf-Rueckfall, Skalierung, nur nicht-endliche Eintraege ersetzen, `worktree_dirty`-Typ, Break-even-Bereich), Baseline gruen, exit 0; Log `results/2026-10-30_issue82_local-gate.log`. Vorlauf: 120/120 Mutanten getoetet, volle Probe 2026-10-30 unter Linux, Baseline gruen, exit 0; 35 neue Mutanten fuer die DDP-Integration (je ein Waechter aus: Buffer-Signatur mit Shape, OOM-Rettung beim Vorbereiten und nie werfend, effektiver AMP-Modus, Batch-Vorbereitung/Datenende vor dem Forward, Buffer-Sync, Config-Digest, Loader-Generatoren je Rank, Rank-0-Bindung unter Fault-Injection, Schritt-Status-Agreement inkl. Forward-Fehler, abgestimmte Konstruktion, Summen-Reduktion, Partitionspruefung, deterministischer Val-Sampler, Checkpoint-/Resume-Agreement, gleiche Schrittzahl, Gewichts-Digest, run_id, rank-eigene RNG-Stroeme, Adapter-Bypass, rohes Modell im Checkpoint, Rank-Ordner, set_epoch, Sampler-Padding); Log `results/2026-10-30_ddp-runner_local-gate.log`. Vorlauf: 84/85 Mutanten getoetet, volle Probe 2026-10-26 @82b974a unter Windows, Baseline gruen, exit 1: einzig M02 ueberlebt (Testklasse POSIX-only); 6 neue Mutanten fuer XF-R88-M2/XF-R34 getoetet. Die Probe davor (@56f9cc7) gab 82/85: M62 (dtype-Waechter, durch die neue Nachkontrolle maskiert) und M76 (Schluesseltyp-Waechter, seit R87-P2 #84 durch das Budget maskiert) ueberlebten, beide Tests auf die Meldung ihres Waechters geschaerft; Log `results/2026-10-26_xf-r88-r98_local-gate.log`. Vorlauf: 78/79, volle Probe 2026-10-23 nach Merge von main (#83) unter Windows, Baseline gruen, exit 1: einzig M02 ueberlebt (Testklasse POSIX-only, unter Windows nicht messbar); 3 neue Phase-1-Mutanten fuer HNT-R86-03/-04 getoetet; Log `results/2026-10-23_phase1-r86_local-gate.log`. Vorlauf: 50/51, volle Probe @9db9cbc unter Windows, Baseline gruen, exit 1: einzig M02 ueberlebt, und das ist unter Windows nicht messbar (Testklasse POSIX-only, alle skipped; so schon 2026-09-28). Der I1-Mutant (Iterationsfehler-Verhaeltnis entfernt) zielt seit 2026-10-12 auf `_i1_level_holds`. Letzter voller Lauf unter Linux: 49/49, exit 0, 2026-10-07 (alte Zaehlung) |

Lokale Umgebung des Laufs 2026-10-15: Windows 11, Python 3.12.10, `torch` 2.6.0+cpu, `numpy`
2.5.3, coverage 7.16.2, ruff 0.16.9, GINO-Gate mit `neuraloperator` 2.0.0, OpenBLAS-Kernel-Schleife;
Log `results/2026-10-15_pr71-hardening_local-gate.log` (Vorlaeufer
`results/2026-10-15_pr61-stack-collection_local-gate.log`, `results/2026-10-12_pr61-i1-v2_local-gate.log`, `results/2026-10-12_pr61-hardening_local-gate.log`)
(gepruefter Commit-SHA, Kommandos, Exit-Codes, Zahlen; der Commit mit Log und README aendert
keinen Code). Vorlauf 2026-10-07 (659 Tests am Commit f4137f8; danach kamen vier Tests ohne
eigenen Gate-Lauf hinzu, Codex P2 auf #61) in folgender Umgebung:
Linux (Cloud-Container), Python 3.12.3, `torch` 2.6.0+cu124
(PyPI-Wheel, CPU-Ausfuehrung ohne CUDA-Geraet; der CPU-Index download.pytorch.org war aus dem
Container gesperrt), `numpy` 2.5.3; Stand: Zweig `claude/hexa-ntk-project-overview-mzkd4p` auf
`main` bb4f986 (Issue #59, ReferenceSpec #33, Reality Anchor Phase 0, Phase-1-Instrumente). Die CI
faehrt dieselbe Kette auf **Python 3.12** mit `torch==2.6.0` (CPU-Wheel, Linux). Log:
`results/2026-10-07_phase1-instruments_local-gate.log` (Commit-SHA, Kommandos, Exit-Codes, Zahlen);
Vorlaeufe: `results/2026-10-07_phase0b_local-gate.log`, `results/2026-10-07_phase0-hex-heat-tri_local-gate.log`,
`results/2026-10-07_issue59_local-gate.log`. Letzter Windows-Lauf (Integration #58):
`results/2026-10-05_integration-r3_local-gate.log`; fruehere Integrationslaeufe:
`results/2026-10-05_integration-r2_local-gate.log`, `results/2026-10-05_integration_local-gate.log`.
Vorlauf 2026-09-28: `results/2026-09-28_codex46-review_local-gate.log`. Fruehere Laeufe
(2026-09-27: 378 Tests, 19/19 Mutanten; 2026-08-26: 166 Tests, 82 %) bleiben in ihren Logs
als historische Evidenz stehen. Die Zaehlangaben dieses Abschnitts zum aktuellen Baum
(Tests, Provenance-Eintraege, Doctests, Mutanten) nagelt `TestDocsContract` in
`src/toolkit/test_hex_timestep_contract.py` am Baum selbst fest.

**Resume an der Epochengrenze (seit 2026-09-27, Loader-Generator seit 2026-10-05).**
`HexTrainingRunner.maybe_resume()` laedt exakt `config.resume_from` (fail-closed bei
fehlender Datei, PR #31) und stellt neben Modell/Optimizer/Scheduler/RNG auch den
**EMA-Mittelwert**, den **Best-Wert** und den Zustand expliziter `torch.Generator` der
Train-/Val-Loader wieder her (z.B. aus `make_reproducible_dataloader_kwargs`; ohne ihn
wiederholte ein Resume die erste Permutation des Seeds). Nicht Teil des Zustands: eine
Position innerhalb einer Epoche, Worker-interner Zustand, eigene Sampler ohne `generator`.
Aeltere Checkpoints ohne Generator-Zustand: Warnung im Log, `loader_generators_missing` im
Bericht, der Shuffle beginnt beim Seed. Vorher startete das EMA nach einem Resume neu, und der Best-Wert begann bei
`None` — die erste Epoche nach dem Resume ueberschrieb ein besseres `best.pt`. Quelle der
Wahrheit ist `best.pt` im eigenen Checkpoint-Ordner: uebernommen wird dessen Wert, wenn er
dieselbe Policy traegt und mindestens so gut ist wie der im Resume notierte (besser = spaetere
Epoche desselben Laufs); fehlt `best.pt` oder ist es schlechter (Fremd-Resume, ersetzte Datei),
wird nichts uebernommen und nichts blockiert. Zusaetzlich muessen Lauf-ID und Metrikname
passen. EMA-Zustand wird nur zusammen mit seinem `ema_decay` gespeichert; ein Resume mit EMA
verlangt den aktuellen Decay und lehnt fehlenden oder anderen Decay mit `EMADecayError` ab,
bevor irgendetwas wiederhergestellt ist (kein stilles Hybrid-EMA). Aeltere Resume-Checkpoints
mit EMA-Zustand, aber ohne Decay-Metadaten, lassen sich nur ohne EMA fortsetzen (das EMA
startet dann neu) — ihr Decay ist nicht mehr pruefbar.
Regressionstest:
unterbrochener Lauf (2 + 2 Epochen) == ununterbrochener Lauf (4 Epochen), bitgleich fuer
Modell und EMA.

**Mid-Epoch-Resume (seit 2026-10-30, `spec/MID_EPOCH_RESUME_v1.md`).** Mit
`RunnerConfig(save_every_n_steps=n)` laesst sich ein Lauf auch mitten in einer Epoche fortsetzen:
der Iterator wird aus dem gesicherten Epochen-Startzustand neu erzeugt, die erledigten Batches
werden geladen und verworfen (Worker-RNG inklusive), dann laeuft das Training mit dem RNG der
Unterbrechung weiter -- bitgleich zum ununterbrochenen Lauf (getestet mit Workern, Dropout,
Python/NumPy-Stroemen, 2 DDP-Ranks mit BatchNorm und mit `broadcast_buffers=False`). Ein Resume
mit anderer Loader-Form (Batches je Epoche, Batch-Groesse, Datensatzlaenge) wird abgelehnt,
ebenso `persistent_workers=True` (die Sample-Reihenfolge waere nicht reproduzierbar). Grenze:
CUDA-RNG.

**DDP (seit 2026-10-30, `spec/DDP_RUNNER_v1.md`).** `RunnerConfig(distributed=True)` mit einem
`DistributedDataParallel`-Modell: `set_epoch` auf den Samplern, gleiche Schrittzahl je Rank, ein
gemeinsamer NaN-Skip vor `backward` (sonst Deadlock im Gradienten-All-Reduce), Validierung auf dem
ungewrappten Modul mit gepruefter exakter Partition (`ExactDistributedEvalSampler`; ein gepaddeter
`DistributedSampler` wird abgelehnt) und `val_nrmse` aus ueber die Ranks summierten float64-Summen;
Konstruktion (inkl. gleicher Konfiguration), Batch-Vorbereitung, Forward-Fehler, Datenende,
Checkpoint-Schritt und Resume enden bei einem Fehler auf irgendeinem Rank auf allen Ranks mit einer
Ausnahme statt einem Haenger, seit v1.1 (2026-11-02) auch ein Fehler nach dem Gradienten-All-Reduce
(Clipping, Optimizer-/Scaler-Schritt, EMA-Update): er wird bis zum naechsten Abstimmungspunkt
gehalten (naechster Batch oder Mid-Epoch-Save, kein zusaetzlicher Kollektiv-Aufruf je Schritt); jede
abgestimmte Ausnahme nennt auf allen Ranks die gescheiterten Ranks, wird auf ihnen mit Traceback
geloggt, und scheitert die Abstimmung selbst (Peer tot, Timeout), sieht der Aufrufer trotzdem die
eigene Ausnahme statt nur des Transportfehlers; ein Adapter muss das DDP-Modell selbst wrappen (sonst laeuft der
Forward an DDP vorbei); Buffer (BatchNorm, EMA) werden vor Validierung und Save von Rank 0
uebernommen, damit alle Ranks das Modell bewerten, das Rank 0 speichert; rank-eigene RNG-Stroeme
und Loader-Generatoren ueberleben ein Resume.
Getestet mit echten 2 und 3 gloo-Ranks auf CPU (== Single-Process-Lauf bis 1e-12, Resume bitgleich;
3 Ranks mit ungleicher Validierungs-Partition 2/2/1); NCCL/CUDA, mehr als 3 Ranks, mehrere Hosts und
ein Fehler *innerhalb* von `backward` (Peers im All-Reduce bis zum Timeout) sind nicht abgedeckt.

**Metrik:** `val_nrmse` ist jetzt der gepoolte relative L2-Fehler
`sqrt(sum |pred - y|^2 / sum |y|^2)` ueber den Validierungssatz (vorher eine Kopie des
MSE-`val_loss`, als "Placeholder" markiert, aber Default-Kriterium fuer `best.pt`).

Toolkit-Stand 2026-04-06, Engine-Stand 2026-05-25. Das gehaertete Experten-Review liegt
in `spec/`, offene Lint-/Test-Schuld in `docs/ROADMAP.md`.

## Kern

- **Engine:** `src/hexantk_v3.py` (1773 Zeilen; Checkpoints, EMA-Policy, OOM-sicherer
  Train-Step, Operator-Vertraege, 26 Selftests inline)
- **Toolkit:** `src/toolkit/` — 23 Module + 30 Testmodule (DDP-Koordination, GINO-Training (Runner-Anbindung), Mid-Epoch-Resume, Parameter-NTK, NTK-Trajektorie, Benchmark, Checkpoint-Integration,
  Dataloader-Utils, Dataset-Split, EMA, Failure-Signature, Hex-FV-Loeser, Lineare POD-Ridge-Baseline,
  Operator-Adapter,
  Phase-0-Referenzfaelle, Phase-1-Aufgabe T1, Phase-1-Protokoll, ReferenceSpec, Resume-Utils, Runner,
  Spektral-Audit, Stress, Warmstart-Utils; dazu die Tests des Provenance-Gates, des DCP-Bundle-Protokolls und des
  Zeitschritt-Vertrags)

## Reality Anchor Phase 0: Referenzfaelle (#60)

Drei kanonische Hex-Faelle mit exakter oder hergestellter Loesung verifizieren den
mechanistischen Loeser `src/toolkit/hex_fv_solver_hex_v3.py` (`spec/HEX_FV_SOLVER_v1.md`:
Dreieck mit Dirichlet-Raendern, periodischer Hex-Torus, Two-Point-Flux mit symmetrischen
Kantenleitfaehigkeiten, Positivitaets-Gate, explizites Euler, CG) und durch ihn die
Engine-Funktion `hex_laplacian_stencil_weight`. Alle drei Studien laufen bei jedem CI-Lauf in
`tests (cpu)`; Gate: beobachtete Ordnung p in [1.95, 2.05] (Celik 2008), GCI berichtet und den
exakten Fehler deckend, vier Level mit konstantem r > 1.3.

| Fall | Spec | Was geprueft wird | p (fein / grob) | GCI_fine vs. exakter Fehler | Decke |
|---|---|---|---|---|---|
| `hex-heat-tri` | `REFERENCE_CASE_HEX_HEAT_TRI_v1` | Lame-Moden = exakte diskrete Eigenvektoren, Dirichlet | 1.998 / 1.993 | 2.5e-4 / 2.0e-4 | `verified_numerical_reference` |
| `hex-heat-torus` | `REFERENCE_CASES_HEX_PHASE0B_v1` | ebene Wellen, periodische Assemblierung, Erhaltung, Isotropie in 0 / 10.9 / 30 Grad | 1.996 / 1.986 | 4.4e-4 / 3.5e-4 | `verified_numerical_reference` |
| `hex-mms-tri` | `REFERENCE_CASES_HEX_PHASE0B_v1` | variables kappa (Mittelpunkt-Leitfaehigkeiten), Quelle, CG; Quelle gegen unabhaengige FD | 2.001 / 2.006 | 1.1e-4 / 9.1e-5 | Orakel `mathematical_oracle`, Loeser `verified_numerical_reference` unter I1 V2 (seit 2026-10-12, E1012-07; N=192 nur `at_rounding_floor`); unter I1 V1 `comparison_only` (historisch, BLOCKED); bis 2026-10-07 `verified_numerical_reference` mit rekursivem Residuum, ueberholt |

Jede Decke gilt **nur** fuer ihren Context of Use. Diskriminierung (Tests + Mutationsprobe):
falsches Gewicht, Gewichtsfehler erster Ordnung, Neumann-artige Slots, kappa am Knoten statt
am Kantenmittelpunkt (nur Ordnung 1), Quelle ohne `grad kappa . grad u`, vorzeitiger CG-Abbruch,
nicht-konservativer Operator und falscher Torus-Umbruch fallen durch; das arithmetische Mittel
der Knoten-kappa (ebenfalls zweiter Ordnung) besteht. Positivitaets-Gate auf dem
assemblierten Operator (#60 Punkt 1): Vorzeichenstruktur + `dt <= min 1/|diag|`, sonst
`ValueError`. Evidenz: `python scripts/oracles/hex_phase0_reference_oracle.py` ->
`results/2026-10-07_phase0_reference.json` (Stand vor der Wahr-Residuum-Stoppregel). Am
2026-10-12 meldete derselbe Schreiber unter I1 V1 `[PHASE0] FAIL` (exit 1): `hex-mms-tri`
verfehlt I1 auf N=192. Unter I1 V2 meldet er `[PHASE0] PASS` (exit 0) @d4acb27, gebunden
(sauberer Arbeitsbaum, verifizierter HEAD): `results/2026-10-12_phase0_reference_i1-v2.json`.
Er gibt nur exit 0, wenn der Quellstand gebunden ist. Phase 0 ist damit unter I1 V2 gruen;
das ist lokal unter Windows gemessen, CI offen. Kein Lern-Backend vor gruener Phase 0 (#60).

## Phase 1: Instrumente und Vorregistrierung (Entwurf)

Vor jedem Training festgelegt, ohne Modell und ohne Lern-Claim:

- **Aufgabe T1 `hex-heat-operator`** (`spec/HEAT_OPERATOR_TASK_v1.md`,
  `src/toolkit/heat_operator_task_hex_v3.py`): Waerme-Halbgruppe `u0 -> u(T)` auf dem
  Dirichlet-Dreieck (ID) und dem Hex-Torus (OOD BC-Familie). Exakte Wahrheit aus der
  Eigenfunktionsbasis (15 bzw. 40 Moden, spektraler Prior, Seeds je `sample_id`, also
  aufloesungsunabhaengig); ID-Manifest mit SHA-256 je Sample und Datensatz; getrennte Pruefung
  von Integritaet (Bytes) und Reproduzierbarkeit (Neugenerierung, 1e-12 - plattformuebergreifende
  Bitgleichheit wird nicht versprochen). Metriken relativ L2 (Zellflaechen), relativ H1
  (Energieform des verifizierten Operators, Dirichlet-Kanten inklusive), relativ Max.
- **Mechanistische Baseline**: Crank-Nicolson mit warm gestartetem CG (`HEX_FV_SOLVER_v1` §4),
  verifiziert zweiter Ordnung in Raum und Zeit (rel. L2 2.2e-2 -> 5.4e-3 -> 1.3e-3 -> 3.3e-4).
- **Vorregistrierung** `spec/PREREGISTRATION_PHASE1_v1.md`: **DRAFT, nicht bindend**. Bindend erst
  nach Owner-Freigabe (Entscheidungen D1-D8); bis dahin kein Training/Tuning auf T1-Daten.
  GINO (`neuraloperator==2.0.0`, MIT, auf PyPI verifiziert) gegen diese Baseline nach
  McGreivy & Hakim (gleiche Laufzeit / gleiche Genauigkeit, Kosten-Genauigkeits-Kurve,
  Break-even inkl. Training und Datengenerierung), >= 5 Seeds, IQM + stratifiziertes Bootstrap.
- **Spektral-Audit** (`spec/SPECTRAL_AUDIT_v1.md`, `src/toolkit/spectral_audit_hex_v3.py`;
  Sekundaerinstrument, als Sekundaermessung Teil der Vorregistrierung:
  `spec/PREREGISTRATION_PHASE1_v1.md` verlangt es fuer jeden trainierten Seed): Eingabe-Jacobi `J` eines beliebigen
  Operators (numpy, torch, `nn.Module`), projiziert auf die W-orthonormierte T1-Basis,
  `S = Q^T W J Q`. Liefert Frequenzgang je Mode, Modenkopplung und Antwort ausserhalb der Basis
  gegen geschlossene Orakel (semidiskret `exp(-kappa lambda_h T)`, Crank-Nicolson, T1-Wahrheit
  `exp(-kappa lambda T)`). Fail-closed bei NaN/Inf, Budget, nicht orthonormaler Basis. Ist
  NICHT die Parameter-NTK (die liegt separat in `src/toolkit/param_ntk_hex_v3.py`, Spec
  `spec/PARAM_NTK_v1.md`). Dazu eine lineare POD-Ridge-Baseline
  (`src/toolkit/linear_baseline_hex_v3.py`) mit vorab fixierten Rang-/Regularisierungsregeln
  und Leckage-Waechter, nur auf synthetischen Daten getestet.
- **Protokoll-Instrumente** (`spec/PHASE1_PROTOCOL_v1.md`, `src/toolkit/phase1_protocol_hex_v3.py`,
  2026-10-19; numpy, kein Modell, kein T1-Fit): legen VOR jedem Lauf fest, wie die Zahlen der
  Vorregistrierungs-Abschnitte 4-7 berechnet werden. Timing-Protokoll (3 Warm-ups, 10 Wiederholungen,
  Median + Perzentil-Bootstrap), Kosten-Genauigkeits-Kurve der Crank-Nicolson-Baseline je `(N, steps)`,
  Pareto-Front mit log-log-Interpolation ohne Extrapolation, IQM (getrimmtes Mittel, Agarwal et al. 2021)
  mit zweistufigem gepaartem Bootstrap (Seeds, dann Sample-IDs; ein Indexsatz fuer alle Testsets, damit
  die Aufloesungsachse gepaart bleibt), Entscheidungsregeln (gleiche Laufzeit / gleiche Genauigkeit /
  Baseline-Floor / kein Claim ausserhalb des Messbereichs), Break-even-Zahl und Lauf-Manifest mit
  SHA-256. Orakel: IQM-Closed-Forms, exakte Reproduktion eines Potenzgesetzes, Paarung unter Skalierung
  bitgenau, Sweep der Baseline zweiter Ordnung in `dt` gegen die exakte semidiskrete Loesung; 12/12 Mutanten
  (ohne Trimmen, Paarung gebrochen, lineare Interpolation, Extrapolation, `<=` statt `<`, ...) rot.
- **D4-Entscheidungshilfe Radius-Ties** (`scripts/oracles/gino_radius_tie_survey.py`,
  `results/2026-10-19_gino_radius_tie_survey.json`): mit der Adapter-Regel aus
  `spec/GINO_ADAPTER_PHASE1_v2.md` gemessen, dass der Phase-1-Default (latent 32, `radius_factor` 2.5) auf
  den Aufloesungs-Gittern N=64 und N=128 je 4 Ties hat (dort verweigert der Adapter), waehrend
  `latent_resolution` 16, 24 oder 48 mit `radius_factor` 1.5 / 2.25 / 2.5 / 2.75 auf allen fuenf
  vorregistrierten Gittern tie-frei sind (12 von 48 Kandidaten). Die Wahl ist Owner-Entscheid D4; der Default
  bleibt unveraendert. **Korrektur 2026-10-20 (Review-Befund F-S4):** tie-frei heisst nicht "float32 und
  float64 bauen denselben Graphen". Die Survey vergleicht jetzt beide GNO-Nachbargraphen, wie das gepinnte
  Backend sie baut (neuraloperator 2.0.0, native Suche; 960 Graphen gegen die Backend-Suche geprueft, 0
  Abweichungen): latent 48 mit 1.5 / 2.25 / 2.5 flippt (8 / 8 / 3 Kanten), empfohlen werden nur noch die
  9 tie- und flip-freien Kandidaten (latent 16 und 24 mit 1.5 / 2.25 / 2.5 / 2.75, latent 48 mit 2.75;
  `results/2026-10-20_gino_radius_tie_survey_float32-graphs.json`). Nur 3 davon haben eine Marge von
  mindestens dem Doppelten des gemessenen float32-Distanzfehlers; geforderte Marge und eine breitere
  Tie-Toleranz im Adapter sind offene Owner-Fragen. **Nachtrag (zweite Review-Runde):** "flip-frei" gilt
  fuer diese Maschine; unter 864 emulierten float32-Summationsreihenfolgen flippt latent 48 / 2.75 in 248,
  die uebrigen acht in keiner. Empfohlen bleiben damit **8** Kandidaten (latent 16 und 24); Linux/CUDA
  nicht gemessen.
- **NTK-Trajektorie** (`spec/NTK_TRAJECTORY_v1.md`, `src/toolkit/ntk_trajectory_hex_v3.py`;
  PROPOSED, nicht Teil der Vorregistrierung): die Parameter-NTK an vorab deklarierten
  Checkpoints eines Laufs auf fester Eingabe. Berichtet relative Drift, Kernel-Distanz und
  -Geschwindigkeit (Fort et al. 2020), Modenkopplung in der Laplace-Basis, effektiven Rang und
  optional Kernel-Target-Alignment. Fail-closed: Checkpoint-Folge = deklarierte Folge,
  Schluessel/Dtype/Shape exakt, Eingabe-Mutation erkannt; byte-gleiche Checkpoints werden
  gemessen und je Eintrag markiert, nicht verweigert (HNT-R25-01: gleiche Bytes beweisen weder
  eine Kopie noch echte Stationaritaet);
  SHA-256 ueber die tatsaechlich gemessenen Bytes (inkl. neuraloperator-`_metadata`), Herkunft
  `unattested`. Orakel: geschlossene Formen, Skalen-/Basis-Invarianz, Lazy-Regime (breites Netz
  driftet weniger, Jacot 2018 / Lee 2019), echter GINO (2 Checkpoints, synthetischer Schritt).

## Reproduzieren

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt                  # zentrale Tool-Pins: ruff/coverage
python -m pip install "numpy==2.5.3"                         # wie CI und Evidence-Lanes
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
python scripts/engine_gate.py                                  # 49 Doctests + 26 Selftests
python scripts/verify_sources.py                               # Provenance-Gate (SOURCES.md)
# GINO-Gate nur mit optionalen Paketen, wie im verpflichtenden ci/gate:
# python -m pip install -r requirements-operator.txt
# python -m unittest discover -s src/toolkit -t src/toolkit -p "test_gino_*_hex_v3.py" -v
python -m coverage run -m unittest discover -s src/toolkit -t src/toolkit -p "test_*.py"
python -m coverage report                                      # 1237 Unit-Tests (2026-11-29 Codex P2 #112 Rezept-Ganzzahlen; 2026-11-27 GINO nie datenparallel; 2026-11-27 main 2ebe471 mit #113 nachgezogen; 2026-11-23 G4 gegen echtes Backend; GINO unter DDP auf gloo; 2026-11-23 Merge #111 mit main; 2026-11-19 GINO durch den Runner; 2026-11-16 DDP v1.6 WP3 Traeger; 2026-11-16 R14 Collective-Order; 2026-11-13 DDP v1.5 WP1/WP2 + Codex P2; 2026-11-12 R12 Phase 2 Selbstpruefung; R12 Phase 2 Schema-Digest + Abstimmung vor dem Schritt; 2026-11-12 R12 Verhaltensgraph; 2026-11-11 Mutationsstellen-Schnelltest; 2026-11-11 R8.1 Methoden-Schnappschuss beim Import; 2026-11-11 R8 vergleichbare Zustaende per Klassenidentitaet; 2026-11-10 NR-Transfer: Killer-Test-Bindung der Probe, fail-open-Sweep; DDP v1.3 Abgleich aller geteilten Zustaende bei Konstruktion und Resume; 2026-11-09 dritte Runde HX102-03; 2026-11-09 dritte Runde HX102-01/-02/-04; 2026-11-09 nicht-endlicher Gradient, DDP v1.2 mit zweiter Runde; 2026-11-03 Codex P2 #97, Nachpruefung #97; 2026-11-02 DDP v1.1 Fehler nach backward + 3 Ranks; 2026-11-02 NR-03 best.pt-Pin + Codex-P2 EIO/Rekursion/FIFO; 2026-10-30 Mid-Epoch-Resume, Issue #82, DDP-Runner; 2026-10-27 Gesamtbericht; 2026-10-26 Cross-Family GPT-6 R88..R98, R87-P2 Metadaten-Budget, Merge main/#83, Phase-1-Protokoll, Codex #80 @426c97f, Cross-Family-Befunde GPT-6 bis R86, Equalita R3/R4/R5) + Coverage-Gate
python scripts/mutation_probe.py                               # optional: 296 Mutanten der Review-Fixes
python scripts/oracles/hex_phase0_reference_oracle.py         # Phase-0-Referenzfaelle (exit 0 = alle Gates gruen)
python scripts/oracles/gino_radius_tie_survey.py              # D4-Entscheidungshilfe: Radius-Ties + float32/float64-Graphvergleich je (latent, radius_factor) x Gitter (braucht requirements-operator.txt)
```

CI (`.github/workflows/ci.yml`), beide Jobs scheitern mit exit != 0 (beide sind
Required Checks: Branch-Schutz `main` gemessen 2026-10-27 per
`gh api repos/marcohost33-maker/hexa-ntk/branches/main/protection/required_status_checks`:
`contexts = ["gate", "tests (cpu)"]`, `strict = true`; der Bericht vom 2026-09-21 "nur `gate`" ist
damit ueberholt; Branch-Schutz liegt ausserhalb des Repos und kann sich ohne Commit aendern):
- **gate** — Lint (`ruff check src scripts`, inklusive Engine `src/hexantk_v3.py`: bis 2026-10-27 ausgenommen,
  solange ihr Pflegeort offen war; Issue #74 hat dieses Repo als kanonisch entschieden), `compileall`, Provenance,
  **zusaetzlich** bei vorhandenem GINO-Adapter: Installation von `torch==2.6.0` und
  `requirements-operator.txt` in einer isolierten CI-Jobumgebung, `neuraloperator==2.0.0`
  Versions-Check, dann `python -m unittest discover -s src/toolkit -t src/toolkit
  -p "test_gino_*_hex_v3.py" -v` (Adapter und, seit 2026-11-19, die Runner-Anbindung) inklusive echtem Forward,
  Backward, synthetischem Optimizerschritt und einem Lauf durch den Runner mit Resume (kein T1-Training). Fehlendes Backend => FAIL.
  Achtung: Abweichung von der noch nicht genehmigten D7-Preregistrierung, die
  `CI stays torch-only` vorsieht: siehe `docs/ADR/ADR-002-Phase1-GINO-required-gate-proposal.md`.
- **tests (cpu)** — Engine-Gate + Toolkit-Unit-Tests (1237, Stand 2026-11-29, Codex P2 #112 Rezept-Ganzzahlen; GINO nie datenparallel; main mit #113 nachgezogen; G4 gegen echtes Backend; GINO unter DDP auf gloo; Merge #111 + main; GINO durch den Runner; DDP v1.6 WP3; R14 Collective-Order; DDP v1.5 + Codex P2; R12 Phase 2 Selbstpruefung; R12 Verhaltensgraph; Mutationsstellen-Schnelltest; R8.1 Methoden-Schnappschuss; R8 Klassenidentitaet; NR-Transfer; DDP v1.3 Zustandsabgleich; HX102-03; nicht-endlicher Gradient DDP v1.2, Codex P2 #97, Nachpruefung #97, DDP v1.1, NR-03 best.pt-Pin + Codex-P2 EIO/Rekursion/FIFO, Mid-Epoch-Resume, Issue #82, DDP-Runner, Gesamtbericht 2026-10-27, Cross-Family GPT-6 R88..R98, R87-P2 Metadaten-Budget, Merge main/#83, Phase-1-Protokoll, Codex #80 @426c97f, Cross-Family-Befunde GPT-6 bis R86, Equalita R3/R4/R5) unter Branch-Coverage;
  danach die torch-freien FV-/Reference-Suites unter jedem portablen OpenBLAS-Kernel
  (`OPENBLAS_CORETYPE` Prescott/Sandybridge/Haswell/Zen, SkylakeX bei AVX-512), weil die
  CG-Stoppregel-Tests an der Rundung von BLAS-`ddot` haengen (2026-10-14). Das Spektral-Orakel (torch) bleibt ausserhalb: unter erzwungenem OPENBLAS_CORETYPE stuerzt es auf dem Runner ab (Exit 139, Haswell, 2026-10-16); seine CN-Toleranz ist stattdessen aus dem CG-Abbruch hergeleitet und lokal unter vier Kerneln gruen.

**Adapter-Ressourcenbudget (Wave19):** Vor kanonischer Gitterallokation werden
Arrayform, n und Dtype geprüft. Die GINO-Linie akzeptiert maximal n=512,
latent_resolution=128, hidden_channels=512, n_layers=16 und radius_factor=16.
Dies ist ein operatives Fail-Closed-Limit, **keine wissenschaftliche Modellgrenze**;
Erhöhungen benötigen Speicherbenchmark und versionierten Review.

## Struktur

```text
src/        Engine + Toolkit
scripts/    Gate-Skripte (engine_gate.py = exit-korrektes Engine-Gate)
spec/       Review/Audit (gehaertete Fassung)
results/    Gate-Logs
docs/ADR/   Architektur-Entscheide
SOURCES.md  Provenance: Quelle + SHA-256 + mtime je Datei
```

## Referenzen (fremde Verfahren — nicht Ergebnisse dieses Repos)

Der vollstaendige Referenz-Block mit Kontext steht in `src/hexantk_v3.py:44-68`.

- **[Li23]** Z. Li, N. Kovachki, C. Choy et al., *Geometry-Informed Neural Operator for
  Large-Scale 3D PDEs*, NeurIPS 2023, arXiv:2309.00583. — Ursprung von **GINO**.
- **[GINOT25]** Q. Liu et al., *Geometry-Informed Neural Operator Transformer*,
  ScienceDirect S0045782525009405 (Dez. 2025).
- **[GAOT25]** S. Wen et al., *Geometry Aware Operator Transformer*, arXiv:2505.18781.
  Die 2D-Default-Hyperparameter in `GAOTConfig` sind aus dieser Arbeit uebernommen;
  fuer 3D gibt es dort **keinen** validierten Default (siehe `src/hexantk_v3.py:847-855`).
- **[Sarkar25]** S. Sarkar et al., *Physics- and geometry-aware spatio-spectral graph
  neural operator* (piG-Sp2GNO / mGNO), arXiv Aug. 2025.
- Hex-FV-Stencil: Lee & Tien 2014 / Lee 2017 (`src/hexantk_v3.py:659`).

Die Herkunft jeder Datei (inkl. der in-repo gehaerteten Ableitungen) ist in `SOURCES.md`
mit SHA-256 gepinnt und mit `scripts/verify_sources.py` nachpruefbar.

## Verwandte Repos

`coworker-dde` haelt eine weitere Kopie der v3-Engine (die Kopien sind auseinandergelaufen;
welche kanonisch ist, entscheidet Issue #74);
`HQST`, `hex-hqst`, `u2-dualspec`, `u6-bifurcation` gehoeren zur selben Serie.
**Diese Repos sind privat und von aussen nicht erreichbar.** Oeffentlich zugaenglich ist
aus der Serie nur [`phi-hex`](https://github.com/marcohost33-maker/phi-hex).

---
*Coworker Research / Coworkerz | Repo-Anlage 2026-06-04*
