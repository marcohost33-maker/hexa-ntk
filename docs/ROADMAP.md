# ROADMAP — HexaNTK

Ehrliche Liste der naechsten Schritte und offenen Schuld. Reihenfolge = Prioritaet.
Status-Konvention: `[x]` erledigt (mit Evidenz) · `[ ]` offen · `[~]` bewusst zurueckgestellt.

## Blockiert

- [ ] **BLOCKED (2026-10-12), historisch (V1): Phase 0b I1, `hex-mms-tri`.** Bleibt als
  Negativ-Befund stehen; gilt fuer den V1-Vertrag weiter (Test `TestMmsI1V1Historical`).
  Abgeloest fuer den geltenden Vertrag durch I1 V2 (unter Erledigt). Text vom
  2026-10-12 vor E1012-07, unveraendert:
  Seit der CG-Loeser seine Stoppregel
  am wahren Residuum `||b - A x||` entscheidet (PR #61, `spec/HEX_FV_SOLVER_v1.md` Abschnitt 5),
  verfehlt `hex-mms-tri` I1 auf N=192: das wahre Residuum stagniert bei 2.34e-13 > 1e-13. Die
  Loeser-Decke von `hex-mms-tri` steht damit auf `comparison_only`, nicht mehr auf
  `verified_numerical_reference`; drei Tests sind absichtlich rot. **Phase 0 ist nicht gruen**:
  kein Lern-Backend und kein Phase-1-Lauf, bevor I1 entschieden ist. Die Schwelle 1e-13 ist
  unveraendert; eine V2 mit anderer Schwelle oder Residuumsberechnung ist ein Owner-Entscheid
  (E1012-07). Gemessen und verworfen: Residual Replacement mit beibehaltener Suchrichtung statt
  Neustart (N=96 und N=192 laufen dann bis maxiter, Spec Abschnitt 5).
  _Evidenz:_ `results/2026-10-12_pr61-hardening_local-gate.log`.

## Erledigt (verifiziert)

- [x] **"Nicht auswertbar" liest sich im Phase-1-Bericht nicht mehr wie "kein Vorteil gemessen" (2026-12-31).** Anlass: externe
  Durchsicht der Abdeckung (28 von 40 Zellen in `results/2026-12-30_phase1-design_reach.json`, nachgerechnet, 0 Abweichungen). Neu:
  `coverage` je Testset im Bericht (`spec/PHASE1_RUN_v1.md` Abschnitt 7d) und die ganze Regel neben jedem `claim = false` und jedem
  leeren Break-even der Entscheidungsdatei. Der Entscheidungs-Record trug `evaluable` und `reason` schon und ist unveraendert; keine
  Regel, Schwelle und kein Urteil geaendert, Vorregistrierung weiter DRAFT. Klarstellung in `spec/PHASE1_PROTOCOL_v1.md` Abschnitt 5: G1 bis G8 sind
  Modellkonfigurationen, je zwei unterscheiden sich nur in der Lernrate; dass auf N = 16 G2 im Zeitbereich liegt und G1 nicht, ist
  Messstreuung. _Offen:_ Die D5-Tabelle nennt Windows 10.0.26200, der Rechner meldet am 2026-12-31 10.0.26300; der registrierte Lauf
  wuerde so verweigert. _Evidenz:_ `results/2026-12-31_phase1-coverage_local-gate.log`.
- [x] **Ein Programm fuehrt Phase 1 aus, von den Daten bis zur Entscheidung (2026-12-30).** `scripts/run_phase1.py`,
  `src/toolkit/phase1_run_hex_v3.py`, Vertrag `spec/PHASE1_RUN_v1.md`. Vorher gab es alle Teile, aber nichts, das sie verband:
  Reihenfolge, "jedes Testset genau einmal", Budget, gescheiterte Laeufe und Fortsetzen nach einem Absturz waren Handarbeit.
  _Zwei Betriebsarten:_ `registered` ist gesperrt, solange die Vorregistrierung ein DRAFT ist, und bei anderer Maschine, anderen
  Versionen, unsauberem Arbeitsbaum, anderer Thread-Zahl oder einem Radius-Graphen mit Flips; `rehearsal` fuehrt denselben Code
  auf synthetischen Tensoren aus und schreibt kein Urteil. **Kein Modell wurde auf T1 angepasst oder ausgewertet; Status bleibt DRAFT.**
  _Gefunden dabei:_ (1) `decide_preregistered` gab unter einem DRAFT die Stufe `"preregistered"` aus; jetzt `"draft"`, der Status steht
  im Datensatz. (2) `torch.set_num_threads` erreicht NumPys OpenBLAS nicht; GINO und Vergleichsloeser haetten auf der D5-Maschine
  verschiedene Thread-Zahlen gehabt. (3) Der Runner ueberspringt einen Schritt mit nicht endlichem Verlust und laeuft weiter; die
  Vorregistrierung zaehlt so einen Lauf als gescheitert, das Programm bricht ihn jetzt ab. (4) Fuer die Aufloesungsachse war offen,
  welcher Digest unter ihrem Namen im Manifest steht (drei Gitter); jetzt festgelegt.
  _Offen fuer den Owner:_ `spec/PHASE1_RUN_v1.md` Abschnitt 9 (Kalenderzeit oder aktive Zeit im Budget; ob 24 h fuer die
  Messungen auf der D5-Maschine reichen: der Vergleichsloeser wurde dort nie gemessen, hier hochgerechnet 10 bis 11 h).
  _Widerlegt:_ die Vermutung, GINOs Latenz bestehe vor allem aus der Nachbarsuche; gemessen sind 3 bis 8 %.
  _Nachgebessert am selben Tag, nach Abgleich mit dem Text der Vorregistrierung:_ es fehlten der Genauigkeitsverlust je OOD-Achse (Abschnitt 1
  und 5; jetzt `ood_loss`) und die Torus-Referenzwerte neben dem Ergebnis (Abschnitt 2). Dazu: GINOs Latenz wird nach dem Vergleichsloeser
  noch einmal gemessen (Drift der Maschine); die Generalprobe prueft, dass sich eine Entscheidung speichern laesst; ein Codefehler
  mitten im Lauf kostet nicht mehr das Training, sondern wird als Abweichung mit Grund eingetragen; Akkubetrieb sperrt, Leerlauf-Schlaf ist
  unter Windows verhindert; die CI prueft das Programm unter Windows (`phase1-windows.yml`), vorher lief es nur unter Linux.
  _Gefunden durch den Windows-Lauf:_ dasselbe Training gab zweimal verschiedene Gewichte. torch addiert float32-Gradienten der
  Nachbarsuche parallel in zufaelliger Reihenfolge; das Training laeuft jetzt mit deterministischen Algorithmen (Kosten nicht messbar).
  _Evidenz:_ `results/2026-12-30_phase1-run_local-gate.log`, `results/2026-12-30_phase1-run_r2_local-gate.log`,
  `results/2026-12-30_phase1-rehearsal_full-n32.json`; 30 neue Mutanten.
  _Dritte Runde am selben Tag, Frage "was kann der Lauf ueberhaupt finden":_ GINO muss auf ID N = 32 unter 0,23 bis 0,24 % Fehler bleiben, auf N = 64 unter
  0,06 bis 0,07 %, auf N = 128 unter 0,02 %, auf dem Torus unter 0,2 %; auf N = 16 unter 0,9 %. Auf N = 16
  und auf ID N = 32 liegt GINOs Rechenzeit an der Kante des Loeserbereichs; dahinter steht H0 unabhaengig vom Fehler fest (Vorschlag: 128 und 256 Schritte). Das war vorher
  nirgends ausgerechnet. Die registrierte Schranke ist bei 30 % Seed-Streuung in 5,7 statt 2,5 % der Faelle zu niedrig; eine zweite steht jetzt daneben.
  Dazu: Neustart nach Absturz, zweiter Versuch bei gesperrten Dateien unter Windows, `--status`, `--verify`, Test des registrierten Zweigs
  als Ganzes. Entscheidung und Ablauf fuer den Owner: `docs/PHASE1_D5_ANLEITUNG.md`. _Evidenz:_ `results/2026-12-30_phase1-run_r3_local-gate.log`,
  `results/2026-12-30_phase1-design_reach.json`, `results/2026-12-30_phase1-design_front.json`, `results/2026-12-30_phase1-design_interval.json`; 18 neue Mutanten.
  _Vierte Runde am selben Tag, Angriff auf die Sperre:_ als Freigabe galten auch ein Datum, das es nicht gibt, ein Zusatz hinter dem Datum
  ("pending owner", "NOT binding") und eine Statuszeile im Codeblock oder Kommentar. Jetzt zaehlt nur die dritte Zeile der Datei, allein und genau in der
  vorgeschriebenen Form. Die T1-Daten pruefen die Freigabe selbst; vorher liess sich die Pruefung im Code umgehen (andere Datenquelle in einer Generalprobe,
  direkter Aufruf, Modus als eigene `str`-Klasse). GINOs Latenz nennt die Proben, an denen sie gemessen ist, und `--verify` vergleicht sie.
  _Evidenz:_ `results/2026-12-30_phase1-run_r4_local-gate.log` (Teil), `results/2026-12-30_phase1-run_r4_completion.log`; 12 neue Mutanten, 2 angepasst, alle getoetet.

- [x] **Elf offene Phase-1-Entscheidungen getroffen und eingetragen (Owner-Entscheid 2026-12-29, "ja zu allen").** Vorlage mit Begruendungen:
  `docs/PHASE1_ENTSCHEIDUNGSVORLAGE_2026-12-29.md`; datierter Vermerk: `spec/PREREGISTRATION_PHASE1_v1.md` Abschnitt 8. D4 mit Batch 10, D5 mit 72 h + 24 h,
  Durchsatz in Bloecken zu 100, 50 getimte Proben, E1b nur berichten, E1c nicht in v1, E2 = A, Trainingseinstellungen benannt, Klemmen der Interpolation,
  ABSTAIN nicht in v1. Nachtrag vom selben Tag (Owner: "ja"): GINOs Latenz auf denselben ersten 50 Testproben. _Code:_ `error_at_time` / `time_at_error` geklemmt (vorher gab ein Rundungsfall `advantage` gegen einen gleich schnellen, genaueren
  Messpunkt); `decide_preregistered` verlangt `timed_samples = 50` (vorher 1 bis 500) und GINO-Zeiten der Form `(50, 10)`
  (vorher ging auch eine einzelne oder eine billige Auswahl); `phase1_config_digest` bindet Rezepte aller Seeds und Modellkonfiguration. **Keine Freigabe**, Status bleibt DRAFT.
  _Evidenz:_ `results/2026-12-29_phase1-decision-memo_local-gate.log` Abschnitte F und G, `TestDecisions20261229`.

- [x] **Torus-Referenzwerte in der Vorregistrierung; keine reine Randbedingungs-Achse in v1 (Owner-Entscheid 2026-12-29).** Der Owner ist
  beiden Empfehlungen gefolgt ("deinen Empfehlungen nach ja"). (1) `spec/PREREGISTRATION_PHASE1_v1.md` Abschnitt 2 nennt neben dem Torus-Ergebnis den Fehler
  exakter Waermeleitung mit Nullrand (0.543) und ohne Randfluss (0.341), weil das Modell die Periodizitaet nicht als Eingabe bekommt und
  der Vergleichsloeser schon; Begruendung in Abschnitt 8. (2) Die reine Randbedingungs-Achse entfaellt in v1. Sinnvoll waere sie erst mit der
  Randbedingung in der Modelleingabe und Training auf mehr als einer; das waere eine andere Aufgabe als T1.
  Regeln, Schwellen und Testsets sind unveraendert, der Status bleibt DRAFT, D4, D5, E1b, E1c und E2 bleiben offen.
  _Evidenz:_ `TestTorusReferences` haelt die Zahlen an `results/2026-12-29_neumann-boundary-shift_r2.json` und die Zeilenverweise der Datei fest.

- [x] **Waermeleitung ohne Randfluss (Neumann) auf dem Dreieck, und was eine reine Randbedingungs-Achse messen kann (2026-12-29).**
  Die Vorregistrierung (D6) verschiebt den reinen Randbedingungs-Test auf eine v2; dafuer fehlte das Gitter. _Jetzt:_
  `hex_neumann_hex_v3.py` mit eigenem Gittertyp (`spec/HEX_NEUMANN_v1.md`), alle Randknoten, Zellen am Rand halb und an der Ecke ein
  Sechstel. Alle (N+1)(N+2)/2 Eigenwerte stimmen mit der geschlossenen Form auf 2e-15 (N = 3 bis 32); Ordnung 2 in Raum (auch bei
  variablem kappa) und Zeit. Der v1-Loeser, T1-Daten und die Vorregistrierung sind unveraendert.
  _Befund:_ GINO bekommt nur `u0` und die Knoten. Bei gleichem `u0` ist die Antwort fuer beide Randbedingungen dieselbe; ein auf
  Dirichlet exaktes Modell hat auf Neumann im Mittel den relativen Fehler 0.481 (`t_final` = 0.01), und bei keinem Modell liegen beide
  Mittelwerte unter 0.278. Der Test misst so den Abstand der Gleichungen, nicht das Modell (entschieden: nicht in v1, oben).
  _Korrigiert am selben Tag:_ hier stand 0.299 als Grenze fuer beide Mittelwerte. Das ist das Mittel der Grenzen je Probe; ein Modell darf
  aber auf manchen Proben die eine, auf anderen die andere Gleichung treffen. Richtig ist 0.278 (mit Optimalitaetsnachweis, 1000 Proben).
  _Auch die registrierte Torus-Achse:_ die Periodizitaet ist ebenfalls keine Eingabe. Exakte Waermeleitung mit Nullrand (wie im Training)
  hat dort im Mittel den Fehler 0.543, ohne Randfluss 0.341; der numerische Vergleichsloeser kennt die Periodizitaet.
  _Gefunden dabei:_ `relative_l2` und `relative_max` prueften ihr Gitter nicht und haetten auf diesem Gitter falsch gewichtet; jetzt
  wie `rel_h1` nur mit dem Fabrikgitter.
  _Grenzen:_ kein Robin, kein vorgegebener Fluss, keine Verfeinerungskurve, kein stationaerer Loeser; nicht an T1 angeschlossen.
  _Evidenz:_ `scripts/oracles/neumann_boundary_shift_oracle.py`, `results/2026-12-29_neumann-boundary-shift_r2.json`,
  `results/2026-12-29_neumann-layer_local-gate.log`; 23 neue Mutanten.

- [x] **Der Abbau einer gloo-Gruppe haengt nicht mehr; Haenger haben ein Zeitlimit (2026-12-29).**
  _Gefunden:_ In der vollen Mutationsprobe blieb ein unveraenderter Test fuer immer stehen (`TestNeverDataParallel`). Ursache ist ein
  Deadlock in torch: Der gloo-Thread braucht das GIL, um einen Tensor freizugeben; der Destruktor der Gruppe wartet mit dem GIL auf den
  Thread. torch behebt das ab 2.8 nur fuer `destroy_process_group` selbst. Lebt ein DDP-Modell laenger als die Gruppe, haengt auch 2.12.1.
  _Jetzt:_ `ddp_hex_v3.close_process_group()` (`spec/DDP_RUNNER_v1.md` Abschnitt 9), benutzt in den Tests und fuenf Orakeln. Der
  Baseline-Lauf der Mutationsprobe hat ein Zeitlimit (vorher nur die Mutanten), und jeder CI-Job hat `timeout-minutes` (vorher galten in
  `ci.yml`, `gino-smoke.yml` und `zizmor.yml` 6 Stunden).
  _Grenzen:_ Untergruppen aus `new_group` und NCCL sind nicht abgedeckt. `ddp_detail_isolation_probe.py` und die Crash-Matrix bauen
  weiter mit torch ab; dort beendet der Elternprozess einen Haenger nach einer Frist.
  _Evidenz:_ `scripts/oracles/gloo_teardown_gil_oracle.py`, `results/2026-12-29_gloo-teardown_torch26.json`,
  `results/2026-12-29_gloo-teardown_torch212.json`, `results/2026-12-29_gloo-teardown_local-gate.log`; 4 neue Mutanten.

- [x] **`rel_h1` ist eine Kantensumme: keine negative Energie, kein Rauschen, jeder Massstab (2026-12-29).**
  Loest die beiden Punkte zu `rel_h1` vom 2026-12-28; sie standen dort als Owner-Entscheid, der Merge ist dieser Entscheid.
  _Gefunden:_ `v . (L_h v)` hebt sich bei Feldern mit konstantem Anteil aus. Auf dem Torus wurden 54 von 192 Vorhersagen mit konstantem
  Fehler als "negative Energie" abgelehnt, die uebrigen bekamen bis zu 6e-8 statt hoechstens 2e-15; eine konstante Wahrheit 0,1 gab
  eine grosse Zahl statt `ValueError`. Felder bis 1e-162 gaben 0 oder "Null-Wahrheit", ab 1e160 `ValueError`.
  _Jetzt:_ dieselbe Groesse als `sum (v_i - v_j)^2 / sqrt(3)` ueber die Kanten, skaliert wie `rel_l2` und `rel_max`. Die Regel zur
  negativen Energie entfaellt (Spec Abschnitt 3). Auf den Feldern der Aufgabe aendert sich nur die Rundung (hoechstens 8e-16 relativ).
  _Evidenz:_ `scripts/oracles/h1_seminorm_rounding_oracle.py`, `results/2026-12-29_h1-seminorm-rounding.json`,
  `results/2026-12-29_h1-metric-and-replay_local-gate.log`; 8 neue Mutanten.

- [x] **#40 P3-4: die Angaben zu #36/#37 sind aus dem Repo nachgerechnet (2026-12-29).** "Mutationsprobe 11/11" und "600/600 bitgleich"
  gelten: `scripts/oracles/issue36_37_replay_oracle.py` stellt den Vergleich 6929097 gegen ff4041c aus der Git-Historie neu auf.
  600/600 Faelle gleich; alle 11 Mutanten rot, mit derselben Zahl fehlgeschlagener Tests wie im Log vom 2026-09-25.
  _Grenze:_ die Skripte der damaligen Sitzung fehlen weiter, Faelle und Mutanten sind nach dem Log neu geschrieben. Braucht die volle
  Historie (`git fetch --unshallow`), deshalb nicht in CI. _Evidenz:_ `results/2026-12-29_issue36-37_replay.json`.

- [x] **Randfaelle der T1-Metriken und der Zeitschrittverfahren getestet (2026-12-28).** Schrittzahl (0, -1, `True`, 1.5), Form (Spalte oder
  Stapel gegen ein Feld), eine Null-Wahrheit im Stapel, NaN und Unendlich auf jeder Seite, Felder um 1e-300 und 1e300. +8 Tests, vier erweitert.
  _Gefunden:_ `explicit_euler_heat` gab fuer endliche, sehr grosse Anfangswerte (ab 1e305 bei N = 64) NaN zurueck; jetzt `ValueError` wie bei
  Crank-Nicolson. Alle anderen Faelle waren richtig oder stehen schon als Owner-Entscheid unten (`rel_h1` ohne Skalierung; geloest 2026-12-29, oben).
  _Offen als Owner-Entscheid (umgesetzt 2026-12-29, oben):_ `rel_h1` erkennt auf dem Torus eine konstante Wahrheit nur, wenn die Rundung mitspielt (1.0 ist `ValueError`,
  0.1 gibt 1.5e7), und lehnt aus demselben Grund manche Vorhersage mit konstantem Versatz ab (N = 16, Versatz 1.0). Die Basis von T1 enthaelt
  die Konstante nicht; betroffen sind fremde Wahrheiten und Vorhersagen mit exakt konstantem Fehler.
  _Evidenz:_ `TestTimeStepperInputs`, `TestMetrics`, `TestResponses.test_invalid`.

- [x] **Eine Datei je Metrik, gleiche Tiefe auf jedem Rang, kein aliasender T1-Datensatz (2026-12-28).**
  _Engine:_ `Loss` nach `loss` hatte einen eigenen Bestwert, unter Windows und macOS aber dieselbe Datei; der zweite Name ist jetzt auf jedem
  Rang `ValueError` (Gross/Klein, Unicode-Normalform, unsichtbare Zeichen). Zustaende mit mehr als 200 Ebenen ebenso; vorher lehnte bei
  angehobenem Rekursionslimit ab 3000 Ebenen (Windows, Python 3.12) Rang 0 allein ab. _T1:_ `generate_dataset` lehnt ein Gitter ab, auf dem
  sich zwei Moden der Aufgabe an allen Knoten gleichen; alle Gitter der Spec bleiben erlaubt.
  _Grenzen:_ ein neuer Manager kennt weder Bestwert noch Namen eines alten Ordners und ersetzt dessen Datei. Offen als Owner-Entscheid:
  `rel_h1` hat anders als `rel_l2` und `rel_max` keine Skalierung (bei Feldern um 1e-162 kommt 0 statt 0,01 heraus); umgesetzt 2026-12-29, oben.
  _Evidenz:_ `results/2026-12-28_metric-files-depth-aliasing_local-gate.log`.

- [x] **JSON-Checkpoints der Engine: was geschrieben wird, kommt bedeutungsgleich zurueck (2026-12-26).**
  _Speichern:_ NaN und Infinity gingen als `NaN` und `Infinity` in die Datei, was kein JSON ist. Ein Zeichen jenseits von U+FFFF, das als zwei
  Surrogate im Text steht, kam als eines zurueck; als Schluessel fiel es mit einem anderen zusammen und ein Eintrag fehlte. Beides ist jetzt
  `ValueError` mit der Stelle im Zustand, auf jedem Rang, auch im Namen der Metrik; die vorhandene Datei und der gemerkte Bestwert bleiben.
  Ebenso auf jedem Rang abgelehnt: ganze Zahlen ueber 640 Stellen (2126 Bit; so viel liest jede Einstellung von Python, vorher scheiterte
  Rang 0 allein ab dem eigenen Limit), `epoch` und `global_step`, die keine ganze Zahl sind (1.5 wurde zu 1, "2" zu 2), und Metriknamen, die
  nicht ueberall Teil eines Dateinamens sind (`val/loss`, `a:b`, ueber 245 Bytes; `a/../../x` fuehrte aus dem Ordner).
  _Laden:_ `load_raw` lehnt doppelte Felder, nicht endliche Zahlen (auch `1e9999`), dieselben ganzen Zahlen und Zaehler und eine Datei ohne
  Objekt auf oberster Ebene ab und liest auf jeder Plattform UTF-8. Aeltere Dateien mit NaN, Infinity oder doppelten Feldern laden nicht mehr.
  _Kosten:_ Laden dauert je nach Form des Zustands das 1,2- bis 2,8-Fache; Speichern aendert sich kaum.
  _Evidenz:_ `results/2026-12-26_json-checkpoints_local-gate.log`.

- [x] **Engine nach coworker-dde spiegeln (Folge der JSON-Checkpoints 2026-12-26).** `src/hexantk_v3.py` hatte hier Blob c0a2ed6, in
  coworker-dde e17cd75. Dieselben Bytes dorthin uebernehmen (Issue #74), danach die Zeile „Engine-Spiegel“ in `AGENTS.md` nachziehen.
  Eigenes Repo, eigener PR, eigener Entscheid. **Erledigt 2026-12-26:** coworker-dde #65 ist gemergt (2bbb357), beide `main` tragen Blob
  c0a2ed6. _Evidenz:_ `results/2026-12-26_engine-mirror_local-gate.log`.

- [x] **Ueberlebende Mutanten gemessen statt nur gelesen (`operator_mutants.py --explain`), lokale CI-Kette selbst getestet
  (2026-12-25).** Kritische Durchsicht des eigenen Berichts zu #143. Dessen Satz, kein Ueberlebender verdecke eine fehlende Pruefung, war gelesen,
  nicht gemessen, und in Einzelfaellen falsch.
  _Werkzeug:_ `--explain` zeichnet auf, was die Tests aus dem Modul zurueckbekommen (Wert, Ausnahme, Argumente), mit und ohne Mutant, und
  trennt "ein Test sah einen anderen Wert und blieb gruen" von "kein Test sah einen Unterschied". Grenzen im Docstring; zwei
  unabhaengige Reviews (25 Befunde) eingearbeitet.
  _Gefunden:_ (1) `scripts/ci_local.py`, erstmals gemessen: 137 von 602 Mutanten lebten, weil kein Test `run_chain` ausfuehrte; die Kette
  haette mit einem roten Schritt gruen melden koennen. Jetzt 11, alle ohne anderes Verhalten. (2) Ein Unterlauf-Ausgang des CG-Loesers und
  die zweite Zustandspruefung von `ntk_trajectory` waren ungetestet. Der Code war in allen drei Faellen richtig.
  _Stand:_ 28 Dateien, 10 283 Mutanten, 309 leben: 17 mal sah ein Test einen anderen Wert (gelesen: Rundung, Startwerte von
  Selbstpruefungen, Werte, die nur auf allen Raengen gleich sein muessen), 268 mal sah keiner einen Unterschied (nicht als
  gleichwertig bewiesen), 24 mal lief die Stelle nicht im Testprozess. Der Runner ist mit allen seinen Tests gemessen (21 von 1315).
  _Evidenz:_ `results/2026-12-25_operator-mutants-explain_local-gate.log`, `results/2026-12-25_operator-mutants-4.json` (alle
  Ueberlebenden mit Messwert).

- [x] **Engine-Runde: `_raw`-Checkpoints, `load_raw`, `OperatorContext` (2026-12-25).** Die beiden offenen Engine-Punkte
  (Befund 2026-12-25 und NR-Sweep 2026-11-10) sind umgesetzt; der Merge ist der Owner-Entscheid dazu.
  _Speichern:_ `save_best_model_checkpoint_raw`, `save_last_model_raw` und `save_resume_raw` schrieben mit `default=str`: ein Tensor wurde zu
  seinem gedruckten Text (433 Zeichen statt 2000 Gewichte), der Bericht sagte `saved: True`. Bei der Arbeit daran gefunden und
  schwerwiegender: JSON macht aus den Parameternummern eines Optimizer-Zustands Strings; torch laedt ihn dann ohne Fehler, aber
  ohne Momentum. Jetzt `TypeError` mit der Stelle im Zustand, auf jedem Rang, bevor etwas gemerkt oder geschrieben wird.
  `save_resume_raw` prueft auch die Semantik auf jedem Rang.
  _Laden:_ `load_raw` hat keine Vorgabe fuer `expected_semantics` mehr; `None` ist der ausdrueckliche Verzicht (Muster SF-R46-01).
  _`OperatorContext.validate`:_ `boundary_mask` muss `bool` und 1D oder 2D sein, `edge_index` (2, E), ganzzahlig und in `[0, N)`; ein
  Index -1 haette still den letzten Punkt genommen.
  Runner und Toolkit benutzen diese Methoden nicht. _Evidenz:_ `results/2026-12-25_engine-round_local-gate.log` (jeder Fall vorher und
  nachher), Engine-Gate 51/51 und 26/26, 10 von 10 neuen Mutanten getoetet.

- [x] **Runner unter torch 2.12.1, Lauf mit jedem eingebauten Optimizer, Messung von Engine, Gate-Skripten und
  `phase1_protocol` (2026-12-25).** Kritische Durchsicht des Standes nach #141; gestapelt auf #142.
  _Runner (`spec/DDP_RUNNER_v1.md` v1.12), jeder Fehler unter torch 2.6.0 und 2.12.1 rot reproduziert:_ (1) `torch.compile` vor dem Import
  des Runners liess ihn jeden Optimizer, Scheduler und `GradScaler` ablehnen (0 von 43 Klassen zugelassen, jetzt 43). (2) Schon
  `torch.compiler.set_stance("default")` liess jeden weiteren Schritt ablehnen; umgekehrt fiel eine nachtraeglich veraenderte Stance nicht
  auf. (3) Zwei Luecken der Verhaltenspruefung: der Dynamo-Cache eines zugelassenen Wrappers und `param_groups` oder `state` in
  einer eigenen Container-Klasse. (4) `LBFGS` und `SparseAdam` stehen auf der Liste der zugelassenen Optimizer, brachen aber immer im
  ersten Schritt ab; ein Sparse-Gradient tat das mit jedem Optimizer. Alle drei werden jetzt mit Grund abgelehnt, die ersten beiden schon
  beim Bauen. Die uebrigen 12 eingebauten Optimizer trainieren, jetzt je Klasse getestet.
  _Testreihe unter torch 2.12.1:_ auf main zwei rote Tests (AdamW, behoben in #142; Praemisse "gloo nimmt keine komplexen
  Tensoren", gilt nur fuer 2.6.0), jetzt gruen.
  _Gates:_ `scripts/engine_gate.py` meldete unter `python -O` und `-OO` PASS, obwohl dann alle `assert` der Selftests und bei `-OO` auch
  die Doctests fehlen (0/0); jetzt rot. In `scripts/verify_sources.py` eine tote Funktion entfernt.
  _Gemessen mit `scripts/operator_mutants.py`, das jetzt auch Dateien ausserhalb des Toolkits nimmt (Ueberlebende vorher -> nachher):_
  `verify_action_pins` 30 -> 6 von 102, `verify_sources` 30 -> 3 von 117, Engine 14 der ersten 50 -> 9 von 346 (alles vor ihren eigenen
  Selftests), `phase1_protocol` 116 der ersten 939 -> 40 von 1345. Die uebrigen sind einzeln gelesen: ein Schalter, Grenzwert oder Hilfetext ohne
  Pruefwirkung, kein beobachtbarer Unterschied oder eine exakte Gleitkommagrenze.
  Der Code von `phase1_protocol` war richtig. Haeufigste Luecke: Tests verlangten bei einer Ablehnung nur die Fehlerklasse, so
  dass der zufaellige Fehler einer spaeteren Zeile genuegte und die Pruefung selbst fehlen durfte. Sie verlangen jetzt den Grund.
  Neu ist `src/toolkit/test_engine_hex_v3.py`; dabei zwei Fehler der Engine gefunden, behoben in der Engine-Runde (oben).
  _Geprueft und in Ordnung:_ `SOURCES.md` wurde auf main in der ganzen Historie nur verlaengert. Das Gate prueft das nicht selbst; es
  braeuchte dafuer die Historie, die der flache CI-Klon nicht hat.
  `scripts/ci_local.py` ist im Eintrag darueber gemessen. CUDA, NCCL und Windows nicht gelaufen.
  _Evidenz:_ `results/2026-12-25_torch212-engine-gates_local-gate.log`, `results/2026-12-25_operator-mutants-3.json`.

- [x] **AdamW nach `torch.compile` wurde im verteilten Lauf faelschlich abgelehnt (2026-12-24).** `torch.compile` setzt
  seinen Wrapper per `setattr` auf `_init_group` jeder Optimizer-Klasse. In torch 2.12.1 erbt `AdamW` die Methode von
  `Adam`; der neue Eintrag galt als fremde Aenderung (`AdamW._init_group (added)`). In torch 2.6.0 (CI-Pin) hat jede
  Klasse die Methode selbst, deshalb blieb es dort unsichtbar. Gefunden beim ersten Lauf der Suite unter Windows.
  Jetzt ist ein neuer Eintrag zulaessig, wenn er torchs Wrapper um genau die Methode ist, die die Klasse an dieser
  Stelle beim Import ausfuehrte (`spec/DDP_RUNNER_v1.md` v1.11), auch bei zwei Basisklassen. Ein Wrapper um eine fremde oder ueberschriebene Funktion bleibt abgelehnt.
  _Evidenz:_ `results/2026-12-24_adamw-inherited-wrapper.log`: Tests rot mit dem alten, gruen mit dem neuen Runner unter
  beiden Versionen, 5 von 5 neuen Mutanten getoetet. Die volle Mutationsprobe (618) wurde nicht wiederholt.

- [x] **Operator-Mutanten, zweiter Teil: elf Fehler in Runner, Checkpoint und Referenzfall behoben, Werkzeug mit Testauswahl
  (2026-12-24).** Durchsicht der am 2026-12-24 als offen genannten Module. Anders als im ersten Teil war der Code hier
  mehrfach falsch; jeder Fehler ist am Stand 942e790 rot reproduziert.
  _Runner (`spec/DDP_RUNNER_v1.md` v1.10):_ (1) Die Warm-up-Lernrate blieb in der Parametergruppe stehen: `warmup_steps=1`
  trainierte den ganzen Lauf mit 1 % der Rate, `warmup_steps=10` mit 90.1 %; ein rekursiver Scheduler (`CosineAnnealingLR`)
  rechnete von dort weiter. Die registrierte GINO-Rezeptur hat `warmup_steps=0` und ist nicht betroffen. (2) Nach einem dauerhaften Anstieg des
  Loss meldete der Spike-Detektor jeden weiteren Schritt und schrieb je einen Replay-Capsule mit dem ganzen Modell; jetzt folgt
  der Median, eine Folge von Spikes schreibt einen Capsule. (3) Capsules waren unbegrenzt: neu `max_replay_capsules`
  (Voreinstellung 20). (4) Der Operator-Kontext im Capsule war gedruckter Text statt Tensoren, auch der `OperatorBatchContext`
  aller Adapter. (5) Eine Vorhersage der Form `(B, 1)` gegen
  ein Ziel `(B,)` wurde still auf `(B, B)` erweitert: falscher Loss, falsches `val_nrmse` (2.97 statt 1.03 im Beispiel); jetzt `ValueError`.
  (6) Ein Batch-Sampler mit eigenem `set_epoch` (Buendeln nach Laenge) bekam den Aufruf nie: jede Epoche hatte dieselbe
  Reihenfolge. (7) Der Generator eines selbst mischenden Batch-Samplers fehlte im Checkpoint: ein Resume wiederholte die ersten
  Reihenfolgen, ohne Warnung. (8) `ReduceLROnPlateau` brach nach einer ganzen Epoche mit `TypeError` ab, vor jedem Checkpoint;
  jetzt `ValueError` beim Bauen.
  _Checkpoint:_ (9) Ein `min_delta` aus NumPy (`np.logspace`) machte `best.pt` fuer `weights_only=True` unlesbar. `best.pt` und
  `last.pt` werden jetzt vor dem Ersetzen zurueckgelesen; was der sichere Lader ablehnt, ersetzt keine lesbare Datei.
  _Referenzfall (`spec/REFERENCE_CASE_HEX_HEAT_TRI_v1.md` v1.1):_ (10) **Divergenz galt als Konvergenz.** Der aeussere Betrag in Celiks Formel
  gab einer Folge, deren Fehler je Verfeinerung um den Faktor 4 waechst, die Ordnung 2.0; C5 bis C8 bestanden, nur C9 fiel durch.
  Jetzt trennt `C6_monotone` nach dem Verhaeltnis der Aenderungen (Eca und Hoekstra: `R > 1` ist monotone Divergenz), und
  `C7_asymptotic_range` verlangt dasselbe vom groben Tripel.
  (11) NumPy-Zahlen in den Konfigurationen blieben stehen: float32-Rechnung, nicht serialisierbare Evidenz.
  Die drei registrierten Studien rechnen vorher und nachher byte-gleich.
  _Werkzeug:_ `scripts/operator_mutants.py` misst je Test, welche Zeilen er ausfuehrt, und startet nur die Tests, die den Mutanten
  bemerken koennen (ausfuehrende zuerst; dazu jeder Test, der einen Prozess startet oder den Quelltext liest; alle Tests bei Zeilen, die
  beim Import laufen). Ein Kill zaehlt nur, wenn dieselben Tests ohne den Mutanten gruen sind. Gegen den vollstaendigen Lauf geprueft: an 757 Mutanten von `reference_case` ging kein Kill verloren. Neu: `--recheck`,
  `--all-tests`, Fortschritt auf stderr; die Mutationsprobe nennt bei roter Baseline die fehlgeschlagenen Tests.
  _Gemessen (Ueberlebende vorher -> nachher):_ `failure_signature` 6 -> 0 von 14 (hatte keine eigenen Tests), `gino_adapter` 56 -> 8 von 293,
  `reference_case` 139 von 754 -> 27 von 760, `gino_training` 22 -> 3 von 223, `ddp` 32 -> 1 von 169, `runner` 20 von 1247 (vorher nicht
  vollstaendig gemessen: 119 in den ersten 750). Alle 59 sind einzeln durchgesehen: aequivalent oder eine exakte Gleitkommagrenze.
  Kein Test im eigenen Prozess hatte bis dahin geprueft, dass der Epochenbericht die Mittelwerte enthaelt (`*` statt `/` blieb gruen).
  _Lehre:_ In einem Lauf mit einem Rang stimmt jeder Rang mit sich selbst ueberein; Vereinbarungen zwischen Ranks prueft im selben Prozess
  nur ein Test, der die Antwort der Gegenseite vorgibt.
  _Negativ-Befund:_ Aequivalente Mutanten am Bytecode zu erkennen (Trivial Compiler Equivalence, in C 7 %) bringt in Python nichts: 0 von
  9024 Mutanten aus 26 Modulen uebersetzen in denselben Bytecode. Nicht eingebaut.
  _Offen (erledigt 2026-12-25, Eintrag oben):_ `phase1_protocol` (1345 Mutanten; seine Testdatei braucht 75 s je Lauf) ist nicht gemessen. CUDA, Windows und NCCL nicht gelaufen.
  _Evidenz:_ `results/2026-12-24_operator-mutants-2_local-gate.log`, `results/2026-12-24_operator-mutants-2.json`.

- [x] **Systematische Operator-Mutanten und sechs Luecken der Mutationsprobe (2026-12-24, Lehre aus Digi PR #67-72 "Eigene
  Mutanten messen nur die eigene Vorstellung").** Der Katalog in `scripts/mutation_probe.py` ist von Hand geschrieben: 545/545
  hiess nur, dass bekannte Fixes festgenagelt bleiben. Neu ist `scripts/operator_mutants.py`: alle Mutanten der ueblichen
  Operatorklassen eines Moduls, aus dem Syntaxbaum, in Wegwerf-Kopien des Repos. Kein Gate und keine Quote, weil
  aequivalente Mutanten nicht toetbar sind; ein Ueberlebender ist eine Frage.
  _Gemessen (19 Module, Ueberlebende mit den alten -> neuen Tests):_ `reference_spec` 70 -> 5, `preapproval_budget`
  107 -> 18, `abstain_gate` 68 -> 27, `hex_fv_solver` 83 -> 45, `heat_operator_task` 73 -> 22, `stress` 49 -> 4,
  `phase1_envelope` 45 -> 5, `param_ntk` 29 -> 6, `dataset_split` 23 -> 3, `linear_baseline` 20 -> 1, `ema` 4 -> 0,
  `checkpoint_integration` 99 -> 12, `benchmark` 92 -> 8, `ntk_trajectory` 64 -> 8, `spectral_audit` 61 -> 21,
  `resume_utils` 17 -> 1, `operator_adapter` 16 -> 2, `dataloader_utils` 8 -> 0, `warmstart_utils` 5 -> 1;
  zusammen 933 -> 189. Die schwersten Luecken, jeweils ohne einen roten Test im Modul: nRMSE und H1-nRMSE mit `*` statt
  `/`; ein Referenzfall mit fehlgeschlagener Raumpruefung wird VERIFIED; das Vorzeichen beider Budgetreserven der
  Phase-1-Kostenpruefung; `best.pt` mit `weights_only=False` geladen; der Checkpoint-Inhalt ohne `fsync` vor dem
  Umbenennen; EMA- und GradScaler-Zustand beim Resume als "restored" gemeldet, aber nicht geladen. In all diesen Faellen
  war der Code richtig, nur haette kein Test des Moduls einen Fehler gesehen.
  _Zwei echte Fehler im ABSTAIN-Gate behoben:_ `alpha_fraction("1e999999999")` baute vor der Ablehnung eine Zahl mit einer
  Milliarde Stellen (haengt; nur ueber ein direktes String-Argument, nicht ueber gespeicherte Records), `10**400` als
  epsilon warf einen rohen `OverflowError` statt `GateContractError`; ab 4301 Stellen scheiterte die Fehlermeldung selbst.
  _Probe gehaertet (je am alten Code reproduziert):_ bytegenaue Wiederherstellung (CRLF), SIGTERM stellt die Datei wieder
  her, Zeitlimit je Klasse (TIMEOUT zaehlt nicht als Kill), ueberlappende Fundstellen, Baseline verlangt einen echten
  Erfolg, eine nicht ladbare Testklasse ist INVALID statt KILLED. Ein Kill nur durch ERROR nennt den Ausnahmetyp: eine
  zufaellige Ausnahme belegt nicht, dass ein Test die Regel prueft. +216 Tests, Katalog 577.
  _Unabhaengiges Review vor dem Merge, drei Defekte am alten Stand reproduziert und behoben:_ Ctrl+C liess einen endlosen Mutanten von
  `operator_mutants.py` weiterlaufen, `--fresh` nach einem Zeitlimit dessen Kindprozesse; SIGTERM waehrend des
  Zurueckschreibens konnte die Quelldatei leer lassen. Ein vierter (ein Test haelt
  unter Windows seinen Ordner offen) ist aus dem Code erschlossen und behoben, unter Windows aber nicht gelaufen.
  _Offen:_ `phase1_protocol`, `runner`, `reference_case`, `gino_adapter`, `gino_training`, `ddp` und `failure_signature`
  sowie die Engine sind mit dem neuen Werkzeug noch nicht durchgesehen. Die 189 Ueberlebenden stehen im JSON;
  durchgesehen, aber nicht jeder einzeln als aequivalent bewiesen.
  _Evidenz:_ `results/2026-12-24_operator-mutants_local-gate.log`, `results/2026-12-24_operator-mutants.json`.

- [x] **Echter PR-#91-Replay lief nie in CI (2026-12-23, Lehre aus Digi PR #63 "Ausnahmen regelmaessig fragen: ist der
  Grund noch wahr?").** `test_r5_real_pr91_replay.TestRealCommit` (5 Tests: der dokumentierte Befehlsaufbau gegen den echten
  Commit 1a54cd8 der Vorregistrierungs-Linie) war mit `skipUnless(... 'shallow checkout')` in jedem CI-Lauf und in jeder
  lokalen Kette uebersprungen -- 5 der 25 Skips im GitHub-Job "tests (cpu)" auf main 1b1be36 (die anderen 20 haben
  einen wahren Grund und laufen anderswo: 16 GINO-Tests im `gate`-Job mit Backend, 2 im DETAIL-Schritt, 1 CUDA, 1
  PyYAML-Orakel lokal). Der Grund stimmte nicht: PR #91 wurde squash-gemergt,
  1a54cd8 ist nur von `refs/pull/91/head` erreichbar, also traegt ihn auch ein voller Klon nicht. Gemessen: nach
  `git fetch --no-tags origin 1a54cd8...` laufen alle 5 gruen (flacher Klon wie in CI: 0.7 s, 2.8 MB). Umgesetzt: die
  Klasse entscheidet in `setUpClass`; CI (`ci.yml` "tests (cpu)", `gino-smoke.yml` "stacked tests (cpu)") und
  `scripts/ci_local.py` holen den Commit per SHA (ohne `--depth`, das macht einen vollen lokalen Klon flach -- gemessen)
  und setzen `HEXANTK_REQUIRE_PR91_COMMIT=1`: ein fehlendes Objekt ist dort ein Fehler, kein Skip; jeder andere Wert als
  leer/0/1 wird abgelehnt. +5 Tests, darunter einer, der aus den Workflow-Dateien ableitet, dass jeder Job mit der
  Toolkit-Suite den Commit holt und verlangt. Gegenproben (flacher Klon ohne Abruf, Tippfehler im Wert, Workflow ohne
  Variable, Workflow ohne Abruf) alle rot aus dem richtigen Grund. Die uebrigen 3 Skips sind echt (2x nur unter
  `TORCH_DISTRIBUTED_DEBUG=DETAIL`, im Mehr-Rang-Schritt gelaufen; 1x CUDA).
  _Evidenz:_ `results/2026-12-23_pr91-replay-required_local-gate.log`.

- [x] **Conformal-ABSTAIN-Gate als Instrument (2026-12-21, PROPOSED, nicht Teil der Vorregistrierung).** Anlass: Input
  "Technische Gesamtpruefung NIGIN / HEXA-GENPIX" (2026-12-21), Abschnitt 3.5 / Stufe 2 schlug ein
  PhysicsNeMo-2.3-Gate "in hexa-ntk einbauen" vor. Geprueft und korrigiert statt uebernommen:
  `spec/ABSTAIN_GATE_v1.md`, `src/toolkit/abstain_gate_hex_v3.py` (numpy), 52 Tests, 21 Mutanten. Split-Conformal auf
  Gruppen-Maxima, Rang k = ceil((n+1)(1-alpha)) exakt, bei k > n verweigert; mehrere Scores als ein skalierter Score;
  Mondrian je Stratum; wahlweise ein Fall je Gruppe (Pro-Sample-Garantie); AURC als Mittel ueber Gleichstands-Ordnungen, E-AURC >= 0; Bericht je Stratum mit Abdeckung neben
  dem Risiko; Record mit allen Gruppen-Maxima, `from_dict` prueft Rang und Schwelle nach. Gemessen
  (`results/2026-12-21_abstain-gate-input-check.json`): PhysicsNeMo-2.3.0-`KNNScorer` bricht bei einer NaN-Zeile den
  ganzen Batch ab (ValueError) -- die Pro-Zeile-Maske des Inputs greift nie; unser k-NN weicht 1.8e-15 ab;
  `torch.quantile(k/n, "higher")` liest in 538/800 Rasterpunkten den (k+1)-ten Wert, `min(1.0, ...)` nimmt bei k > n
  still das Maximum (127 Punkte, Unterdeckung bis 0.49); Sample- statt Gebaeude-Kalibrierung: 19.8 % statt 9.25 %
  Fehlablehnung je ID-Gebaeude bei alpha = 0.10 (exakt 4/41 = 9.76 %; ein Fall je Gruppe: 9.97 % je Sample); Box-Test als Vereinigung +21.3 % ID-Ablehnung; `normalize=True`
  akzeptiert 88.5 % zehnfach skalierter Anfragen. PhysicsNeMo 2.3.0 verlangt torch >= 2.13.0 (Repo: 2.6.0), daher
  kein Import. Falsifiziert: "hexa-ntk enthaelt weder Crank-Nicolson noch OOD-Gates" (CN in `hex_fv_solver_hex_v3.py`
  und `spectral_audit_hex_v3.py`, OOD-Regime in `stress_hex_v3.py`, ABSTAIN-Urteile im Spektral-Audit; offen war nur
  ein Inferenz-Gate). Selbstpruefung: der eigene Erstentwurf schloss Gleichstandsbloecke am Ende ab und gab fuer
  Verluste (0, 1, 1) bei perfekter Ordnung E-AURC = -1/18 (Mutant M503 fand es, Regressionstest); ein Manipulations-
  test war nur ueber ein redundantes Feld rot (M495 ueberlebte zuerst, Test geschaerft). Nach der GPT-Nachpruefung
  von #138: ein Float-alpha wird als kuerzeste Dezimalzahl gelesen (0.3 = 3/10), gleiche Raenge wie Q-Forge; binaer
  gelesen lag der Rang in 256 von 19 800 Faellen (alpha 1..99 %, n 1..200) einen hoeher (konservativ).
  Variante im "Systemaudit Hausatelier und HEXA-GENPIX" (20:29) gemessen (Oracle Teil F): `quantile(0.99) * 1.5`
  auf Leave-one-out-Referenzwerten -- ungeskaliert 4.54 % statt 1 % Fehlablehnung (Geschwister bleiben Nachbarn),
  mit 1.5 dann 1.62 % je Gebaeude ohne festgelegtes alpha; uebernommen: Warnstufe ueber p-Werte, Feature-Vertrag.
  Haertung 2026-12-23 nach zwei Pruefungen an cd6a9da (interne Pruefung F1-F7, externer Patch), jeder Befund zuerst
  reproduziert: veraenderte Skala im Record nahm jeden Score an; mit anderem `normalize` bewertete Anfragen
  500/500 angenommen; Float-p bei Gleichheit und das alte Warnstufen-Rezept (NaN) widersprachen dem Gate; eine
  NaN-Schwelle und maskierte Eintraege wurden angenommen; fehlende Referenznamen schalteten die Leckpruefung ab.
  Jetzt: `record_digest` ueber ein geschlossenes Schema, Pflichtargument `scorer`, Stratum im Record,
  Vertragspruefung bei jeder Konstruktion, `from_split_record`, eine gemeinsame Entscheidungsfunktion. 94 Tests,
  100 % Zweigabdeckung des Moduls, 21/21 Gate-Mutanten einzeln KILLED; volle Mutationsprobe am neuen Kopf offen.
  Dritte Pruefung 2026-12-23 (zweite Instanz, an 4bfe971): die Haertung des Inhabers nachgemessen (94/94 Tests,
  100 % Zweige, Oracle bitgleich, 28 Gegenproben, 194 395 p-Wert-Zeilen ohne Abweichung). Befunde: (1) die
  Mutationsprobe las bei zwei gleich langen Mutanten in derselben Sekunde den Bytecode des vorigen (M495 lief
  M494s Code; 23 Paare gleicher Laengenaenderung im Katalog), jetzt ohne .pyc, mit Regressionstest und
  Negativkontrolle; (2) `record_digest` faengt nur Versehen -- jetzt `expected_record_digest` (aufbewahrter Digest,
  Vergleich in konstanter Zeit); (3) der k-NN-Kern haengt nicht mehr an numpys Summationsreihenfolge (Spalten
  nacheinander, k naechste exakt per `math.fsum`): bitgleich zu reinem Python, fuer jede Blockgroesse und jede
  Reihenfolge aus `np.partition`, 1.2-6.2x schneller, hoechstens 20 MiB Zusatzspeicher statt 34-45 MiB; (4)
  `KnnScorer` bereitet die Referenz einmal vor (eine Anfrage gegen 20000 x 64: 1.2 ms statt 39 ms). Gemessen
  (`results/2026-12-23_abstain-gate-benchmark.json`): exakte PhysicsNeMo-Variante in torch bleibt 3-9x schneller
  (4 Threads), Abweichung <= 4.4e-16. Eigene Fehler: im Bericht davor "umfassend" ohne Messung behauptet; erster
  Kern mit falscher Grenze beim Leave-one-out (13 Tests rot); M525 zuerst auf eine Stelle gezielt, die numpy 2.5.3
  zufaellig sortiert liefert (ueberlebte, Test mit einer absteigenden Partition und 16 Groessenordnungen ersetzt).
  98 Tests, 44/44 Gate-Mutanten KILLED. _Evidenz:_ `results/2026-12-23_abstain-gate-hardening_local-gate.log`.
  Danach die Befunde von Equalita (PRUEFUNG2 an 4bfe971, kein P0-P2, N1-N4 P3) und Gemini (Cross-Family, HX138-F1 bis
  F4) geschlossen: N1 eine Maske hinter `__array__` ging verloren (0.0 angenommen) -- jetzt verweigert, Eingaben als
  Basis-ndarray (F3); N2 unbenannte Gates unter vertauschten Schluesseln und ein benanntes Gate per `decide()` auf
  fremden Zeilen entschieden -- jetzt nennt jedes Mondrian-Gate sein Stratum, `decide(stratum=)` prueft es; N3 ein
  str-Enum-Label wurde zu "E.A" -- jetzt zaehlen die Zeichen (`str.__str__`), nur im str-Zweig, int-Labels bleiben
  heil (F1); N4 Test und Mutant fuer den Referenz-Vergleich; F4 alpha muss auch als float in (0, 1) liegen. F2
  (Record ohne Labels entscheidet) bleibt dokumentierte Grenze mit `from_split_record` und
  `expected_record_digest`. 103 Tests, 54/54 Gate-Mutanten KILLED, Katalog 539.
  Danach GPT (Pruefpaket Rev9): HX-01 P1 -- eine an `dataclasses.replace` uebergebene Liste blieb von aussen
  veraenderbar (`scales[0] = 10` liess die Schwelle 8 den Score 9 annehmen); jetzt kopiert jede Konstruktion die Felder
  in unveraenderliche Werte, Entscheidungs-Arrays sind schreibgeschuetzt. HX-02 (Maske hinter `__array__` bei
  `hard_reject`) war mit N1 schon geschlossen; GPTs sechs HX-Kontrollen bestehen. 104 Tests, 60/60 Gate-Mutanten,
  Katalog 545.
  _Evidenz:_ `results/2026-12-21_abstain-gate_local-gate.log`, volle Mutationsproben 506/506 an 8685694 und a7ba293
  (`results/2026-12-21_full-probe-abstain-gate.log`, `results/2026-12-21_full-probe-abstain-gate-float-alpha.log`).

- [x] **Laufstatistiken der Normierungsschichten beim Resume; exakte EMA unendlicher Puffereintraege (2026-12-18,
  dritte Runde zu #133, vor dem Merge von #135).** Selbstpruefung der zweiten Runde, gemessen auf fd02452: (1) ein
  Checkpoint mit NaN in `running_mean` wurde angenommen, der Lauf endete normal (im Trainingsmodus normiert BatchNorm
  mit den Batch-Statistiken), die EMA-Validierung meldete jede Epoche `val_loss=nan`, kein `best.pt`. (2) Beim
  Positivtest mit einer -inf-Maske (Form einer kausalen Attention-Maske) fiel auf: `create_ema_model`
  (`use_buffers=True`) macht die Maske ab dem zweiten Update NaN -- torch mittelt Parameter und Puffer mit einem
  `_foreach_lerp_`, `lerp(-inf, -inf, w)` ist NaN, je nach Gewicht auch `lerp(inf, 1, 0.01)` und `lerp(1, -inf, 0.5)`
  (torch 2.6.0 gemessen); jede EMA-Vorhersage eines maskierten Modells war NaN. Relevant fuer attention-basierte
  Operatoren (GINOT/GAOT), falls sie Masken als Puffer tragen. Umgesetzt: `_norm_running_stats` (BatchNorm,
  SyncBatchNorm, InstanceNorm mit Tracking; Modell und EMA; Lazy-Schichten ausgenommen) in der Resume-Pruefung; andere
  Puffer weiterhin nicht (die -inf-Maske ist legitim). In `ema_hex_v3`: Puffereintraege mit +/-inf auf einer Seite
  bekommen den exakten Wert von `decay * ema + (1 - decay) * model` (die unendliche Seite gewinnt, entgegengesetzte
  Unendlichkeiten und NaN bleiben NaN, decay 1 behaelt, decay 0 uebernimmt); endliche Werte bitgleich zu torch;
  Parameter bleiben bei torch (ein unendlicher Parameter stoppt den Lauf). Keine Upstream-Loesung gefunden (torch
  `AveragedModel` und timm ModelEmaV3 mitteln gleich). +10 Tests (2 `TestResumeStateFinite`, 8 `TestInfiniteBuffers`;
  ohne den EMA-Fix 8 rot), +17 Mutanten (Katalog 481), redundante Waechter vorher entfernt (sonst aequivalente
  Mutanten). Kosten (`results/2026-12-18_bench-finite-checks-v2.json`, mit 458 x 458 -inf-Maske): EMA-Update 4.3 ms
  gegen 2.7 ms reines torch (float32, Schritt 45.1 ms). Falsifiziert unterwegs: eine summenbasierte statt
  max-abs-Endlichkeitspruefung brachte unter Last keinen Vorteil (nur relativ gemessen, nicht uebernommen).
  Nachgezogen nach dem Codex-Review an bdde232 (P2, verifiziert): mit `broadcast_buffers=False` ueberschreiben die
  rank-eigenen Puffer des Mid-Epoch-Datensatzes den geprueften Zustand; ein NaN in `running_var` von Rank 1 lief auf
  beiden Ranks durch (gemessen, 2-Rank-gloo). Jetzt im abgestimmten Resume geprueft (`spec/MID_EPOCH_RESUME_v1.md`
  v1.1): +2 Tests (Weltgroesse 1 mit Positiv-/Negativkontrolle, 2-Rank-Szenario), +4 Mutanten (Katalog 485), M166 auf
  eindeutigen Kontext umgezielt.
  _Evidenz:_ `results/2026-12-18_resume-finite-133_local-gate.log`.
- [x] **Resume prueft den geladenen Zustand auf Endlichkeit; DDP-Beleg und Kostenmessung (2026-12-18, zweite Runde zu
  #133).** Selbstpruefung von #134 fand drei Luecken. (1) **Resume ohne Endlichkeitspruefung**, gemessen auf `main`
  523568c: ein float32-Checkpoint mit `exp_avg_sq = inf` wurde angenommen, das Gewicht blieb bis zum Ende eingefroren,
  der Lauf endete normal und schrieb neue Checkpoints; ein float16-Checkpoint fiel erst nach dem naechsten Schritt auf,
  mit einer Meldung, die diesem Schritt die Schuld gab. (2) **`Optimizer.load_state_dict` castet den Zustand auf den
  Parameter-dtype** (torch 2.6.0, ausser `step`): ein endlicher float32-Zustand 1e5 ist in float16-Parametern vor jedem
  Schritt inf -- ein zweiter Weg zum eingefrorenen Gewicht, den keine Pro-Schritt-Pruefung rechtzeitig sieht. (3) Die
  DDP-Aussage von v1.8 war unbelegt. Umgesetzt: `HexTrainingRunner._check_resumed_state_finite` direkt nach dem Laden,
  jeder dtype, Gewichte + EMA-Gewichte + jeder Optimizer-Zustand, `NonFiniteParameterError` /
  `NonFiniteOptimizerStateError` mit Checkpoint-Pfad und Eintraegen, vor jedem Trainingsschritt; Schalter
  `check_finite_params`; Puffer bewusst nicht (eine -inf-Maske ist legitim); unter DDP Teil des abgestimmten Ladens.
  Gemeinsame Hilfsfunktionen `_optimizer_state_entries` / `_non_finite_state_labels`. +5 Tests
  `TestResumeStateFinite` (4 rot gegen 523568c, 1 Fehler dort: Methode fehlt), +2 DDP-Tests Weltgroesse 1 (Zustandsfehler
  pro Schritt ohne Checkpoint; Resume-Ablehnung im abgestimmten Laden), +7 Mutanten (Katalog 464), M170/M172 umgezielt.
  `spec/DDP_RUNNER_v1.md` v1.9. **Kosten jetzt per Skript im Repo** (`scripts/bench_finite_checks.py`, Ergebnis
  `results/2026-12-18_bench-finite-checks.json`; CPU 4 Threads mit AVX512-FP16, 10.5M-Parameter-MLP, Adam, Batch 64,
  Median aus 30): float32-Schritt 40.1 ms, Parameterpruefung 9.4 ms (23 %), Zustandspruefung 0.007 ms; float16-Schritt
  28.4 ms, Parameterpruefung 8.3 ms (29 %), Zustandspruefung 16.2 ms (57 %); Resume-Pruefung einmalig 33 ms. Die
  gewaehlte `_foreach_norm`-Form ist die schnellste von drei exakten (pro Tensor `isfinite().all()` 17.7 ms,
  `isfinite(cat)` 58.0 ms). Eigener Messfehler unterwegs: die erste Fassung des Benchmarks skalierte die Gewichte mit
  0.05, die Aktivierungen liefen in den Denormal-Bereich (float32-Schritt 178 ms statt 40 ms) -- das Skript prueft jetzt
  Ausgabe und Gradienten und bricht bei einem entarteten Netz ab. Owner-Option, nicht umgesetzt: inf/NaN in
  Exponentialmittel-Zustaenden ist klebrig (`beta * inf + x = inf`), eine Pruefung alle N Schritte plus vor jedem
  Checkpoint-Schreiben haelte Checkpoints sauber bei hoechstens N eingefrorenen Schritten (gilt nicht fuer
  ueberschriebene Zustaende wie LBFGS/Rprop). Keine Regel, keine Schwelle, keine Zeile der Vorregistrierung geaendert.
  _Evidenz:_ `results/2026-12-18_resume-finite-133_local-gate.log`.
- [x] **Optimizer-Zustand bei float16-Parametern exakt geprueft (2026-12-18, Issue #133).** Gemessen auf `main`
  c5ff9f9 (torch 2.6.0, CPU): float16-Gewichte, Adam, Gradient 9000 -- die Norm (in float32 akkumuliert) ist
  endlich, das Norm-Gate laesst den Schritt durch, `exp_avg_sq` wird inf, das Gewicht bleibt fuer den Rest des
  Laufs auf seinem Startwert, `last.pt` und `resume_last.pt` werden geschrieben. Weder das Norm-Gate noch
  `_check_parameters_finite` sieht das. **Die im Issue empfohlene Option A (Konstruktionspruefung mit Schwelle
  `grad_clip_max_norm > 255`) ist durch Messung falsifiziert und nicht umgesetzt:** Adams L2-Weight-Decay addiert
  `wd * p` nach der Klemmung; mit der Standard-Klemmung 1.0, `wd = 0.5` und `p = 20000` entsteht derselbe
  inf-Zustand. Die Aussage des Issues "float16 mit Klemmung <= 255 ist sicher" gilt also nur ohne L2-Weight-Decay
  (AdamW, entkoppelt, ist nicht betroffen). RMSprop (`square_avg`) und AMSGrad (`max_exp_avg_sq`) frieren genauso
  ein; SGD mit Momentum laeuft in die Gewichte ueber und wird von der Parameterpruefung gesehen. Umgesetzt ist
  deshalb die exakte Pruefung am Zustand selbst (Option B, aber nur dort, wo sie noetig ist):
  `HexTrainingRunner._check_optimizer_state_finite` prueft nach jedem angewandten Schritt jeden
  Gleitkomma-Tensor in `optimizer.state` (auch in Listen und verschachtelten Dicts), wenn der Optimizer einen
  float16-Parameter fuehrt, und wirft `NonFiniteOptimizerStateError` vor EMA-Update und Checkpoint; unter DDP ein
  gehaltener Fehler wie die Parameterpruefung, kein neuer Kollektiv-Aufruf, kein neues Konfigurationsfeld
  (Schalter bleibt `check_finite_params`). Fuer float32/float64/bfloat16 begrenzt die endliche Norm jedes
  Gradientenquadrat im Wertebereich des Zustands; dort kostet die Pruefung einen dtype-Vergleich je
  Parameter-Tensor (gemessen 0.007 ms gegen 8.8 ms der Parameterpruefung, 10.5M-Parameter-MLP), mit float16
  18.3 ms gegen 8.2 ms. Die Norm-Pruefung beider Checks liegt jetzt in einer gemeinsamen Funktion `_all_finite`.
  `spec/DDP_RUNNER_v1.md` v1.8 (Abschnitt 3.7). +8 Tests (`TestOptimizerStateFinite`, mit Negativkontrolle
  "ohne Pruefung endet der Lauf und das Gewicht ist eingefroren"), +10 Mutanten (Katalog 457), M165 auf
  `_all_finite` umgezielt. Nicht abgedeckt, dokumentiert: ein float32/float64-Zustand, der ueber den
  Weight-Decay-Term ueberlaeuft (braucht `|wd * p|` um 1.8e19); CUDA nicht gemessen. Nebenbefund (bestehendes
  Gate, gemessen): reines float16 mit Adams Standard-`eps = 1e-8` (rundet in float16 auf 0) liefert bei
  Gradienten unter etwa 8e-3 sofort inf/NaN-Gewichte -- das stoppt die Parameterpruefung; unterstuetzter Weg
  bleibt AMP mit float32-Mastergewichten. Eigene Fehler dieser Runde: (1) Empfehlung A im Issue ohne
  Weight-Decay-Fall ausgesprochen; (2) die erste Fassung wiederholte die Norm-Zeile der Parameterpruefung, M165
  waere damit STALE gewesen (volle Probe exit 2) -- vor dem Lauf durch eine statische Eindeutigkeitspruefung aller
  457 Mutanten gefunden. Keine Regel, keine Schwelle, keine Zeile der Vorregistrierung geaendert.
  _Evidenz:_ `results/2026-12-18_optimizer-state-133_local-gate.log`.
- [x] **NaN-Gates der Engine und der Identitaetspruefung exakter Eingaben (2026-12-17, Issues #129 und #130).**
  Waechter der Form `x < schranke` lassen NaN durch (jeder Vergleich mit NaN ist False). Vor dem Fix gemessen
  (Engine `src/hexantk_v3.py`, Blob 7b2c475): `BestCheckpointPolicy(min_delta=nan|inf|True)` angenommen, NaN und
  inf blockierten danach jedes neue Bestes; eine NaN-Metrik als erste Beobachtung wurde selbst das Beste (in
  `best_loss.json` geschrieben) und blockierte alle spaeteren; `GAOTConfig` nahm `vit_depth`, `vit_heads`,
  `vit_hidden_dim`, `geometry_embed_dim` = NaN/inf/2.5/True an, `patch_size=True`, ein leeres oder
  nicht-positives Latent-Gitter (`(0, 32)` und `(-4, 32)` bestanden die Teilbarkeitspruefung) und bool-Radien;
  `OperatorContext.validate(GAOT)` ueberging NaN-Koordinaten still (`diam > 0` False) und liess inf durch. Jetzt
  (Spiegel des Toolkit-Fixes von #40): `min_delta` endlich, reell, >= 0, kein bool (ValueError);
  `save_best_model_checkpoint_raw` prueft die Metrik als erste Anweisung, auf jedem Rank und vor jeder
  Zustandsaenderung (ValueError); GAOT-Ganzzahlfelder und Latent-Gitter-Eintraege ganze Zahlen >= 1 (TypeError
  fuer NaN, inf, 2.5, 8.0, True; ValueError unter 1; numpy-Ganzzahlen gelten), Gitter nicht leer, Radien reell
  und kein bool; ein nicht-endlicher Durchmesser faellt geschlossen aus. Verhaltensaenderungen: `min_delta="x"`
  wirft ValueError statt TypeError; ganzzahlige Floats wie `8.0` sind fuer GAOT-Ganzzahlfelder nicht mehr
  zulaessig. Die Metrik-Annahme bleibt die des Toolkits (`float(value)`, also auch `"0.5"` und `True`) -- eine
  Verschaerfung betrifft beide Kopien und ist eigene Arbeit. #130 (`phase1_protocol_hex_v3._check_exact_input`):
  endliche Koeffizienten mit wechselndem Vorzeichen 1e308 laufen in der Moden-Summe ueber (inf - inf = NaN);
  `deviation > band` war False, die Identitaetspruefung liess das Feld durch, und erst der Loeser meldete
  "u0 must be finite" fuer ein endliches u0. Jetzt die negierte Form `not deviation <= band`; fuer endliche
  Abweichungen identisch, die registrierten Orakelberichte (an ihre Commits gebunden, `_source_revision`)
  bleiben unberuehrt. Provenance geprueft: kein Orakel und kein Test bindet die Bytes des Moduls, nur
  `SOURCES.md` (neue Zeile). Tests 1646 (+7 `TestEngineNanGates`, +1 in `TestRefinedBaselineCurve`), Mutanten 447
  (+17 Engine, +1 Identitaetspruefung, +4 fuer die Split-Waechter aus #128, die keinen Revert-Nachweis hatten;
  M191 auf die neue Form umgezielt), jeder einzeln KILLED durch seinen benannten Test; volle Probe an 5610999:
  447/447 KILLED, Baseline gruen, exit 0, 103 min (`results/2026-12-17_full-probe-nan-gates-129-130.log`). Eigener
  Fehler: CI-Gate rot an 5610999 (ruff E501 in fuenf neuen Mutantenzeilen), behoben in 0eef9f3, Katalog
  inhaltsgleich. Lokale Kette an 0eef9f3: 20/20 Schritte gruen (4 stateful-loader-Schritte nach Installation des
  torchdata-Pins nachgeholt). Falsifiziert (Bericht
  R2-Reaudit, "Adam-Zustand kann inf werden, Parameter bleiben endlich"): im Runner laeuft das Norm-Gate vor
  jedem Optimizer-Schritt; jedes `g_i^2 <= ||g||^2` ist dann endlich, und ein ueberlaufendes `||g||` ist selbst
  inf und ueberspringt den Schritt (torch 2.6.0 auf CPU gemessen: `clip_grad_norm_` liefert inf fuer `g = 1e20` in fp32,
  auch mit `max_norm=inf`; die Quadratsumme laeuft in der Genauigkeit der Gradienten). **Korrektur 2026-12-18
  (Issue #133): die Falsifikation war zu breit.** Sie gilt fuer fp32-, fp64- und bf16-Parameter und fuer fp16 mit
  `grad_clip_max_norm <= 255` (Default 1.0). Fuer fp16-Parameter wird die Norm in fp32 akkumuliert und bleibt
  endlich, `exp_avg_sq` liegt aber in fp16: `g = 9000` gibt Norm 9000, `exp_avg_sq = inf`, der Parameter friert
  still ein (endlich, Update 0). Mit grosser oder abgeschalteter Klemmung ist der Bericht fuer fp16 damit
  bestaetigt; Optionen A/B/C dort, Owner-Entscheid. N5 (log-log-Interpolation hebt die Front an) war bereits umgesetzt: `refinement_sensitivity`
  berichtet `attained_points` (e_best(t) = min{e_i : t_i <= t}) und `block_envelope` (Front je Block), PR #116/#118.
  Spiegelung erledigt (2026-12-18): coworker-dde #58 traegt denselben Blob c22affb (coworker-dde main 1d2e5a0,
  hexa-ntk main 81d980d; per git-Blob beider `main` gemessen, AGENTS.md). Evidenz:
  `results/2026-12-17_nan-gates-129-130_local-gate.log`.

- [x] **Mutationsprobe: Baseline meldet uebersprungene Zieltests (2026-12-10, Befund aus der vollen Probe des
  Orakels v5).** Ein uebersprungener Test besteht. Die volle Probe an 07326c2 lief ohne das optionale Backend
  `neuraloperator` 84 Minuten und meldete dann M418 SURVIVED (419/420, exit 1): sein erwarteter Test
  `TestRealBackend.test_every_built_gino_refuses_data_parallel` wurde nie ausgefuehrt; mit Backend 2.0.0 (wie im
  CI-Job `gate`) war derselbe Mutant einzeln KILLED durch genau diesen Test. Jetzt liest `check_baseline` je
  Zielklasse den Lauf mit dem TestProgram von `python -m unittest` und eine JSON-Zeile mit den ganz
  uebersprungenen Tests und ihren Gruenden (`baseline_red`): rot, wenn ein erwarteter Test eines Mutanten
  uebersprungen wurde, alle Tests einer Klasse uebersprungen wurden, ein Test rot war (der Lauf endet dort
  immer mit exit 0) oder der Bericht fehlt; ein Skip in einem einzelnen Subtest zaehlt nicht. Ohne Backend
  gemessen: `TestRealBackend` rot mit dem Grund aus dem Skip, exit 3 vor dem ersten Mutanten statt eines
  falschen SURVIVED; mit Backend gruen. +3 Tests in `test_hex_timestep_contract.py`, +5 Mutanten (je einer pro
  Waechter, je einzeln KILLED durch ihre benannten Tests), Katalog 425. Volle Probe an eca078d mit Backend:
  425/425 KILLED, Baseline gruen, exit 0, 74 min (`results/2026-12-10_full-probe-e1d-pilot-v5.log`; der erste
  Lauf ohne Backend: `results/2026-12-10_full-probe-e1d-pilot-v5_without-backend.log`). Lokales Gate:
  `results/2026-12-10_e1d-pilot-v5_local-gate.log`, PR #125.

- [x] **ADR-003 E1d, Folgepunkt des Entscheids A erledigt (2026-12-10): Messlauf mit mittleren Zeiten, Orakel v5
  (keine Regel, keine Schwelle, keine Zeile der Vorregistrierung geaendert; B3 neu bewerten blieb beim Owner -- seit
  E1210-01 vom 2026-12-10 entschieden: E1d bleibt A, Punkt weiter unten --,
  offener Punkt unten).** Die vier Laeufe vom 2026-12-04 mit denselben Argumenten noch einmal gemessen, jetzt mit
  `mean_wall_time_s` je Punkt (Orakel v4 an `main` b447e39, gebunden, 26 Kurven, alle `passed`,
  `results/2026-12-10_e1d-pilot-v4_*.json`); Datensatz-Digests, jeder Fehler bitgleich und die Fronten gleich wie
  am 2026-12-04. Der erste Versuch von Lauf (a) endete am Job-Zeitlimit und lief teils neben Nebenarbeiten; er
  zaehlt nicht (Log behalten), Lauf (a) ist ungestoert ganz neu gemessen. Mittel/Median je Punkt 0.926-1.160,
  an den Frontpunkten der Sehnen zwischen den Bloecken 0.956-1.089. Orakel v5
  (`results/2026-12-10_e1d-pilot-v5_*.json`, alle an 5607db7 gelesen): B3 gegen die beste Mischung der zwei
  Nachbarpunkte bei ihren gemessenen Mitteln (Item 10, Zeitbudget) und gegen die konvexe Huelle aller 14 Punkte
  (Item 11), je als Teil des B3-Bands, an der registrierten Sehne gekappt, die Tiefe darunter getrennt.
  Ergebnis: 49.4-61.8 % (Dreieck) und 59.9-75.0 % (Torus) des Bands liegen ueber der Mischung der Nachbarpunkte
  (Annahme Mittel = Median auf denselben Laeufen: 55.3-61.7 / 60.5-78.0 %); Seed 1 zweimal gemessen: bei
  gemessenen Mitteln bis 11.3 Prozentpunkte Unterschied, bei Mittel = Median bis 2.2. Ausserdem CF-P2 (Review
  1e3fa243 Teil 3): ob ein Bericht ohne Mittel gelesen werden darf, entscheidet eine geschlossene Menge der vier
  Messungen vom 2026-12-04 (sha256 der LF-Bytes) und eine Glied fuer Glied verifizierte `reread_of`-Kette, nicht
  mehr das Schema-Etikett. Eigene Fehler vor dem Merge korrigiert (zwei CI-Runden; Bandanteil ungekappt: das
  6.4-fache des Bands bei Seed 3, Torus 16). Tests 1578, Mutanten 420 (mit der Probe-Baseline danach 1581 und 425/425 in der vollen Probe), lokales Gate
  und CI im Gate-Log. Evidenz: `results/2026-12-10_e1d-pilot-v5_local-gate.log`, ADR-003 E1d (Nachtrag
  2026-12-10), `spec/PHASE1_PROTOCOL_v1.md` 5b (Amendment 2026-12-10), PR #125.

- [x] **ADR-003 E1d, Folgepunkt des Entscheids A (2026-12-05): mittlere Zeiten neben den Medianen (Instrument,
  nichts neu gemessen, keine Regel geaendert).** `CostAccuracyPoint` traegt jetzt `mean_wall_time_s`, das
  arithmetische Mittel ueber dieselben getimten Aufrufe wie `median_wall_time_s` (ohne Default, wie die Felder
  davor); die Entscheidung liest es nicht, der Entscheidungs-Record traegt es nicht (`_POINT_NOT_IN_RECORD`,
  Record-Format unveraendert). Das Orakel `e1d_refinement_sensitivity_pilot.py` (Schema v4, v1-v3 weiter lesbar)
  speichert es je Punkt und gibt je Fall die Spanne Mittel/Median (`mean_wall_times`); eine v4-Messung ohne
  endliches positives Mittel in jedem Punkt besteht ihre Pruefungen nicht, auch beim Wieder-Lesen (ob die
  Pruefung greift, entscheidet das Schema des Berichts, nicht die Punkte: Selbstpruefung des eigenen Waechters,
  ein v4-Bericht ganz ohne Mittel haette sonst als v1-v3 gegolten und bestanden; Codex P2 auf #122: die
  Ausgabe eines Wieder-Lesens traegt die Mittel-Pflicht ihrer Messung in `mean_wall_times_required`, damit ein
  wieder gelesener v3-Bericht wieder lesbar bleibt, eine direkte v4-Messung kann sich davon nicht befreien). Tests gegen von Hand gerechnete
  Fixtures (kubische Uhr: Mittel 45 / 279 neben Median 37 / 271; sechs Dauern ueber zwei Proben, Mittel 126,
  Median 94; im Orakel 370 / 2710 neben 274 / 2614) und eine Negativkontrolle (Erzeuger ohne Mittel -> Orakel
  `passed = false`). Offen: der Messlauf selbst und danach die Neubewertung von B3 (Owner).
  Evidenz: `spec/PHASE1_PROTOCOL_v1.md` Abschnitt 2 (Tabelle) und 5b (Nachtrag 2026-12-05).
- [x] **ADR-003 E1d-Pilot, Orakel v3: Abstand zur Anhebung, Mischungslinie, Huellkurve mit eigenem Bereich
  (2026-12-05, Linux-Container, Python 3.12.3, torch 2.6.0+cu124 auf der CPU, numpy 2.5.3; PR #118).** Fast alle
  offenen Punkte dieser Roadmap sind Owner-Entscheide; dieser Schritt schaerft die Grundlage fuer den naechsten
  (E1d = A / B1 / B2 / B3 / C), ohne ihn vorwegzunehmen. Nichts neu gemessen, keine Regel geaendert: die vier
  Messdateien vom 2026-12-04 (26 Kurven) sind mit dem erweiterten Orakel neu gelesen, gebunden an 69f392a, alle
  `exit 0`, Fronten und Kartenzahlen unveraendert (`results/2026-12-05_e1d-pilot-v3_*.json`).
  (1) **Abstand zur Anhebung im Orakel statt im Einmal-Skript** (`lift_margin`), gleiche Zahlen: Anhebung erst bei
  um Faktor 2.57-6.62 billigerem `k = 2`; dazu das Kostenverhaeltnis der Maschine (1.9-10.6). (2) **Mischungslinie**
  (Websuche: Erreichbarkeit der ROC-Konvexhuelle durch zufaellige Kombination, Scott/Niranjan/Prager 1998, Provost/
  Fawcett 2001; auf Zeit-Fehler-Kurven uebertragen): eine Mischung zweier gemessener Konfigurationen erreicht im
  Mittel die Gerade zwischen ihren Punkten, die registrierte log-log-Sehne liegt darunter. 37-47 % des gemessenen
  Bands liegen auch unter der Mischungslinie der zwei Nachbarpunkte, 53-63 % darueber. (3) **B3 gegen die
  Mischungslinie:** 55-62 % (Dreieck) bzw. 59-78 % (Torus) des Bands, das die Blockhuellkurve zwischen den Bloecken
  wendet, liegen ueber der Mischungslinie, wenn mittlere Zeit = gespeicherter Median; dort wuerde B3 `advantage`
  lesen, obwohl eine Mischung der zwei Nachbarpunkte im Mittel genauer und gleich schnell waere. Laege jede
  mittlere Zeit 5 / 10 / 25 % ueber dem Median, waeren es auf dem Dreieck 49-56 / 43-51 / 30-41 %: "mehr als die
  Haelfte" haelt dort nur ohne Schiefe der Zeiten. (4) **Huellkurve mit eigenem Bereich gemessen statt geschaetzt:** 96-873 weitere Zellen je
  Karte gegen 0-9 im registrierten Bereich; die Zahl misst das Kartenfenster. Grenzen: die Gerade gilt fuer
  Mittelwerte, registriert ist ein Median, unter dem eine Mischung gar kein sinnvoller Vergleich ist; Mischungen
  gehoeren nicht zur registrierten Familie; Pilotdaten. **Unabhaengige Gegenpruefung** (eigene Nachimplementierung
  aus den gespeicherten Punkten, alle gespeicherten Zahlen und Bereiche reproduziert) fand an der ersten Fassung
  (7b399bb): eine falsche Aussage ("weder ein Messpunkt noch eine Mischung" gilt nur fuer Nachbarpunkte; in 3 von
  26 Kurven liegt eine Mischung entfernterer Punkte unter der registrierten Front), eine falsch gerundete
  Tabellenzelle, die fehlende Empfindlichkeit von (3) gegen die Zeitstatistik, drei ueberlebende Mutanten im Test
  des Abstands (keine Positivkontrolle fuer "teurer" und fuer die `k = 2`-Front) und einen Rundungsfehler am
  Leiterende. Alles behoben und offen vermerkt (ADR-Nachtrag, Gate-Log Abschnitt E).
  13 neue Tests (geschlossene Formen, eigene Quadratur), 25 neue Mutanten und drei neu gezielte (Katalog 401).
  Evidenz: ADR-003 Nachtrag 2026-12-05, `spec/PHASE1_PROTOCOL_v1.md` 5b,
  `results/2026-12-05_e1d-pilot-v3_local-gate.log`.
- [x] **ADR-003 E1d-Pilot: Selbstpruefung, zwei unabhaengige Gegenpruefungen, Falsifikationsversuche (2026-12-04,
  gleiche Umgebung wie der Eintrag darunter; PR #118).** Der erste Stand (Eintrag darunter) hielt einer
  getrennten, nicht am eigenen Ergebnis verankerten Pruefung nicht in allen Punkten stand. Behoben:
  (1) **falscher Satz in ADR-003** ("ein `H0` in diesem Band stuetzt sich auf die Sehne zwischen den Gittern"):
  nur 0-9 der 14-38 nicht robusten Zellen je Gitter liegen dort, die uebrigen auf Sehnen innerhalb eines Blocks;
  das Orakel zaehlt jetzt getrennt, der ADR-Nachtrag traegt den Korrekturvermerk. (2) **Refactor nicht rein:** der
  Stolperdraht von `refinement_sensitivity` lief nach dem Auszug erst hinter den weiteren Lesarten; er laeuft
  wieder davor (`check`-Rueckruf), Test und Mutant halten die Reihenfolge. (3) **Zellzahlen sind
  rasterabhaengig** (Rasterschritt 1.259 gegen ein Band von 1.05-1.08 auf dem Torus); neu ist die rasterfreie
  Flaeche zwischen registrierter Front und Lesart in Quadratdekaden. (4) **"B1/B2 aendern keine Zelle" war als
  eigener Befund berichtet**, ist aber die Folge von "keine Anhebung"; die Messung ist zwischen A, B1 und B2
  neutral. (5) Orakel haerter: r2-Quervergleich fail-closed und mit Datensatz-Digest, unbekanntes Gebiet und
  `N <= 0` abgelehnt, leerer Lauf nicht `passed`, `--reread` (liest gespeicherte Punkte neu, misst nichts),
  `--dataset-seed`. **Falsifikationsversuche gegen "keine Anhebung"**, alle an 7f6473a gebunden, `exit 0`:
  Stoerungsstudie (jede Zeit mal log-uniformem Faktor in `[1/f, f]`, 2000 Ziehungen je `f`): keine Anhebung bis
  `f = 1.5` bzw. `2`, erste bei `f = 2` bzw. `4`; Wiederholung mit Seed 1 und zwei weitere Datensatz-Seeds
  (je `N` = 16, 32, 64, beide Gebiete): keine Anhebung, Wachen 0 / 0, gleiches Frontmuster; Fehler der
  Wiederholung bitgleich, Zeitmediane um Faktor 0.81-1.10 verschoben; Zellzahlen schwanken dabei (14 -> 23 auf
  Torus 16), die gemessene Bandflaeche um hoechstens 4 %. Die Aussage hielt. Abstand zum gemessenen
  Zeitrauschen (ein Median zwischen zwei Laeufen bis Faktor 1.24, zwei Punkte eines Gitters gegeneinander bis
  1.34, Bootstrap-Intervall eines Medians -29 % bis +36 %): gerechnet auf den gespeicherten Punkten braucht eine
  Anhebung ein um Faktor 2.6-6.6 guenstigeres `k = 2` (je Punkt gegenlaeufig 1.60-2.57); keine Ecke des Wuerfels
  `[1/1.5, 1.5]^14` hebt an. Das gilt fuer das Kostenverhaeltnis dieser Maschine. **Zweite Gegenpruefung** (nur
  Doku gegen Messdateien, eigene Nachimplementierung, alle Kartenzahlen reproduziert): eine falsch gelesene
  Rauschangabe ("+-19 %" war die Halbbreite eines schiefen Intervalls) und mehrere zu starke Schlusssaetze
  (Abstand zum Rauschen, "erst bei Faktor 2", B3-Zellzahl als untere Schranke) berichtigt; Gate-Log Abschnitt E.
  27 neue
  Tests (`test_e1d_pilot_oracle.py`: Flaechen und Sehnentyp gegen geschlossene Formen, Stoerungsstudie,
  Wiederlesen der committeten Messung), 17 neue Mutanten und ein neu gezielter (Katalog 376); alle 18 einzeln
  `KILLED`. Ein CI-Fehlschlag unterwegs (Job "stacked tests" mit numpy 2.5.5 neben 2.5.3: Bitvergleich von
  Gleitkommazahlen im Wiederlese-Test) ist in 5a12b2a behoben, diskrete Felder bleiben exakt.
  _Evidenz:_ `results/2026-12-04_e1d-refinement-sensitivity-pilot_reread.json`,
  `results/2026-12-04_e1d-pilot_seed1-rep2.json`, `results/2026-12-04_e1d-pilot_seed2.json`,
  `results/2026-12-04_e1d-pilot_seed3.json` (je mit `.log`), `results/2026-12-04_e1d-pilot_local-gate.log`,
  `results/2026-12-04_full-probe-e1d-pilot.log` (volle Probe an 5a12b2a: 376/376 `KILLED`, Baseline gruen, exit 0;
  lokale Gates an 7241b48: 1545 Tests gelaufen von 1547 entdeckten, OK, Branch-Coverage ueber der Schwelle,
  Engine-Gate, Provenance, Lint gruen).
  _Offen:_ `N = 128` nur einmal
  gemessen; 50 statt 500 Proben; Primaerquellen (Fonseca/Fleming 1996, McGreivy/Hakim 2024) aus dem Container
  nicht abrufbar und nur sekundaer belegt; der CI-Job "stacked tests" installiert numpy ungepinnt (Beobachtung,
  nicht geaendert).
- [x] **ADR-003 E1d: Pilot auf den registrierten Gittern und drei weiteren (2026-12-04, Linux-Container, 4 Kerne, Python 3.12.3,
  torch 2.6.0+cu124 auf der CPU, numpy 2.5.3; PR #118).** Neues Orakel
  `scripts/oracles/e1d_refinement_sensitivity_pilot.py` misst je Gebiet und `N` in 16, 32, 64, 128 die registrierte
  Baseline-Kurve auf 50 Pilot-Proben und liest sie gegen 2346 hypothetische GINO-Ergebnisse mit demselben Lese-Kern
  wie `refinement_sensitivity` (Refactor `_sensitivity_readings`, reiner Auszug; ein neuer Test bindet Kern und
  Bericht, ein neuer Mutant prueft das). Registriert sind fuenf der acht (Gebiet, `N`)-Paare (Dreieck 16-128,
  Torus 32). Ergebnis an 144823f, Quelle gebunden, `exit 0`, 72.7 min: keine Anhebung
  ueber einem Block auf keinem Gitter; B1/B2 aendern 0 von 8 x 2346 Zellen; `interpolation_robust` falsch in
  14-38 Zellen je Gitter (0.6-1.6 % aller, 1.1-2.1 % der auswertbaren), stets ein registriertes `H0`, das eine Kontext-Lesart in `advantage` wendet;
  Fehler bei `N = 32` bitgleich mit Pilot r2. Tabelle und Grenzen in ADR-003 E1d (Nachtrag 2026-12-04) und
  `spec/PHASE1_PROTOCOL_v1.md` §5b. Korrekturen und Einordnung dieses Stands stehen im Eintrag darueber; die an
  144823f begonnene volle Probe (359 Mutanten) wurde bei 215, alle `KILLED`, abgebrochen und zaehlt nicht.
  _Evidenz:_ `results/2026-12-04_e1d-refinement-sensitivity-pilot.json`,
  `results/2026-12-04_e1d-refinement-sensitivity-pilot.log`. Ein erster Lauf wurde bei Torus `N = 128` vom Zeitlimit der
  Sitzung abgebrochen und hat kein JSON geschrieben; er zaehlt nicht.
- [x] **ADR-003 E1d, Nachbesserung nach unabhaengiger Gegenpruefung (2026-12-03, gleiche Umgebung wie der
  Eintrag darunter; PR #117).** Eine getrennte, nicht am eigenen Ergebnis verankerte Pruefung des Diffs
  6cca400..8daa84d fand einen echten Fehler der ersten Fassung: die geschuetzten Lesarten (B1/B2) werteten
  eine Regel ueberall aus, wo irgendeine ihrer Fronten auswertbar war, und vergaben so `advantage`, wo die
  registrierte Regel `H0` sagt (14 von 1600 geschuetzten Regeln der geseedeten Stichprobe; der alte
  Eigenschaftstest zaehlte beide Richtungen in einer Zahl und blieb gruen). Die registrierte Entscheidung
  war nie betroffen (Diagnose, keine Regel). Behoben: Lesarten an die registrierte Regel gebunden, sie
  streichen nur noch Ansprueche; Eigenschaftstest auf dem Ergebnis statt auf der Formel, Richtungen getrennt.
  Dazu aus der eigenen Nachpruefung: (1) Sehnen-Hub je Block statt nur ueber `k = 1` (der Spiegelfall war
  im Hub unsichtbar); (2) **zweiter Befund:** die gemeinsame Front enthaelt Sehnen zwischen zwei Gittern,
  die keine Konfiguration beschreiben -- im Pilot r2 43.9 % / 47.6 % des log-Zeitbereichs, registrierter
  Wert bis 1.36x / 1.06x strenger als die Block-Huellkurve (konservativ, gegen GINO); dafuer die
  Kontext-Lesarten `block_envelope` und `attained_points` und das Feld `interpolation_robust`;
  (3) Verhaeltnisse auf den groessten Float gedeckelt (Record bleibt striktes JSON).
  Evidenz: `results/2026-12-03_e1d-sensitivity-r2_local-gate.log` (1518 Testfaelle entdeckt, +5;
  Mutanten-Katalog 353, die 18 der E1d-Linie im Einzellauf 18/18 KILLED; volle Laeufe an d4cc37b:
  1516 gelaufen OK, Coverage 94 %, Probe 353/353). Owner-Frage E1d jetzt mit
  B1 / B2 / B3 (`block_envelope`) neben A und C, ADR-003 E1d.
  **Zweite Gegenpruefung (gleicher Tag):** kein P1, Korrektur haelt (rund 150 000 Betriebspunkte, kein
  hinzugefuegter Anspruch), alle dokumentierten Zahlen reproduziert. Nachgezogen: Test fuer exakte
  Gleichstaende (5 vorher ueberlebende Mutanten jetzt im Katalog, 358), Ordnung der Lesarten "bis auf
  Rundung" formuliert, "innerhalb eines Blocks realisierbar" als Annahme gekennzeichnet. **Offen (Owner,
  aelter als dieser PR):** die registrierte Interpolation kann um 1 ulp ueber eine Stuetzstelle runden
  und so an einem exakt getroffenen Messpunkt einen Anspruch aus Rundung vergeben; Abhilfe (Klemmen)
  aendert die registrierte Rechenvorschrift, ADR-003 E1d.
- [x] **ADR-003 E1d: Sensitivitaets-Diagnose der Verfeinerungsbloecke + registrierter Kurvenerzeuger
  (2026-12-03, Linux-Container, Python 3.12.3, numpy 2.5.3, torch 2.6.0+cu124 von PyPI auf CPU,
  neuraloperator 2.0.0; gestapelt auf #116 6cca400).** Ausgangspunkt: Review-Befund F3 zu #116 (ein nicht
  dominierter k = 2-Punkt ueber der k = 1-Sehne hebt die interpolierte Baseline und kann H0 in "advantage"
  kippen; `results/2026-12-02_e1-chord-lift.log`). Gebaut wurde das Instrument fuer Option A (berichten), keine
  Regel, Schwelle oder registrierte Zahl geaendert: `refinement_sensitivity(**raw)` in
  `phase1_protocol_hex_v3.py` rechnet zuerst `decide_preregistered`, dann dieselben Regeln je
  Verfeinerungsblock und zwei abgesicherte Lesarten ("reference_or_all" = B1, "every_front" = B2), dazu den
  exakten Sehnen-Hub `chord_lift` (Maximum an Knoten/Bereichsenden, nicht gerastert); Record mit
  `"grade": "diagnostic"`, gebunden an den SHA-256 des Entscheidungs-Records. `registered_baseline_curve`
  ist der in #116 benannte Folgeschritt: ein Aufruf mit allen registrierten Kurven-Einstellungen, damit der
  Phase-1-Lauf sie nicht von Hand zusammensetzt. **Neuer Befund:** der Effekt ist symmetrisch -- ein
  k = 1-Punkt ueber einer k = 2-Sehne kippt genauso; Option B im Wortlaut "k = 1-Front gegen Front aller
  Punkte" (B1) deckt das nicht, das Minimum ueber jede Front (B2) deckt beide Richtungen -- in der
  ersten Fassung nicht uneingeschraenkt, siehe Korrektur im Eintrag darueber -- (Test
  `test_the_mirror_case_needs_the_guard_over_every_front`). Pilot r2 (N = 32, Dreieck/Torus, `linear`): Hub = 1.0 exakt in beiden Richtungen.
  Evidenz: 1513 Testfaelle entdeckt (+16), 1511 gelaufen und OK (2 DETAIL-only-Klassen ueberspringen), Coverage 94 %, ruff/compileall/verify_sources gruen,
  10 neue Mutanten je durch ihren benannten Test KILLED, volle Probe 345/345;
  `results/2026-12-03_e1d-sensitivity_local-gate.log`, `results/2026-12-03_full-probe-e1d-sensitivity.log`.
  Grenzen: nur synthetische Tabellen und die committeten Pilotpunkte, kein GINO-Lauf, keine Aussage ueber
  ungesehene Daten. **Offen (Owner):** E1d = A (nur berichten), B1, B2 oder C -- eine Aenderung der
  Entscheidungsregel braucht einen Abweichungsvermerk in der Vorregistrierung, bevor ungesehene Daten
  gelesen werden (ADR-003 E1d Nachtrag 2026-12-03).
- [x] **GINO durch den Runner: Anbindung fuer Phase 1, vor der Freigabe gebaut und nur auf synthetischen
  Tensoren gemessen (2026-11-19, Linux-Container, Python 3.12.3, torch 2.6.0, numpy 2.5.3, neuraloperator 2.0.0).**
  Ausgangsfrage: was passiert, wenn nach der Owner-Freigabe der erste Phase-1-Lauf startet? Adapter
  (`gino_adapter_hex_v3.py`) und Runner (`runner_hex_v3.py`) waren je fuer sich gehaertet, aber nirgends
  verbunden; die einzige Trainingsschleife mit dem echten GINO ist eine Handschleife im Kosten-Orakel von PR #91.
  Gemessen an main 18ab389 mit dem kleinsten Wrapper, der den Aufruf ueberhaupt moeglich macht
  (`_PlainWrapper` im Orakel): (1) kein Aufrufpfad -- der Runner ruft `model(x)`, `OperatorAdapterV3` ruft
  `model(x, coords_cart=...)`, das Backend nimmt `input_geom, latent_queries, output_queries, x`; (2) mit EMA
  (Runner-Standard) bricht der Lauf am ersten Checkpoint ab (`'dict' object has no attribute 'detach'`);
  (3) ohne EMA laeuft er durch und schreibt `best.pt`/`last.pt`, die sich mit `weights_only=True` nicht lesen
  lassen (`Unsupported global: torch._C._nn.gelu`); (4) ein Resume per Pickle liest die Datei und scheitert
  dann am Laden (`Unexpected key(s) in state_dict: "_metadata"`). Ursache von (2)-(4): neuraloperator 2.0.0
  legt seine Konstruktor-Argumente samt der Funktion `gelu` als `"_metadata"` in den State-Dict, ohne
  Modul-Praefix (der Befund vom 2026-10-22 hatte das fuer die NTK-Trajektorie behandelt, nicht fuer den Runner).
  (5) Der Aufgaben-Datensatz liefert `{"u0", "uT"}` in float64, der Runner liest `{"input", "target"}`.
  (6) Die Runner-Standards (Clipping 1.0, EMA 0.9999, Bestmodell nach gepooltem `val_nrmse`) nennt die
  Vorregistrierung nicht.
  Jetzt (`spec/GINO_TRAINING_PHASE1_v1.md`, PROPOSED; `src/toolkit/gino_training_hex_v3.py`, der Runner ist
  unveraendert): `GinoRunnerModule` (Vorwaertslauf bitgleich zu `predict_gino`; Zustand nur aus Tensoren;
  der Config-Digest steht als `uint8[32]` im Zustand und wird beim Laden geprueft -- `radius_factor` aendert
  keine Tensor-Form, Gewichte von 2.5 luden vorher still in ein Modell mit 2.25; Geometrie als
  nicht-persistente Buffer, damit dieselben Gewichte auf jedem Gitter laden), `RelativeL2Loss` (Mittel der
  Quotienten, == `relative_l2` bis 1e-15), `RunnerPairDataset` (float64 -> float32 geprueft),
  `Phase1TrainingRecipe` + `build_phase1_runner` (jede Trainingseinstellung explizit und in einem Digest),
  `mean_rel_l2` (die vorregistrierte Auswahlstatistik; `val_loss` des Runners ist das Mittel der Batch-Mittel,
  `val_nrmse` gepoolt -- beides andere Zahlen, im Test gezeigt).
  Beleg mit dem echten Backend: unterbrochen == ununterbrochen bitgleich an der Epochengrenze und mitten in
  der Epoche, mit und ohne EMA; `best.pt`/`last.pt` laden mit `weights_only=True`; zwei Builds mit einem
  Seed trainieren auf dieselben Bits. 34 neue Tests (27 ohne Backend mit einem Stellvertreter, der die
  Aufrufsignatur und den `_metadata`-Eintrag des Backends hat; 7 mit dem echten GINO), Modul-Abdeckung 100 %;
  22 neue Mutanten, jeder von seinem benannten Test getoetet; volle Probe 257/257 an 6a74ea9, exit 0. CI: der GINO-Schritt in `gate` und der
  Smoke-Job fahren jetzt `test_gino_*_hex_v3.py` (vorher nur den Adapter-Test), sonst liefen die 7
  Backend-Tests nirgends.
  Eigene Fehler unterwegs: (a) der erste Entwurf nahm an, torch reiche `strict` an `_load_from_state_dict`
  durch -- torch uebergibt dort immer `True` und wendet `strict` danach an (Test korrigiert, Kommentar im
  Code); (b) die erste volle Mutationsprobe lief in einer Kopie ohne `.git` und brach mit roter Baseline ab
  (`TestIssue82Residuals` braucht git) -> im git-Worktree wiederholt.
  Grenzen: kein T1-Fit, kein Kostenmass eines echten Laufs, CUDA und DDP mit echtem GINO nicht gelaufen.
  _Nachtrag 2026-11-23:_ DDP mit echtem GINO inzwischen gemessen -- auf gloo (torch 2.6.0) nicht
  konstruierbar (komplexe Spektralgewichte), siehe den Punkt "GINO unter DDP auf gloo" und Spec Abschnitt 8a.
  _Evidenz:_ `results/2026-11-19_gino-training_local-gate.log`,
  `results/2026-11-19_gino_runner_integration.json` (quellgebunden, exit 0).
  Offen fuer den Owner (Spec Abschnitt 7): die freigegebene Vorregistrierung sollte Clipping, EMA,
  Weight-Decay/Betas/eps/`eta_min`, "letzte Epoche statt best.pt" und `mean_rel_l2` als Auswahlstatistik
  benennen; das Rezept setzt bis dahin die schlichte Lesart (kein Clipping, keine EMA, torch-Standards).

- [x] **DDP_RUNNER v1.6: die offenen Punkte von #107 (2026-11-16, Linux-Container, Python 3.12.3, torch 2.6.0
  als PyPI-CUDA-Wheel 2.6.0+cu124 auf der CPU -- der CPU-Wheel-Index war aus dem Container nicht erreichbar --,
  numpy 2.5.3).** (1) _Volle Mutationsprobe_ am Kopf von #107 (347abaf, 256 Mutanten): 255/256, exit 1. M193
  (Abgleich nach dem Resume entfernt) war KILLED_ELSEWHERE: seit v1.5 stoppt der Epochenend-Abgleich einen
  Rank mit anderen Gewichten ebenfalls, eine Epoche spaeter, und `test_resume_with_other_weights_on_one_rank_fails_both`
  nahm beide Meldungen an. Beide Resume-Tests verlangen jetzt die Meldung des Resume; M193 KILLED durch beide.
  (2) _WP3_: der Verhaltensgraph haelt Traeger (`functools.partial`, `partialmethod`, `lru_cache`-Wrapper) mit
  ihren Teilen; ein unbekannter Traeger verweigert jede Zulassung. 11 Tests, alle rot an 347abaf; 11 Mutanten,
  alle KILLED durch ihre benannten Tests. Zensus torch 2.6.0: 312 Funktionen, 2 Traeger, 0 partials, 0 ungehalten.
  (3) _Crash-Matrix am Original-Runner_ (007acc2 A7 R2-HX107-01, `scripts/oracles/ddp_crash_matrix_oracle.py`):
  2 und 3 gloo-Ranks, ein Rank stirbt (`os._exit`) oder haengt an 7 Stellen der zweiten Epoche, danach Resume des
  ganzen Jobs. 39/39 Faelle halten I1-I4 (kein Haenger, kein Erfolg eines Ueberlebenden, Checkpoint ladbar und aus
  einer zulaessigen Epoche, Resume gleich dem ununterbrochenen Lauf), ohne und mit `TORCH_DISTRIBUTED_DEBUG=DETAIL`.
  **Befund (Grenze, kein Runner-Fehler):** mit 3 Ranks ist ein fortgesetzter Lauf nicht bitgleich zum
  ununterbrochenen (max. 1.4e-15 relativ; die Ranks untereinander bitgleich; mit 2 Ranks 16/16 bitgleich). Ursache
  gemessen: gloos All-Reduce rundet je nach Pufferposition anders (3 Ranks: 4 verschiedene Ergebnisse an 6
  Positionen, 2 Ranks: 1), und DDP baut seine Gradienten-Buckets nach der ersten Iteration um. In der Spec als
  Grenze benannt (Abschnitt 8). Nicht gemessen: NCCL/CUDA, mehrere Hosts, Crash in backward.
  Volle Mutationsprobe am neuen Stand 748326d: 267/267, exit 0.
  _Evidenz:_ `results/2026-11-16_ddp-v1-6_local-gate.log`, `results/2026-11-16_full-probe-347abaf.log`,
  `results/2026-11-16_full-probe-748326d.log`,
  `results/2026-11-16_ddp-crash-matrix_gloo.json`, `results/2026-11-16_ddp-crash-matrix_gloo-detail.json`.
- [x] **HNTK-98-01: End-to-End-Split-Probe des gefitteten Vergleichs + Rollen-Label (2026-11-10,
  Linux-Container; offen aus dem Cross-Family-Review 2026-11-06, Drive `007acc2/02_ANTWORTEN`,
  Verdikt zu #98 `REVIEW_REQUIRED`: "exakte Map darf nicht als lernbarer fairer Wettbewerber
  ausgegeben werden; Trainings-/Testtrennung muss im vollstaendigen End-to-End-Lauf mit metamorpher
  Identitaetsprobe bestaetigt werden").** `spec/PHASE1_PROTOCOL_v1.md` §2c:
  `LinearComparatorPoint.role` ist an `kind` gebunden (`oracle_upper_bound` /
  `learned_from_train_split`); `comparator_split_probe` fittet POD-Ridge auf dem Trainingssplit und
  prueft auf dem echten, getimten Pfad zehn Relationen: Split disjunkt (IDs und Inhalt inkl.
  `-0.0`, fail-closed **vor** jedem Fit), ID- und Zeilen-Leck abgelehnt, umbenannte Trainings-IDs
  -> bitgleicher Operator (IDs speisen nur den Guard), Refit bitgleich, Trainingsreihenfolge bis
  Toleranz (gemessen 2.2e-15 relativ), andere Test-Ziele -> Operator und Vorhersagen bitgleich bei
  bewegtem Fehler, jede Vorhersage bitgleich unter Umkehr und Ueberschreiben der uebrigen Eingaben,
  Punkt an den Fit gebunden, optional Recovery gegen eine Referenz (gemessen 4.5e-10 gegen die
  synthetische Halbgruppe). Jede Relation hat eine Negativkontrolle (Guard umgangen, IDs im Fit,
  Ziele in der Vorhersage, zwei Kopplungen ueber Samples), die genau ihre Relation rot macht.
  Zugleich ist main 22e6308 (DDP v1.2, #102) in die #98-Linie gemergt; Konflikte nur in README,
  ROADMAP und SOURCES (append-only, beide Bloecke behalten). Grenzen: kein T1-Fit (nur synthetische
  Daten vor der Freigabe), Beinahe-Duplikate (1 ulp) erkennt die Probe nicht, kein GINO-Adapter.
  _Evidenz:_ `results/2026-11-10_hntk98-split-probe_local-gate.log`.
- [x] **Internes NR-Wissen auf hexa-ntk uebertragen (2026-11-10, Linux-Container, Python 3.12.3, torch 2.6.0,
  neuraloperator 2.0.0).** Quellen: 007acc2-Wissens- und Auditdokumente (selbst als REVIEW_REQUIRED markiert,
  daher nichts ungeprueft uebernommen) und das NR-Register. Drei Regeln gegen das Repo geprueft:
  (1) _"Handdiskriminierung als Sammelzahl verdeckte blinde Falsifier"_ (Digi #21, 2026-11-07): ein Mutant
  galt als getoetet, sobald irgendein Test seiner Klasse rot war. Jetzt zeichnet `scripts/mutation_probe.py`
  je Lauf die roten Testmethoden auf (`killed_by`, wie das Stryker-Report-Schema) und ein Mutant kann sie
  verlangen (`expect`); bleibt ein erwarteter Test gruen, lautet das Urteil `KILLED_ELSEWHERE` (zaehlt
  nicht). Gemessen fuer alle 20 Mutanten von #104 und einen alten: keiner ist blind, aber der Mutant
  "Digest-Berechnung ohne Abstimmung" riss 6 fremde Tests mit (sein Szenario desynchronisierte den
  2-Rank-Job fuer alle spaeteren) -> Szenario ans Ende verschoben, danach nur noch sein eigener Test rot.
  (2) _"Optionaler Pruefer mit Default None ueberspringt den Waechter"_ (SF-R46-01, 2026-11-03; flottenweit
  laut NR nicht gesucht): Sweep ueber Toolkit, Skripte und Engine. Zwei Befunde behoben, je rot belegt:
  `predict_gino` liess ein Modell ohne Config-Bindung unter jeder Config laufen (Provenienz der
  Phase-1-Laeufe) -> abgelehnt ausser mit `allow_unbound=True`, Bindung auch hinter Wrappern (DDP)
  gefunden, zwei verschiedene Bindungen abgelehnt (`spec/GINO_ADAPTER_PHASE1_v2.md` Amendment 2026-11-10);
  `validate_bundle` (Checkpoint-Orakel) meldete ohne Argument `valid` fuer ein Bundle beliebiger Quelle ->
  Keyword Pflicht, Bericht `source_sha_verified`; das Evidenz-Orakel `dcp_bundle_2rank_oracle.py` lokal
  `exit 0`. Wie die NR vorhersagt, stuetzten sich 5 GINO- und 9 Bundle-Tests auf den offenen Default.
  (3) _"Abgeschalteter Runner macht CI still cancelled"_ (2026-11-09): alle Jobs `ubuntu-latest`, der
  einzige zeitgesteuerte Lauf (zizmor) wöchentlich `success` -> kein Befund.
  Eigener Fehler unterwegs: ein neuer Mutant war INVALID (Zeile geloescht, leerer `if`-Block) -> `pass`.
  5 neue Tests, 5 neue Mutanten, volle Probe 212/212.
  _Evidenz:_ `results/2026-11-10_ddp-resume-state_local-gate.log`.

- [x] **Resume unter DDP: alle geteilten Zustaende abgeglichen, nicht nur die Gewichte; erste
  AMP-unter-DDP-Evidenz (2026-11-10, Linux-Container, Python 3.12.3, torch 2.6.0; DDP_RUNNER v1.3).**
  Auf main 22e6308 gemessen: nach einem verteilten Resume verglich der Runner Epoche, Schritt,
  Best-Metrik, Mid-Epoch-Position, run_id und die Modellgewichte mit Rank 0 -- nicht aber Optimizer-,
  Scheduler-, GradScaler- und EMA-Zustand. Eine veraltete Kopie mit gleichen Gewichten (kein gemeinsames
  Dateisystem) lief durch: Rank 1 mit anderem Momentum, halbierter Loss-Skala oder anderem EMA-Mittel
  trainierte auf beiden Ranks bis zum Ende, die Gewichte liefen auseinander (rot belegt: beide Ranks
  `ok`, Digests verschieden). Jetzt (`spec/DDP_RUNNER_v1.md` Abschnitt 6): fuenf SHA-256-Digests
  (Gewichte, `optimizer.state_dict()`, `scheduler.state_dict()`, `grad_scaler.state_dict()`, EMA-Modul)
  in einem Broadcast plus einem 5-Element-All-Reduce -- gleich viele Kollektiv-Aufrufe wie vorher --,
  die Fehlermeldung nennt die abweichenden Komponenten. Der Digest ist kanonisch und exakt (Floats per
  `float.hex`, Schluessel sortiert, unbekannte Objekte nur per Typname, nie per `repr` mit
  Speicheradresse). AMP unter DDP, soweit auf der CPU messbar: CPU-`GradScaler` auf beiden Ranks ->
  Gewichte, EMA und Skala bitgleich zwischen den Ranks und gleich dem Einzelprozess-Lauf (<= 1e-12,
  Skala 1024 -> 8192); NaN-Gradient nur auf Rank 1 -> beide Ranks ein Backoff (Skala 2048 statt 8192),
  keine Kapsel, bitgleich. 8 neue Tests (4 aus dem 2-Rank-Job: abweichender geteilter Zustand mit 3
  Szenarien, Positivkontrolle, 2 AMP-Szenarien; 4 Digest-Unit-Tests; dazu die Gewichts-Meldung
  geschaerft); 8 neue Mutanten, der alte Mutant des Gewichts-Checks auf die Komponente `model weights` umgezielt (sein Ziel gab es nicht mehr; die erste volle Probe brach daran als STALE ab). Eigene Nachpruefung: zwei
  Mutanten ueberlebten zuerst -- der Typname-Test erzeugte seine Objekte nacheinander und CPython
  verwendete die Speicheradresse wieder (Test geschaerft), der bool-Mutant war aequivalent (gestrichen).
  _Review-Runde (Selbstpruefung von 5c9d753, gleicher Tag):_ (1) die als offen gemeldete Grenze
  "Ranks, deren Optimizer ohne Resume mit verschiedenen Hyperparametern starten" ist geschlossen: derselbe
  Abgleich laeuft jetzt auch bei der Konstruktion (rot gegen 5c9d753: Rank 1 mit Lernrate 0.2 statt 0.1
  oder anderem StepLR lief bis zum Ende, Gewichte auseinander; jetzt `initial state differs ...:
  optimizer state, scheduler state`). (2) Der Digest verlor Werte: NumPy-Skalare/-Arrays, bytes, Mengen
  und komplexe Zahlen fielen in den Typname-Zweig -- verschiedene Werte, gleicher Digest (11 Teilfaelle
  rot gegen 5c9d753); jetzt typisiert und exakt kodiert. (3) Mengen werden sortiert: die
  Iterationsreihenfolge von String-Mengen haengt von `PYTHONHASHSEED` ab und ist je Prozess (= Rank)
  anders -- per Subprozess mit drei Seeds belegt. (4) Falsch-Positive geprueft statt angenommen: 6
  Optimizer x 11 Scheduler (u. a. LBFGS, OneCycleLR, ReduceLROnPlateau, SequentialLR,
  ChainedScheduler), zweimal gebaut oder neu geladen -> gleicher Digest, ein Schritt mehr -> anderer;
  zudem laufen alle 2- und 3-Rank-Szenarien durch den neuen Konstruktions-Check. Primaerquelle: die
  DDP-Doku setzt voraus, dass der Optimizer die reduzierten Gradienten auf allen Prozessen gleich
  anwendet; DDP gleicht nur Parameter/Buffer bei der Konstruktion ab. 4 neue Tests, 8 neue Mutanten,
  volle Probe 203/203. Kosten gemessen: 50,4M Parameter mit Adam -> 0,17 s Gewichte + 0,34 s Adam-Zustand
  je Abgleich (SHA-256 ca. 1,1 GB/s, Container-CPU), einmal bei Konstruktion und je Resume.
  _Dritte Runde (Selbstpruefung von f173c56, gleicher Tag):_ (5) scheiterte das Berechnen der Digests auf
  nur einem Rank (ein `state_dict()`, das wirft; ein OOM beim Kopieren eines GPU-Zustands), verliess dieser
  Rank den Abgleich und die anderen warteten im Broadcast bis zum Timeout (rot: Rank 0 nach 30,1 s mit
  gloo-`RuntimeError` statt `PeerRankError`); jetzt per `run_agreed` abgestimmt, auch auf dem mittleren von
  3 Ranks (Kosten: ein 1-Element-All-Reduce mehr je Abgleich; die Aussage oben "gleich viele
  Kollektiv-Aufrufe wie vorher" gilt damit nicht mehr). (6) Sparse-Tensoren liessen Digest und den aelteren Gewichts-Digest abstuerzen (`.contiguous()`);
  jetzt per Wert (koaleszierte COO-Indizes und -Werte, CSR = COO gleichen Werts). Die zuerst vermutete
  Regression (Resume mit sparsem SGD-Momentum) ist ueber den Runner nicht erreichbar -- falsifiziert, siehe
  den offenen Punkt "Sparse-Gradienten" unten. 3 neue Tests, 4 neue Mutanten, volle Probe 207/207.
  Grenzen: Autocast (fp16/bf16) unter DDP, CUDA-GradScaler, NCCL weiter nicht gelaufen; was ein
  `state_dict` nicht enthaelt (z. B. die Funktionen eines `LambdaLR`), ist nicht vergleichbar.
  _Evidenz:_ `results/2026-11-10_ddp-resume-state_local-gate.log`.
- [x] **Lizenzstand GAOT/GINOT nachgeprueft (#60 Punkt 3, 2026-11-10).** Beide Repos
  (`camlab-ethz/GAOT`, `QibangLiu/GINOT`) zeigen auf ihrer GitHub-Seite weiterhin keine Lizenzdatei und
  keinen Lizenzhinweis im README (Seitenabruf; die Lizenz-API antwortete 403, daher nur Seitenbefund).
  Stand unveraendert: kein Vendoring, Nutzung nur mit Erlaubnis der Autoren oder Clean-Room aus dem
  Paper (Owner-Entscheid D8 der Vorregistrierung).

- [x] **Nicht-endlicher Gradient bei endlichem Loss (2026-11-09, Linux-Container; Drive-Befund
  NTK-R5-NR03/PR04 der Cross-Family-Runde R5 vom 2026-11-04, bisher nicht ins Repo uebernommen).**
  Auf main cd5f6dc gemessen: liefert `backward` bei endlichem Loss einen NaN-/Inf-Gradienten, skaliert
  `clip_grad_norm_` alle Gradienten mit der NaN-Norm, `optimizer.step()` schreibt NaN in jedes Gewicht,
  die EMA-Kopie wird vergiftet, `last.pt` und `resume_last.pt` werden mit NaN-Gewichten gespeichert
  (ein Resume trainiert auf NaN weiter), und der Lauf meldet die Ursache einen Schritt zu spaet als
  `NaN_or_Inf_Loss`. Jetzt (`spec/DDP_RUNNER_v1.md` Abschnitt 3.7, v1.2, gilt mit und ohne DDP): ohne
  `GradScaler` ueberspringt eine nicht-endliche Gesamtnorm Optimizer-Schritt und EMA-Update
  (Schritt zaehlt als Anomalie, Replay-Kapsel mit den Gewichten *vor* dem verworfenen Update,
  FailureSignature `NaN_or_Inf_Grad`); ein nach dem Schritt nicht-endlicher Parameter stoppt den Lauf
  mit `NonFiniteParameterError` vor EMA-Update und jedem Checkpoint (kein Rollback moeglich, daher
  fail-closed). Unter DDP kein zusaetzlicher Kollektiv-Aufruf: jeder Rank liest dieselben reduzierten
  Gradienten; das wird nicht angenommen, sondern an den Abstimmungspunkten aus 3.6 mitgezaehlt
  (vierter Zaehler in `_agreed_next`, zweiter vor dem Mid-Epoch-Save), uneinige Ranks ->
  `DistributedContractError` auf allen Ranks vor jedem Save. 6 neue Tests (4 Single-Process, je einer
  im 2- und 3-Rank-gloo-Job), alle rot gegen cd5f6dc (5 + 11 Fehler; eigene Nachpruefung: das 2-Rank-Mid-Save-Szenario
  wurde bei auseinandergelaufenem Job still uebersprungen statt rot -> an die Suite gebunden);
  7 neue Mutanten, alle getoetet, volle Probe 167/167.
  _Zweite Runde (Selbstpruefung von PR-Kopf 1f06120, gleicher Tag):_ die Aussage "GradScaler-Pfad
  unveraendert, braucht CUDA" war falsch -- `torch.amp.GradScaler("cpu")` (torch 2.6) macht ihn
  testbar, und gemessen: nach einem vom Scaler uebersprungenen Schritt lief das EMA-Update weiter
  (`n_averaged` zaehlt, der Mittelwert wandert) und der Schritt zaehlte als gesund mit `grad_norm`
  NaN/inf (`mean_grad_norm` der Epoche nicht endlich) -> Skip ueber den Scale-Backoff erkannt
  (`get_scale()` nach `update()` kleiner), EMA uebersprungen, als Skip gezaehlt, keine Kapsel
  (Routine in AMP); Test rot gegen 1f06120, Wachstums-Positivkontrolle gruen. Bisher undokumentiert,
  jetzt dokumentiert und getestet: fp32-Ueberlauf der Norm *endlicher* Gradienten wird ebenfalls
  uebersprungen. Kosten der Parameterpruefung gemessen statt angenommen: 23-29 % eines
  Kleinbatch-Schritts (10.5M-Parameter-MLP, CPU) mit `isfinite().all()` je Tensor -> exakte,
  ueberlauffreie Max-Abs-Norm per `torch._foreach_norm(inf)` je (Geraet, dtype), ~20 % auf der CPU,
  dazu Opt-out `RunnerConfig(check_finite_params=False)`. Neu belegt: Mid-Epoch-Resume ueber einen
  Gradienten-Skip ist bitgleich (rot gegen cd5f6dc); Randfaelle 3e38/1e308/leerer Parameter/gemischte
  dtypes; ein deaktivierter GradScaler (`enabled=False`, Skala fest 1.0, `step` ueberspringt nie)
  nimmt den Pfad ohne Scaler (ohne den Guard: NaN-Gewichte; seit der dritten Runde ist der Guard
  ueberfluessig und entfernt, s. u.). Ein Mutant der ersten Runde war nach der Umstellung INVALID (leerer `if`-Block) und ist
  neu gezielt. Grenzen: ein Scaler, der endlos ueberspringt (NaN, den Reskalieren nicht entfernt),
  und endlose NaN-Loss-Skips stoppen den Lauf nicht -- eine Schranke fuer aufeinanderfolgende Skips
  ist ein Owner-Entscheid; ein Fehler *innerhalb* von `backward` bleibt wie in 3.6 offen.
  _Dritte Runde (Owner, unabhaengiges Review von cc9f73a, HX102-01/-02/-04):_ das Protokollieren
  eines Skips (Kapsel/FailureSignature) laeuft unter DDP in der gehaltenen Region (ein `OSError` auf
  einem Rank liess die Peers haengen); `unscale_` prueft *vor* dem Unskalieren, daher liefen
  Norm-Ueberlauf endlicher Gradienten und Skala 0 (1/0 -> NaN) am inf-Check vorbei -> jede
  nicht-endliche Norm ueberspringt `scaler.step`, nur ein Skip mit gesenkter Skala ist Routine.
  _Nachpruefung von 3ba3835 (Claude):_ Praemisse auf torch 2.6.0 bestaetigt (`found_inf` 0 bei Skala 0
  und bei 3e19); CI und lokales Gate waren rot (README-Zaehlungen 1101 statt 1105 Tests nicht
  nachgezogen), die volle Probe 175/176 -- M167 (`is_enabled()`-Guard aus Runde 2b) ueberlebte als
  aequivalenter Mutant, weil der HX102-02-Fix einen deaktivierten Scaler bereits wie keinen behandelt
  -> Guard und Mutant entfernt (Praezedenz #94), Verhaltenstest bleibt; Zaehlungen nachgezogen.
  _Nachpruefung von 41e0043 (HX102-03, Claude, Linux):_ 1116 Tests OK, volle Probe 187/187 (M02,
  unter Windows POSIX-bedingt ueberlebend, ist unter Linux gemessen und getoetet). Der vom Owner
  gefundene Schein-Kill (Mutant ruft das in 40ff255 entfernte `_scaler_active()` auf, rot durch
  `AttributeError` statt durch einen Test) war eine Luecke der Probe selbst: `run_mutant` zaehlte
  jeden roten Lauf. Jetzt `static_invalid` (Modul parsebar, jedes `self.<name>` der Ersetzung im
  Modul definiert) -> INVALID; der ganze Katalog wird im Unit-Gate geprueft
  (`test_every_mutant_is_statically_valid`), rueckwirkend auf 495ae48 angewandt meldet er genau M162.
  _Evidenz:_ `results/2026-11-09_non-finite-gradient_local-gate.log`.
  _Nachtrag 2026-11-24 (#103 auf main 75fdc57 gehoben, Linux-Container, Python 3.12.3, torch 2.6.0):_ Konflikte nur
  in README/SOURCES; alle 267 Mutanten von main statisch gueltig. Eigene Nachpruefung der Regel: sie sah nur
  `self.<name>` -- ein Ersatz, der einen entfernten *freien* Modul-Helfer aufruft (der 40ff255-Fall ohne `self.`),
  waere per `NameError` weiter als Kill gezaehlt worden. Vor der Aenderung gemessen (ruff F821 je Mutant gegen das
  unveraenderte Modul): kein Mutant von main (267) oder von #112 (289) fuehrt einen neuen undefinierten Namen ein --
  die Luecke war offen, nicht eingetreten. Jetzt zusaetzlich `_unresolved_globals` (Scope-Analyse des Compilers per
  `symtable`, wie pyflakes/ruff F821): nur Namen, die der Ersatz *neu* unaufgeloest laesst, machen INVALID; die
  Basismenge ist in jedem Modul der Kataloge leer, kein Fehlalarm auf 556 Mutanten. Neuer Test mit Negativkontrollen
  (spaeter definierte Funktion, Builtin, Parameter, Import, lokale Variable, vorbestehender Fehler im Modul), rot
  ohne die Regel. Kosten: der Katalog-Schnelltest braucht ~8,5 s statt <1 s.
  _Evidenz:_ `results/2026-11-24_probe-static-invalid_local-gate.log`.
- [x] **D-T1-2 und D-T1-1 als Instrumente: Raumverfeinerung der Baseline-Kurve und linearer
  Vergleichsmassstab (2026-11-05, Linux-Container; offen aus dem Gesamtbericht 2026-10-28 /
  2026-11-05, Gates G2/G3, roter blinder Fleck "PR #91 friert eine T1-Baseline ohne
  Raumverfeinerung und ohne linearen Massstab ein").** `spec/PHASE1_PROTOCOL_v1.md` §2a: die
  Kurve kann auf `N_solve = k N` loesen (`k` Zweierpotenz; `nested_node_index`,
  `spec/HEX_FV_SOLVER_v1.md` §2: Knoten `(i, j)` von `N` ist `(k i, k j)` von `k N`, bitgleiche
  Koordinaten, geprueft), Injektion im getimten Aufruf, Fehler auf `N`; die feine Anfangsbedingung
  kommt aus den Modenkoeffizienten und muss `u0` auf den Auswertungsknoten reproduzieren
  (Negativkontrolle: fremde Koeffizienten, eine Aenderung um 1e-9). `CostAccuracyPoint.n_solve`
  neu (Formatbruch, §5a). `decide_preregistered` akzeptierte nur `_REGISTERED_REFINEMENTS = (1,)`,
  bis der Owner registriert (`PROPOSED_REFINEMENTS = (1, 2, 4)`; seit 437f627 `(1, 2)`, ADR-003 E1 = A). §2b: `exact_linear_map` (T1-Orakel
  aus der Basis, kein Fit), `PODRidgeBaseline.factors()`, `linear_comparator_point` (gleiches
  Timing, Leakage-Guard vor jeder Messung, von keiner Regel gelesen). Pilot auf IDs
  `900100..900149` ohne Modell (erste Runde, Orakel-Anfangsbedingung): Boden der Kurve auf
  `N = 32` mit `k = 1, 2, 4` 16-mal tiefer (Dreieck 3.47e-3 -> 2.15e-4, Torus 2.09e-3 -> 1.30e-4),
  zweite Ordnung im Raum (Faktoren 4.1/4.3), exakte lineare Abbildung ~5e-16 in Mikrosekunden.
  **Korrektur der Begruendung:** die registrierte Kurve ist wegen "keine Extrapolation" H0-lastig,
  nicht GINO-beguenstigend; die Verfeinerung nahm auf einem Gitter hypothetischer Ausgaenge
  (1886 Zellen je Fall) keinen `k = 1`-Claim weg und macht den Vergleich im realistischen
  GINO-Bereich erst entscheidbar (ADR-003). Die Vorregistrierung ist **nicht** geaendert (kein
  Konflikt mit PR #91); der Owner-Entscheid steht in
  `docs/ADR/ADR-003-Phase1-baseline-refinement-and-linear-comparator.md`. 27 neue Tests, 9 neue
  Mutanten (M163 ueberlebte zuerst: Fail-fast-Test ergaenzt).
  _Evidenz (erste Runde):_ `results/2026-11-05_d-t1-instruments_local-gate.log`,
  `results/2026-11-05_t1-baseline-refinement-pilot.json`.
  - [x] **Selbstpruefung der ersten Runde: blinder Fleck Anfangsbedingung, faire Prolongation und
    Richardson (2026-11-05, zweite Runde).** Die erste Runde startete den verfeinerten Loeser von
    der **exakten** feinen Anfangsbedingung aus den Modenkoeffizienten, ungetimt — Information, die
    das Modell nie sieht. Jetzt `prolongation="linear"` (Default, fair): `prolongate_linear`
    (`spec/HEX_FV_SOLVER_v1.md` §2, P1-Interpolant auf der groben Triangulation, bitgleich mit einem
    unabhaengigen Paritaets-Orakel, zweite Ordnung) **im getimten Aufruf**; `"exact"` bleibt als
    Orakel-Obergrenze, ungetimt, nicht registrierbar. Dazu `richardson=True`
    (`scheme="cn_richardson_h"`, `(4 u_2k - u_k)/3`, beide Loesungen in einem getimten Aufruf, nur
    berichtet). Punktfelder `prolongation`, `scheme`; Entscheidung bindet `scheme = cn` und die
    Prolongation (`none` fuer `k = 1`, registriert `linear` darueber). **Falsifikation:** mit der
    fairen Prolongation bringt die Verfeinerung wenig — der Interpolationsfehler der
    Anfangsbedingung ist selbst O(h_N^2), eine Stufe hilft noch, die zweite nicht mehr, Richardson
    laesst genau diesen Fehler stehen; der Faktor 16 (und Richardson >100) gilt nur fuer das
    Orakel (`N = 16` in den Tests; `N = 32` in der r2-Pilotmessung, Zahlen in ADR-003). Die
    Differenz ist die Information in der Anfangsbedingung; eine generische Prolongation hoeherer
    Ordnung (spektral, Gitter-Eigenbasis) ist als offenes Instrument benannt. 13 neue Tests, 6 neue
    Mutanten, 2 Mutationsstellen nachgezogen; Oracle v2 mit CLI (`--threads` pinnt BLAS/torch vor
    dem numpy-Import, Stichproben, Gitter, Modi).
    _Evidenz:_ `results/2026-11-05_d-t1-fair-prolongation_local-gate.log`,
    `results/2026-11-05_t1-baseline-refinement-pilot_r2_{triangle_dirichlet,torus_periodic}.json`.
- [x] **DDP v1.1: Fehler nach `backward` abgestimmt + 3-Rank-Evidenz (2026-11-02, Linux-Container;
  offen aus dem DDP-Eintrag unten: "Fehler in backward/optimizer.step", "> 2 Ranks").**
  `spec/DDP_RUNNER_v1.md` Abschnitt 3.6: Clipping, Optimizer-/`GradScaler`-Schritt und EMA-Update
  laufen nach DDPs Gradienten-All-Reduce; warf dort ein Rank, verliess er den Lauf allein, und die
  Peers warteten in der naechsten Abstimmung bis zum Prozessgruppen-Timeout (rot reproduziert gegen
  f414a98: Rank 0 bekam `RuntimeError: Application timeout caused pair closure` statt
  `PeerRankError`, danach liefen die Ranks im Test-Job auseinander). Jetzt haelt der Rank den Fehler
  (ein OOM bekommt zuerst die Rettung), und der naechste Abstimmungspunkt wirft ihn auf allen Ranks:
  `_agreed_next` traegt dafuer einen dritten Zaehler im selben All-Reduce (kein zusaetzlicher
  Kollektiv-Aufruf je Schritt; auch im letzten Schritt einer Epoche), `_save_mid_epoch` stimmt vor
  jedem Gather/Write ab (kein Checkpoint eines auf einem Peer gescheiterten Schritts). Fehler
  *innerhalb* von `backward` bleiben offen (Peers sind schon im All-Reduce; Timeout/NCCL-Watchdog).
  Neu: 3-Rank-gloo-Job (12 Trainings-Samples, globaler Batch 3 x 2, Validierung 2/2/1 per
  `ExactDistributedEvalSampler`) == Single-Process-Lauf mit Batch 6 bis 1e-12, alle drei Ranks
  bitgleich; gepaddeter Val-Sampler, NaN-Skip, Forward-Fehler und die drei Post-Step-Szenarien
  enden auf allen drei Ranks. 8 neue Tests, 4 neue Mutanten. Die Spec-Zeile "Mid-epoch resume:
  resume stays at epoch boundaries" war seit #94 veraltet und ist korrigiert.
  _Evidenz:_ `results/2026-11-02_ddp-post-step_local-gate.log`.
  - [x] **Kritische Nachpruefung desselben PRs (#97, 2026-11-02).** Drei Luecken gefunden und
    geschlossen, jede zuerst rot gegen den PR-Kopf 8448003: (1) `GradScaler.unscale_` lief nach dem
    All-Reduce, aber ausserhalb des gehaltenen Bereichs -> jetzt in `_apply_update`; (2)
    `PeerRankError` sagte "see that rank's log", nannte den Rank aber nicht, und dort war nichts
    geloggt -> jede abgestimmte Ausnahme nennt die gescheiterten Ranks (`failed_ranks`, ein
    One-Hot-All-Reduce nur im Fehlerpfad) und wird auf ihnen mit Traceback geloggt; (3) scheiterte
    die Abstimmung selbst (Peer tot, Timeout), ersetzte der Transportfehler die eigentliche
    Ursache -> `keeping` reicht die eigene Ausnahme mit Notiz weiter. 5 neue Mutanten.
    Gesucht und nicht uebernommen: ein NCCL-Abort, der Peers aus einem haengenden `backward`
    befreit, existiert nur als private API (`ProcessGroupNCCL._abort`/`_shutdown`), nicht fuer gloo
    -> Fehler in `backward` bleiben beim Timeout/Watchdog.
- [x] **Mid-Epoch-Resume (2026-10-30, Linux-Container; ROADMAP-Punkt unten, Cross-Family GPT-6
  R89/R90 P1).** Vertrag `spec/MID_EPOCH_RESUME_v1.md`, `RunnerConfig(save_every_n_steps=n)`: alle
  n globalen Schritte wird der Resume-Checkpoint mit der Position in der Epoche neu geschrieben
  (Epochen-Startzustand von RNG und Loader-Generatoren je Rank, bisherige Losses/Gradnormen,
  Skip-Zahl). Resume: Iterator aus dem Epochen-Startzustand neu erzeugen, die erledigten Batches
  laden und verwerfen (reproduziert auch Worker-RNG), dann den RNG der Unterbrechung
  wiederherstellen. Behauptung und Beleg: unterbrochen == ununterbrochen, bitgleich (Gewichte,
  EMA, Epochen- und Val-Berichte, Anomalie-Historie) -- mit explizitem Generator und ohne, mit
  2 DataLoader-Workern und Worker-RNG-Rauschen, mit Dropout und Python/NumPy-Stroemen, und als
  echter 2-Rank-DDP-Lauf mit BatchNorm + Dropout + Rank-Seeds sowie mit
  `broadcast_buffers=False` und einem Buffer, den der Trainings-Forward liest. Positivkontrolle:
  ohne Mid-Epoch-Record weicht das Ergebnis ab. Unabhaengiges Review vor dem Merge (Sweep ueber
  jeden Abbruchschritt, Scheduler, Warmup, NaN-Skips, Kadenzen, Worker: sauber) fand 4 Befunde,
  alle rot reproduziert und behoben: (1) DDP mit `broadcast_buffers=False` setzte jeden Rank auf
  Rank 0s Buffer -> rank-eigene Buffer im Record; (2) ein Resume mit anderer Batch-Groesse oder
  Datensatzlaenge lief still durch (Batch-Groesse 4: Fast-Forward frisst die Epoche) -> Loader-Form
  im Record, Abweichung abgelehnt; (3) unter DDP fehlte die Anomalie-Historie -> je Rank
  gesichert; (4) zwei Waechter ohne Test (Skip-Zahl, abgestimmte Position) -> Tests. Codex fand
  (1) und (3) ebenfalls und dazu (5): ein Generator, der nur dem Sampler gehoert
  (`RandomSampler(ds, generator=g)`), fehlte im Epochen-Startzustand -> Fast-Forward ueber die
  Permutation der ersten Epoche; rot reproduziert, jetzt erfasst (auch im Batch-Sampler und mit
  `batch_size=None`), fremde Generator-Namen abgelehnt. Eigene
  Gegenpruefung: die Spec-Behauptung, bei `persistent_workers=True` bleibe die Sample-Reihenfolge
  erhalten, war falsch (mit und ohne Generator) -> die Kombination wird abgelehnt. 21 Mutanten
  (je ein Waechter aus); einer davon zeigte einen ueberfluessigen Buffer-Sync vor dem Mid-Save
  (aequivalenter Mutant) -> entfernt. Grenzen (Spec Abschnitt 4): CUDA-RNG, nicht-persistente
  Buffer, gleiche Maschine/Software.
- [x] **Issue #82: Restbefunde der Equalita-Runde f1b54bc (2026-10-30, Linux-Container).** Jeder
  Punkt gegen main @a19c992 nachgemessen. Offen und jetzt behoben: F-E5 (Spec Abschnitt 8 "keine
  Funktion liefert inf" war falsch: `IQM([1e308] * 3)`, der Median zweier Dauern von 1.5e308 s,
  Bootstrap-Mittel und Quantile ueberliefen auf endlichen Eingaben) -> `_finite_stat` rechnet nur
  im Ueberlauffall auf einer exakt mit einer Zweierpotenz skalierten Kopie nach, jedes endliche
  Ergebnis bleibt bitgleich; F-E3 (`{**fields, **source_revision()}` -> "unknown manifest keys")
  -> optionaler Manifest-Schluessel `worktree_dirty` (bool, mitgehasht); Break-even an die
  Gleich-Genauigkeits-Regel gebunden (`break_even_at_equal_accuracy` rechnet die Baseline-Latenz
  aus der Front nach statt sie anzunehmen); Zitat korrigiert: der Code resampelt Seeds und
  Sample-IDs unabhaengig (gekreuztes Design) = Pigeonhole-Bootstrap (Owen 2007, AOAS 1(2):386-411,
  konservativ), nicht das genestete Schema von Davison/Hinkley 3.8; Modul-Docstring "numpy only"
  korrigiert. Schon vorher erledigt (nur Statuspflege): F-E2 Hardware-Werte, F-E4 `\Z`,
  Break-even-Overflow (HNT-R86-04), AMP/Backend auf Entscheidungs-Ebene (R4-F3, D7),
  `n_seeds == 5` (Equalita R2). 8 neue Tests rot gegen a19c992, gruen jetzt; eine Positivkontrolle
  (normale Werte bitgleich). Codex-Review von #93: zwei echte Fehler im ersten Wurf (der
  Ueberlauf-Rueckfall skalierte alle Zeilen neu, eine Zeile 5e-324 unterlief zu 0; Break-even warf bei
  oberer Schranke 0 statt `None`) -> rot reproduziert, behoben. 5 neue Mutanten, volle Probe 125/125. _Evidenz:_
  `results/2026-10-30_issue82_local-gate.log`. Offene Messung aus #82 nachgeholt: Radius-Tie-Survey unter Linux
  (Container, Python 3.12.3, torch 2.6.0, numpy 2.5.3, neuraloperator 2.0.0, @a19c992 sauber):
  Tie- und Flip-Zahlen aller 48 Kandidaten identisch zu Windows 2026-10-20, dieselben 9 tie- und
  flip-freien Kandidaten, 960 Backend-Graphen ohne Abweichung; verschieden nur der gemessene
  float32-Distanzfehler nahe dem Radius (BLAS-Rundung, 16/48 Kandidaten). Abstand >= 2x
  float32-Fehler haben auch unter Linux nur drei (latent 16 mit 1.5 / 2.25 / 2.75).
  _Evidenz:_ `results/2026-10-30_gino_radius_tie_survey_float32-graphs_linux.json` (exit 0).
  Offen fuer den Owner: ob ein entscheidungsfaehiger Lauf `worktree_dirty == False` verlangen soll
  (heute nur aufgezeichnet); D4/D5 unveraendert.
- [x] **DDP-Integration des Runners (2026-10-30, Linux-Container; ROADMAP-Punkt unten, Cross-Family
  GPT-6 R89 P1 / Antwort 2026-10-28 A6).** Vertrag `spec/DDP_RUNNER_v1.md`, Modul `ddp_hex_v3.py`,
  `RunnerConfig(distributed=True)`. Vorher: nur `is_main_process`, kein `set_epoch`, Validierung
  rank-lokal, keine Barriere nach dem Checkpoint-Write. Jetzt: `set_epoch` auf Train-/Val-Sampler;
  gleiche Schrittzahl je Rank (sonst `DistributedContractError` statt Haenger); NaN-Skip als ODER
  ueber alle Ranks vor `backward` (sonst Deadlock im Gradienten-All-Reduce); Validierung auf dem
  ungewrappten Modul, exakte Partition geprueft (Index-Zaehlung per All-Reduce; der gepaddete
  `DistributedSampler` n=5/W=2 aus R89 D1 wird abgelehnt, `ExactDistributedEvalSampler` neu),
  `val_nrmse` aus float64-Summen `sqrt(sum e^2 / sum y^2)` (R89 D2); Checkpoint-Schritt und Resume
  per `run_agreed` (Fehler auf einem Rank -> Fehler auf allen, das All-Reduce ist die Barriere);
  Resume prueft Epoche/Schritt/Best-Wert/run_id und SHA-256 der geladenen Gewichte gegen Rank 0;
  `run_id` von Rank 0; FailureSignatures je Rank in `failures/rank{r}/`; Checkpoints ohne
  `module.`-Praefix. Nur Tensor-Collectives, kein Pickle.
  _Kritische Selbstpruefung vor dem Merge (gleicher Tag), fuenf Luecken geschlossen:_
  (1) ein `OperatorAdapterV3` um `model.module` haette den Trainings-Forward an DDP vorbei
  gefuehrt (kein Gradienten-All-Reduce, Ranks divergieren still) -> `adapter.model is model`
  Pflicht; (2) Konstruktions-Pruefungen waren selbst nicht abgestimmt (falsches
  `is_main_process` nur auf Rank 1 -> Rank 0 haengt im run_id-Broadcast) -> Konstruktion in
  `run_agreed`; (3) eine Exception im Forward/Loss eines Ranks liess die anderen haengen -> der
  Schritt-Status traegt jetzt 0/1/2 (ok/Skip/Fehler) im selben All-Reduce; (4) die
  Entscheidungswerte der Validierung sind rank-0-gebunden (Broadcast nach dem All-Reduce, keine
  Annahme ueber Bitgleichheit der Backends); (5) rank-eigene RNG-Stroeme (torch/Python/NumPy)
  werden vor jedem Resume-Save gesammelt und beim Resume je Rank restauriert (Dropout +
  Rank-Seeds: Resume == ununterbrochen, bitgleich). Dazu: Val-Sampler muss deterministisch sein
  (zweimal gelesen), NCCL-Tensoren auf dem Runner-Device. Gemessen statt angenommen: Forward ohne
  Backward auf allen Ranks funktioniert mit default-DDP, `find_unused_parameters` und
  `static_graph` (torch 2.6.0).
  _Zweite Runde nach unabhaengigem Review von a875020 (gleicher Tag), sechs Befunde, alle mit
  echtem 2-Rank-Lauf reproduziert und geschlossen:_ (1) ein Fehler VOR dem Forward (fehlender
  `target`-Key, OOM in `.to(device)`, Adapter-Kontext) liess bei Modellen mit Buffern (BatchNorm,
  `broadcast_buffers=True`) den Peer im Buffer-Broadcast haengen -> Vorbereitung + naechster Batch
  werden vor dem DDP-Forward abgestimmt ([Fehler, erschoepft] je Schritt); (2) BatchNorm-/EMA-Buffer
  divergierten je Rank, die gepoolte Metrik gehoerte zu keinem Modell (0.91806 vs. 0.92015 fuer
  Rank 0s EMA) -> Buffer-Sync von Rank 0 vor Validierung und Save; (3) Konfiguration nicht
  abgeglichen (`resume_from` nur auf Rank 0 -> Haenger) -> Config-Digest bei der Konstruktion;
  (4) `len()` eines IterableDataset kann luegen -> Schrittzahl wird pro Schritt abgestimmt
  (IterableDataset dadurch erlaubt); (5) Resume gab allen Ranks Rank 0s Loader-Generator ->
  je Rank gesammelt/restauriert; (6) zwei blinde Tests (Python/NumPy-Stroeme, Rank-0-Bindung
  unter gloo unbeobachtbar) -> Verlust haengt jetzt von beiden Stroemen ab, Fault-Injection
  verschiebt Rank 1s All-Reduce-Ergebnisse um 1 ulp.
  _Dritte Runde (Review von 205f293):_ alle fuenf Befunde der ersten Runde vom Reviewer erneut
  reproduziert und als geschlossen bestaetigt; neu: (1) Regression des Buffer-Syncs -- der
  Namensabgleich pruefte keine Shapes, ein je Rank anders geformter nicht-persistenter Buffer
  (`broadcast_buffers=False`) brach gloo mit SIGABRT ab -> Signatur aus Name, dtype und Shape;
  (2) OOM in der Batch-Vorbereitung unter DDP ohne Rettung -> gleiche Rettung wie im Schritt;
  (3) RNG-/Generator-Zustaende kamen bei `map_location=<cuda>` als CUDA-Tensoren an -> `.cpu()`
  (auch im bestehenden `resume_utils.restore_rng_states`; CUDA hier nicht gelaufen);
  (4) der effektive AMP-Modus (bf16-Rueckfall je GPU) gehoert in den Konstruktions-Abgleich.
  _Abschlusspruefung (Review von 0e86c52):_ keine Befunde; die vier Fixes aendern weder die
  Reihenfolge der Collectives noch den Single-Process-Pfad. Mitgenommen: die OOM-Rettung wirft nie
  (sie laeuft vor der Abstimmung), die bewusste Ablehnung rang-abhaengiger Buffer-Shapes steht in
  der Spec.
  Evidenz: echter 2-Rank-gloo-Lauf (CPU, float64) == Single-Process-Lauf (Gewichte, EMA,
  `val_nrmse`, `mean_loss` <= 1e-12; beide Ranks bitgleich); Resume 2+2 == 4 Epochen bitgleich
  mit mischendem `DistributedSampler` (auch mit Dropout und Rank-Seeds); jedes Fehlerszenario
  (gepaddeter Val-Sampler, NaN auf einem Rank, Forward-Fehler, Konstruktionsfehler, Schreibfehler
  Rank 0, ungleiche Batchzahl, Resume-Datei fehlt/abweichend auf einem Rank) endet auf beiden
  Ranks mit der erwarteten Ausnahme statt Haenger; Welt 1 == ohne DDP bitgleich; BatchNorm: Buffer
  beider Ranks bitgleich, Metrik == Rank 0s EMA-Modell auf dem ganzen Val-Satz, Resume bitgleich.
  Mutationsprobe: 35 DDP-Mutanten (je ein Waechter aus). _Evidenz:_ `results/2026-10-30_ddp-runner_local-gate.log`.
  Offen (Spec Abschnitt 8): NCCL/CUDA, > 2 Ranks, mehrere Hosts, AMP unter DDP; CUDA-RNG je Rank,
  Worker-RNG; Fehler in backward/optimizer.step; Mid-Epoch-Resume.

- [x] **Cross-Family GPT-6 R88..R98 gegen main triagiert und eingebaut (2026-10-26, Windows).**
  Die meisten Befunde R88..R98 betreffen ein externes Sidecar (DDP-/Trust-/Katalog-Module), das auf
  main nicht existiert; eingebaut sind die zwei, die `ntk_trajectory_hex_v3.py` treffen.
  XF-R88-M2: `__module__`/`__qualname__` sind schreibbar, eine Callable-Instanz oder umbenannte
  Funktion kodierte exakt wie `math.sin`; ein Callable bindet jetzt nur unter einem Namen, der in
  `sys.modules` (statisch, ohne Import) zu ihm fuehrt; gueltige Eintraege behalten ihre v1-Bytes.
  XF-R34: ein `load_state_dict`-Hook oder -Override konnte das Geladene aendern, waehrend der
  Record die Snapshot-Bytes nannte; die geladene Kopie wird ueber ihre Parameter/Buffer gelesen
  (nicht ueber `state_dict()`, das ebenfalls Modellcode ist) und muss den Digest zurueckgeben.
  Rot auf 30e7ba2 nachgewiesen, Diskriminierung 13/13 (DK-20261026T093104-d5ef26d6c9aa),
  Mutationsprobe 84/85 (einzig M02, POSIX-only). Nicht eingebaut: list==tuple (Spec Abschnitt 3,
  bewusst; echtes GINO traegt Tupel), natives `OrderedDict._metadata` (wird nicht geladen).
  _Evidenz:_ `results/2026-10-26_xf-r88-r98_local-gate.log`.

- [x] **Phase-1-Protokoll-Instrumente + D4-Entscheidungshilfe Radius-Ties (2026-10-19, Linux-Container).**
  Vorregistrierungs-Abschnitte 4-7 hatten keinen Code: wie die Kosten-Genauigkeits-Kurve, die Latenz,
  der IQM, sein Konfidenzintervall, die Entscheidungsregeln, der Break-even und das Lauf-Manifest
  berechnet werden, stand nur als Prosa. Neu `spec/PHASE1_PROTOCOL_v1.md` + `phase1_protocol_hex_v3.py`
  (numpy): Timing-Protokoll (Warm-up/Wiederholungen, Median, Perzentil-Bootstrap, injizierbare Uhr),
  Baseline-Sweep je `(N, steps)` mit Cluster-Bootstrap der Latenz, Pareto-Front + log-log-Interpolation
  (ausserhalb des Messbereichs `None`, nie Extrapolation), IQM als getrimmtes Mittel (`int(0.25 n)` je
  Seite; fuer 5 Seeds die mittleren drei), zweistufiger gepaarter Bootstrap (Indexsaetze EINMAL gezogen,
  fuer alle Testsets identisch, Chunking ohne Einfluss), `decide_test_set` (gleiche Laufzeit / gleiche
  Genauigkeit / Baseline-Floor / kein Claim), `break_even_queries`, `build_run_manifest` (fail-closed
  Schema, SHA-256 ueber kanonisches JSON). 37 Tests mit Closed-Form-Orakeln; 12/12 Mutanten rot
  (`results/2026-10-19_phase1-protocol_local-gate.log`). Dazu `scripts/oracles/gino_radius_tie_survey.py`
  (Adapter-Regel `_radius_ties`): Default latent 32 / 2.5 hat auf N=64 und N=128 je 4 Ties; tie-frei auf
  allen fuenf vorregistrierten Gittern sind latent 16/24/48 mit `radius_factor` 1.5/2.25/2.5/2.75
  (12/48). Keine Default-Aenderung, kein Modell, kein T1-Fit; D4/D5 bleiben Owner-Entscheid.
  _Evidenz:_ `results/2026-10-19_phase1-protocol_local-gate.log`,
  `results/2026-10-19_gino_radius_tie_survey.json` (quellgebunden, exit 0).
  _Korrektur 2026-10-20 (Equalita-Review von f1b54bc):_ F-E1 `decide_test_set` an die vorregistrierte
  Statistik gebunden (0.95 / 10 000 / 0.25, sonst `DecisionInputError`); Orakel-Tests gegen die
  ueberlebenden Mutanten D4/D5/D10 (Konfidenzniveau, Seed-Achse); F-S4 Survey vergleicht float32- und
  float64-Graphen des Backends: 9 statt 12 Kandidaten empfohlen
  (`results/2026-10-20_gino_radius_tie_survey_float32-graphs.json`).
  _Zweite Runde 2026-10-20 (Equalita R2 @35a5a45):_ Teilmengen-Faelscher (3 von 5 Seeds, 20 von 500
  Samples) kippten H0 in "advantage" -> `decide_test_set` bindet jetzt auch `n_seeds == 5` und
  `n_samples == 500`; NEP-50-Vergleich, `low >= 0` und einmaliges Lesen von `high` (TOCTOU) gehaertet.
  Latent 48 / 2.75 flippt unter 248 von 864 emulierten Summationsreihenfolgen -> 8 Kandidaten empfohlen.
  Rest in #82.
  _Cross-Family 2026-10-21 (GPT-6 HEX-P1-01, R2-Paarung):_ ein per `dataclasses.replace` gefaelschtes
  Summary mit intakten Labels kippte H0 in "advantage" (@3b041db nachgestellt). **API-Bruch:**
  `decide_test_set` ist nur noch Diagnose (`"grade": "diagnostic"`); entscheidungsfaehig ist
  `decide_preregistered` (Rohfehler 5x500, registrierte Seeds/IDs/Gitter, Manifest-Digest, Bootstrap
  intern, Record mit SHA-256 der Rohbytes) + `verify_preregistered_decision`. Signatur/Attestierung
  (Schritt 4) offen. `paired_bootstrap_iqm` paart nur noch bei gleichen `sample_ids` (`PairingError`;
  Dreieck 100000.. vs Torus 200000..) und rechnet in C-Ordnung (Punktschaetzer hing @3b041db um 1 ulp am
  Speicherlayout).
  _Equalita R4-F1 2026-10-21 (@646254d):_ echte Baseline-Kurven auf fremdem steps-Gitter
  (1,8,16,24,32,48,64) bzw. fremder Lattice (n=64 unter n=32) kippten H0 in "advantage", der Record
  nannte trotzdem die registrierten steps/n. **API-Bruch:** `decide_preregistered` nimmt
  `baseline_curve` (Tupel `CostAccuracyPoint`, neues Pflichtfeld `domain`); jeder Punkt wird an
  steps/n/domain/sample_count geprueft, der Record aus den Punkten geschrieben; die zwei Float-Listen
  werden abgelehnt (`TypeError`). Manifest braucht `hardware.amp = False` (R4-F3). Grenzen:
  Eingabe-Identitaet (sample_ids/Dataset-Digest je (test_set, n), R4-F4), Fast-Kopien (R4-F2),
  Handbau-Punkte (authenticity) -> spec/PHASE1_PROTOCOL_v1.md 5a.
  _Equalita R5-F1 2026-10-21 (@d6cfdec):_ echte Kurven mit Solver kappa=2 bzw. T=0.02 gegen die
  registrierte Wahrheit kippten H0 in "advantage" (Record bei kappa ununterscheidbar). **API-/Format-
  Bruch:** `CostAccuracyPoint` traegt acht neue Pflichtfelder (kappa, t_final, task_config_sha256,
  rtol, warmup, repeats, timing_protocol_sha256, clock), geprueft gegen [D1], dt == t_final/steps, rtol
  1e-12, `TimingProtocol()` und `time.perf_counter`; Record-Eintraege der Punkte wachsen entsprechend (alte Records verifizieren
  nicht mehr). R5-F3 einmaliges Lesen jedes Felds, R5-F4 Plausibilitaet (>= 0, CI geordnet). Grenze neu
  benannt: Maschine/Threads (Prereg :141/:144, keine Seite traegt eine Maschinen-Identitaet; Owner).
- [x] **NTK-Trajektorie (#60 Punkt 2, 2026-10-22).** `PARAM_NTK_v1` (seit #71) misst die
  Parameter-NTK an einem Parameterpunkt; der Statuskommentar auf #60 vom 2026-10-20 nannte
  Punkt 2 deshalb noch offen. Neu: `spec/NTK_TRAJECTORY_v1.md` (PROPOSED),
  `src/toolkit/ntk_trajectory_hex_v3.py`: dieselbe Messung an einer vorab deklarierten
  Checkpoint-Folge eines Laufs (GPT-6-Roadmap 2026-10-19, Schritt G2). Relative Drift,
  Kernel-Distanz/-Geschwindigkeit (Fort et al. 2020), Modenkopplung in der Basis, effektiver
  Rang, optional Kernel-Target-Alignment; Null-Kerne ergeben `null`, nie `inf`. Bindung: die
  Digests rechnet das Modul selbst aus den gemessenen Bytes (State-Dicts, Eingabe, Basis,
  Parametersignatur, Kerne, Record); fremde Hash-Strings werden nicht angenommen (Kritikpunkt
  am GPT-6-Parallelmodul vom 2026-10-19). Befund am echten Backend: neuraloperator 2.0.0 legt
  Konstruktor-Metadaten (`_metadata`, mit `F.gelu` und der Klasse `SpectralConv`) in den
  State-Dict und entfernt sie in `load_state_dict` per `pop` aus dem uebergebenen dict. Der
  Vertrag bindet sie kanonisch (Callables per qualifiziertem Namen, Lambdas/gebundene Methoden
  verweigert), verlangt Gleichheit mit dem Modell (sonst andere Architektur) und laedt aus
  einer Kopie. Mutationsprobe: der Mutant "Schluesselnamen nicht gehasht" ueberlebte zuerst
  (der Split-Test deckte ihn nicht) -> Test fuer umbenannte Schluessel ergaenzt.
  _Evidenz:_ `results/2026-10-22_ntk-trajectory_local-gate.log`.
  Offen: welche Laeufe/Checkpoints/Eingaben in Phase 1 gemessen werden (Owner, Vorregistrierung);
  Laufzeitbudget fuer GINO-Groesse ungemessen.
  - [x] **HNT-R25-01 (Cross-Family GPT-6 R25, P2, 2026-10-23): byte-gleiche Checkpoints werden
    gemessen und markiert statt verweigert.** Der erste Entwurf verweigerte gleiche State-Digests
    als "falsch nummerierte Kopie". Gleiche Bytes beweisen aber weder eine Kopie noch echte
    Stationaritaet (lr = 0, eingefrorene Parameter, Plateau); die Sperre schloss gueltige
    Null-Drift-Trajektorien aus. Jetzt: jeder Checkpoint wird unter dem vollen PARAM_NTK_v1-Orakel
    neu gemessen und je Eintrag markiert (`state_unchanged_since_previous`,
    `repeated_state_digest_of`, `stationary_drift` = `measured_zero` nur bei bitgleichem
    Nachmess-Kern, sonst `not_measured`); `check_trajectory_record` verweigert Records, deren
    Markierungen den eigenen Digests widersprechen. `authenticity` bleibt `unattested`; eine
    falsch nummerierte Kopie ist auf Herkunftsebene abzulehnen (authentisierte
    Checkpoint-Provenienz, offen), nicht per Hash. Spec v1 im Draft geaendert (Abschnitt 2.1),
    weil #83 ungemergt ist und kein Record unter dem alten Vertrag existiert. Der Test der alten
    Sperre ist ersetzt (gleicher Input A-B-A, jetzt gemessen + markiert), der zugehoerige Mutant
    durch sechs neue ersetzt. _Evidenz:_ `results/2026-10-23_hnt-r25-01_local-gate.log`.

- [x] **CI rot auf #61 (`tests (cpu)`, Head 6d219d9): CG-V2-Tests hingen am BLAS-Kernel
  (2026-10-14).** `test_at_rounding_floor_where_v1_stagnates` und
  `test_acceptance_hangs_on_true_comparisons` setzten voraus, dass V1 `rtol=1e-16` auf
  `_hex_system(12)` nie erreicht. Das erreichbare wahre Residuum liegt selbst bei ~1e-16 und haengt
  von der Summationsreihenfolge des OpenBLAS-`ddot`-Kernels ab: mit `OPENBLAS_CORETYPE` =
  Haswell/Zen/Prescott konvergiert V1 (9.9e-17 / 9.8e-17), mit SkylakeX/Sandybridge stagniert es
  (lokal reproduziert; der CI-Lauf scheitert genauso; numpy 2.5.4 ist NICHT die Ursache). Auf Zen waren beide
  Tests unabhaengig vom Code rot (null Trennschaerfe); zwei weitere Tests (Skalierungs-Invarianz
  n=12, nicht-endlicher Floor) liefen dort still den Konvergenz- statt den Floor-Pfad.
  Fix (nur Tests): `_RTOL_BELOW_ROUNDING = 1e-17` (~u/11) fuer jede "rtol unerreichbar"-Praemisse;
  jeder Kernel stagniert (bestes Residuum 9.4e-17 .. 3.8e-16, <= 683/2000 Iterationen); der
  Skalierungstest pinnt den Status je Fall. CI-Schritt "FV solver + reference case across OpenBLAS
  kernels" faehrt die torch-freien FV/Reference-Suites unter Prescott/Sandybridge/Haswell/Zen (+SkylakeX
  bei AVX-512) und faellt mit den alten Tests sofort. Mutanten der V2-Akzeptanz (NaN akzeptiert,
  nie akzeptieren, Floor >= 1 akzeptiert) auf Zen und SkylakeX getoetet.
  _Phase-0-Evidenz kernelunabhaengig im Urteil:_ `hex_phase0_reference_oracle.py` unter allen fuenf
  Kerneln: 55/55 Urteilsfelder gleich (Kriterien inkl. I1, Ceilings); p und GCI_fine identisch auf
  4 Stellen, physikalische Groessen (GCI, Fehler) <= 5e-11 relativ verschieden; nur
  Rundungsdiagnosen (Eigen-Residuum ~1e-12, CG-Residuum ~1e-16, 7 Iterationsfelder) schwanken
  kernelabhaengig. _Evidenz:_ `results/2026-10-14_cg-v2-blas-kernel_local-gate.log`.

- [x] **Phase 0b I1 V2 (E1012-07 = A, 2026-10-12).** Marco hat entschieden: I1 bekommt eine
  versionierte V2 mit erreichbarer Schwelle; V1 bleibt als historischer, ehrlich roter Vertrag
  stehen (Blockiert, oben). `spec/HEX_FV_SOLVER_v2.md`: Annahme bei
  `||b - A x|| <= tol_eff ||b||`, `tol_eff = max(rtol, 8 u (|| |A| |x| || + ||b||) / ||b||)`,
  `u = 2^-53` (c = 8: Zeilen mit 7 Termen plus die Subtraktion von b, gamma_8-Schranke der
  Residuumsauswertung), konsultiert erst, wo V1 aufgibt; Status `converged` /
  `at_rounding_floor`, Rueckwaertsfehler `eta` berichtet. Ergebnis @d4acb27: N=24/48/96
  `converged`, N=192 `at_rounding_floor` (2.344e-13 > 1e-13, <= tol_eff 4.437e-12,
  eta 4.69e-17; 1e-13 dort NICHT erreicht); Loeser-Decke `verified_numerical_reference` unter
  I1 V2. Lokal Windows, CI offen.
  _Evidenz:_ `results/2026-10-12_phase0_reference_i1-v2.json`,
  `results/2026-10-12_pr61-i1-v2_local-gate.log`.

- [x] **Phase-1-Instrumente (#60, 2026-10-07).** Ohne Modell und ohne Training:
  Crank-Nicolson mit warm gestartetem CG im Loeser (exakter Verstaerkungsfaktor auf
  Eigenvektoren, Ordnung 2 in der Zeit, unbedingt L2-stabil, massenerhaltend auf dem Torus);
  Aufgabe T1 `hex-heat-operator` (`spec/HEAT_OPERATOR_TASK_v1.md`): exakte Wahrheit aus der
  Eigenfunktionsbasis ((m,n)/(n,m) als ein Eigenraum per Gram-Rang geprueft), Seeds je
  `sample_id`, Manifest mit SHA-256, Integritaet vs. Reproduzierbarkeit getrennt, Split ueber
  `dataset_split_hex_v3` (Integrationsbefund: der Splitter verlangt das `samples`-Attribut),
  Metriken rel. L2/H1(Energieform)/Max, Baseline zweiter Ordnung. Vorregistrierung als DRAFT.
  _Evidenz:_ `results/2026-10-07_phase1-instruments_local-gate.log`.

- [x] **Reality Anchor Phase 0b: `hex-heat-torus` + `hex-mms-tri`, Loeserschicht (#60, W1-K08,
  2026-10-07).** Damit ist Phase 0 komplett (0a + 0b). Neue mechanistische Schicht
  `hex_fv_solver_hex_v3.py` (`spec/HEX_FV_SOLVER_v1.md`): Dreieck-Dirichlet- und periodisches
  Torus-Gitter, Two-Point-Flux mit exakt symmetrischen Mittelpunkt-Leitfaehigkeiten,
  Positivitaets-Gate (jetzt auch variables kappa), explizites Euler, CG (SPD, fail-closed); die
  0a-Logik ist bitgleich umgezogen (0a-`study_sha256` unveraendert 6a366cdb...).
  `spec/REFERENCE_CASES_HEX_PHASE0B_v1.md`: Torus mit ebenen Wellen (exakt, Erhaltung C10,
  Isotropie in drei nicht aequivalenten Richtungen), MMS mit variablem kappa + Quelle
  (Orakel O1-O3 inkl. unabhaengiger FD-Pruefung der Quelle, Loeser M1-M3, Celik C5-C9 auf
  dem Zentroid-Wert, Iterationsfehler I1); zwei ReferenceSpecs fuer MMS (Orakel
  `mathematical_oracle`, Loeser `verified_numerical_reference`). Diskriminierung u.a.: kappa am
  Knoten (nur Ordnung 1), Quelle ohne Gradiententerm, vorzeitiger CG-Abbruch, nicht-konservativer
  Operator; das arithmetische Mittel der Knoten-kappa (zweiter Ordnung) besteht.
  _Evidenz:_ `results/2026-10-07_phase0b_local-gate.log`, `results/2026-10-07_phase0_reference.json`.
  **Ueberholt 2026-10-12 (PR #61):** "Phase 0 komplett" und die Loeser-Decke
  `verified_numerical_reference` fuer `hex-mms-tri` gelten nicht mehr. Die Evidenz von 2026-10-07
  beruhte auf dem rekursiven CG-Residuum; mit dem wahren Residuum ist I1 rot und die Decke
  `comparison_only` (siehe Blockiert oben). Der Eintrag bleibt als Lineage stehen.
  **Nachtrag 2026-10-12 (E1012-07):** unter I1 V2 ist die Decke wieder
  `verified_numerical_reference` (Eintrag "Phase 0b I1 V2" oben); unter I1 V1 bleibt sie
  `comparison_only`.

- [x] **Reality Anchor Phase 0a: Referenzfall `hex-heat-tri` + ReferenceSpec v1 (#60, #33,
  W1-K08, 2026-10-07).** ReferenceSpec v1 aus Draft #33 per Merge-Commit uebernommen (Commits
  erhalten; dessen CI-Rot: fehlender SOURCES-Eintrag fuer `spec/REFERENCE_SPEC_v1.md` und Pins
  vor den letzten Haertungs-Commits -> append-only nachgezogen). Neuer Vertrag
  `spec/REFERENCE_CASE_HEX_HEAT_TRI_v1.md`, Modul `reference_case_hex_v3.py`: Lame-Moden (m, n,
  sin/cos) sind exakte diskrete Eigenvektoren des 7-Punkt-Hex-Laplace (Engine-Gewicht) auf dem
  Dirichlet-Dreieck; Studie N = 16..128 reproduziert die Zahlen aus #60 (lambda_h 51.9649 ...
  52.6273, Celik p 1.998 / 1.993), Waermeloesung Ordnung 2.00, GCI_fine 2.51e-4 >= exakter
  Fehler 2.01e-4, alle Kriterien C1-C9 gruen, abgeleitete Decke `verified_numerical_reference`
  nur fuer diesen Context of Use. Positivitaets-Gate auf dem assemblierten Operator (#60 Punkt
  1): Vorzeichenstruktur + `dt <= h^2/(4 kappa)`, gegen `hex_positivity_max_dt` geprueft.
  Diskriminierung: 1-%-Gewichtsfehler, Gewichtsfehler erster Ordnung, Neumann-artige Slots und
  ein zu kleiner GCI-Sicherheitsfaktor fallen durch; Mutationsprobe 34/34.
  _Evidenz:_ `results/2026-10-07_phase0-hex-heat-tri_local-gate.log`,
  `results/2026-10-07_hex-heat-tri_reference.json` (study_sha256 6a366cdb..., Quelle d23dec8).

- [x] **Issue #59: Folgepunkte aus PR #58 (2026-10-07).**
  _DCP-Bundle (P2):_ `finalize_bundle` fsynct den Inhalt jeder im Manifest gelisteten Datei
  (`fsync_file`, `rb+`-Handle, Windows-tauglich), dann die Shard-Verzeichnisse, dann Manifest
  und Marker. Vorher waren nur die Verzeichniseintraege dauerhaft. DCPs `FileSystemWriter`
  synct per Default (`sync_files=True`); das Bundle-Protokoll haengt davon nicht mehr ab.
  _MetricSpec v4 (P2):_ `metric_semantics_label` steht in `__all__`; `spec/METRIC_SPEC_v4.md`
  Abschnitt 0 listet die oeffentlichen Namen, ein Test liest genau diese Liste.
  _dt-Vergleich (P3):_ zwei dt-Schluessel einer Trajektorie sind dieselbe Schrittweite, wenn
  sie auf dasselbe endliche float32 runden oder relativ innerhalb `2**-20` liegen (vorher nur
  relativ: 0.0 vs 1e-46 nie erkannt). Testpraemisse des Property-Tests korrigiert (0.0/5e-324
  sind float32-Zwillinge; Pool nutzt jetzt `2**-149`).
  _Evidenz:_ rot gegen die alten Bytes failures=5, errors=2 -> 536/536 OK; Mutationsprobe
  27/27 (M23-M27 neu); DCP-Oracles lokal exit 0; `results/2026-10-07_issue59_local-gate.log`.
  Weiter offen aus #59: Reality Anchor (#33/#60), dt-Gruppierung als deklarierter
  Quantisierungsvertrag (`dt_round_ndigits=-1` wird akzeptiert), Positivitaets-Hinweis
  (`safety=0.85` ist nicht positivitaetserhaltend; dokumentiert, kein Default verspricht es).

- [x] **Codex-Review #46 nach Merge von `main` (2026-09-28).**
  _EMA-Decay (PRRT_kwDOSwvSC86m2eei):_ die oeffentlichen Resume-Helfer nahmen `ema_state_dict`
  ohne `ema_decay` an, und der Loader uebersprang den Vergleich, sobald eine Seite fehlte (stilles
  Hybrid-EMA). Jetzt Pflicht beim Speichern (auch im Manager, auf jedem Rang) und beim
  Wiederherstellen, Gleichheit gefordert, `EMADecayError` vor jedem Restore. Entscheid: Alt-Checkpoints
  ohne Decay-Metadaten scheitern mit EMA (fail-closed), Ausweg Resume ohne EMA.
  _Zaehlangaben (PRRT_kwDOSwvSC86m2eeU):_ README-Zahlen aus eigenem Lauf, am Baum festgenagelt
  (`TestDocsContract`). Mutationsprobe: Decay-Mutant auf den neuen Code, drei Vertrags-Mutanten neu.
  _Evidenz:_ `results/2026-09-28_codex46-review_local-gate.log`.

- [x] **Review-Haertung 2026-09-27: Issues #40 und #42 geschlossen, Resume vollstaendig.**
  Alle Befunde vor dem Fix reproduziert (`results/2026-09-27_review-hardening_local-gate.log`).
  _Resume/Checkpoint:_ Der Resume-Checkpoint traegt jetzt den EMA-Zustand und den Best-Wert
  (`checkpoint_manager_state`); vorher startete das EMA nach Resume neu und `best_metric_value`
  bei `None`, sodass die erste Epoche ein besseres `best.pt` ueberschrieb. Uebernommen wird der
  Wert aus `best.pt`, wenn es dieselbe Policy, Lauf-ID (`run_id`) und denselben Metriknamen traegt
  und mindestens so gut ist wie der notierte Wert; ein anderes `ema_decay` beim Resume -> `ValueError`
  (Codex-Review auf #46). `CheckpointDurabilityError` (#40 P3-3): scheitert
  nach `os.replace` nur noch der Verzeichnis-fsync, wird der Best-Wert trotzdem committet (Speicher
  == Datei). `epoch`/`global_step` ueber `as_step_count` (inf/NaN/1.5/-1 -> `ValueError`, bool ->
  `TypeError`), in `load_resume_checkpoint` **vor** dem Ueberschreiben von Modell/Optimizer.
  `min_delta` NaN/inf -> `ValueError`. P3-2 per Test gepinnt.
  _Runner:_ Best-Checkpoint jede Epoche (vorher nur an `save_every_n_epochs`-Epochen), last/resume
  zusaetzlich nach der letzten Epoche; leere Validierung -> NaN + FailureSignature
  `Empty_Validation` statt Bestwert 0.0; Epoche ohne gesunden Schritt -> `mean_loss` NaN statt 0.0;
  `val_nrmse` = gepoolter relativer L2-Fehler statt MSE-Kopie; `RunnerConfig` validiert
  (`save_every_n_epochs=0` war ZeroDivisionError); `TrainingAnomalyDetector(window_size=1)` war
  StatisticsError, NaN-`spike_multiplier` schaltete die Erkennung ab.
  _Split (#42, #40 P3-1/5/6):_ Owner-Entscheid E0927-03 (Option B, woertlich in #42): die Invariante
  "keine Trajektorie in train UND val" gilt IMMER, unabhaengig von dt-Typen und `group_by_dt`.
  Umsetzung: die Split-Einheit ist die Trajektorie; unter `group_by_dt=True` bleiben die
  (trajectory_id, dt)-Gruppen fuer die Auswertung getrennt, landen aber immer auf derselben Seite
  (vorher 28/50 Seeds mit Trajektorie auf beiden Seiten bei dt 0.1+0.2); `val_fraction` und
  `min_val_groups` zaehlen Trajektorien; ein `val_group_keys_override`, der nur einen Teil der
  dt-Gruppen einer Trajektorie nennt -> `ValueError`. Bei einer Schrittweite je Trajektorie ist der
  Split je Seed unveraendert (gepinnt). dt-Schluessel einer Trajektorie, die sich nur unterhalb
  float32-Aufloesung unterscheiden (0.1 vs. `tensor(0.1)`), werfen weiterhin `ValueError` mit
  Hinweis auf `dt_round_ndigits` (Metadaten-Konsistenz). `trajectory_id`: 0-d
  numpy-Werte werden entpackt (1.5 -> Fehler statt 1), bool/bytes und nicht-kanonische Strings
  (`"012"`, `"+12"`, `" 12"`) abgelehnt, kanonische (`"12"`) bleiben gueltig; `Decimal('sNaN')`
  war bereits korrekt, jetzt gepinnt. `dt_round_ndigits` typvalidiert, Rundungs-Overflow ->
  `ValueError`.
  _Warmstart/EMA:_ Prefix-Transformationen scheitern bei Schluessel-Kollision (vorher still ein
  Tensor verworfen); optional `skip_shape_mismatch` mit Bericht; EMA-`decay` ausserhalb [0, 1]
  -> `ValueError`; `load_ema_state` respektiert `strict` auch im Full-State-Pfad.
  _Evidenz:_ neue Tests gegen die alten Modul-Bytes (HEAD 9538e87): failures=52, errors=16 (2
  Testmodule scheitern schon am Import neuer Namen; Shim-Lauf dieser 2 Module mit alter Logik:
  50 rot) -> mit Fix 372/372 OK, nach Codex-Review 378/378;
  Mutationsprobe 19/19 (mit Baseline-Pflicht) (`scripts/mutation_probe.py`, im Repo); Coverage 83 % -> **89,6 %**,
  `fail_under` 79 -> 87; warmstart 43 % -> 94 %, ema 56 % -> 88 %.

- [x] **Endlichkeitsvertrag `dt` beim Gruppieren (Issue #39, 2026-09-26).**
  `dataset_split_hex_v3`: mit `group_by_dt=True` wurde ein NaN-`dt` Teil des Gruppenschluessels;
  NaN != NaN, also bildete jedes Sample mit frischem NaN (`tensor.item()`, Arithmetik) eine
  eigene Gruppe und eine Trajektorie landete in Train UND Val (Repro auf `cdb81b2`: 50/50 Seeds).
  `_extract_dt_value` wirft jetzt fuer NaN/±inf (float, numpy float64, Skalar-Tensor) den
  Vertrags-`ValueError` `Sample 'dt' must be finite, got ...`, bevor der Schluessel gruppiert
  wird; ohne `group_by_dt` wird `dt` weiterhin nicht gelesen. Ein geteiltes NaN-Objekt verdeckt
  den Fehler (Identitaetsvergleich im Tupel) - die Tests erzeugen deshalb je Sample ein neues.
  _Evidenz: Rot 3 Methoden failures=36 -> 275/275 OK (skipped=2), Diskriminierung 8/8,
  `results/2026-09-26_issue39_local-gate.log`._

- [x] **Eingabevertrag `trajectory_id` + Zustandsreihenfolge Best-Checkpoint (Issues #36, #37,
  2026-09-25).** `dataset_split_hex_v3`: `int(trajectory_id)` warf fuer `inf` einen rohen
  `OverflowError` und schnitt nicht-ganzzahlige IDs still ab (1.5 und 1.7 → Gruppe 1, zwei
  Trajektorien in einer Split-Gruppe) → Vertrags-`ValueError` (`from exc`), exakte Integer
  unveraendert. `checkpoint_integration_hex_v3`: NaN wurde als Bestwert gespeichert und
  blockierte danach jede Verbesserung; `best_metric_value` wurde vor Konversion und Write
  gesetzt → jetzt validieren (NaN/±inf/10**400 → `ValueError`) → schreiben → committen.
  `runner_hex_v3` ueberspringt eine NaN/inf-Validierungsmetrik mit FailureSignature
  `NaN_or_Inf_Metric` statt abzubrechen (Muster Lightning `ModelCheckpoint`: NaN wird nie Best).
  _Evidenz: Rot 25 Tests failures=33 → 269/269 OK, Mutationsprobe 11/11, Differential alt/neu
  600/600 bitgleich, `results/2026-09-25_issues36-37_local-gate.log`._

- [x] **SOURCES.md vervollstaendigt + Provenance-Gate CI-enforced** — die 16 (jetzt 17)
  `src/toolkit/`-Eintraege sind erfasst (PR #5, LF-Normalisierung PR #6); `verify_sources.py`
  laeuft seit 2026-07-03 als blocking Step im CI-`gate`-Job (vorher existierte das fail-closed
  Skript, wurde aber nirgends automatisch ausgefuehrt — Integritaetsvertrag ohne Enforcement).
  _Evidenz: 17/17 PASS, `results/2026-07-03_coverage-baseline_gate.log`._
- [x] **Coverage gemessen + Gate gesetzt** — Branch-Coverage via `coverage.py` (7.15.0, gepinnt),
  Konfig in `pyproject.toml`, blocking im CI-`tests (cpu)`-Job. Ist-Wert **68%** ueber die 10
  Toolkit-Module (Engine wie beim Lint-Gate ausgenommen, Pflege via coworker-dde);
  `fail_under=65` als Ratchet knapp unter Ist. Zielkorridor 80–90% (Scientific-Python-Guide;
  Ratchet-Praxis: Schwelle folgt dem Ist-Wert nach oben, nie Wunschwert ueber Ist).
  _Evidenz: `results/2026-07-03_coverage-baseline_gate.log`._
- [x] **Testluecke `dataset_split_hex_v3.py` geschlossen** — einziges Toolkit-Modul ohne
  jeden Test (0% Coverage, wurde nicht einmal importiert), obwohl Leakage-Safety das
  Kernversprechen des Moduls ist. Neu: `test_dataset_split_hex_v3.py` (34 Tests: kein
  Trajectory-Overlap, Partition vollstaendig+disjunkt, Seed-Determinismus, group_by_dt +
  dt-Rundung, Override-Pfade, Subset-Wrapper, Fehlerpfade) → Modul **95%**, Suite 112→146
  Tests. SOURCES.md-Eintrag append-only ergaenzt (SHA-First).
  _Evidenz: 146/146 PASS, `results/2026-07-03_coverage-baseline_gate.log`._
- [x] **Atomic-Checkpoint-Writer cross-platform-Bug gefixt** — `AtomicCheckpointWriter.
  save_torch_payload_atomic` (`checkpoint_integration_hex_v3.py`) fsync'te (a) den Temp-File ueber
  einen read-only (`"rb"`) Handle und (b) unbedingt das Parent-Directory. Beides scheitert auf
  Windows mit `OSError(EBADF)` bzw. `OSError(EACCES)` → der "fuer Cluster-Preemption kritische"
  durable Write war auf nicht-POSIX komplett funktionsunfaehig (15/110 Toolkit-Tests rot). Fix:
  Temp-File ueber `"rb+"` flush+fsync (Pattern python-atomicwrites: fsync des *Write*-Handles);
  Directory-fsync POSIX-only gegated (auf Windows liefert `os.replace`/MoveFileEx die Durability).
  +2 Regressionstests. CI (ubuntu) war gruen, aber der Cross-Platform-Korrektheitsfehler blieb.
  _Toolkit-Modul (kein Engine-Kanon → kein coworker-dde-Sync). Evidenz: 112/112 Toolkit-Tests +
  unabhaengiges Oracle (atomar + byte-faithful + nonzero), Windows `os.name=nt`._
- [x] **Lint-Baseline gesetzt** — `ruff check` von non-blocking auf blocking, ruff==0.15.8
  gepinnt, Konfig in `pyproject.toml`. 16 Toolkit-Defekte gefixt (14 unused imports, 1
  Redefinition, 1 toter Block). _Evidenz: `results/2026-06-18_lint-baseline_gate.log`._
- [x] **CI-Test-Gate** — neuer `tests (cpu)`-Job: CPU-torch + Engine-Doctests/Selftests
  (`scripts/engine_gate.py`, exit-korrekt) + 110 Toolkit-Unit-Tests. _Evidenz: s.o._
- [x] **Pre-Commit-Hooks** — `.pre-commit-config.yaml` (ruff lint + Hygiene/Secret-Hooks).
- [x] **Engine-Lint-Schuld + `__main__` exit-Code (coworker-dde-Sync).** In der kanonischen
  Quelle `coworker-dde/src/hexantk_v3.py` gefixt (F401 `field` Z.76, F541 5× f-string ohne
  Platzhalter, `__main__` fail-closed via `sys.exit`) und byte-identisch hierher gesynct
  (git-Blob `3dd0b2af55bedd0b7385e9f6569ce84a0f89cc7c`, verifiziert `git hash-object` beide
  Repos). Ruff (E/F/W, line-length 120) auf der Engine jetzt clean (6→0). `src/hexantk_v3.py`
  blieb in `extend-exclude` (Pflege damals via coworker-dde, kein hiesiger Lint-Enforce —
  verhinderte, dass ein coworker-dde-Edit die HexaNTK-CI bricht). **Nachtrag 2026-10-27
  (Gesamtbericht HXB-09):** Issue #74 hat die Richtung umgekehrt (hexa-ntk kanonisch, Spiegel
  nach coworker-dde), damit entfiel der Grund; die Engine ist jetzt im Lint-Gate (0 Befunde
  @c5f5072, keine Engine-Bytes geaendert), festgehalten in
  `TestDocsContract.test_engine_is_inside_the_lint_gate`. _Evidenz: coworker-dde-Fix-PR + Engine-Gate PASS._

## Offen

- [x] **Engine nach coworker-dde spiegeln (Folge von 2026-12-28).** `src/hexantk_v3.py` hatte hier Blob 5d1ebda, in coworker-dde c0a2ed6.
  Dieselben Bytes dorthin uebernehmen (Issue #74), danach die Zeile „Engine-Spiegel“ in `AGENTS.md` nachziehen.
  **Erledigt 2026-12-28:** coworker-dde #66 ist gemergt (ef3a0a4), beide `main` tragen Blob 5d1ebda.
- [ ] **ABSTAIN-Gate: Owner-Entscheid ueber den Einsatz (2026-12-21; fuer Phase 1 v1 am 2026-12-29 entschieden: nicht eingesetzt, offen fuer spaeter).** `spec/ABSTAIN_GATE_v1.md` Abschnitt 12:
  (1) fuer T1 oder eine spaetere Phase uebernehmen (Vorregistrierungs-Nachtrag VOR jeder T1-Zahl) und mit welchem
  alpha; (2) Gruppen- und Strata-Definition (Geometrie-, Randbedingungsfamilie); (3) Merkmalsquelle (Eingabeparameter
  jetzt, Operator-Latents erst mit trainiertem Operator); (4) ob neben dem torch-2.6.0-Pin je eine
  PhysicsNeMo-Umgebung (torch >= 2.13) gewuenscht ist. Planung: fuer alpha = 1/20, epsilon = 0.05, delta = 0.05
  ab n = 61 Kalibriergruppen (Spec Abschnitt 7). Nebenbefund: `requirements-operator.txt` zieht Pillow transitiv
  (matplotlib) ungepinnt, aufgeloest 2026-12-21 zu 13.0.0 (enthaelt die Fixes der GitHub-Advisories GHSA-5x8w-8jj5-q52h,
  GHSA-8g5g-8vmr-9782, GHSA-cp9v-662q-vvx9; die CVE-Nummern dazu nennen parallele Pruefungen uneinheitlich);
  eine Untergrenze waere Defense-in-Depth, der Code des Repos nutzt PIL nicht.

- [ ] **Engine-Abdeckung als Gate? (Gesamtbericht 2026-10-27, HXB-09).** Gemessen, nicht gegated:
  Branch-Coverage `src/hexantk_v3.py` 86 % (Engine-Gate allein) / 87 % (mit Toolkit-Tests),
  `results/2026-10-27_gesamtbericht_local-gate.log`. Ob daraus ein eigener `fail_under` im CI wird
  (eigene rcfile, die Toolkit-Schwelle `fail_under = 87` in `pyproject.toml` bleibt getrennt), entscheidet der Owner; jede CI-Aenderung
  kostet Laeufe.
- [ ] **Reality Anchor Phase 1 (#60): Owner-Freigabe der Vorregistrierung.**
  `spec/PREREGISTRATION_PHASE1_v1.md` ist ein DRAFT mit den Entscheidungen D1-D8 (Aufgaben-Konfig,
  Seeds, Stichprobengroessen, GINO-Raster/Budget, Hardware, BC-Achse nur periodisch in v1,
  optionale Abhaengigkeit `neuraloperator==2.0.0`, Lizenzanfrage GAOT/GINOT). Erst nach Freigabe:
  Datensaetze mit Manifest erzeugen, GINO-Raster auf Validierung, 5 Seeds, Testsets einmal,
  Kosten-Genauigkeits-Kurve der Baseline, Bericht mit IQM + Bootstrap-KI. Neumann-Achse braeuchte
  ein Neumann-Gitter im Loeser (v2; seit 2026-12-29 vorhanden, oben). Nachtrag 2026-10-19: die Rechenvorschriften der Abschnitte 4-7
  sind als Instrument festgelegt (`spec/PHASE1_PROTOCOL_v1.md`, oben unter Erledigt); offen bleiben
  D4 (Raster, <= 8 Konfigurationen; Radius-Tie-Tabelle als Entscheidungshilfe in
  `results/2026-10-19_gino_radius_tie_survey.json`) und die D5-Maschine. Nachtrag 2026-11-05: D4/D5
  liegen als Freigabekandidat in Draft-PR #91; vor der Freigabe zusaetzlich E1 (D-T1-2,
  Raumverfeinerung) und E2 (D-T1-1, linearer Massstab) entscheiden, Vorlage und Textbausteine in
  `docs/ADR/ADR-003-Phase1-baseline-refinement-and-linear-comparator.md` (Instrumente fertig, oben).
  Stand 2026-11-27: E1 ist entschieden (Owner 2026-11-08, Option A, ADR-003-Statuszeile seit b5aa428), aber
  nicht umgesetzt (`_REGISTERED_REFINEMENTS` unveraendert, Vorregistrierung DRAFT; Umsetzung laut ADR in einem
  PR mit Abweichungsvermerk, nachdem #91 und diese Linie auf `main` sind); E1b, E1c und E2 offen.
  Nachtrag 2026-11-30: E1 umgesetzt in 437f627 (`_REGISTERED_REFINEMENTS = (1, 2)`, 14 registrierte
  Punkte, Textbaustein Abschnitt 4 + Abweichungsvermerk Abschnitt 8; Vorregistrierung weiter DRAFT), vor #91.
  Nachtrag 2026-12-03: E1d (Sehnen-Effekt, beide Richtungen) ist als Diagnose messbar
  (`refinement_sensitivity`, oben unter Erledigt); die Entscheidung A / B1 / B2 / C ist Owner-Sache und offen.
  Nachtrag 2026-12-04: auf allen acht Pilot-Gittern gemessen (oben unter Erledigt): keine Anhebung, B1/B2 aendern
  keine Zelle (Folge von "keine Anhebung", kein eigener Befund), die Kontext-Lesarten wenden 0.6-1.6 % der
  Zellen von `H0` zu `advantage` (rasterabhaengig; rasterfrei als Flaeche in ADR-003). Die Entscheidung
  A / B1 / B2 / B3 / C bleibt Owner-Sache und offen, ebenso das 1-ulp-Klemmen (ADR-003 E1d).
  Nachtrag 2026-12-05: **E1d entschieden, A** (Vero, taktisch, unter Owner-Vollmacht bis 2026-12-08; Kommentar
  des Owner-Kontos in PR #118, 2026-12-05T17:02:20Z, Wortlaut in ADR-003 E1d "Entscheid 2026-12-05"). Begruendung
  dort: auch die Orakel-v3-Lesung trennt A, B1 und B2 nicht; B3 haengt an einer ungemessenen Annahme (mittlere Zeit
  gegen gespeicherten Median); eine Wahl nach Ansicht der Daten waere eine nachtraegliche Anpassung. Registrierte
  Regel, Schwellen und Vorregistrierung unveraendert; die Mischungslinie bleibt eine Lesart, keine Option.
  Nachtrag 2026-12-30: die Ausfuehrung ist fertig (`scripts/run_phase1.py`, oben unter Erledigt). Es fehlen nur Schritte des Owners auf der
  D5-Maschine (`docs/PHASE1_D5_ANLEITUNG.md`): zuerst die Wahl zwischen Lauf, Lauf mit Abbruchregel und anderer Frage, dann `--check`, die
  Generalprobe, die Epochenkosten mit Batch 10, dann der Freigabesatz.
  Offen bleiben das 1-ulp-Klemmen, E1b, E1c, E2 und der Folgepunkt Mittelwert-Zeiten (eigener Punkt unten).
  Nachtrag 2026-11-19: die Trainings-Anbindung steht (`spec/GINO_TRAINING_PHASE1_v1.md`, oben unter
  Erledigt). Sie zeigt sechs Einstellungen, die der Vorregistrierungstext nicht nennt (Clipping, EMA,
  Weight-Decay, Adam-Betas/eps, `eta_min`, letzte Epoche vs. `best.pt`) und dass die Auswahlstatistik
  nicht `val_nrmse` des Runners ist -- vor der Freigabe zu benennen (Spec Abschnitt 7).
  Nachtrag 2026-12-29: **alle offenen Entscheidungen stehen mit Empfehlung in `docs/PHASE1_ENTSCHEIDUNGSVORLAGE_2026-12-29.md`** (elf Punkte, am
  selben Tag alle wie empfohlen entschieden, oben unter Erledigt). **Offen vor der Freigabe:** Kostenmessung mit Batch 10 und Radius-Survey auf dem D5-Rechner, dann der
  Freigabesatz des Owners. Neu gefunden: Batch 500 passt auf `N = 128` nicht in den Speicher des D5-Rechners; `timed_samples` ist nirgends festgelegt und die
  Dauer der Vergleichskurven fehlt im Budget; der D4-Vorschlag ergibt nur 4 500 Schritte je Lauf (Empfehlung: Batch 10). Weight Decay und
  letzte Epoche nennt der Vorschlag vom 2026-10-29 schon.
- [x] ~~**ADR-003 E1d, Folgepunkt aus dem Entscheid A (2026-12-05): mittlere Zeiten mitspeichern, dann B3 neu
  bewerten.** Die Messpunkte tragen bisher nur Median-Zeiten; die B3-Lesung gegen die Mischungslinie (ADR-003 E1d,
  Nachtrag 2026-12-05, Punkt 3) setzt mittlere Zeit = Median voraus. Beim naechsten Messlauf die mittleren Zeiten
  neben den Medianen speichern (Orakel-Erweiterung, nur additiv), dann B3 neu bewerten. Keine Regel- oder
  Schwellenaenderung; eine andere Regel braeuchte einen datierten Abweichungsvermerk vor ungesehenen Daten.~~
  Messteil erledigt 2026-12-10 (oben unter Erledigt, PR #125); die Neubewertung selbst ist der naechste Punkt.
- [x] ~~**ADR-003 E1d: B3 neu bewerten (Owner).** Die Zahlen liegen vor (ADR-003 E1d, Nachtrag 2026-12-10, Punkte
  4-5 und "Fuer den Owner"): bei gemessenen Mitteln liegen 49.4-61.8 % (Dreieck) und 59.9-75.0 % (Torus) des
  B3-Bands zwischen den Bloecken ueber einer Mischung der zwei Nachbarpunkte (25 von 26 Kurven ueber der Haelfte),
  sofern die mittlere Zeit als Kosten gilt; zwischen zwei Laeufen derselben Kurve wandert der Wert um bis zu 11
  Prozentpunkte. Zu entscheiden: ob E1d bei A bleibt (Stand 2026-12-05) oder B3 erneut zur Wahl steht. Eine andere
  Regel braucht einen datierten Abweichungsvermerk in der Vorregistrierung vor ungesehenen Daten. Optional fuer
  den naechsten Messlauf: Einzelzeiten je getimtem Aufruf speichern und mehr als einen Lauf je Kurve messen, damit
  das Mittel ein Intervall bekommt (Kalibera und Jones 2013, Hoefler und Belli 2015).~~
  **Entschieden 2026-12-10, Owner-Entscheid E1210-01: E1d bleibt bei A**, B3 wird nicht erneut zur Wahl gestellt,
  ein Abweichungsvermerk in der Vorregistrierung entfaellt (Kommentar des Owner-Kontos in PR #125,
  2026-12-10T15:17:08Z; Wortlaut und Folgen in ADR-003 E1d, Punkt "Entscheid 2026-12-10 (E1210-01)"). Keine
  Regel, keine Schwelle, keine Zeile der Vorregistrierung geaendert. Der optionale Messausbau (Einzelzeiten,
  mehrere Laeufe je Kurve) ist damit kein Folgepunkt; er wird erst gebraucht, wenn E1d neu geoeffnet wird.
- [x] ~~**ReferenceSpec v1 (#33), Review-Befund.** `ConvergenceStudy.observed_order` wird nur auf
  endlich/positiv geprueft, nicht gegen die Werte der Levels nachgerechnet.~~ Ueberholt (Hinweis
  cross-family GPT-6 R88/R91-09, nachgemessen 2026-10-26): seit #61 (2c82d77) rechnet
  `ConvergenceStudy.__post_init__` die Ordnung aus den drei feinsten Levels nach
  (`_observed_order_from_finest_three`, `reference_spec_hex_v3.py`), verlangt konstantes
  Verfeinerungsverhaeltnis und monotone Differenzen und weist eine abweichende Angabe ab
  (`spec/REFERENCE_SPEC_v1.md`). Die Zeile war stehen geblieben.
- [x] ~~**dt-Gruppierung als deklarierter Quantisierungsvertrag (#59).** `dt_round_ndigits=-1` wird
  akzeptiert; Vertrag fuer zulaessige Werte und Semantik fehlt.~~ Ueberholt (nachgemessen
  2026-11-02): seit #58 (0a03436, 2026-10-05) verlangt `_validate_dt_round_ndigits`
  (`dataset_split_hex_v3.py`) `None` oder ein nicht-negatives int (bool abgelehnt), der Modul-Docstring
  nennt den Vertrag ("non-negative number of decimal places in dt's native unit"; negative Werte
  wuerden 0.1 und 0.2 auf 0.0 zusammenlegen), `test_dt_round_ndigits_non_negative_contract` prueft
  -1, -308 und `np.int64(-1)`. Die Zeile war stehen geblieben.

- [x] ~~**Coverage-Ratchet Richtung 80–90%.**~~ Erledigt 2026-09-27: 89,6 % Branch-Coverage,
  `fail_under = 87` (siehe oben). Schwaechste Module jetzt `runner_hex_v3.py` / `stress_hex_v3.py`
  (je 84 %). Draft-PR #20 (aelterer Ratchet-Versuch 79->91 + resume_from-Fix) ist damit inhaltlich
  ueberholt: resume_from kam mit PR #31, der Ratchet hiermit — Schliessen empfohlen.
- [x] ~~**Nachbarn der float→int-Klasse (P3).**~~ Erledigt 2026-09-27 (`as_step_count`, siehe oben).
- [x] ~~**Nachbarn im Split-Modul (P3, #42).**~~ Erledigt 2026-09-27 (siehe oben).
- [x] **Evidenz-Nachtrag zu frueheren Eintraegen (#40 P3-4).** Erledigt 2026-12-29, siehe oben. Damals: Die Angaben "Mutationsprobe 11/11"
  und "Differential alt/neu 600/600 bitgleich" (Eintrag #36/#37) stammen aus Skripten einer
  externen Sitzung, die nie ins Repo kamen; sie sind **aus dem Repo nicht reproduzierbar** und
  gelten hier nur als Bericht, nicht als Evidenz. Neue Mutationsbehauptungen nur noch mit
  Skript im Repo (Beispiel: `scripts/mutation_probe.py`).
- [x] ~~**`tests (cpu)` als Required Check.**~~ Erledigt, gemessen 2026-10-27 (Gesamtbericht
  NR-6): `gh api repos/marcohost33-maker/hexa-ntk/branches/main/protection/required_status_checks`
  liefert `contexts = ["gate", "tests (cpu)"]`, `strict = true`. Nur ein Messpunkt: der
  Branch-Schutz liegt ausserhalb des Repos. Historie: Laut externem Bericht (2026-09-21) war nur `gate`
  Required Check; ein roter Testjob blockiert den Merge also nicht. Nur der Repo-Owner kann das
  im Branch-Schutz aendern. Nachtrag 2026-10-07: ein Session-Handoff vom 2026-10-05 (Drive)
  meldet "Required gate + tests (cpu)" als gesetzt; aus dem Repo/der Agent-Sitzung nicht
  pruefbar (keine Branch-Protection-API) -> Owner bestaetigt, dann diesen Punkt schliessen.
- [x] ~~**Mid-Epoch-Resume.** `dataloader_state_dict` wird gespeichert/geladen, der Runner nutzt es
  aber nicht (Resume nur an Epochengrenzen). Fuer lange Epochen auf Preemptible-Clustern relevant
  (Muster: `torchdata.StatefulDataLoader`).~~ Erledigt 2026-10-30 (`spec/MID_EPOCH_RESUME_v1.md`,
  Eintrag unter Erledigt).
- [x] ~~**DDP-Integration des Runners.** Nur `is_main_process`-Guard; kein `DistributedSampler.
  set_epoch`, kein Barrier nach dem Checkpoint-Write, Metriken nicht ueber Ranks reduziert.~~
  Erledigt 2026-10-30 (`spec/DDP_RUNNER_v1.md`, Eintrag unter Erledigt). Offen daraus: NCCL/CUDA,
  > 2 Ranks, AMP unter DDP, CUDA-RNG je Rank, Fehler in backward/optimizer.step. Nachtrag
  2026-11-02 (v1.1): 3 Ranks und Fehler nach backward (Optimizer-Schritt, EMA) erledigt; offen
  bleiben NCCL/CUDA, > 3 Ranks, mehrere Hosts, AMP unter DDP, CUDA-RNG je Rank, Fehler in backward.
  Nachtrag 2026-11-10 (v1.3): AMP unter DDP mit CPU-`GradScaler` belegt (Autocast/CUDA/NCCL weiter offen);
  Resume gleicht jetzt alle geteilten Zustaende ab (oben unter Erledigt).
- [x] ~~**CI-Reproduzierbarkeit:** `numpy` ist im Testjob ungepinnt.~~ Erledigt 2026-10-14
  (siehe oben): `numpy==2.5.3` im Testjob, wie in den Evidence-Lanes; inline wie `torch==2.6.0`,
  weil `requirements-dev.txt` laut Kopf nur Dev-Tools pinnt.

- [x] ~~**Sparse-Gradienten im Runner.**~~ Entschieden und umgesetzt 2026-12-25 (Auftrag des Owners, offene Punkte
  abzuarbeiten; klare Ablehnung statt eigener Norm, `spec/DDP_RUNNER_v1.md` v1.12, Eintrag unter Erledigt). Befund vom
  2026-11-10: Ein Modell mit
  `nn.Embedding(sparse=True)` (von DDP unterstuetzt) bricht im ersten Schritt ab: `clip_grad_norm_`
  (torch 2.6.0) kennt `linalg_vector_norm` fuer `SparseCPU` nicht (`runner_hex_v3.py` `_apply_update`), und der
  Runner ruft es in jedem Schritt auf, auch mit `grad_clip_max_norm=inf`. Optionen: Norm ueber
  `grad.coalesce().values()` selbst berechnen, oder Sparse-Gradienten bei der Konstruktion klar ablehnen.
  Phase 1 (GINO) braucht keine Sparse-Gradienten.

- [x] **GINO unter DDP auf gloo nicht lauffaehig (entschieden 2026-11-27: GINO wird nie datenparallel trainiert, siehe unten; Befund 2026-11-23, Linux-Container, Python 3.12.3,
  torch 2.6.0, neuraloperator 2.0.0; `spec/GINO_TRAINING_PHASE1_v1.md` Abschnitt 8a).** Die Spec v1.0 fuehrte
  "DDP mit dem echten GINO" als nicht gelaufen und nahm an, es gehe, weil das Modul keinen Kollektiv-Aufruf
  hinzufuegt. Gemessen (torch 2.6.0; unter 2.12.1 gilt es nicht mehr, siehe Nachtrag 2026-12-25 am Ende dieses Punkts): `DistributedDataParallel(GinoRunnerModule(...))` wirft auf jedem Rank schon bei der
  Konstruktion `RuntimeError: Invalid scalar type` -- die zwei Spektralgewichte sind `complex64`-Parameter,
  DDP broadcastet bei der Konstruktion jeden Parameter, und gloo (torch 2.6.0) broadcastet keine komplexen
  Tensoren (All-Reduce geht). Schon 1 Rank reproduziert es: Praemissen-Test
  `TestRealBackend.test_ddp_on_gloo_refuses_the_complex_spectral_weights` (seit 2026-12-25
  `test_ddp_takes_the_complex_spectral_weights_only_if_gloo_broadcasts_them`; mit Negativkontrolle) laeuft im
  `gate`-Job. Phase 1 ist nicht betroffen (D5: eine CPU-Maschine, ein Prozess). Gemessene Optionen fuer den
  Owner, keine uebernommen: (1) Gewicht per `parametrize` reell halten -- scheitert an tltorchs
  `FactorizedTensor`; (2) komplexe Gewichte aus DDP ausnehmen, einmal als reelle Sicht broadcasten,
  Gradienten per Hook mitteln -- 2 Ranks bitgleich, mit SGD 3.7e-9 vom Einzelprozess (komplexe Gewichte
  exakt gleich), mit Adam 9.6e-4 (Adam verstaerkt float32-Rundung in fast-null Gradienten; gleich gross auf
  den von DDP selbst reduzierten reellen Gewichten, also nicht vom Hook). Nicht uebernommen, weil die
  zusaetzlichen Kollektive ausserhalb von DDPs Reducer an den Abstimmungspunkten des Runners
  (`spec/DDP_RUNNER_v1.md` 3.6/6) und unter der R14-Reihenfolgepruefung nicht gemessen sind. Owner-Entscheid
  (Spec Abschnitt 7, Frage 7): braucht Phase 1 je datenparallele CPU-Laeufe? NCCL nicht gelaufen.
  _Evidenz:_ `results/2026-11-23_gino_ddp_gloo.json` (quellgebunden).
  _Zweite Runde (Selbstpruefung, gleicher Tag, Spec v1.2):_ (a) Mechanismus im torch-2.6.0-Quelltext gelesen:
  `all_reduce`/`all_gather`/`scatter` wandeln komplexe Tensoren in Python per `view_as_real`, `broadcast` und
  DDPs `_broadcast_coalesced` nicht. (b) Die Adam-Erklaerung getestet statt angenommen (Orakel Teil D, ganz ohne
  Verteilung: Gradient des 4er-Batches gegen den aus zwei Haelften akkumulierten): SGD 3.7e-9, Adam 6.1e-4 --
  eine andere float32-Summationsreihenfolge allein verschiebt Adam-Gewichte nach 6 Schritten um ~1e-3, "bitgleich"
  gilt also nur bei gleicher Batch-Aufteilung und Thread-Einstellung. (c) Naheliegende dritte Option falsifiziert
  (Orakel Teil E): `init_sync=False` (in 2.6.0 nicht vorhanden, in der aktuellen Doku schon) per No-op-Ersatz von
  `_sync_module_states` emuliert -- DDP konstruiert, aber das erste `backward` scheitert mit demselben Fehler, weil
  DDPs Reducer den komplexen Gradienten-Bucket ebenfalls ohne reelle Sicht an gloo gibt; ein torch-Upgrade nur um
  `init_sync` loest den Befund also nicht. (d) Praemisse im `gate`-Job auch mit dem offiziellen CPU-Wheel
  torch 2.6.0+cpu bestaetigt. (e) Review-Befunde der Gemini-Linie vom 2026-11-21 ("Hexa-NTK Validierung und
  Haertung") am Code geprueft: `LATTICE_SLOTS`-Duplikat und `nb > 0`-Maske gibt es im Code nicht (Code: `nb >= 0`),
  `RelativeL2Loss` ist so ungewichtet wie `relative_l2` (gleiche Zellflaechen), die G4-Lesart `m/2 = 5.5` trifft
  die Spec nicht (`m` wird gerade gerundet) -- neu gegen das echte Backend getestet
  (`test_spectral_budget_formula_bounds_the_real_spectral_weights`) und in `spec/GINO_ADAPTER_PHASE1_v2.md`
  (Amendment 2026-11-23) klargestellt, dort auch: DDP als Wrapper des echten GINO ist auf gloo nicht moeglich.
  _Evidenz:_ `results/2026-11-23_gino_ddp_gloo_r2.json`.
  Nachtrag 2026-11-27 (Option 4 von 8a, gemessen, nicht uebernommen): die komplexen Gewichte als reelle
  Sichten desselben Speichers in DDPs eigenem Reducer (`functional_call`), also ohne Kollektiv ausserhalb von DDP
  -- der Einwand gegen Option 2. Gradienten auf 2 gloo-Ranks bitgleich zur Reducer-Arithmetik der
  Einzelprozess-Haelften; Runner unter DETAIL, SGD und Adam, beide Ranks bitgleich, aber nur ohne die Sichten im
  State-Dict (sonst verweigert `torch.save` den ersten Checkpoint: zwei Tensoren, ein Speicher, zwei Typen);
  SGD auf der reellen Sicht rundet in einzelnen Eintraegen anders als SGD auf dem komplexen Gewicht, Adam nicht.
  Offen fuer eine Uebernahme: Optimizer-Zustand in anderem Layout als im Einzelprozess, Resume, EMA, AMP, privates
  DDP-Attribut; Owner-Frage 7 unveraendert. _Evidenz:_ `results/2026-11-27_gino_ddp_realview.json`.
  **Entschieden 2026-11-27 (Owner, Frage 7 = (a)): GINO wird nie datenparallel trainiert.** Umgesetzt als
  typisierte Ablehnung statt der rohen gloo-Ausnahme (`spec/GINO_TRAINING_PHASE1_v1.md` v1.4 Abschnitt 8a,
  `spec/DDP_RUNNER_v1.md` v1.7 Abschnitt 2): `build_gino` und `GinoRunnerModule` tragen die Markierung
  `DATA_PARALLEL_REFUSAL_ATTR`, `HexTrainingRunner` wirft dafuer `DataParallelRefusedError`
  (`HEXANTK-DDP-REFUSED`) -- mit `distributed=True` (ohne und mit Prozessgruppe) und bei einem DDP-Modell mit
  `distributed=False`. Optionen 1-4 bleiben dokumentiert, keine umgesetzt. Offen bleibt nur: `DDP(...)` im
  Aufrufer-Code trifft weiter zuerst gloo; `ddp_hex_v3.refuse_data_parallel` davor aufrufen.
  _Nachtrag 2026-12-25 (torch 2.12.1, CPU):_ Der technische Grund gilt nur fuer torch 2.6.0. Unter 2.12.1 konstruiert
  `DDP(GinoRunnerModule)` auf zwei gloo-Ranks, und die Rueckwaertsrechnung laeuft durch DDPs eigenen Reducer. Der Entscheid
  steht, der Runner lehnt GINO unter jeder Version ab. Neu ist nur: Wer GINO dort ohne Runner in DDP huellt, bekommt keinen
  Fehler mehr. _Evidenz:_ `results/2026-12-25_gino_ddp_gloo_torch212.json`, Spec Abschnitt 8a.

- [x] **Engine nach coworker-dde spiegeln (Folge der Engine-Runde 2026-12-25).** `src/hexantk_v3.py` hatte hier Blob e17cd75, in
  coworker-dde noch c22affb. Dieselben Bytes dorthin uebernehmen (Issue #74), danach den Blob-Stand in `AGENTS.md` nachtragen. Eigenes
  Repo, eigener PR, eigener Entscheid. **Erledigt 2026-12-25:** coworker-dde #60 ist gemergt (7777d0c),
  beide `main` tragen Blob e17cd75. Neu dort: ein Test, der die gespiegelte Engine startet
  und Bytes, Groesse und Hashes gegen `src/MANIFEST.md` und den Herkunftsnachweis prueft, und `tools/check_src_bundle.py --upstream`, das
  hexa-ntk selbst fragt. Neu hier: `TestDocsContract.test_the_recorded_engine_mirror_state_is_current` haelt die Zeile „Engine-Spiegel“
  in `AGENTS.md` und diese Aufgabe am Stand der Datei fest. _Evidenz:_ `results/2026-12-25_engine-mirror_local-gate.log`.

## Zurueckgestellt (bewusst, mit Begruendung)

- [~] **Typing-Modernisierung (PEP 585/604).** Ruff `UP`-Regeln finden ~210 Stellen
  (`Dict`->`dict`, `Optional[X]`->`X | None`) in den gehaerteten Modulen. Wertvoll, aber grosse
  Aenderung — erst nach gruenem `tests (cpu)`-Gate als separater, einzeln verifizierter PR
  (Reality-Anchor). `select` in `pyproject.toml` dann um `UP`,`I` erweitern.
- [~] **`ruff format` durchsetzen.** Alle 16 Module sind nicht ruff-format-konform; ein
  Format-Gate wuerde grossflaechig reformatieren. Erst nach Typing-PR sinnvoll.
