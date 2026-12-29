# ADR-003 — Phase-1-Baseline: Raumverfeinerung (D-T1-2) und linearer Vergleichsmassstab (D-T1-1) (E1 entschieden, Rest offen)

**Status: E1 ACCEPTED (Option A), umgesetzt in 437f627c50da1914a54e7f4d957567a019ab8e94; E1d entschieden: A (2026-12-05, keine Regel geaendert, Abschnitt E1d; Folgepunkt mittlere Zeiten 2026-12-10 erledigt; B3 neu bewertet, E1d bleibt A: Owner-Entscheid E1210-01 vom 2026-12-10); E1b, E1c, E2 und das 1-ulp-Klemmen entschieden 2026-12-29 (E1b: nur berichten; E1c: nicht in v1; E2: A; geklemmt), letzter Abschnitt** · Owner-Entscheid 2026-11-08
(ENTSCHEIDE_LOG E1108-01, Wortlaut: "#98 ADR-003 E1 Option A (faire lineare Prolongation k in (1,2))
-> PENDING-ACTION Welle 2 (Statuszeile spec, Survey-Rerun D5 vor erstem Fit)"). Umsetzung
2026-11-30 (437f627): `_REGISTERED_REFINEMENTS = (1, 2)`, `decide_preregistered` verlangt 14 Punkte
(`k = 1` "none", `k = 2` "linear"); der E1-Teil des Textbausteins unten steht in
`spec/PREREGISTRATION_PHASE1_v1.md` Abschnitt 4 (Zeilen 134-137 unveraendert gezaehlt), der
Abweichungsvermerk in Abschnitt 8. Die Vorregistrierung bleibt **DRAFT — NOT binding** (Freigabe ist
der Owner-Akt); der Survey-Rerun auf D5 vor dem ersten Fit steht aus; kein Fit auf T1-Daten. Gebaut vor #91,
zusammengefuehrt nach #91 (main f221d26, 2026-12-01; §8 traegt beide Absaetze, zuerst #91, dann E1). Erste Fassung 2026-11-05 (zweite Fassung nach Selbstpruefung), Status damals PROPOSED / NOT APPROVED · betrifft
`spec/PREREGISTRATION_PHASE1_v1.md` Abschnitte 4-6 und 8 (DRAFT) sowie den Freigabekandidaten
Draft-PR #91. Entscheider: Owner `[M]`.

Dieses ADR war bis zum Owner-Entscheid eine **Entscheidungsvorlage** und aenderte die Vorregistrierung
nicht. Seit der Umsetzung von E1 (437f627, PR #116) aendert es sie: Abschnitt 4 (Kurve, Verfahren) und der
Vermerk in Abschnitt 8. Fuer E1b, E1c und E2 bleibt es Vorlage: ob und wie diese Instrumente in den
registrierten Vertrag kommen, entscheidet der Owner. Nichts hier erlaubt einen Fit auf T1-Daten. Die
Abschnitte "Selbstpruefung", "Messung r2" und "Entscheidungsvorschlag" stehen auf dem Stand vor dem
Entscheid; "registriert" heisst dort `k = 1`. (Text berichtigt 2026-12-02.)

## Kontext

Der Gesamtbericht vom 2026-11-05 (Drive, `HexaNTK_Gesamtbericht_2026-11-05.pdf`, Kapitel 9, 11,
18, 20) nennt als roten blinden Fleck: PR #91 friert die T1-Baseline-Kurve **ohne
Raumverfeinerung** (D-T1-2) und **ohne linearen Vergleichsmassstab** (D-T1-1) ein; beides gehoert
vor die Freigabe in die Abschnitte 4-7. Beide Punkte stammen aus der Gegenpruefung vom
2026-10-28 und waren weder auf `main` (cd5f6dc) noch in PR #91 (e21e596) umgesetzt.

- **D-T1-2.** Die registrierte Kurve variiert nur die Zeitschritte auf dem Auswertungsgitter.
  Ihr Fehler bleibt beim Raumfehler von `N` stehen.
- **D-T1-1.** T1 ist exakt linear (Rang 15 auf dem Dreieck, 40 auf dem Torus). Ein Modell, das
  eine lineare Abbildung dieses Rangs darstellen kann, lernt sie aus 15 bzw. 40 generischen
  Paaren. Ein Sieg gegen Crank-Nicolson sagt dann wenig ueber neuronale Operatoren.

## Selbstpruefung der ersten Fassung (2026-11-05): ein blinder Fleck

Die erste Fassung dieses ADR (Commit 520702d) startete den verfeinerten Loeser von der
**exakten** feinen Anfangsbedingung aus den Modenkoeffizienten, ungetimt, und nannte das
"Problemdaten". Das ist Information, die das Modell nie sieht: es bekommt `u0` auf `N`. Ein
Praktiker mit `u0` auf `N` muss auf `k N` **prolongieren**, und das kostet Zeit und Genauigkeit.
Der dort gemessene Faktor 16 ist deshalb eine **Orakel-Obergrenze**, nicht die faire Baseline.
Dieselbe Herkunft hat vermutlich der Befund vom 2026-10-28 (CN "mit k = 2/4 5.7e-4 / 1.2e-4"),
auf den sich der Gesamtbericht stuetzt: er entspricht der Orakel-Kurve (zweite Ordnung je
Stufe), nicht einer Kurve aus `u0` auf `N`.

## Was gebaut ist (Instrumente, keine Entscheidung)

| Baustein | Ort | Vertrag |
|---|---|---|
| `nested_node_index(coarse, fine)` | `src/toolkit/hex_fv_solver_hex_v3.py` | `spec/HEX_FV_SOLVER_v1.md` §2, Nesting: Knoten `(i, j)` von `N` ist `(k i, k j)` von `k N`, `k` Zweierpotenz, Koordinaten **bitgleich** (geprueft) |
| `prolongate_linear(u, coarse, fine)` | `hex_fv_solver_hex_v3.py` | §2, Prolongation: P1-Interpolant auf der groben Triangulation (Rand 0), bitgleich mit einem unabhaengigen Paritaets-Orakel, zweite Ordnung; kennt keine Basis der Aufgabe |
| `baseline_cost_accuracy_curve(..., refinements, prolongation, coefficients, richardson)` | `src/toolkit/phase1_protocol_hex_v3.py` | `spec/PHASE1_PROTOCOL_v1.md` §2a: Loesung auf `k N`; `prolongation="linear"` (fair, **im getimten Aufruf**) oder `"exact"` (Orakel, ungetimt, Identitaet geprueft); Injektion auf die Auswertungsknoten; `richardson=True` fuegt `(4 u_2k - u_k)/3` als `scheme="cn_richardson_h"` hinzu (beide Loesungen in einem getimten Aufruf); Felder `n_solve`, `prolongation`, `scheme` |
| Bindung in der Entscheidung | `decide_preregistered` | §5a: nur `_REGISTERED_REFINEMENTS = (1, 2)` (seit 437f627, E1 = A; davor `(1,)`), also 14 Punkte, erst der Block `k = 1`, dann `k = 2`; `scheme = "cn"`, Prolongation `none` fuer `k = 1`, `"linear"` fuer `k = 2`; `k = 4`, `"exact"` und Richardson werden abgelehnt |
| `exact_linear_map(config, lattice)` | `phase1_protocol_hex_v3.py` | §2b: die T1-Wahrheit als Faktoren `L (R u0)`; Orakel aus der Basis, kein Fit |
| `PODRidgeBaseline.factors()` | `src/toolkit/linear_baseline_hex_v3.py` | `G = L @ R` bitgleich `matrix()` |
| `linear_comparator_point(...)` | `phase1_protocol_hex_v3.py` | §2b: Latenz und Fehler einer linearen Abbildung mit demselben Timing-Protokoll; Leakage-Guard vor jeder Zeitmessung; von keiner Regel gelesen |
| Pilotmessung v2 | `scripts/oracles/t1_baseline_refinement_pilot.py` | Pilot-IDs `900100..900149`; fair und Orakel, mit Richardson; Fehlerbudget der Prolongation; Entscheidungskarten; `--threads` pinnt BLAS/torch; kein Modell |

## Messung r2 (Pilot, Linux-Container, 4 Threads gepinnt, Zeiten dieser Maschine, nicht D5)

Registrierte Aufgabe [D1], registriertes Timing (3 + 10), `steps` 1..64, `N = 32`, 50
Pilot-Samples, davon 10 getimt. Evidenz: `results/2026-11-05_t1-baseline-refinement-pilot_r2_{triangle_dirichlet,torus_periodic}.json`
(gebunden an Commit b92b53c, Exit 0) und `results/2026-11-05_d-t1-fair-prolongation_local-gate.log`.
Die Fehler sind deterministisch; die Zeiten sind Medianwerte dieses Containers.

### Boden der Kosten-Genauigkeits-Kurve (bester Punkt der Pareto-Front, `mean rel_l2`)

| Fall | registriert (`k = 1`) | fair (`linear`, `k = 1, 2, 4`) | fair + Richardson | Orakel (`exact`) | Orakel + Richardson | exakte lineare Abbildung |
|---|---|---|---|---|---|---|
| Dreieck `N = 32` | 3.47e-03 | 2.25e-03 (x1.54) | 2.25e-03 (x1.54) | 2.15e-04 (x16.17) | 3.62e-05 (x95.77) | 4.1e-16 in 4.8 µs |
| Torus `N = 32` | 2.09e-03 | 1.91e-03 (x1.09) | 1.91e-03 (x1.09) | 1.30e-04 (x16.11) | 1.79e-05 (x116.83) | 6.3e-16 in 11.9 µs |

Fehlerbudget der linearen Prolongation allein (`u0` von `N` auf `2N` / `4N`, relativer
L2-Fehler gegen das exakte feine Feld): Dreieck 1.08e-02 / 1.12e-02, Torus 8.02e-03 /
8.27e-03; Ordnung `N -> 2N` gegen `2N -> 4N`: Verhaeltnis 3.98 (Dreieck), 3.99
(Torus). Zweite Ordnung des Orakels im Raum bei `steps = 64`: Faktoren 4.10 / 4.32 (Dreieck),
4.08 / 4.27 (Torus).

### Befund (Falsifikation der ersten Fassung)

- **Fair** bringt die Verfeinerung nur den Faktor 1.54 (Dreieck) bzw. 1.09 (Torus) am Boden der Front; bei `steps = 64` Dreieck 5.39e-03 -> 2.25e-03 -> 3.91e-03, Torus 2.99e-03 -> 1.91e-03 -> 2.97e-03 fuer `N_solve = 32, 64, 128`. Der Mechanismus: der Interpolationsfehler
  der Anfangsbedingung ist `O(h_N^2)`, unabhaengig vom Loesungsgitter, und ersetzt den
  Diskretisierungsfehler `O(h_N^2)`, statt ihn zu beseitigen. Richardson hebt den
  Diskretisierungsterm auf und laesst genau den Interpolationsfehler stehen.
- **Orakel** gewinnt ~4 je Stufe, mit Richardson weit mehr. Die Differenz zwischen beiden ist
  die Information in der Anfangsbedingung, die das Modell nicht hat.
- Die exakte lineare Abbildung dominiert mit ~`5e-16` in Mikrosekunden jede CN-Front: D-T1-1 in
  Zahlen.

### Was die faire Verfeinerung an der Entscheidung aendert

Entscheidungskarte des Oracles (hypothetische Ausgaenge, kein Modell: 41 Latenzen von 0.1 ms
bis 1 s x 46 obere IQM-Schranken von 1e-5 bis 10^-0.5, Regeln aus `_rules`), jeweils gegen die
registrierte Kurve:

| Fall | Kandidat | gleiches Urteil | undecidable/H0 -> advantage | advantage -> H0 | "baseline floor" wird ausgewertet | Gleich-Laufzeit wird auswertbar |
|---|---|---|---|---|---|---|
| Dreieck | `linear_k124` | 1569 | 317 | 0 | 82 | 552 |
| Dreieck | `linear_k124_richardson` | 1569 | 317 | 0 | 82 | 552 |
| Dreieck | `exact_k124` | 1432 | 452 | 2 | 492 | 782 |
| Dreieck | `exact_k124_richardson` | 1400 | 484 | 2 | 820 | 920 |
| Torus | `linear_k124` | 1591 | 295 | 0 | 41 | 552 |
| Torus | `linear_k124_richardson` | 1591 | 295 | 0 | 41 | 552 |
| Torus | `exact_k124` | 1425 | 455 | 6 | 492 | 828 |
| Torus | `exact_k124_richardson` | 1387 | 493 | 6 | 861 | 920 |

- Die registrierte Kurve ist **nicht GINO-beguenstigend, sondern strukturell H0-lastig**: ihre
  Front endet nach wenigen Millisekunden, und ausserhalb gibt es keine Gleich-Laufzeit-Aussage
  (keine Extrapolation, Abschnitt 6). Das Beispiel des Gesamtberichts ("1e-3 bei 20 ms gewinnt")
  ergibt mit `k = 1` **H0** mit der Begruendung "baseline floor" — formal kein Claim, aber eine
  Formulierung, die wie ein Genauigkeitsvorsprung gelesen wird.
- Die faire Verfeinerung nimmt 0 / 0 `k = 1`-Claims weg und macht 552 / 552 Gleich-Laufzeit-Zellen auswertbar (317 / 295 davon fuer das Modell); das Orakel (`exact_k124`) dagegen 782 / 828.
- Das Beispiel des Gesamtberichts (`1e-3` bei 20 ms) lautet registriert **H0** ("baseline
  floor"), fair **advantage** auf beiden Gittern, Orakel **advantage** (Dreieck) / **H0** (Torus). Zwischen r1 (Threads
  ungepinnt) und r2 (4 Threads gepinnt) kippte das Orakel-Urteil auf dem Dreieck von H0 zu
  advantage, weil die Zeiten der `N_solve = 64`-Punkte um ~10-20 % wanderten; das faire Urteil
  kippte nicht. Zeiten von ±20 % bewegen Urteile nahe der Front: ein Grund, die Kurve auf der
  D5-Maschine mit gepinnten Threads zu messen und Urteile nahe der Front als solche zu
  berichten.
- Befund dieser Maschine: auf D5 ist die Karte neu zu rechnen.

## Entscheidungsvorschlag

**E1 (D-T1-2), empfohlen: A, wegen der Entscheidbarkeit (der Boden allein wuerde A nicht tragen).**
- **A** Registrieren mit der fairen Prolongation: die Kurve laeuft fuer jedes Auswertungsgitter
  mit `N_solve = k N`, `k in (1, 2)`, Anfangsbedingung per `prolongate_linear` im getimten
  Aufruf, Fehler auf `N` nach Injektion (`spec/PHASE1_PROTOCOL_v1.md` §2a). Der Grund ist
  **Entscheidbarkeit, nicht der Boden**: der Boden sinkt fair nur um x1.54 / x1.09,
  aber die Pareto-Front reicht von 3.9 / 7.0 ms (registriert) bis
  57.3 / 103.9 ms (fair, `k = 2`) — in den Latenzbereich, in dem ein CPU-GINO
  liegen wird; ohne Verfeinerung ist dort keine Gleich-Laufzeit-Aussage moeglich. `k = 4` bringt
  fair nichts mehr (Messung) und wuerde fuer `N_eval = 128` (`N_solve = 512`) nur Kosten erzeugen.
  Code-Folge: `_REGISTERED_REFINEMENTS` und der Text aendern sich zusammen, in einem PR mit
  Abweichungsvermerk.
- **B** Nicht registrieren (Stand heute). Dann muss der Bericht jedes "baseline floor" als
  "nicht entschieden, Baseline nicht verfeinert" ausweisen, nicht als Genauigkeitsvorsprung, und
  die Orakel-Kurve als Kontext nennen.
- **C** (nicht empfohlen) Die Orakel-Anfangsbedingung registrieren: eine Baseline mit
  Information, die das Modell nicht hat, ist kein fairer Vergleich; die Entscheidung lehnt
  `"exact"` ab.

**E1b (Richardson, Orakel-Obergrenze), empfohlen: berichten, nicht registrieren.** Mit fairer
Prolongation ohne Nutzen; mit Orakel eine Obergrenze dessen, was ein Loeser mit vollstaendiger
Anfangsinformation erreicht — nuetzlich als Einordnung jedes T1-Ergebnisses.

**E1c (offenes Instrument, Owner-Frage):** eine generische Prolongation hoeherer Ordnung
(spektral: Zero-Padding in der Eigenbasis des Gitters, auf dem Torus Standard-FFT-Interpolation,
auf dem Dreieck eine Lame-Moden-Sinustransformation) wuerde den Abstand zum Orakel fuer
bandbegrenzte Eingaben schliessen. Ob ein solcher Loeser als "Praktiker-Methode" gilt, ist ein
Fairness-Entscheid; das Instrument ist nicht gebaut.

**E1d (Owner-Notiz 2026-12-02, PROPOSED, keine Regel geaendert): ein `k = 2`-Punkt kann die Baseline schwaechen.**
- **Entschieden 2026-12-05: A** (Wortlaut und Folgen im Punkt "Entscheid 2026-12-05" weiter unten; sein Folgepunkt,
  die mittleren Zeiten, ist im "Nachtrag 2026-12-10" danach erledigt; B3 ist neu bewertet und E1d bleibt A,
  Punkt "Entscheid 2026-12-10 (E1210-01)" danach).
  Die Punkte bis zum Entscheid stehen auf dem Stand vor dem Entscheid.
- **Mechanismus.** Zwischen zwei gemessenen Punkten gilt die gerade log-log-Linie (Sehne). Ein `k = 2`-Punkt,
  der nicht dominiert ist, aber ueber der Sehne der `k = 1`-Punkte liegt, kommt auf die Front und hebt sie an.
- **Nachgestellt** mit `decide_preregistered` (`results/2026-12-02_e1-chord-lift.log`): `k = 1`-Fehler `0.4 / t`,
  GINO bei 3.92 s mit oberer Schranke 0.153, `k = 2`-Punkt (3.92 s, 0.156). Die Baseline bei 3.92 s steigt von
  0.102 auf 0.156, das Urteil kippt von H0 auf advantage (beide Regeln). Drei Kontrollen (dominiert; Punkt
  unter der Sehne; gleicher Punkt, aber dominiert) bleiben H0.
- **Echte Pilotdaten r2, `N = 32`:** Anhebung 0 auf Dreieck und Torus. `N = 16, 64, 128` sind nicht gemessen
  (Stand 2026-12-02; nachgemessen 2026-12-04 auf allen vier Gittern, Nachtrag am Ende dieses Abschnitts).
- **Optionen.** A: Regel lassen und im Bericht jede Anhebung innerhalb des `k = 1`-Bereichs mit beiden Urteilen
  nennen. B: die staerkere der beiden Kurven nehmen (bei gleicher Zeit der kleinere Fehler, bei gleichem Fehler
  die kuerzere Zeit, `k = 1`-Front gegen gemeinsame Front). C: nichts tun.
- **Empfehlung: B vor der Freigabe**, weil der `k = 2`-Block dann innerhalb des `k = 1`-Bereichs kein Urteil
  zugunsten von GINO drehen kann (ausserhalb macht er weiterhin Faelle entscheidbar, wie E1 es will).
  B ist eine Regelaenderung und braucht den Owner-Entscheid. Ohne Entscheid mindestens A.
- **Nachtrag 2026-12-03 (Instrument fuer A, keine Regel geaendert).** `refinement_sensitivity`
  (`spec/PHASE1_PROTOCOL_v1.md` §5b) liefert neben jedem Entscheidungs-Record: beide Regeln je Block
  (`k = 1`, `k = 2`) und auf allen Bloecken, zwei geschuetzte Lesarten und die exakte Anhebung
  (Maximum an den Stuetzstellen, nicht abgetastet). Damit ist A ohne Handrechnung erfuellbar, und B waere
  eine Textaenderung plus die Wahl einer der beiden Lesarten.
- **Neuer Befund dabei: B in der obigen Formulierung deckt die Gegenrichtung nicht.** Ein `k = 1`-Punkt
  ueber einer Sehne des `k = 2`-Blocks hebt die gemeinsame Front genauso an. Nachgestellt (Test
  `test_the_mirror_case_needs_the_guard_over_every_front`): `k = 1`-Fehler `0.68 / t`, `k = 2`-Punkte bei
  `1.5 t` mit `0.561 / t'`, GINO bei 4 s mit oberer Schranke 0.153. Gemeinsame Front bei 4 s: 0.17 (der
  `k = 1`-Punkt), `k = 2`-Front allein: 0.140. Urteil registriert `advantage`; "`k = 1`-Front gegen
  gemeinsame Front" (B wie oben) ebenfalls `advantage`; erst das Minimum ueber **alle** Fronten
  (`k = 1`, `k = 2`, gemeinsam) gibt `H0`. Synthetisch, nicht in Pilotdaten beobachtet.
- **Damit drei Fassungen von B fuer den Owner:** B1 = `"reference_or_all"` (wie oben formuliert),
  B2 = `"every_front"` (deckt beide Richtungen; Empfehlung, falls B gewaehlt wird), oder A/C. Beide
  Lesarten behalten, was E1 will: ausserhalb des `k = 1`-Bereichs bleibt der Fall entscheidbar
  (`extended_domain`). Eine nach dem F3-Befund gewaehlte Regel ist keine konfirmatorische Evidenz fuer
  sich selbst; sie gehoert datiert in die Vorregistrierung, bevor ungesehene Daten entstehen.
- **Korrektur 2026-12-03 (unabhaengige Gegenpruefung, Befund 1; eigener Fehler der ersten Fassung).**
  Die geschuetzten Lesarten der ersten Fassung (c8a5dc3) werteten eine Regel ueberall aus, wo irgendeine
  ihrer Fronten auswertbar war. Die gemeinsame Front ist aber genau dort nicht auswertbar, wo die Baseline
  stark ist (Latenz hinter dem Frontende; Schranke ueber dem Fehler des schnellsten Punkts). Ein
  dominierter Block allein liess die Lesart dann `advantage` vergeben, wo die registrierte Regel `H0`
  sagt (nachgestellt: `test_a_guard_refuses_where_the_registered_rule_is_not_evaluable`; 14 von 1600
  geschuetzten Regeln in der geseedeten Stichprobe). Der Satz oben "B2 deckt beide Richtungen" galt fuer
  jene Fassung also nicht uneingeschraenkt. Behoben: B1 und B2 sind an die registrierte Regel gebunden
  (auswertbar nur, wo sie es ist; Anspruch nur, wo sie und jede weitere auswertbare Front ihn geben). Eine
  geschuetzte Lesart kann damit ein `advantage` streichen, nie eines hinzufuegen (Eigenschaftstest,
  Richtungen getrennt gezaehlt). Die Empfehlung "B2, falls B" gilt fuer diese korrigierte Fassung.
- **Zweiter neuer Befund (Gegenrichtung zu F3): Sehnen zwischen zwei Gittern.** Die gemeinsame Front
  interpoliert auch zwischen einem `k = 1`- und einem `k = 2`-Punkt. Diese Sehne beschreibt keine
  Konfiguration, die gelaufen ist oder die eine Schrittzahl zwischen zwei gemessenen erreichen wuerde; sie
  macht die Baseline dort strenger als jeden Lauf. Im Pilot r2 (`N = 32`) ist das der Normalfall: die Front
  ist `k=1,k=1,k=1,k=1,k=2,k=2,k=2`, die eine Sehne zwischen den Bloecken ueberspannt 43.9 % (Dreieck) bzw.
  47.6 % (Torus) des log-Zeitbereichs der Front, und der registrierte Wert liegt dort bis zum 1.36-fachen
  (Dreieck) bzw. 1.06-fachen (Torus) unter der Block-Huellkurve
  (`results/2026-12-03_e1d-sensitivity-r2_local-gate.log`). Richtung: konservativ (gegen GINO), also kein
  Risiko fuer einen falschen `advantage`, aber ein `H0` in diesem Band stuetzt sich auf einen Wert, den
  keine Konfiguration erreicht. Der Bericht fuehrt dafuer zwei Kontext-Lesarten: `"block_envelope"`
  (Interpolation nur innerhalb eines Blocks, Boden gehalten) und `"attained_points"` (nur gemessene
  Punkte; Attainment-Flaeche nach Fonseca/Fleming 1996 -- nach der Sekundaerdarstellung in MDPI
  Algorithms 16(6):283 halten sie das Verbinden nicht dominierter Punkte durch eine Kurve fuer nicht
  korrekt; Primaerquelle hier nicht gegengelesen). Je Regel gilt
  `every_front <= block_envelope <= attained_points` und `every_front <= registriert <= attained_points`,
  bis auf die Rundung von `exp(interp(log))` (1-2 ulp an einer Stuetzstelle).
- **Einordnung nach der zweiten Gegenpruefung (2026-12-03, kein P1; Korrektur haelt).** (1) "Innerhalb
  eines Blocks realisierbar" ist eine Annahme, keine Messung: zwischen den Schrittzahlen 1 und 2 gibt es
  keine ganze Zahl, die Pilot-Fehler sind nicht log-linear in der Schrittzahl (Dreieck `k = 1`: 8 Schritte
  0.003471, 16 Schritte 0.004908), und F3 selbst ist ein Punkt 1.53-fach ueber einer Sehne. Nur
  `attained_points` kommt ohne Annahme aus. Die Zahlen 1.36 / 1.06 sind das Maximum ueber 2000 abgetastete
  Stellen, kein exaktes. (2) **Owner-Notiz zur registrierten Regel (aelter als dieser PR):**
  `error_at_time` / `time_at_error` runden `exp(interp(log))`; der Wert kann 1 ulp jenseits der
  benachbarten Stuetzstelle landen. Nachgestellt: ein Baseline-Punkt exakt bei GINOs Latenz mit Fehler
  1 ulp unter GINOs Schranke -- registriert `advantage` (Baseline-Zeit 1 ulp ueber der Latenz), obwohl
  ein gemessener Punkt gleich schnell und genauer ist. Praktisch ein Ereignis vom Mass null, aber ein
  Anspruch aus Rundung. Abhilfe waere ein Klemmen des interpolierten Werts in das Intervall der beiden
  Stuetzstellen; das aendert die registrierte Rechenvorschrift und braucht deshalb Owner-Entscheid und
  datierten Vermerk (hier nicht geaendert). (3) B3 als Regel braeuchte einen eigenen
  Auswertbarkeitsbereich: die Kontext-Lesart wertet nur aus, wo die registrierte Regel auswertbar ist,
  obwohl die Huellkurve dahinter (gehaltener Boden) einen Wert haette.
- **Fuer den Owner damit vier Fassungen neben A:** B1, B2 (beide streng: nie schwaecher als registriert),
  **B3 = `"block_envelope"`** (behebt F3, den Spiegelfall und die Sehne zwischen Gittern in einem; ist an
  manchen Stellen schwaecher als die registrierte Regel, kann also ein `H0` in ein `advantage` wenden und
  braucht deshalb zwingend den datierten Abweichungsvermerk vor ungesehenen Daten), C. Ohne Entscheidung
  bleibt es bei A: registrierte Regel unveraendert, Bericht mit allen Lesarten, sobald
  `interpolation_robust` falsch ist. Kontext-Lesarten sind nie ein Grund, ein registriertes `H0`
  aufzuwerten.
- **Nachtrag 2026-12-04: Pilot auf acht Gittern, fuenf davon registriert (Messung, keine Regel geaendert).**
  `scripts/oracles/e1d_refinement_sensitivity_pilot.py`, Linux-Container mit 4 Kernen, 4 Threads, Python 3.12.3,
  torch 2.6.0+cu124 auf der CPU, numpy 2.5.3. Je Gebiet und `N`: 50 Pilot-Proben ausserhalb der registrierten
  Id-Bereiche (ab 900100), 10 davon getimt, registrierter Kurvenerzeuger (14 Punkte, `k = 1` ohne, `k = 2` mit
  linearer Prolongation). Registriert sind fuenf (Gebiet, `N`)-Paare (Dreieck 16, 32, 64, 128 und Torus 32);
  Torus 16, 64, 128 sind zusaetzlich gemessen und unten mit `(+)` markiert. Laeufe, alle `exit 0` und an ihren
  Commit gebunden:
  (a) alle acht Gitter, Datensatz-Seed 1, an 144823f, 72.7 min (`results/2026-12-04_e1d-refinement-sensitivity-pilot.json`);
  (b) dieselben Messpunkte mit dem nachgebesserten Orakel erneut gelesen, an 7f6473a
  (`..._reread.json`; Fronten, Anhebungen und Kartenzahlen von (a) kommen unveraendert zurueck);
  (c) Wiederholung Seed 1 und (d) Seeds 2 und 3, je `N` = 16, 32, 64 auf beiden Gebieten, an 7f6473a
  (`results/2026-12-04_e1d-pilot_seed1-rep2.json`, `..._seed2.json`, `..._seed3.json`). `N = 128` ist nur einmal
  und nur mit Seed 1 gemessen. Gelesen wird jede Kurve mit demselben Lese-Kern wie `refinement_sensitivity`
  (`_sensitivity_readings`), auch ueber ein Raster hypothetischer GINO-Ergebnisse (51 Latenzen 1e-4..10 s x 46
  obere Schranken 1e-5..10^-0.5 = 2346 Zellen je Gitter, Schritt 0.1 Dekade).

  | Gitter | Front | Sehne zw. Bloecken: Anteil / Huelle / gemessen | nicht robust (zw. Bloecken / in einem Block) | davon wendet `block_envelope` | Bandflaeche gemessen (davon zw. Bloecken) / Huelle | keine Anhebung bis `f` / erste ab `f` |
  |---|---|---|---|---|---|---|
  | Dreieck 16 | 1112222 | 41.1 % / 1.337 / 1.467 | 21 (5 / 16) | 4 | 0.238 (0.063) / 0.0478 | 1.5 / 2 |
  | Dreieck 32 | 1111222 | 45.0 % / 1.370 / 1.425 | 28 (8 / 20) | 6 | 0.322 (0.066) / 0.0583 | 1.5 / 2 |
  | Dreieck 64 | 1111122 | 49.4 % / 1.386 / 1.415 | 38 (9 / 29) | 8 | 0.368 (0.072) / 0.0681 | 2 / 4 |
  | Dreieck 128 | 1111112 | 54.6 % / 1.380 / 1.413 | 35 (9 / 26) | 9 | 0.396 (0.081) / 0.0751 | 2 / 4 |
  | Torus 16 (+) | 11122222 | 33.7 % / 1.072 / 1.075 | 14 (0 / 14) | 0 | 0.179 (0.010) / 0.0094 | 2 / 4 |
  | Torus 32 | 1111222 | 52.6 % / 1.057 / 1.064 | 25 (2 / 23) | 2 | 0.235 (0.013) / 0.0121 | 2 / 4 |
  | Torus 64 (+) | 1111122 | 57.1 % / 1.055 / 1.058 | 28 (3 / 25) | 3 | 0.253 (0.013) / 0.0125 | 2 / 4 |
  | Torus 128 (+) | 1111112 | 55.1 % / 1.054 / 1.057 | 30 (4 / 26) | 4 | 0.276 (0.012) / 0.0113 | 2 / 4 |

  Spalten (Lauf (a), gelesen in (b)): "Huelle" = groesstes Verhaeltnis `block_envelope` zum registrierten Wert auf
  der Sehne (Maximum ueber die 1999 inneren Stellen von 2000 log-gleichen Intervallen, kein exaktes);
  "gemessen" = `e0 / e1` der Sehne, das exakte Supremum von `attained_points` zum registrierten Wert;
  "nicht robust" = Zellen mit `interpolation_robust` falsch, geteilt danach, ob eine gewendete Regel auf der
  Sehne zwischen den Bloecken liegt oder auf einer Sehne innerhalb eines Blocks ("zw. Bloecken" zaehlt jede
  Lesart, auch Zellen, in denen dort nur `attained_points` widerspricht; was B3 = `block_envelope` allein wendet,
  steht in der Spalte daneben); "Bandflaeche" = Flaeche
  zwischen registrierter Front und Lesart im log-log-Raum in Quadratdekaden (die Menge der Ergebnisse, die die
  Lesart wendet; braucht kein Raster; eine Rasterzelle hat 0.01); "keine Anhebung bis / erste ab" = groesste getestete Stufe `f` der
  Stoerungsstudie (Punkt 1) ohne Anhebung in 2000 Ziehungen und die naechste Stufe mit einer; die Stufen sind
  1.1, 1.25, 1.5, 2, 4, es ist also keine Schwelle.
  1. **Keine Anhebung** ueber einem der beiden Bloecke: auf keinem der acht Gitter, in keiner der 6
     Wiederholungen und in keinem der 12 Faelle mit Seed 2 oder 3. F3 und der Spiegelfall kommen in diesen
     Pilotdaten nicht vor. Die Fehler sind deterministisch (Wiederholung bitgleich), verrauscht sind nur die
     Zeiten. **Gemessenes Zeitrauschen:** zwischen Lauf (a) und (c) weicht ein Median um Faktor 0.81-1.10 ab
     (groesste Abweichung 1.24), zwei Punkte desselben Gitters gegeneinander um hoechstens 1.34; das
     95-%-Bootstrap-Intervall eines Medians reicht in (c) und (d) von -29 % bis +36 % (Halbbreite bis 19 %;
     fuer Lauf (a) nicht gespeichert). **Abstand zur Anhebung, deterministisch** (Rechnung auf den gespeicherten
     Punkten, Gate-Log Abschnitt E): eine Anhebung erscheint erst, wenn der ganze `k = 2`-Block gegen `k = 1` um
     Faktor 3.4 / 3.0 / 4.6 / 5.5 (Dreieck 16..128) bzw. 4.0 / 4.2 / 6.6 / 5.3 (Torus) billiger wird, ueber alle
     26 Kurven 2.6-6.6; je Punkt gegenlaeufig verteilt sind das 1.60-2.57. Wird `k = 2` teurer, entsteht bis
     Faktor 40 keine. An keiner der 2^14 Ecken des Wuerfels `[1/1.5, 1.5]^14` entsteht eine (alle 26 Kurven).
     **Zufaellig** (Stoerungsstudie im Orakel, geseedet): jede Zeit mit einem unabhaengigen log-uniformen Faktor
     in `[1/f, f]` multipliziert, Anhebung exakt neu gerechnet, 2000 Ziehungen je Stufe: keine Anhebung bis
     `f = 1.5`; bei `f = 2` in 0-47 Ziehungen (hoechstens 2.4 %), bei `f = 4` in 53-411. "Keine in 2000
     Ziehungen" ist schwaecher als "keine Ecke". Die Studie zeigt, dass der Schalter unter Stoerung anspricht;
     dass er jede Anhebung findet, belegen die Tests, nicht sie. Sie stoert unabhaengig je Punkt um die Zeiten
     dieser Maschine und laesst die Fehler stehen; ein anderes Kostenverhaeltnis `k = 2` / `k = 1` (andere
     Maschine, anderer Loeser) ist eine blockweise Verschiebung, dafuer steht der Blockfaktor oben. **Warum
     keine Anhebung:** bei gleicher Schrittzahl kostet `k = 2` das 1.9- bis 10.1-fache von `k = 1`; ein
     `k = 2`-Punkt im Zeitbereich des `k = 1`-Blocks ist deshalb entweder dominiert oder liegt selbst auf der
     Front und unter der `k = 1`-Sehne (so bei `N = 16`, wo `k = 2` mit wenigen Schritten `k = 1` mit vielen
     schlaegt). Alle Stoerungen sind gerechnet, keine Messung.
  2. **B1 und B2 aendern keine Zelle** (0 gestrichene Ansprueche in allen 26 gelesenen Karten; "0 hinzugefuegte"
     gilt nach Konstruktion, eine Wache vergibt nur, wo die registrierte Regel vergibt).
     Das ist **kein zweiter Befund, sondern die Folge von 1**: ohne Anhebung ist das Minimum der Fronten der
     registrierte Wert (bis auf die Rundungsschwelle der Anhebung, 1e-12 relativ). Auf diesen Daten sind A, B1 und B2 nicht unterscheidbar; die Messung ist zwischen ihnen
     neutral und sagt nur, dass B1/B2 hier nichts gekostet haetten.
  3. **Die Front** ist ueberall ein `k = 1`-Block gefolgt von einem `k = 2`-Block, also genau eine Sehne zwischen
     den Gittern; mit wachsendem `N` verschiebt sie sich zum `k = 1`-Block (4-5 `k = 2`-Punkte auf der Front bei
     `N = 16`, einer bei `N = 128`). Das Muster hielt in allen Wiederholungen und Seeds, ist aber weniger stabil
     als "keine Anhebung": bei `f = 1.25` bleibt es in Lauf (a) nur in 1262-1952 von 2000 Ziehungen, auf Torus 128 schon bei
     `f = 1.1` nur in 1812.
  4. **Kontext-Lesarten.** In 14-38 von 2346 Zellen je Gitter ist `interpolation_robust` falsch (Lauf (a); ueber
     alle 26 Karten 12-48); das sind
     1.1-2.1 % der Zellen, in denen die registrierte Regel auswertbar ist, und 2.2-4.7 % der auswertbaren
     `H0`-Zellen. In jeder wendet eine Kontext-Lesart ein registriertes `H0` in `advantage`, nie umgekehrt.
     **Korrektur (unabhaengige Gegenpruefung, Befund 1; eigener Fehler der ersten Fassung 274e5a9):** dort stand,
     ein `H0` in diesem Band stuetze sich auf die Sehne zwischen den Gittern. Das gilt nur fuer 0-9 der Zellen
     (5, 8, 9, 9, 0, 2, 3, 4); die uebrigen 14-29 liegen auf Sehnen **innerhalb** eines Blocks, wo nur
     `attained_points` widerspricht (die gemessenen Punkte gegen die Sehne desselben Gitters).
  5. **Zellzahlen haengen vom Raster ab, die Flaechen nicht.** Der Rasterschritt ist Faktor 1.259 in der Schranke,
     das Band zwischen den Gittern auf dem Torus nur Faktor 1.057-1.075 dick (`e0 / e1`, Seed 1): eine Rasterzeile trifft es oder
     nicht. Die "0" bei Torus 16 ist ein Beinahe-Treffer (Band 0.007968..0.008564, naechste Rasterzeile 0.007943),
     nicht "B3 aendert nichts"; die Flaeche ist dort 0.0094. Die Wiederholung zeigt dasselbe an den Zeiten: bei
     bitgleichen Fehlern aendern sich die Zellzahlen (nicht robust 21 -> 25, 28 -> 35, 38 -> 48, 14 -> 23, 25 -> 26,
     28 -> 26), die gemessene Bandflaeche um hoechstens 4 % (0.238 -> 0.243, 0.322 -> 0.316, 0.368 -> 0.374,
     0.179 -> 0.174, 0.235 -> 0.243, 0.253 -> 0.256), die kleinere Huellkurven-Flaeche um hoechstens 11 %
     (0.0121 -> 0.0108 auf Torus 32). Zum Vergleichen taugen deshalb die Flaechen. Weder ein Zellanteil
     noch eine Flaeche im log-log-Raum ist eine Wahrscheinlichkeit (das Raster ist kein Modell von GINO), und
     stabil sind die Flaechen nur gegen die Zeiten, nicht gegen den Datensatz (Punkt 6).
  6. **Die Banddicke haengt vom Datensatz ab.** `e0 / e1` auf der Sehne zwischen den Gittern: Dreieck 1.41-1.47
     (Seed 1 und 2), 1.29-1.34 (Seed 3); Torus 1.06-1.08 (Seed 1 und 2), 1.004-1.039 (Seed 3; auf Torus 16
     verschwindet das Huellkurven-Band fast). Huellkurven-Flaeche fuer Seed 1 / 2 / 3: Dreieck 16
     0.0478 / 0.0516 / 0.0335, Torus 16 0.0094 / 0.0082 / 0.0005. Die Tabelle zeigt nur Seed 1. 50 Proben je
     Seed; registriert sind 500.
  7. **Quervergleich.** Bei `N = 32` und Seed 1 sind Datensatz-Digest und Fehler bitgleich mit dem committeten
     Pilot r2 (beide Laeufe); die Zeiten nicht, daher weichen die Sehnenanteile ab (Dreieck 43.9 -> 45.0 -> 43.7 %,
     Torus 47.6 -> 52.6 -> 47.8 %), die Verhaeltnisse kaum (1.36 -> 1.37, 1.06 -> 1.06). r2 lief in einer anderen
     Umgebung (Python 3.13.18); seine Zeiten taugen nicht als Rauschmass fuer diese.

  **Grenzen:** Pilot-Ids, nicht die registrierten; 50 statt 500 Proben; Zeiten dieser Maschine, nicht der
  D5-Maschine, bei `N = 16` ab 0.2 ms je Loesung; `N = 128` einmal gemessen; was waehrend (c) und (d) sonst auf der Maschine
  lief, ist nicht protokolliert (kein Testlauf, keine Probe); die GINO-Seite ist ein Raster, kein Modell; kein
  Phase-1-Ergebnis. **Fuer den Owner:** (i) Zwischen A, B1 und B2 entscheidet diese Messung nichts;
  die Empfehlung "B2, falls B" stuetzt sich weiter allein auf die nachgestellten Faelle (F3, Spiegelfall), die
  hier nicht auftreten. Auf dieser Maschine braeuchte eine Anhebung ein um Faktor 2.6-6.6 guenstigeres `k = 2`; ueber eine
  Maschine oder einen Loeser mit anderem Kostenverhaeltnis sagt die Messung nichts. (ii) B3 wuerde auf jedem
  Gitter Ergebnisse wenden: die Huellkurven-Flaeche ist 0.0005-0.075 Quadratdekaden, bei Seed 1 auf dem Dreieck
  rund fuenf- bis siebenmal so gross wie auf dem Torus. Auf diesem Raster wendet `block_envelope` 4, 6, 8, 9, 0,
  2, 3, 4 Zellen (ueber alle Karten 0-9); die Zahl ist rasterabhaengig und gilt nur fuer eine B3, die im
  registrierten Auswertbarkeitsbereich bleibt. Eine B3 mit dem eigenen Bereich der Huellkurve (Punkt (3) oben,
  gehaltener Boden) wuerde weit mehr wenden: nach einer Ueberschlagsrechnung der Gegenpruefung (eigene
  Nachimplementierung, nicht im Orakel, nicht committet) rund 100-900 weitere Zellen je Gitter. Die Bereichswahl
  wiegt dann schwerer als das Band; sie ist hier nicht gemessen. (iii) Der groessere Teil der nicht
  robusten Zellen betrifft keine der Optionen B1-B3, sondern die Frage, ob zwischen zwei Punkten desselben
  Gitters interpoliert werden darf (`attained_points`); sie ist mit der registrierten Regel entschieden und
  wird unter A nur berichtet.

  **Quellen.** Die Primaerquelle zu Fonseca/Fleming 1996 ist verortet (PPSN IV, LNCS 1141, S. 584-593,
  DOI 10.1007/3-540-61723-X_1022; Nachdruck auf der Seite des Erstautors), aus dem Container aber nicht
  abrufbar; die Aussage oben bleibt als Sekundaerdarstellung markiert (eine zweite Suche fand nur dieselbe
  Sekundaerquelle). Kontext zur Fairness von Baselines, ebenfalls nur ueber Abstract und Verlagsangaben belegt:
  McGreivy und Hakim, Nature Machine Intelligence 6, 1256-1269 (2024), DOI 10.1038/s42256-024-00897-5, finden
  laut Abstract in 79 % (60 von 76) der Arbeiten, die fuer stroemungsnahe PDEs einen Vorteil von ML gegenueber
  einem Standardverfahren behaupten, eine schwache Baseline; der Volltext ist hier nicht gelesen.
- **Nachtrag 2026-12-05: Orakel v3, drei weitere Lesungen derselben Messpunkte (nichts neu gemessen, keine Regel
  geaendert).** Die vier Messdateien vom 2026-12-04 (Laeufe (a), (c), (d); 26 Kurven) sind mit dem erweiterten
  Orakel neu gelesen, gebunden an 69f392a, alle `exit 0`; Fronten, Anhebungen und Kartenzahlen kommen unveraendert
  zurueck (`results/2026-12-05_e1d-pilot-v3_run-a.json`, `..._seed1-rep2.json`, `..._seed2.json`, `..._seed3.json`;
  Auswertung im Gate-Log `results/2026-12-05_e1d-pilot-v3_local-gate.log`). Eine unabhaengige Gegenpruefung
  (eigene Nachimplementierung aus den gespeicherten Punkten, ohne Orakel und Toolkit) hat alle gespeicherten Zahlen
  und alle Bereiche unten reproduziert und an der ersten Fassung dieses Nachtrags (7b399bb) eine falsche Aussage,
  eine falsch gerundete Tabellenzelle und mehrere zu starke Saetze gefunden; die Stellen tragen unten einen
  Korrekturvermerk.

  | Gitter (Lauf (a)) | Kosten `k = 2` / `k = 1` bei gleicher Schrittzahl | Anhebung erst ab (Block / je Punkt) | Sehne zw. Bloecken, groesstes Verhaeltnis zum registrierten Wert: Mischungslinie / Huelle | Huellband zw. Bloecken / davon ueber der Mischungslinie | gemessenes Band / davon unter der Mischungslinie | Huelle mit eigenem Bereich, weitere Zellen: hinter dem langsamsten Punkt / ueber dem groebsten Fehler |
  |---|---|---|---|---|---|---|
  | Dreieck 16 | 1.94-3.47 | 3.41 / 1.85 | 1.102 / 1.337 | 0.0478 / 0.0268 (56 %) | 0.238 / 0.102 (43 %) | 870 / 0 |
  | Dreieck 32 | 3.17-5.43 | 3.00 / 1.73 | 1.101 / 1.370 | 0.0583 / 0.0348 (60 %) | 0.322 / 0.126 (39 %) | 576 / 0 |
  | Dreieck 64 | 6.01-7.66 | 4.60 / 2.14 | 1.109 / 1.386 | 0.0681 / 0.0398 (58 %) | 0.368 / 0.139 (38 %) | 306 / 0 |
  | Dreieck 128 | 8.06-10.10 | 5.51 / 2.35 | 1.118 / 1.380 | 0.0751 / 0.0411 (55 %) | 0.396 / 0.149 (38 %) | 96 / 0 |
  | Torus 16 (+) | 2.39-4.41 | 4.02 / 2.01 | 1.013 / 1.072 | 0.0094 / 0.0071 (75 %) | 0.179 / 0.084 (47 %) | 783 / 24 |
  | Torus 32 | 4.62-7.02 | 4.25 / 2.06 | 1.017 / 1.057 | 0.0121 / 0.0072 (60 %) | 0.235 / 0.094 (40 %) | 483 / 33 |
  | Torus 64 (+) | 6.93-10.07 | 6.62 / 2.57 | 1.017 / 1.055 | 0.0125 / 0.0075 (60 %) | 0.253 / 0.093 (37 %) | 221 / 57 |
  | Torus 128 (+) | 7.02-9.15 | 5.32 / 2.31 | 1.015 / 1.054 | 0.0113 / 0.0071 (63 %) | 0.276 / 0.102 (37 %) | 55 / 84 |

  Flaechen in Quadratdekaden wie oben; die Verhaeltnisse sind Maxima ueber dieselben 1999 Stellen. Ein
  Flaechenanteil ist ein Mass im log-log-Raum, kein Anteil an Ergebnissen. "Mischungslinie" heisst hier immer:
  die Gerade zwischen zwei **benachbarten** Frontpunkten, gelesen bei mittlerer Zeit = gespeicherter Median-Zeit
  (Korrektur der Tabelle: Dreieck 64 je Punkt 2.14, nicht 2.15).
  1. **Abstand zur Anhebung, jetzt im Orakel.** Die Rechnung aus Gate-Log Abschnitt E vom 2026-12-04 (Punkt 1 oben)
     war ein Einmal-Skript; sie steht jetzt im Orakel (`lift_margin`: Leiter in 0.5-%-Schritten bis Faktor 40, exakte
     Anhebung je Stufe) und ist gegen eine geschlossene Form getestet. Die Zahlen sind dieselben: ueber alle 26
     Kurven braucht eine Anhebung ein um Faktor 2.57-6.62 billigeres `k = 2` (je Punkt gegenlaeufig 1.60-2.57);
     teurer entsteht bis Faktor 40 keine. Daneben steht das Kostenverhaeltnis dieser Maschine, zu dem der Abstand
     gehoert: `k = 2` kostet bei gleicher Schrittzahl das 1.9- bis 10.6-fache von `k = 1` (alle 26 Kurven).
  2. **Mischungslinie (neu).** Wer fuer einen Teil der Proben die eine und fuer den Rest die andere von zwei
     gemessenen Konfigurationen nimmt, erreicht im mittleren Fehler und in der mittleren Zeit jeden Punkt der
     **Geraden** zwischen den beiden Messpunkten (Erwartungswert bei zufaelliger Aufteilung; dasselbe Argument
     macht in der ROC-Analyse die konvexe Huelle erreichbar). Die registrierte Sehne ist im log-log-Raum gerade,
     also ein Potenzgesetz, und liegt als konvexe Kurve **unter** dieser Geraden; die gemessenen Punkte (Treppe)
     liegen darueber. Damit teilt die Mischungslinie das "gemessene Band" (was `attained_points` wendet) in zwei
     Teile: **unter** ihr (37-47 % der Flaeche, alle 26 Kurven) stuetzt sich ein registriertes `H0` auf einen
     Baseline-Wert, den weder ein Messpunkt noch eine Mischung der zwei Nachbarpunkte erreicht; **ueber** ihr
     (53-63 %) haette eine Mischung der zwei Nachbarpunkte den kleineren mittleren Fehler bei gleicher mittlerer
     Zeit, auch wenn kein einzelner Messpunkt das leistet. Auf der Sehne zwischen den Bloecken liegt die
     Mischungslinie hoechstens 7-12 % (Dreieck) bzw. 0.1-2 % (Torus) ueber dem registrierten Wert.
     **Korrektur (Gegenpruefung, P1; eigener Fehler der Fassung 7b399bb):** dort stand "weder ein Messpunkt noch
     eine Mischung". Das gilt nur fuer Nachbarpunkte. In 3 der 26 Kurven (Torus 16 in Lauf (a), in der Wiederholung
     und mit Seed 3) ist die Front in linearen Koordinaten nicht konvex: ein Frontpunkt liegt 0.5 %, 0.5 % und
     2.9 % ueber der Mischung seiner beiden Nachbarn, und eine Mischung nicht benachbarter Punkte liegt dort
     **unter** der registrierten Front (Flaeche 0.0003, 0.0003 und 0.0039 Quadratdekaden; bei Seed 3 das Achtfache
     des ganzen Huellbands dieser Kurve, 0.0005). Die konvexe Huelle aller Punkte rechnet das Orakel nicht; diese
     drei Zahlen kommen aus einem Einmal-Skript auf den gespeicherten Punkten (Gate-Log Abschnitt E).
  3. **B3 gegen die Mischungslinie (neu).** Auf der Sehne zwischen den Bloecken liegt die Blockhuellkurve in allen
     26 Kurven durchgehend ueber der Mischungslinie (bis 23-39 % ueber dem registrierten Wert auf dem Dreieck,
     0.4-7 % auf dem Torus). Vom Band, das B3 = `block_envelope` dort wendet, liegen 55-62 % (Dreieck) und 59-78 %
     (Torus) ueber der Mischungslinie: Ergebnisse, die B3 als `advantage` lesen wuerde, obwohl eine Mischung der
     beiden benachbarten Frontpunkte im Mittel genauer und gleich schnell waere, **sofern die mittlere Zeit der
     gespeicherten Median-Zeit gleicht**. Das ist nicht gemessen, und der Anteil haengt daran. Laege jede mittlere
     Zeit um den Faktor `f` ueber ihrem Median (schiefe Zeitverteilung; die Linie rueckt dann nach rechts), waeren es

     | mittlere Zeit / Median | Dreieck (13 Kurven) | unter der Haelfte | Torus (13 Kurven) | unter der Haelfte |
     |---|---|---|---|---|
     | 1 (oben) | 55-62 % | 0 | 59-78 % | 0 |
     | 1.05 | 49-56 % | 3 | 55-71 % | 0 |
     | 1.10 | 43-51 % | 9 | 51-65 % | 0 |
     | 1.25 | 30-41 % | 13 | 42-49.7 % | 13 |

     (im Orakel gerechnet, `block_envelope_above_mixture_if_mean_over_median`; links von `f * t0` hat die
     verschobene Linie keinen Wert, dort wird nichts gezaehlt). "Mehr als die Haelfte" haelt auf dem Dreieck also
     nur ohne Schiefe der Zeiten. **Korrektur (Gegenpruefung, P2):** die Fassung 7b399bb nannte nur die erste Zeile
     und schloss daraus zu fest.
  4. **Huellkurve mit eigenem Bereich (gemessen statt geschaetzt).** Die Ueberschlagsrechnung der Gegenpruefung
     ("rund 100-900 weitere Zellen") ist jetzt im Orakel und bestaetigt: liest man die Huellkurve auch dort, wo die
     registrierte Regel nicht auswertet (keine Extrapolation), kommen je Karte 96-873 Zellen mit `advantage`
     hinzu, gegenueber 0-9 im registrierten Bereich; gestrichen wird keine. Sie liegen in zwei Gebieten: hinter dem
     langsamsten Frontpunkt (Boden gehalten, 55-870 Zellen) und ueber dem groebsten Frontfehler (schnellster Punkt
     genuegt, 0-84 Zellen). Beide Gebiete sind unbeschraenkt, die Zahl misst also das Fenster der Karte (bis 10 s,
     bis 1e-5), nicht die Kurve: die Summe und das erste Gebiet fallen mit `N` (870 -> 96, 783 -> 55), weil der
     langsamste Frontpunkt nach rechts und der Boden nach unten wandert, waehrend das Fenster fest bleibt; das
     zweite Gebiet waechst auf dem Torus mit `N` (24 -> 84), weil der schnellste Punkt langsamer wird. Eine
     Pruefung im Orakel stellt sicher, dass jeder hinzugefuegte Anspruch in genau eine der drei Klassen faellt.

  **Grenzen.** Die Gerade gilt fuer **Mittelwerte** von Fehler und Zeit. Die registrierte Zeitstatistik ist ein
  Median, die Messpunkte tragen Median-Zeiten (10 getimte Proben), mittlere Zeiten sind nicht gespeichert.
  **Unter der registrierten Statistik selbst ist eine Mischung kein sinnvoller Vergleich:** mit knapp ueber der
  Haelfte der Proben auf der schnelleren Konfiguration haette sie (bei getrennten Zeitverteilungen) deren
  Median-Zeit und etwa den mittleren Fehler beider, laege also weit unter jeder Sehne. Der Median taugt nicht als
  Kostenmass fuer Mischungen; das Mischungsargument lebt deshalb ganz in der mittleren Zeit und sagt ueber die
  registrierte Regel nur etwas, wenn man die mittlere Zeit als Kosten gelten laesst (**Korrektur, Gegenpruefung
  P2:** die Fassung 7b399bb nannte den Median nur als Einschraenkung, ohne diese Richtung). Eine Mischung haelt
  eine Latenz ausserdem nur im Mittel ein, nicht je Probe. Die registrierte Familie enthaelt einzelne
  Konfigurationen, keine Mischungen. Innerhalb eines Blocks ist die log-log-Sehne die registrierte Annahme ueber
  nicht gemessene Schrittzahlen; gemessen ist sie nicht, und die Pilotfehler sind in der Schrittzahl nicht
  log-linear (siehe `_block_envelope_values`). Zwischen zwei Bloecken gibt es auch diese Annahme nicht. Gemischt
  werden nur Nachbarpunkte (Punkt 2). Sonst wie oben: Pilot-Ids, 50 Proben, Zeiten dieser Maschine, Raster statt
  GINO-Modell, kein Phase-1-Ergebnis. **Fuer den Owner:** (iv) Punkt 3 ist ein Einwand gegen B3 in der Form
  "Huellkurve als Regel", kein Beleg: zwischen den Bloecken liegt rund die Haelfte ihres Bands (je nach Schiefe
  der Zeiten 30-62 % auf dem Dreieck, 42-78 % auf dem Torus) ueber einer Baseline, die sich aus zwei Messpunkten
  bilden laesst, sofern man mittlere Zeit als Kosten gelten laesst. Unter der registrierten Median-Statistik ist
  dieser Vergleich nicht definiert. (v) Falls B3: der Auswertbarkeitsbereich muss ausdruecklich mitentschieden
  werden; er bewegt 96-873 Zellen, das Band selbst 0-9. (vi) Die Mischungslinie ist keine Option dieses ADR und
  hier kein Vorschlag. Wer sie als Lesart erwaegt: dafuer spricht, dass sie im Mittel erreichbar ist und zwischen
  den Bloecken weniger wendet als die Huellkurve (0.0001-0.034 gegen 0.0005-0.075 Quadratdekaden); dagegen, dass
  sie nach Ansicht dieser Daten entstand, dass sie wie B3 nur `advantage` hinzufuegen kann, dass das
  Erreichbarkeitsargument genauso innerhalb eines Blocks gilt und dann auch dort angewandt werden muesste, und
  dass es unter der registrierten Median-Zeit nicht gilt. (vii) Zwischen A, B1 und B2 entscheidet auch diese
  Lesung nichts.

  **Quellen (beide nur ueber Suchergebnis und Abstract belegt, Volltexte aus dem Container nicht abrufbar).**
  Scott, Niranjan und Prager, "Realisable Classifiers: Improving Operating Performance on Variable Cost
  Problems", BMVC 1998, S. 31.1-31.10, DOI 10.5244/C.12.31 (zufaellige Kombination zweier Klassifikatoren
  erreicht Punkte zwischen ihren ROC-Punkten); Provost und Fawcett, "Robust Classification for Imprecise
  Environments", Machine Learning 42, 203-231 (2001), DOI 10.1023/A:1007601015854 (ROC-Konvexhuelle). Die
  Uebertragung auf Zeit-Fehler-Kurven ist eine eigene; sie braucht nur die Linearitaet des Erwartungswerts und
  ist im Test gegen die geschlossene Form gerechnet, nicht aus den Quellen uebernommen.
- **Entscheid 2026-12-05: E1d = A (nur festgehalten; keine Regel, keine Schwelle, kein registrierter Wert und
  keine Zeile der Vorregistrierung geaendert).** Getroffen von Vero, taktisch, unter der Vollmacht des Owners bis
  2026-12-08, als Kommentar des Owner-Kontos in PR #118 (2026-12-05T17:02:20Z,
  https://github.com/marcohost33-maker/hexa-ntk/pull/118#issuecomment-7441803479). Wortlaut, Auszug; ausgelassen
  sind die zwei Absaetze zum Merge von #118 und zum ungepinnten numpy (dafuer Issue #119):

  > **Entscheid Vero (2026-12-05, taktisch, Vollmacht bis 2026-12-08):**
  >
  > - **E1d bleibt bei A.** Die registrierte Regel, die Schwellen und die Vorregistrierung bleiben unverändert. Begründung: Auch die Orakel-v3-Lesung trennt A, B1 und B2 nicht. B3 hängt an einer ungemessenen Annahme (mittlere Zeit gegen gespeicherten Median). Eine Wahl nach Ansicht der Daten wäre eine nachträgliche Anpassung.
  > - **Die Mischungslinie bleibt eine Lesart und wird keine Option.** Folgeauftrag: beim nächsten Messlauf die mittleren Zeiten mitspeichern (NEXT 2). Danach wird B3 neu bewertet.

  Was daraus fuer dieses ADR folgt: (1) `decide_preregistered` bleibt die einzige registrierte Regel; B1, B2, B3
  und C sind nicht gewaehlt, die Empfehlung "B vor der Freigabe" weiter oben ist nicht angenommen. Option A
  verlangt, jede Anhebung innerhalb des `k = 1`-Bereichs mit beiden Urteilen zu berichten; das leistet die
  Diagnose `refinement_sensitivity` (`spec/PHASE1_PROTOCOL_v1.md` §5b), die dabei keine Regel wird. (2) Die
  Vorregistrierung bleibt DRAFT und unveraendert. (3) Folgepunkt: beim naechsten Messlauf die mittleren Zeiten
  neben den Median-Zeiten speichern, danach B3 neu bewerten. Bis dahin bleibt die Bedingung "mittlere Zeit =
  gespeicherte Median-Zeit" aus Punkt 3 des Nachtrags 2026-12-05 ungemessen. Eine spaeter gewaehlte andere Regel
  braucht, wie oben, einen datierten Abweichungsvermerk in der Vorregistrierung, bevor ungesehene Daten entstehen.
  (4) Offen bleiben das 1-ulp-Klemmen, E1b, E1c, E2 und die Freigabe der Vorregistrierung.
- **Nachtrag 2026-12-10: Folgepunkt des Entscheids A erledigt -- Messlauf mit mittleren Zeiten, Orakel v5 (keine
  Regel, keine Schwelle, kein registrierter Wert und keine Zeile der Vorregistrierung geaendert; B3 neu bewerten
  bleibt beim Owner).** PR #125; Auswertung, Skripte und Ausgaben im Gate-Log
  `results/2026-12-10_e1d-pilot-v5_local-gate.log`.
  1. **Messung.** Die vier Laeufe vom 2026-12-04 mit denselben Argumenten noch einmal gemessen, jetzt mit der
     mittleren Zeit je Punkt neben dem Median (Orakel v4 an `main` b447e39, Quelle gebunden, alle `passed`;
     `results/2026-12-10_e1d-pilot-v4_{run-a,seed1-rep2,seed2,seed3}.json`, 26 Kurven). Datensatz-Digests,
     **jeder Fehler bitgleich** und die Fronten gleich wie am 2026-12-04, in allen 26 Kurven. Die Kurvenzeiten
     liegen beim 1.20- bis 1.44-fachen derer vom 2026-12-04 (Container derselben Art, anderer Tag), je Lauf
     gleichmaessig. **Offenlegung:** der erste Versuch von Lauf (a) wurde um 07:26 UTC vom Zeitlimit des
     Hintergrund-Jobs beendet (Torus 128, keine JSON) und lief teilweise neben einfaedigen Nebenarbeiten mit
     Leerlauf-Prioritaet (Dreieck 128 dabei 1.70-fach statt rund 1.3-fach); er zaehlt nicht, sein Log bleibt als
     Beleg (`results/2026-12-10_e1d-pilot-v4_run-a_killed.log`). Lauf (a) ist danach **ganz** neu gemessen, vom
     Job-Limit geloest und ohne jede Nebenarbeit (07:27-09:00 UTC; alle acht Kurven 1.20-1.30-fach). Neben
     Seed 3, Torus 16 und 32 lief eine Minute lang ein einfaediger Testlauf; deren Kurvenzeiten (19.9 / 67.1 s)
     liegen zwischen denen der anderen Seeds (19.3-19.7 / 65.7-70.4 s).
  2. **Mittel gegen Median (gemessen statt angenommen).** Mittlere Zeit / Median je Punkt 0.926-1.160 (Dreieck)
     und 0.968-1.118 (Torus); an den zwei Frontpunkten der Sehnen zwischen den Bloecken, auf die es fuer B3
     ankommt, 0.956-1.089 und 0.974-1.054. Die Bedingung "mittlere Zeit = gespeicherte Median-Zeit" aus Punkt 3
     des Nachtrags 2026-12-05 trifft also auf wenige Prozent zu, aber nicht mit einem gemeinsamen Faktor: das
     Verhaeltnis liegt auch unter 1, und sein Niveau wechselt zwischen Laeufen (Dreieck, Seed 1: an den
     Frontpunkten 0.960-1.042 in Lauf (a), 1.024-1.089 in der Wiederholung desselben Tags). Werte von 1.10 oder
     1.25, bei denen "mehr als die Haelfte" auf dem Dreieck kippen wuerde, kommen an keinem Frontpunkt dieser
     Sehnen vor.
  3. **Orakel v5: zwei Lesungen bei gemessenen Mitteln.** Item 10 legt die Mischungslinie durch die zwei
     benachbarten Frontpunkte bei ihren gemessenen Mitteln und liest sie als Zeitbudget (die beste Mischung mit
     mittlerer Zeit <= t; vor dem ersten Mittel wird nichts gezaehlt); ist jedes Mittel `f` x Median, gibt sie
     genau die Lesung mit Faktor `f` (Test). Item 11 nimmt statt der zwei Nachbarn die untere konvexe Huelle aller
     14 Punkte bei ihren Mitteln: jede Mischung beliebiger gemessener Konfigurationen liegt auf oder ueber ihr
     (die ROC-Konvexhuelle, Quellen unten). Beide geben je Sehne zwischen den Bloecken den Teil des B3-Bands
     (registrierte Sehne bis Huellkurve) **ueber** der Mischung, an der registrierten Sehne gekappt, und
     **getrennt** die Flaeche, auf der die Mischung **unter** der registrierten Sehne liegt; diese Tiefe gehoert
     nicht zum Band, denn dort sagt schon die registrierte Regel `advantage`. Ausserdem (Gegenpruefung 1e3fa243,
     Teil 3, P2 auf #122): ob ein Bericht ohne Mittel gelesen werden darf, entscheidet eine geschlossene Menge, die
     vier Messungen vom 2026-12-04 (sha256 ihrer LF-Bytes), und eine Glied fuer Glied gegen die Dateien dieses
     Repositorys verifizierte `reread_of`-Kette, nicht mehr das Schema-Etikett oder `mean_wall_times_required` im
     Bericht selbst. **Korrektur vor dem Merge (eigener Fehler):** ein erster v5-Entwurf zaehlte die Tiefe mit
     und kam bei Seed 3, Torus 16 auf das 6.4-fache des Bands; aufgefallen in einer Probe-Wieder-Lesung, behoben
     in 2181705. Die vier Messungen sind danach an einem Commit (5607db7) mit v5 gelesen
     (`results/2026-12-10_e1d-pilot-v5_*.json`, gebunden, alle `passed`; ein Test liest sie bei jedem Lauf nach).
  4. **B3 gegen die Mischung.** Anteil des B3-Bands zwischen den Bloecken, der ueber der Mischung liegt, je Kurve
     wie am 2026-12-05 (Teil ueber der Mischung / Bandflaeche; jede Kurve hat eine Sehne zwischen den Bloecken);
     Spannen ueber die Kurven, in Klammern die Zahl der Kurven unter der Haelfte:

     | Lesung (Laeufe vom 2026-12-10) | Dreieck (13 Kurven) | Torus (13 Kurven) |
     |---|---|---|
     | Annahme: mittlere Zeit = Median | 55.3-61.7 % (0) | 60.5-78.0 % (0) |
     | Annahme: beide Mittel 1.05 x Median | 47.9-56.2 % (3) | 56.3-71.0 % (0) |
     | Annahme: 1.10 | 39.9-51.4 % (11) | 52.6-64.8 % (0) |
     | Annahme: 1.25 | 22.2-41.0 % (13) | 42.9-49.6 % (13) |
     | **gemessene Mittel, Nachbarpunkte (Item 10)** | **49.4-61.8 % (1)** | **59.9-75.0 % (0)** |
     | gemessene Mittel, Huelle aller Punkte (Item 11) | 49.4-61.8 % (1) | 59.9-100.0 % (0) |

     Die Zeile "mittlere Zeit = Median" gleicht je Kurve der vom 2026-12-05 bis auf 3.3 Prozentpunkte (dort
     54.7-61.6 % und 59.0-77.7 %). Gegen sie verschieben die gemessenen Mittel den Anteil je Kurve um -9.1 bis
     +4.4 Prozentpunkte auf dem Dreieck und -5.4 bis +0.9 auf dem Torus (Median je -0.9 und -1.0; 16 Kurven
     tiefer, 6 hoeher, 4 gleich). Die eine Kurve unter der Haelfte ist Dreieck 16 der Wiederholung (49.4 %).
  5. **Wiederholung, Huelle, Tiefe.** Lauf (a) und die Wiederholung messen Seed 1, `N` = 16-64, am selben Tag im
     selben Container (6 Kurvenpaare, Fronten 6/6 gleich): unter der Annahme `f = 1` weicht der Anteil um
     hoechstens 2.2 Prozentpunkte ab (im Mittel 0.7), **bei gemessenen Mitteln um hoechstens 11.3 (im Mittel
     5.1)**: Dreieck 16 60.7 % gegen 49.4 %, Dreieck 32 61.8 % gegen 51.9 %, weil das Verhaeltnis Mittel / Median
     an den Frontpunkten zwischen den Laeufen wandert (Punkt 2). Die Streuung von Lauf zu Lauf ist damit so gross
     wie die ganze Verschiebung gegen `f = 1` (Punkt 4); zehn getimte Proben je Punkt bestimmen das Mittel nicht
     feiner. Die Huelle aller Punkte gleicht der Nachbarlinie in 24 von 26 Kurven; groesser ist sie bei Seed 3,
     Torus 16 (100 % gegen 74.6 %: das Band ist dort nur 0.0005 Quadratdekaden breit, und eine Mischung nicht
     benachbarter Punkte liegt auf 0.0026 Quadratdekaden unter der registrierten Sehne, wie 2026-12-05 bei
     Median-Zeiten schon 0.0039) und Seed 3, Torus 64 (63.7 % gegen 62.4 %). Bei den Mitteln ueberspringt die
     Huelle einen Frontpunkt in Torus 16 von Lauf (a), Wiederholung und Seed 3 (wie 2026-12-05) und neu in
     Seed 3, Torus 64. Die Mischung der Nachbarpunkte liegt in 13 der 26 Kurven irgendwo unter der registrierten
     Sehne, auf hoechstens 0.12 % der Bandflaeche (5.6e-5 Quadratdekaden, Dreieck 16 von Lauf (a)).

  **Grenzen.** Die Mischung gilt fuer **Mittelwerte**; die registrierte Zeitstatistik ist der Median, und unter ihr
  ist eine Mischung kein sinnvoller Vergleich (Nachtrag 2026-12-05, Grenzen). Wie dort in Punkt 3 steht nur die
  Mischung bei mittleren Zeiten, die Huellkurve und die registrierte Sehne bleiben bei Median-Zeiten; der Anteil
  misst deshalb auch das Niveau Mittel / Median des Laufs, das zwischen Laeufen wandert (Punkt 5). Eine Lesung
  ganz in mittleren Zeiten (auch Sehne und Huellkurve) ist nicht gerechnet: sie waere eine neue Lesart nach
  Ansicht dieser Daten. Gemessen ist jetzt, wie weit Mittel und Median auseinanderliegen, nicht, ob die mittlere
  Zeit das richtige Kostenmass ist; das bleibt eine Wahl. Gespeichert sind Median und Mittel je Punkt, nicht die
  zehn Einzelzeiten: ein Konfidenzintervall des Mittels traegt der Bericht nicht, die Streuung zeigt nur die
  Wiederholung, und die nur fuer Seed 1. Eine Mischung haelt eine Latenz nur im Mittel ein, nicht je Probe.
  Sonst wie oben: Pilot-Ids, 50 Proben, Zeiten dieses Containers, Raster statt GINO-Modell, kein
  Phase-1-Ergebnis.

  **Fuer den Owner (Neubewertung B3).** (viii) Der Einwand gegen B3 aus Punkt 3 des Nachtrags 2026-12-05 haengt
  nicht mehr an einer ungemessenen Annahme ueber Mittel und Median: bei den gemessenen Mitteln liegen 49.4-61.8 %
  (Dreieck) und 59.9-75.0 % (Torus) des Bands, das B3 zwischen den Bloecken wendet, ueber einer Mischung der zwei
  benachbarten Frontpunkte, in 25 von 26 Kurven mehr als die Haelfte. Das ist dieselbe Groessenordnung wie unter
  der Annahme `f = 1` (rund die Haelfte bis drei Viertel), nicht der Fall `f` >= 1.10, in dem der Einwand auf dem
  Dreieck zerfiele. Feiner als "rund die Haelfte bis drei Viertel" tragen die Daten den Wert nicht (Punkt 5). Er
  bleibt bedingt: nur wenn man die mittlere Zeit als Kosten gelten laesst. (ix) Die Huelle aller Punkte aendert
  das Bild nur dort, wo die Front nicht konvex ist (Seed 3, Torus 16; dort ist das Band sehr schmal). (x) Zwischen
  A, B1 und B2 entscheidet auch diese Lesung nichts. Eine andere Regel als A braucht weiter einen datierten
  Abweichungsvermerk in der Vorregistrierung, bevor ungesehene Daten entstehen. (xi) Soll B3 feiner bewertet
  werden: beim naechsten Messlauf die Einzelzeiten je getimtem Aufruf speichern und mehr als einen Lauf je Kurve
  messen, damit das Mittel ein Intervall bekommt (Quellen unten); kein Teil dieses Nachtrags.

  **Quellen (wie 2026-12-05 nur ueber Bibliographie und Zusammenfassung belegt, Volltexte nicht gelesen).**
  Provost und Fawcett, "Robust Classification for Imprecise Environments", Machine Learning 42, 203-231 (2001),
  DOI 10.1023/A:1007601015854 (ROC-Konvexhuelle, durch Zufallsmischung zweier Klassifikatoren erreichbar);
  Kalibera und Jones, "Rigorous Benchmarking in Reasonable Time", ISMM 2013, DOI 10.1145/2464157.2464160
  (Wiederholungen auf der Ebene ansetzen, auf der die Streuung entsteht, auch zwischen Laeufen); Hoefler und
  Belli, "Scientific Benchmarking of Parallel Computing Systems", SC15, DOI 10.1145/2807591.2807644 (Kosten wie
  Zeit mit dem arithmetischen Mittel zusammenfassen, nichtdeterministische Messungen mit ihrer Unsicherheit
  berichten). Die Uebertragung auf Zeit-Fehler-Kurven ist eine eigene und im Test gegen geschlossene Formen
  gerechnet.

- **Entscheid 2026-12-10 (E1210-01): E1d bleibt bei A, B3 wird nicht erneut zur Wahl gestellt (nur festgehalten;
  keine Regel, keine Schwelle, kein registrierter Wert und keine Zeile der Vorregistrierung geaendert).** Als
  Kommentar des Owner-Kontos in PR #125 (2026-12-10T15:17:08Z,
  https://github.com/marcohost33-maker/hexa-ntk/pull/125#issuecomment-7590759485), ueberschrieben
  "Owner-Entscheid E1210-01", gezeichnet "Coworker Research / Coworkerz (Vero)"; #125 danach vom Owner-Konto
  gemergt (2dc22c6, 2026-12-10T15:58:59Z). Wortlaut, Auszug; ausgelassen ist der Absatz zu den naechsten Schritten
  (Merge von #125, danach #123 rebasen und die SOURCES-Zeilen pruefen):

  > **Owner-Entscheid E1210-01 (2026-12-10): E1d bleibt bei Regel A.**
  >
  > Grundlage ist ADR-003 E1d, Nachtrag 2026-12-10. Bei gemessenen Mitteln liegen 49–62 % (Dreieck) und 60–75 % (Torus) des B3-Bands über der Nachbarmischung. Die Laufstreuung beträgt bis 11,3 Prozentpunkte. Die Daten tragen also nur „rund die Hälfte bis drei Viertel“. B3 wird nicht erneut zur Wahl gestellt, ein Abweichungsvermerk in der Vorregistrierung entfällt.

  Was daraus fuer dieses ADR folgt: (1) `decide_preregistered` bleibt die einzige registrierte Regel; B1, B2, B3
  und C sind nicht gewaehlt. Die Diagnose `refinement_sensitivity` (`spec/PHASE1_PROTOCOL_v1.md` §5b) berichtet
  weiter beide Urteile je Block und wird keine Regel. (2) Die Vorregistrierung bleibt DRAFT und unveraendert; ein
  Abweichungsvermerk entfaellt. (3) Punkt (xi) des Nachtrags 2026-12-10 (Einzelzeiten je getimtem Aufruf, mehr als
  ein Lauf je Kurve) ist kein Folgepunkt mehr; er wird erst wieder gebraucht, wenn E1d neu geoeffnet wird. Die
  Orakel-Lesungen (Items 7, 10, 11) bleiben Diagnosen. (4) Offen bleiben das 1-ulp-Klemmen, E1b, E1c, E2 und die
  Freigabe der Vorregistrierung.

**E2 (D-T1-1), empfohlen: A.**
- **A** Der gelernte lineare Massstab (POD-Ridge, `LinearBaselineConfig()` Defaults, nur auf dem
  Train-Split von [D3] gefittet, nach Freigabe) wird als `LinearComparatorPoint` neben jeder
  Kurve berichtet, ebenso das Orakel `exact_linear_map`. Jede Aussage "GINO vs. CN" nennt im
  selben Satz GINOs Stand gegen diesen Punkt. Keine neue Entscheidungsregel: T1 bleibt die
  Kalibrierstudie (Owner 2026-10-13), H0/advantage bleibt gegen CN definiert.
- **B** Den linearen Massstab zur Entscheidungs-Baseline machen. Auf T1 waere H0 damit praktisch
  vorentschieden (die Abbildung ist exakt und schneller); sinnvoll erst auf T2 (`hex-darcy`,
  dort laesst ein linearer Ersatz 6.7-9.4 % Fehler, Kandidat vom 2026-10-28).

### Textbausteine fuer die Vorregistrierung (bei E1 A und E2 A, Abschnitt 4 und 5)

> **Cost-accuracy curve.** For each evaluation lattice `N_eval` in `16, 32, 64, 128`, the
> baseline solves on `N_solve = k N_eval` for `k` in `1, 2`, with `steps` in
> `1, 2, 4, 8, 16, 32, 64`, on the same test inputs; for `k = 2` the initial condition is the
> piecewise-linear prolongation of `u0` from `N_eval`, inside the timed call, and the solution is
> injected onto the evaluation nodes (`spec/PHASE1_PROTOCOL_v1.md` section 2a). Per point it
> records the mean `rel_l2` on `N_eval` and the median wall time per sample.

> **Linear comparator (reported, not a decision baseline).** The POD-ridge map fitted on the
> training split only, and the exact linear map of T1, are timed with the same protocol and
> reported as points beside each curve (`spec/PHASE1_PROTOCOL_v1.md` section 2b). Every
> statement about GINO against the baseline names GINO's standing against these points. The
> oracle curve (exact initial condition, Richardson) is reported as an upper bound of the solver.

## Konsequenzen

+ Die Phase-1-Aussage wird dort entscheidbar, wo ein CPU-GINO liegen wird, gegen eine faire,
  staerkere Baseline (McGreivy & Hakim, Regel 2), und ein T1-Ergebnis wird gegen den linearen
  Massstab und die Orakel-Obergrenze eingeordnet.
+ Die Instrumente sind fertig: der Owner-Entscheid ist eine Textaenderung plus zwei Konstanten.
- Der faire Gewinn der Verfeinerung ist klein; der grosse Gewinn der ersten Fassung war ein
  Orakel-Artefakt. Das ist ein Negativbefund erster Klasse, nicht ein Rueckschlag.
- Die Baseline-Kurve wird mit `k = 2` etwa 4-5x teurer je Punkt (Messung oben).
- Der PR der ersten Fassung (#98) aenderte die Vorregistrierung nicht, um keinen Konflikt mit #91 zu
  erzeugen. #91 ist seit f221d26 auf `main`; die E1-Umsetzung (PR #116) aendert Abschnitt 4 und 8 der
  weiterhin als DRAFT gefuehrten Vorregistrierung. (Text berichtigt 2026-12-02.)
- Format: `CostAccuracyPoint` und der Entscheidungs-Record haben die neuen Felder `n_solve`,
  `prolongation`, `scheme` (Bruch, `spec/PHASE1_PROTOCOL_v1.md` §5a); es gibt noch keinen
  Phase-1-Record.

## Verifikation

- Tests, Mutationsprobe und Gate: `results/2026-11-05_d-t1-fair-prolongation_local-gate.log`
  (erste Runde: `results/2026-11-05_d-t1-instruments_local-gate.log`).
- Pilotmessung r2 (gebunden an den Commit, Exit 0):
  `results/2026-11-05_t1-baseline-refinement-pilot_r2_{triangle_dirichlet,torus_periodic}.json`; erste Runde (Orakel allein):
  `results/2026-11-05_t1-baseline-refinement-pilot.json`.

## Entscheid 2026-12-29: E1b, E1c, E2 und das 1-ulp-Klemmen

Der Owner hat den elf Empfehlungen in `docs/PHASE1_ENTSCHEIDUNGSVORLAGE_2026-12-29.md` zugestimmt ("ja zu allen", Arbeitssitzung zu PR #153). Fuer dieses ADR heisst das:

- **E1b:** Richardson und die Kurve mit exakter Anfangsbedingung werden als Obergrenze berichtet, nicht registriert.
- **E1c:** keine Prolongation hoeherer Ordnung in v1.
- **E2 = A:** der gelernte und der exakte lineare Massstab stehen neben jeder Kurve und in jeder Aussage; keine neue Entscheidungsregel.
- **1-ulp-Klemmen (E1d, Einordnung nach der zweiten Gegenpruefung, Punkt 2):** umgesetzt in `error_at_time` und `time_at_error`; der nachgestellte Fall gibt jetzt `H0`.

Datierter Vermerk: `spec/PREREGISTRATION_PHASE1_v1.md` Abschnitt 8, 2026-12-29. Die aelteren Saetze "offen bleiben ... E1b, E1c, E2" oben gelten fuer ihren
Stand. Offen bleibt die Freigabe der Vorregistrierung.
