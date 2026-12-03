# ADR-003 — Phase-1-Baseline: Raumverfeinerung (D-T1-2) und linearer Vergleichsmassstab (D-T1-1) (E1 entschieden, Rest offen)

**Status: E1 ACCEPTED (Option A), umgesetzt in 437f627c50da1914a54e7f4d957567a019ab8e94; E1b / E1c / E2 PROPOSED** · Owner-Entscheid 2026-11-08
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
- **Mechanismus.** Zwischen zwei gemessenen Punkten gilt die gerade log-log-Linie (Sehne). Ein `k = 2`-Punkt,
  der nicht dominiert ist, aber ueber der Sehne der `k = 1`-Punkte liegt, kommt auf die Front und hebt sie an.
- **Nachgestellt** mit `decide_preregistered` (`results/2026-12-02_e1-chord-lift.log`): `k = 1`-Fehler `0.4 / t`,
  GINO bei 3.92 s mit oberer Schranke 0.153, `k = 2`-Punkt (3.92 s, 0.156). Die Baseline bei 3.92 s steigt von
  0.102 auf 0.156, das Urteil kippt von H0 auf advantage (beide Regeln). Drei Kontrollen (dominiert; Punkt
  unter der Sehne; gleicher Punkt, aber dominiert) bleiben H0.
- **Echte Pilotdaten r2, `N = 32`:** Anhebung 0 auf Dreieck und Torus. `N = 16, 64, 128` sind nicht gemessen.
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
