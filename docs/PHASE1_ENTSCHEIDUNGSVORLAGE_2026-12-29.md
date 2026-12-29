# Phase 1: Entscheidungsvorlage vor der Freigabe (2026-12-29)

**Status: ENTSCHIEDEN am 2026-12-29, alle elf Empfehlungen angenommen ("ja zu allen"), eingetragen in
`spec/PREREGISTRATION_PHASE1_v1.md` Abschnitte 3-6 und 8. Das ist nicht die Freigabe: die Vorregistrierung bleibt DRAFT.** Der Text darunter ist die
Vorlage, wie sie zur Entscheidung vorlag. Es gab keinen Fit und keine Auswertung auf T1-Daten; alle neuen Messungen nutzen Zufallstensoren.

**Antwort genuegt so:** "Ja zu allen Empfehlungen" oder "Ja, ausser Nr. ...". Das ist noch nicht die Freigabe (Ablauf unten).

| Nr. | Frage | Empfehlung |
|---|---|---|
| 1 | D4: Modellraster und Training | Raster (8 Konfigurationen), Radius 1.5 und 50 Epochen wie vorgeschlagen, aber **Batchgroesse 10 statt 20** |
| 2 | D5: Rechner und Budget | Rechner wie vorgeschlagen; Budget **72 h Training + 24 h Messung** statt 48 h |
| 3 | Marge und Tie-Band | wie am 2026-10-29 vorgeschlagen |
| 4 | Durchsatz mit Batch 500 | 500 Proben in Bloecken zu 100, auf allen Gittern gleich |
| 5 | Zeitmessung des Vergleichsloesers | die ersten **50** der 500 Proben timen, Fehler auf allen 500 |
| 6 | E1b: Richardson und Orakel-Kurve | berichten, nicht als Regel registrieren |
| 7 | E1c: Prolongation hoeherer Ordnung | in v1 nicht bauen |
| 8 | E2: linearer Massstab | Option A: immer daneben berichten, keine neue Regel |
| 9 | Ungenannte Trainingseinstellungen | kein Clipping, keine EMA, kein Warm-up, Adam-Standardwerte, `eta_min = 0`, letzte Epoche |
| 10 | Rundung an der Entscheidungsgrenze (1 ulp) | Wert zwischen die beiden Messpunkte klemmen |
| 11 | ABSTAIN-Gate | in Phase 1 v1 nicht einsetzen |

Nr. 4 und 5 sind neu gefunden; 3, 10 und 11 waren schon offen, fehlten aber in der letzten Aufzaehlung im Chat.

## Begruendungen

**1. Raster und Training (D4).** Der Vorschlag ergibt 90 Schritte je Epoche, also 4 500 Schritte je Lauf. Die Konfigurationen der
Bibliothek (neuraloperator 2.0.0) liegen weit darueber: Darcy mit FNO 37 500 Schritte (300 Epochen, 1000 Proben, Batch 8), GINO auf
Car-CFD 150 500 (301 Epochen, 500 Proben, Batch 1). Das sind andere Aufgaben, also kein Beweis, dass 4 500 zu wenig sind. Das Risiko
ist aber einseitig: ein zu kurz trainiertes Modell liefert "kein Vorteil", ohne dass man die Ursache kennt.
- Batch 10 verdoppelt auf 9 000 Schritte. Gemessene Epochenkosten gegen Batch 20 (dieser Container): Faktor 1.53 / 0.64 / 1.01 / 1.17 fuer
  Breite/Latent 32/16, 32/24, 64/16, 64/24. Auf die D5-Zeiten uebertragen: 49.2 h statt 43.7 h. Die Uebertragung ist eine
  Schaetzung, das Verhaeltnis haengt am Rechner.
- Latent 24 behalten: die Aufgabe enthaelt Schwingungen bis 3.71 Perioden je Laengeneinheit. Die Fourier-Schichten behalten bei
  Latent 16 in einer Richtung nur rund 2.8, bei Latent 24 rund 3.8. Oberhalb von 2.8 liegen 1.6 % der Loesung (RMS), der Vergleichsloeser hat auf `N = 32` 0.35 %
  Fehler. Das ist keine Schranke, denn das Netz hat auch andere Wege.
- *Alternative:* Batch 20 lassen (43.7 h). Dann gehoert in den Bericht, dass ein H0 auch am kurzen Training liegen kann.
- In beiden Faellen gilt jedes Ergebnis nur "bei diesem Trainingsbudget". Verlaengert wird nach der Freigabe nichts.

**2. Rechner und Budget (D5).** Frueher im Chat hiess es "hoechstens 43.7 h". Das war zu stark: die Zahl rechnet mit Medianen eines nebenher genutzten
Laptops, mit den langsamsten gemessenen Epochen sind es 45.4 h, bei Batch 10 geschaetzt 51.5 h. Laeuft das Budget ab, gilt alles als
unvollstaendig; 48 h waeren deshalb zu knapp. Ausserdem enthaelt es die Messungen nach dem Training nicht (Nr. 5). Fuer die
Zeitmessungen sollte der Rechner am Netz haengen und nichts anderes tun.

**3. Marge und Tie-Band.** Radius 1.5 hat den groessten kleinsten Abstand zum float32-Fehler (1.14, verlangt > 1). Strenger geht mit beiden
Latent-Groessen nicht. Der Nachbarschafts-Survey muss vor dem ersten Fit auf dem D5-Rechner 0 Wechsel zeigen.

**4. Durchsatz mit Batch 500.** Registriert ist eine zweite Zeitmessung mit 500 Proben auf einmal. Gemessener Spitzenspeicher auf `N = 128`:
Breite 64 / Latent 24 bricht bei 8.73 GiB ab, ohne fertig zu sein, Breite 64 / Latent 16 bei 7.60 GiB. Der D5-Rechner hat insgesamt 7.69 GiB. Mit
Bloecken zu 100 sind es 2.52 GiB. Die Entscheidungsregeln nutzen nur Batch 1, sie aendern sich nicht.

**5. Zeitmessung des Vergleichsloesers.** Wie viele der 500 Proben getimt werden, steht weder im Text noch fest im Code; der Standardwert ist alle.
Hochgerechnet aus dem Pilotlauf vom 2026-12-10 dauern die fuenf registrierten Kurven auf jenem Container 19.9 h (alle 500), 3.3 h (50) oder
1.8 h (10, wie im Pilot). Beim GINO-Training war der D5-Rechner 2 bis 5-mal langsamer. 50 geben dem Intervall fuenfmal mehr Proben als der Pilot.

**6. E1b.** Richardson bringt mit fairer Anfangsbedingung keinen Gewinn. Mit exakter Anfangsbedingung bekaeme der Loeser Information, die GINO nicht hat.
Als Obergrenze im Bericht ist die Kurve nuetzlich, als Regel waere sie unfair.

**7. E1c.** Eine spektrale Prolongation naehert sich dem Orakel und dem exakten linearen Massstab an. Beide werden nach Nr. 6 und 8
ohnehin berichtet. Der Bau kostet Pruefaufwand und eine neue Fairnessfrage, ohne eine Regel zu aendern.

**8. E2.** T1 ist exakt linear. Eine exakte lineare Abbildung loest es in Mikrosekunden (Fehler rund 5e-16). Ein Vorteil von GINO gegen Crank-Nicolson
waere ohne diesen Hinweis irrefuehrend. Option B (Massstab als Entscheidungsgrundlage) wuerde T1 vorab entscheiden und gehoert zu einer nichtlinearen
Aufgabe.

**9. Trainingseinstellungen.** Weight Decay 0 und Auswahl nach der letzten Epoche nennt der Vorschlag vom 2026-10-29 bereits; wirklich ungenannt sind Clipping,
EMA, Warm-up, Adam-Betas/eps und `eta_min`. Die Literatur ist beim Clipping uneinheitlich: mehrere Arbeiten zu neuronalen Operatoren
clippen (Schwellen 0.125 bis 1.0), das Trainingsskript der Bibliothek fuer GINO nicht. Ohne eigene Daten waere jede Schwelle geraten. Dazu gehoert eine feste Regel: ein Lauf mit
nicht endlichem Verlust zaehlt als gescheitert und wird berichtet, nicht mit anderen Einstellungen wiederholt.
- *Gegenargument letzte Epoche:* Googles Tuning-Leitfaden empfiehlt den besten Zwischenstand nach Validierung. Die
  Vorregistrierung schliesst Early Stopping aber aus, und beim Cosine-Plan ist die Lernrate am Ende fast null. Deshalb bleibt es dabei.

**10. Rundung.** Der interpolierte Vergleichswert kann um die letzte Stelle ausserhalb der beiden Messpunkte liegen: nachgestellt in 131 von 4 000
konstruierten Grenzfaellen. Praktisch fast nie, aber ein "Vorteil" aus Rundung waere falsch. Das Klemmen ist eine kleine Codeaenderung mit Test und datiertem Vermerk.

**11. ABSTAIN-Gate.** Fuer die in seiner Spec genannten Zielwerte (alpha 1/20, epsilon und delta 0.05) braucht es 61 unabhaengige Kalibriergruppen. T1 hat eine Geometrie und eine Randbedingung im Training, also keine solchen Gruppen.

## Ablauf nach dem Ja

1. Ich trage die Entscheidungen in die Vorregistrierung ein (Textbausteine unten), setze Nr. 10 um und oeffne einen Draft-PR.
2. Auf dem D5-Rechner laufen zwei Skripte, ohne T1-Daten (Kosten geschaetzt 1.5 bis 2.5 h):
   `python scripts/oracles/gino_epoch_cost_synthetic.py --threads 4 --batch-size 10 --output results/<Datum>_gino_epoch_cost_d5_batch10.json` und
   `python scripts/oracles/gino_radius_tie_survey.py --output results/<Datum>_gino_radius_tie_survey_d5.json`.
3. Mit den echten Zeiten wird das Budget bestaetigt oder angepasst.
4. Erst dann folgt deine Freigabe mit dem Satz aus Abschnitt 8 und der Commit-Nummer. Vorher wird nichts trainiert.

## Textbausteine (englisch, wie die Spec; erst nach dem Entscheid einzutragen)

> **D4.** Grid G1-G8, `radius_factor = 1.5`, `E = 50`, batch size 10 (180 steps per epoch, 9000 per run). Adam with betas (0.9, 0.999), eps 1e-8, no weight
> decay; cosine schedule to 0, no warm-up, no gradient clipping, no EMA; training samples are shuffled every epoch and none is dropped. The model evaluated and
> selected is the one after the last epoch, by `mean_rel_l2`. A run with a non-finite loss counts as failed and is reported; it is not repeated with other
> settings. The run manifest carries `Phase1TrainingRecipe.digest()` and `GinoPhase1Config.digest()`. Every result is stated for this training budget.

> **D5.** The machine of the 2026-10-29 table; 72 h wall-clock for training and 24 h for the measurements after it.

> **Timing.** Baseline and linear comparator: errors on all 500 test inputs, wall times on the first 50 (`timed_samples = 50`). Throughput: 500 samples in
> batches of 100 on every lattice (batch 500 at once exceeds the memory of the D5 machine at `N = 128`). No decision rule reads the throughput.

> **Linear comparator (reported, not a decision baseline).** Text of ADR-003, "Textbausteine", second block (covers E1b and E2).

> **Rounding.** An interpolated baseline value is clamped to the interval of its two neighbouring measured points.

## Belege und Grenzen

- Kosten je Batchgroesse: `results/2026-12-29_gino_epoch_cost_batch{20,10}_r{1,2}.json`. Je Epoche nur 100 Proben, vier Epochen; Zeiten dieses Containers.
- Speicher, Kurvendauer, Frequenzen, Rundung: `results/2026-12-29_phase1-decision-memo_local-gate.log` (mit den Einmal-Skripten).
- D5-Zeiten: `results/2026-10-29_gino_epoch_cost_synthetic.json`. Speicher unter Windows ist nicht gemessen.
- Ob 9 000 Schritte reichen, ist offen; das liesse sich nur mit einem Training pruefen, das vor der Freigabe nicht erlaubt ist.
- Bibliothekswerte aus den Dateien des Tags 2.0.0: [Car-CFD-Konfiguration](https://github.com/neuraloperator/neuraloperator/blob/2.0.0/config/gino_carcfd_config.py),
  [Car-CFD-Trainingsskript](https://github.com/neuraloperator/neuraloperator/blob/2.0.0/scripts/train_gino_carcfd.py),
  [Darcy-Konfiguration](https://github.com/neuraloperator/neuraloperator/blob/2.0.0/config/darcy_config.py).
- Nur als Suchauszug gelesen: [McGreivy und Hakim](https://arxiv.org/abs/2407.07218) (faire Vergleiche),
  [Tuning Playbook, Schrittzahl](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/number-of-steps) und
  [Checkpoint-Auswahl](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/additional-guidance),
  Clipping in [2502.17386](https://arxiv.org/abs/2502.17386), [2512.01576](https://arxiv.org/abs/2512.01576), [2608.13562](https://arxiv.org/abs/2608.13562).
