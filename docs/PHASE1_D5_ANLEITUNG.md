# Phase 1 auf dem D5-Rechner: Entscheidung und Ablauf

Stand 2026-12-30. Vertrag des Programms: `spec/PHASE1_RUN_v1.md`. Dieses Dokument gibt nichts frei; die Vorregistrierung ist ein DRAFT.

## 1. Zuerst entscheiden: Was kann der Lauf überhaupt finden?

Beide Entscheidungsregeln lesen dieselbe Zahl: GINOs obere Fehlerschranke muss unter dem Fehler liegen, den der Löser in derselben Zeit
erreicht. Dieser Wert steht fest, bevor ein Modell trainiert ist. Gemessen am 2026-12-30 in vier Läufen auf dem Linux-Container (GINOs Rechenzeit
mit Zufallsgewichten, Fehler des Lösers aus dem Pilotlauf vom 2026-12-10; letzter Lauf: `results/2026-12-30_phase1-design_reach.json`):

| Testset | GINO muss unter diesem Fehler bleiben | Bemerkung |
|---|---|---|
| ID, N = 32 | 0,23 bis 0,24 % | die einzige Hürde auf der Verteilung und dem Gitter des Trainings |
| Auflösung, N = 16 | 0,9 % oder gar nicht gewinnbar | GINO (17 bis 50 ms) ist etwa so langsam wie der langsamste sinnvolle Löserpunkt (16 bis 17 ms) oder langsamer; dahinter greift keine Regel. In drei von vier Läufen lag höchstens eine Randvariante darin, wenige Prozent Rechenzeit entscheiden |
| Auflösung, N = 64 | 0,06 bis 0,07 % | Gitter im Training nie gesehen |
| Auflösung, N = 128 | 0,02 % | Gitter im Training nie gesehen |
| Torus, N = 32 | 0,19 bis 0,20 % | andere Randbedingung; exakte Lösungen mit falschem Rand liegen bei 34 und 54 % |

Zum Vergleich: Im GAOT-Paper (arXiv 2505.18781) liegt GINO auf drei anderen, schwereren Aufgaben bei 4,4 bis 20 % (Median, relativer L1-Fehler). T1 ist
linear und glatt, also leichter; ein direkter Vergleich ist das nicht. **Erwartung: H0 bleibt auf allen fünf Gittern, am ehesten offen ist ID N = 32.**
Ein H0 ist ein gültiges Ergebnis. Es sagt aber nur: Auf dieser kleinen, linearen Aufgabe ist ein guter Löser auf der CPU schwer zu
schlagen. Liegt GINO bei N = 16 außerhalb des Zeitbereichs, sagt ein H0 dort nichts über seine Genauigkeit.

Drei Wege, zu wählen **vor** der Freigabe:

- **A. Lauf wie geschrieben.** Bis zu 72 h Training und 24 h Messung.
- **B. Lauf mit Abbruch bei Aussichtslosigkeit (Empfehlung).** Wortlaut für die Vorregistrierung: "Liegt nach den acht Rasterläufen der kleinste mittlere
  Validierungsfehler über 1 %, endet der Lauf. H0 bleibt; berichtet werden das Raster und die Hürden." 1 % liegt über allen fünf Hürden und ist das
  Vierfache der Hürde auf derselben Verteilung. Das spart fünf Trainings und die Messphase. Ein falscher Vorteil wird dadurch nicht wahrscheinlicher, weil der Abbruch nur zu H0
  führen kann. Preis: Die Frage nach dem Genauigkeitsverlust auf den verschobenen Sets bleibt dann offen.
- **C. Andere Frage.** Neuronale Operatoren haben Aussicht, wo der Löser teuer ist: nichtlinear, 3D, viele Zeitschritte, GPU mit großen Batches. Das wäre eine neue
  Vorregistrierung.

B ist nicht eingebaut; ein "ja zu B" genügt, dann wird es mit Test umgesetzt. Eine Regel nach dem ersten Blick auf Ergebnisse wäre keine mehr.

**Zweite Entscheidung: das Intervall.** Die registrierte obere Schranke soll in 2,5 % der Fälle zu niedrig sein. Simuliert mit bekannter Wahrheit
(`results/2026-12-30_phase1-design_interval.json`, je 2000 Tabellen) sind es 2,1 bis 3,6 %, wenn die fünf Seeds um höchstens 10 % streuen, 5,7 % bei
30 % und 12,7 %, wenn jeder zehnte Seed doppelt so schlecht ist. Eine zu niedrige Schranke hilft GINO. Das Programm nennt deshalb neben jeder
Entscheidung eine zweite Schranke (Student-t über die fünf Seed-Mittel: 0,2 bis 2,5 %, im letzten Fall 5,5 %) und was die Regeln damit sagen
würden. **Empfehlung:** Regel unverändert lassen und im Bericht einen Vorteil nur dann "robust" nennen, wenn er auch mit der zweiten Schranke besteht.

## 2. Vor der Freigabe auf dem D5-Rechner messen

PowerShell im Ordner des Repos, Netzteil angeschlossen, andere Programme geschlossen:

```
git status                                  # muss sauber sein
python scripts/run_phase1.py --check        # darf nur noch den DRAFT nennen
python scripts/oracles/phase1_design_oracle.py --part reach --output C:\phase1\reach.json
python scripts/run_phase1.py --mode rehearsal --output C:\phase1\probe-klein
python scripts/run_phase1.py --mode rehearsal --scale full --output C:\phase1\probe-gross --restarts 5
python scripts/oracles/gino_epoch_cost_synthetic.py --threads 4 --batch-size 10
```

Die große Probe zeigt, ob 24 h für die Messungen reichen. Die Ordner müssen außerhalb des Repos liegen.

## 3. Freigabe

Entscheidungen aus Abschnitt 1 und aus `spec/PHASE1_RUN_v1.md` Abschnitt 9 nennen, dann der Freigabesatz aus der Vorregistrierung (Abschnitt 8). Im
Freigabe-Commit wird die Statuszeile zu `**Status:** APPROVED <JJJJ-MM-TT>`, und `SOURCES.md` bekommt eine neue Zeile für genau diese Fassung. Danach
muss `--check` `[READY]` melden.

## 4. Windows vorbereiten

- Netzteil. Auf Akku startet der registrierte Lauf nicht.
- `powercfg /change standby-timeout-ac 0` und `powercfg /change hibernate-timeout-ac 0` (0 = nie). Während des Laufs verhindert das Programm den
  Leerlauf-Schlaf selbst; die Befehle schützen die Zeit zwischen Absturz und Neustart.
- Deckel offen lassen.
- Updates: erst alle installieren und neu starten, dann unter Einstellungen > Windows Update pausieren. Die "Nutzungszeit" reicht nicht, sie deckt höchstens
  18 Stunden ab.
- Nichts anderes auf dem Rechner tun, vor allem nicht in der Messphase.

## 5. Starten und beobachten

```
python scripts/run_phase1.py --mode registered --output C:\phase1\lauf1 --restarts 20
```

In einem zweiten Fenster, so oft wie gewünscht:

```
python scripts/run_phase1.py --status C:\phase1\lauf1
```

`last_sign_of_life_min` nennt die Minuten seit dem letzten Lebenszeichen; im Training kommt nach jeder Epoche eines. `phases` nennt die Reststunden.
Das Repo während des Laufs nicht ändern, auch kein `git pull`.

| Ende | Bedeutung | Was tun |
|---|---|---|
| 0 | vollständig und geprüft | Abschnitt 6 |
| 1 | abgelehnt, Grund steht dabei | Grund beheben, gleicher Befehl |
| 3 | Budget erschöpft | nicht verlängern; der Bericht zeigt, was fertig ist |
| 4 | keine Entscheidung (Training gescheitert) | berichten, nicht wiederholen |
| 5 | auch nach allen Neustarts abgestürzt | Meldung sichern; Codefehler: Fix committen, mit `--deviation "Grund"` fortsetzen |
| 6 | fertig, aber die Dateien passen nicht zusammen | nichts berichten, `problems` klären |

Nach einem Neustart des Rechners genügt derselbe Befehl; fertige Schritte werden nicht wiederholt. Das Budget ist Kalenderzeit und läuft weiter.

## 6. Danach

```
python scripts/run_phase1.py --verify C:\phase1\lauf1
```

Die Prüfung rechnet Auswahl, Entscheidungen und OOD-Verlust aus den Rohwerten nach. Sie muss auf dem Commit des Laufs geschehen. Erst wenn `problems` leer
ist, kommen `plan.json`, `ledger.jsonl`, `steps/` und `report_*.json` nach `results/`. Die Gewichte getrennt aufbewahren. Ein H0 wird genauso berichtet wie ein Vorteil.
