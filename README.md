# Vielgestalter Experte: Abweichung ist kein Fehler – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-vielgestalter-experte-demo.streamlit.app/)**

Sechstes Stück der Reihe „Imitation Learning: Lernen aus Demonstrationen“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Vorgänger sind „Verhaltensklonen“, „Verteilungsverschiebung“, „DAgger“, „Wie viele Demonstrationen reichen?“ und „Kausale Verwechslung“. Das Vehikel ist dasselbe **Lagerroboter-Labyrinth** mit Value-Iteration-Experte und den Lernern Tabelle, 1-NN und flacher Baum.
Neu ist der **Experte mit mehreren gleich guten Richtungen**: Wo zwei Wege um ein Regal gleich lang sind, wählt er unter ihnen. Die Frage: **Ist es ein Fehler, wenn der Lerner eine andere Richtung wählt als der Experte?**
Die Messung trennt die **Abweichung** (andere Richtung als der det-Experte, der die kleinste optimale Richtung nennt) vom **echten Fehler** (Richtung, die nicht optimal ist).

## Warum dieses Problem

In den ersten Stücken zeigt der Experte auf jedem Feld eine Richtung, und jede andere Richtung des Lerners gilt dort als Abweichung. Im Labyrinth ohne Rutschen gibt es aber oft mehrere gleich gute Richtungen. Wer die Abweichung zählt, zählt dann auch Entscheidungen, die den Regret nicht ändern.
Die Kernaussage, soweit gemessen: **Ohne Rutschen und mit Tabelle, 1-NN, Mischer oder Mittler ist der Regret in allen 40 + 40 Labyrinthen und bei jedem der vier Experten 0, obwohl diese Lerner von der Richtung des det-Experten abweichen (bei mix mit der Tabelle etwa in 34 von 40 Labyrinthen bei acht Läufen).
Beim Baum der Tiefe 5 steigt der Regret nach der Einstufungsregel (Regret bei *N* = 55 gegen *N* = 1, nicht der ganze Verlauf), wenn der Experte je Lauf eine Rangfolge wählt (modus) oder sie je Schritt wechselt (wechsel); beim det-Experten und beim mix-Experten liegt er nach dieser Regel flach (bei mix sinkt der Mittelwert, bleibt aber über der Hälfte).** Die konstruierte Säule zeigt, dass ein Mittelwert-Lerner an gleich guten Wegen scheitern kann; in den 80 festen Labyrinthen kommt das nicht vor, in anderen Seeds schon (Beispiel: Seed 500495, mix-Experte, *N* = 4, Mittler-Regret 70,00).
Die Messung zeigt nicht, woran das beim Baum liegt (Hypothese, nicht nachgemessen: der Baum fasst Felder zusammen).

## Modell

* **Labyrinth, Rückgabe, Regret:** wie in „Verhaltensklonen“ (Raster 4 bis 12, jedes Feld mit 10 bis 35 % (Standard 22 %) ein Regal; Rutschen 0 bis 20 %, Standard hier 0 %; Belohnung −1 je Schritt, +9 beim Betreten der Packstation; Horizont *T* = 4 · (Kantenlänge + Kantenlänge)).
  Die Module `labyrinth.py`, `experte.py`, `lerner.py` und `bewertung.py` sind Kopien der gemeinsamen Vehikel-Module.
* **Menge der optimalen Richtungen** (`vge_experte.py`): *A*\*(*s*) = { *a* : *Q*\*(*s*, *a*) ≥ max *Q*\*(*s*, ·) − 10⁻⁶ } aus der Value Iteration (γ = 0,99). Mehr als ein Element heißt **Gleichstand**.
* **Vier Experten**, alle wählen nur aus *A*\*(*s*) und haben dieselbe Rückgabe wie der det-Experte (`test_die_experten_haben_dieselbe_rueckgabe_wie_der_det_experte`): **det** die kleinste Richtung (Norden, Osten, Süden, Westen; wie in den Stücken 1 bis 4), **mix** zufällig gleichverteilt in jedem Schritt,
  **modus** je Lauf eine feste Rangfolge (Norden, Osten, Süden, Westen oder die umgekehrte, je mit 1/2), **wechsel** (nur in den Messungen, nicht im Regler): die Rangfolge kippt je Schritt mit Wahrscheinlichkeit 0,1.
  **Jeder Lauf zieht zuerst einen Modus** (`rng.below(2)`): Alle Experten starten mit demselben Seed und derselben ersten Ziehung. Danach verbrauchen det und modus nur die Ziehungen für die Übergänge, mix und wechsel zusätzlich eine je Schritt (Seed 100000, ohne Rutschen, 18 Schritte: 19, 19, 37 und 37 Ziehungen für det, modus, mix und wechsel; `test_die_experten_verbrauchen_je_lauf_verschieden_viele_zufallszahlen`). Der Strom des det-Experten unterscheidet sich deshalb mit Rutschen von dem der Stücke 1 bis 4 (Tabelle, 10 % Rutschen, *N* = 1: 11,39 hier gegen 11,16 in Stück 4); auch zwischen den vier Experten sind die Stichproben mit Rutschen nicht dieselben, Unterschiede dort enthalten Stichprobenrauschen.
* **Sieben Lerner** (`vge_lerner.py`): Tabelle (häufigste Richtung je Feld, bei Gleichstand die kleinste), 1-NN, Baum Tiefe 3 und 5 (Gini, Mehrheit), **Mischer** (Politik = Häufigkeit der Etiketten je Feld), **Mittler** (wählt die Richtung mit dem größten Nettoanteil: Etiketten der Richtung minus Etiketten der Gegenrichtung;
  das ist der auf die nächste Richtung gerundete Mittelwert der Richtungspfeile; Nullvektor: Norden; **eine eigene Konstruktion dieser Demo, kein Verfahren aus der Literatur**) und **Baum Tiefe 5 mit Mischen** (die Blätter geben die Häufigkeit der Etiketten aus).
* **Maße** (`vge_algorithm.py`, exakt aus den Zustandsverteilungen): **Regret** gegen den det-Experten; **Abweichung** = erwartete Schritte vor dem Ziel mit einer anderen Richtung als der des det-Experten; **echter Fehler** = erwartete Schritte mit einer Richtung außerhalb von *A*\*(*s*);
  beide unter der **eigenen** Verteilung des Lerners (der echte Fehler ist nie größer als die Abweichung).
* **Die Säule** (`vge_saeule.py`): 5 × 5, drei Regale, Start (4,2), Ziel (0,2), ohne Rutschen, *T* = 40. Links herum und rechts herum sind je 8 Schritte; am Start sind Osten und Westen optimal. Aus *N* Läufen gehen *k* links herum. Bei *k* = *N*/2 heben sich die Etiketten genau auf, der Mittler wählt Norden (Regal) und bleibt stehen: Rückgabe −40 statt 2, Regret 42.
* **DAgger mit zufälliger Beschriftung** (`vge_algorithm.dagger`): wie in der Demo „DAgger“ (ein Lauf des Lerners je Runde), aber der Experte kann zufällig unter *A*\*(*s*) beschriften (`mix`) statt immer mit der kleinsten Richtung (`det`).
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App.

## Methodik

* **Rückgabe, Regret und Besuche, exakt:** aus fortgeschriebenen Zustandsverteilungen. Zufällig sind nur Labyrinth und Läufe des Experten (Zufallsquelle SplitMix64, `vge_rng.py`; Seed + 1 000 000 für die Läufe des Experten, + 2 000 000 für die des Lerners, + 3 000 000 für die zufällige Beschriftung).
* **Ausfall:** ein Regret über 5 (Messkonvention dieser Linie, keine Größe aus der Literatur). **„Regret 0“** in den Zählungen heißt höchstens 10⁻⁶.
* **Einstufung einer Lernkurve** (`ev.art_der_kurve`), vor den Messungen festgelegt: „null“ (Regret in jedem *N* unter 0,001), „fällt“ (Regret bei *N* = 55 unter der Hälfte des Regrets bei *N* = 1), „steigt“ (über dem 1,5-fachen), sonst „flach“. Eine Einstufung, kein Test.
* **Zwei Mengen:** Haupt = 40 Labyrinthe mit den Zufalls-Seeds 100000 bis 100039, Hold-out = 40 mit 200000 bis 200039 (je 10 × 10, 22 % Regale). **Eine Aussage über eine Lernkurve steht hier nur, wo beide Mengen dieselbe Einstufung haben.** Nicht behauptet wird deshalb etwas über den Baum Tiefe 3 mit dem modus-Experten
  (Haupt flach, Hold-out steigt) und über den Baum mit Mischen mit dem mix-Experten (Haupt flach, Hold-out steigt).
* *N* = 1, 3, 8, 21, 55 in den Lernkurven, 1 bis 55 im Regler. Die Läufe werden einmal gezogen, ein kleineres *N* nimmt die ersten.
* **Literatur:** Ross, Gordon und Bagnell (2011) ist die Quelle von DAgger und Theorem 2.2 (Regret ≤ *u* · *T* · ε für einen deterministischen Experten); diese Demo überträgt den Satz **nicht** auf Experten mit mehreren gleich guten Richtungen und testet ihn nicht.
  Zu mehreren gleich guten Aktionen in der Imitation gibt es Arbeiten wie Florence et al. (2021, „Implicit Behavioral Cloning“, arXiv 2109.00137) und Shafiullah et al. (2022, „Behavior Transformers“, arXiv 2206.11251). **Beide wurden nicht im Volltext gelesen**; die Demo behauptet nichts über ihren Inhalt und testet nichts daraus. Es gibt daher **keinen Literatur-Test** in dieser Demo.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: Haupt- und Hold-out-Menge (je 40 Labyrinthe, 10 × 10, 22 % Regale), Mittel des Regrets über die Labyrinthe. Alle Zahlen stehen in `tests/test_claims.py` (und die der Säule in `tests/test_algorithm.py`).

| Frage | Befund | Test |
|---|---|---|
| Wie viele Gleichstände gibt es? | Ohne Rutschen im Mittel 33,8 Felder je Labyrinth mit mindestens zwei optimalen Richtungen (von 76,7 ohne das Ziel), davon 6,0 auf dem Weg des det-Experten, in 40 von 40 Labyrinthen mindestens einer; mindestens zwei optimale Wege in 40 von 40 (Median 324, kleinste Zahl 18, größte 5704). Hold-out: 34,4 und 6,5, Median 623 (12 bis 6679). Mit 5, 10 und 20 % Rutschen nur 0,875, 0,85 und 0,8 Felder (Hold-out 0,7, 0,65, 0,6), auf dem Weg 0,675, 0,65, 0,6 (Hold-out 0,6, 0,55, 0,5) in 20, 19 und 18 von 40 Labyrinthen (Hold-out 17, 17, 15). | `test_gleichstaende_in_den_40_labyrinthen_haupt_und_hold_out`, `test_optimale_wege_ohne_rutschen` |
| Gegenüberliegende optimale Richtungen (Norden und Süden oder Osten und Westen)? | Ohne Rutschen im Mittel 1,125 Felder je Labyrinth (Hold-out 0,9), **auf den Feldern, die der mix-Experte besucht, 0**; mit Rutschen 0. Deshalb können sich die Etiketten in diesen 80 Labyrinthen dort nicht genau aufheben (Nullvektoren in allen Messungen 0); in anderen Seeds kommt es vor (Seed 500495, 10 × 10, 22 %, mix-Experte, *N* = 4, Mittler: Regret 70,00, ein Feld mit ausgeglichenen Etiketten). | `test_gleichstaende_in_den_40_labyrinthen_haupt_und_hold_out`, `test_ohne_rutschen_haben_tabelle_1nn_mischer_und_mittler_bei_jedem_experten_und_jedem_n_regret_0`, `test_der_mittler_scheitert_in_anderen_labyrinthen_am_nullvektor_aber_nicht_in_den_80_festen` |
| Ohne Rutschen: Tabelle, 1-NN, Mischer, Mittler? | **Regret 0,00 bei *N* = 1, 3, 8, 21 und 55, bei jedem der vier Experten, in beiden Mengen, 0 Ausfälle.** Keine Nullvektoren, kein echter Fehler. Begründung (📐): jede optimale Richtung verkürzt den Weg um einen Schritt, und das Folgefeld jedes Etiketts wurde vom selben Lauf beschriftet. | `test_ohne_rutschen_haben_tabelle_1nn_mischer_und_mittler_bei_jedem_experten_und_jedem_n_regret_0`, `test_ohne_rutschen_haben_tabelle_1nn_mischer_und_mittler_bei_jedem_experten_regret_0` |
| Regret 0 trotz Abweichung? | Tabelle, mix-Experte, *N* = 8: Regret 0 in 40 von 40, davon mit Abweichung von der det-Richtung in 34 (Hold-out 36), mit echtem Fehler in 0; *N* = 55: 39 (38). modus: 13 (19) bei *N* = 8, 21 (15) bei *N* = 55; wechsel: 22 (16) und 22 (25). Tabelle hat in keinem Labyrinth einen echten Fehler. Die Abweichung ist hier **kein** Maß für Fehler. | `test_regret_0_mit_abweichung_und_mit_echtem_fehler`, `test_tabelle_hat_in_keinem_labyrinth_einen_echten_fehler_und_baeume_nie_bei_regret_0` |
| Das falsche Maß (Besuche des det-Experten statt der eigenen)? | Tabelle, mix-Experte: echter Fehler in 0 von 40 Labyrinthen, das falsche Maß zählt Fehler in 24 (*N* = 8, beide Mengen), bei *N* = 55 in 4 (Haupt) und 6 (Hold-out). | `test_das_falsche_mass_zaehlt_auf_dem_pfad_des_det_experten_fehler_wo_keiner_ist` |
| Ohne Rutschen: Baum Tiefe 5 | Regret bei *N* = 1, 3, 8, 21, 55 (Haupt \| Hold-out): **det** 23,25 in jedem *N* \| 14,40 (flach, Ausfälle 13 \| 8); **mix** 34,20 → 27,00 \| 30,55 → 19,80 (flach beide, Ausfälle 19 → 15 \| 17 → 11); **modus** 12,55 → 28,75 \| 12,60 → 26,95 (**steigt in beiden**, Ausfälle 7 → 16 \| 7 → 15); **wechsel** 19,75 → 41,25 \| 17,95 → 35,95 (**steigt in beiden**, 11 → 23 \| 10 → 20). Verläufe zwischen *N* = 1 und 55 nicht monoton (Tabelle der App). | `test_baeume_ohne_rutschen_beide_mengen`, `test_die_einstufung_gilt_nur_dort_wo_beide_mengen_gleich_sind`, `test_baum5_mix_sinkt_bleibt_aber_ueber_der_haelfte_und_modus_ist_nicht_monoton` |
| Ohne Rutschen: Baum Tiefe 3 | det, mix und wechsel flach in beiden Mengen (Regret zwischen 39,55 und 64,60); **modus: Haupt flach (53,80 → 61,00), Hold-out steigt (35,95 → 57,55): keine Aussage.** | `test_baeume_ohne_rutschen_beide_mengen` |
| Ohne Rutschen: Baum Tiefe 5 mit Mischen | Beim det-Experten 2,13 \| 1,53 (flach, gegen 23,25 \| 14,40 des Baums); **modus** 1,93 → 11,40 \| 1,84 → 11,85 und **wechsel** 2,41 → 7,05 \| 1,41 → 11,17 **steigen in beiden Mengen**; mix: Haupt flach (5,64 → 6,99), Hold-out steigt (5,07 → 7,84): keine Aussage. Der Baum mit Mischen ist schon beim det-Experten besser als der Baum, sein Vorteil hängt also nicht an der Vielgestalt. | `test_baeume_ohne_rutschen_beide_mengen` |
| Hängt der Anstieg am Anteil der Felder mit zwei Etiketten? | Bei *N* = 55 haben im Mittel 42,2 % (Hold-out 42,6 %) der beschrifteten Felder mindestens zwei Etiketten beim mix-Experten, 5,1 % (4,3 %) beim modus-Experten, 37,1 % (38,2 %) beim wechsel-Experten, 0 % beim det-Experten (beschriftete Felder 45,1, 31,6, 45,4, 18,2; Hold-out 48,2, 32,5, 48,8, 18,1). Die Kurve des Baums Tiefe 5 steigt bei modus (wenig Widerspruch) und wechsel (viel), bei mix (am meisten) nicht: **kein einfacher monotoner Zusammenhang zwischen diesem Anteil und der Kurvenart bei diesen vier Experten** (kein Nachweis, dass es keinen gibt); die Ursache bleibt eine Hypothese. | `test_anteil_der_felder_mit_mindestens_zwei_etiketten_und_beschriftete_felder_bei_n_55`, `test_viele_felder_mit_widerspruch_gehen_nicht_mit_steigender_kurve_zusammen` |
| Mit Rutschen 10 %: Tabelle (alle vier Experten) | Regret bei *N* = 1 → 55 (Haupt \| Hold-out): det 11,39 → 0,33 \| 14,48 → 0,31; mix 9,94 → 0,32 \| 14,13 → 0,36; modus 11,55 → 0,31 \| 14,20 → 0,31; wechsel 9,94 → 0,32 \| 14,03 → 0,36: **fällt bei jedem Experten in beiden Mengen**. 1-NN, Mischer und Mittler ebenso. Baum Tiefe 3 und 5: flach bei jedem Experten in beiden Mengen. | `test_mit_10_prozent_rutschen_faellt_die_tabelle_bei_jedem_experten_in_beiden_mengen`, `test_mit_10_prozent_rutschen_fallen_1nn_mischer_mittler_und_die_baeume_bleiben_flach` |
| Mit Rutschen 10 %: Felder mit zwei Etiketten | Höchstens 1,6 % (Haupt) bzw. 0,8 % (Hold-out) der beschrifteten Felder bei jedem Experten und *N*, beim det-Experten 0 %. Baum mit Mischen: det und modus fallen in beiden Mengen, mix und wechsel werden in den beiden Mengen verschieden eingestuft. | `test_mit_10_prozent_rutschen_haben_nur_wenige_felder_zwei_etiketten`, `test_mit_10_prozent_rutschen_wird_baum_mit_mischen_beim_det_und_modus_experten_fallend_bei_mix_und_wechsel_uneinheitlich` |
| Säule: erwarteter Regret des Mittlers | Gerades *N* = 2, 4, 6, 8, 10: 21, 15,75, 13,125, 11,484375, 10,3359375 (= 42 · C(*N*, *N*/2) / 2^*N*); ungerades *N*: 0. Tabelle und Mischer 0 für jedes *N* und *k*; Mittler 42 genau bei *k* = *N*/2. Von Hand in der App (🧮). | `test_der_mittler_bleibt_bei_ausgeglichenen_etiketten_stehen_regret_42`, `test_erwarteter_regret_des_mittlers_mit_bruechen_von_hand`, `test_saeule_zahlen` |
| DAgger mit zufälliger Beschriftung, Tabelle, ohne Rutschen | Regret in den Runden 0, 1, 2, 5, 10 (Ausfälle): det-Beschriftung 0,00 in jeder Runde; **mix-Beschriftung 0,00 \| 27,69 (31) \| 19,05 (27) \| 5,65 (10) \| 3,40 (7)** (Hold-out 0,00 \| 29,28 (34) \| 22,10 (29) \| 6,30 (9) \| 1,41 (4)); Verhaltensklonen mit 1 + *k* Läufen des mix- oder det-Experten 0,00. Anteil der Besuche des Lerners auf Feldern ohne Beschriftung 0,0 \| 50,8 \| 40,2 \| 13,5 \| 9,0 % (Hold-out 0,0 \| 55,6 \| 45,1 \| 14,1 \| 4,1 %); in allen Labyrinthen mit Regret über 0,001 (0 \| 33 \| 29 \| 17 \| 10; Hold-out 0 \| 35 \| 33 \| 15 \| 4) gibt es solche Besuche. Die Deutung (Wechsel auf eine andere gleich gute Richtung, deren Folgefeld nie beschriftet wurde) ist eine Hypothese. | `test_dagger_tabellen`, `test_dagger_mix_beschriftung_luecken_ohne_rutschen` |
| DAgger, Baum Tiefe 5, ohne Rutschen | det-Beschriftung 23,25 \| 8,85 \| 10,65 \| 5,40 \| 0,00 (wie in der Demo „DAgger“); mix-Beschriftung 34,20 \| 35,85 \| 37,65 \| 28,80 \| 19,80, Verhaltensklonen mit mix-Läufen 34,20 \| 32,30 \| 28,80 \| 30,60 \| 30,60 (Hold-out: det 14,40 \| 5,40 \| 5,40 \| 1,80 \| 1,80, mix 30,55 \| 34,20 \| 32,40 \| 23,40 \| 12,55, Verhaltensklonen 30,55 \| 27,00 \| 28,80 \| 18,00 \| 21,55). | `test_dagger_tabellen`, `test_dagger_runde_0_mit_det_beschriftung_ist_die_zahl_aus_stueck_3_fuer_den_baum` |
| DAgger mit 10 % Rutschen | Kein einheitlicher Unterschied zwischen det- und mix-Beschriftung: Tabelle Runde 10 (Haupt) 2,57 (4 Ausfälle) gegen 2,56 (5), Hold-out 3,11 (5) gegen 3,47 (9). | `test_dagger_tabellen` |
| Standardfall der App (Tabelle, mix-Experte, Seed 55, 8 Läufe, ohne Rutschen) | 83 Felder, 37 beschriftet, davon 8 mit mehreren Etiketten; Regret 0,00, Abweichung 4,00 erwartete Schritte, echter Fehler 0,00. 39 Felder mit Gleichstand, 7 auf dem Weg des det-Experten. | `test_standardfall_und_presets_der_app` |
| Presets „Der Baum stolpert“ (Baum Tiefe 5, modus, *N* = 55) und „Baum mit Mischen“ | Regret 72,00 (Abweichung 75,00, echter Fehler 75,00; die Kurve dieses Labyrinths ist nicht monoton: 0,00 → 72,00 → 0,00 → 72,00 → 72,00); mit Mischen Regret 8,70 (Abweichung 11,81, echter Fehler 9,24). Ein einzelnes Labyrinth schwankt stark; belegt sind die Mittel über 40 Labyrinthe oben. Preset „Mit Rutschen: wenige Gleichstände“: Regret 2,09, 1 Gleichstand im Labyrinth. | `test_standardfall_und_presets_der_app` |

## Ehrliche Grenzen

* **Ein Labyrinthtyp, zwei Mengen zu je 40 Labyrinthen.** Die Zahlen gelten für 10 × 10 mit 22 % Regalen; ohne Rutschen für die Aussagen über Tabelle, 1-NN, Mischer und Mittler, die Bäume und die Säule; mit 10 % Rutschen für die Einstufungen. Signifikanztests gibt es nicht.
* **Die Aussage „Regret 0 bei Tabelle, 1-NN, Mischer, Mittler“ gilt ohne Rutschen.** Mit Rutschen gibt es kaum Gleichstände (Tabelle oben), und der Unterschied zwischen den Experten ist dort nicht das Thema. Auch die Säule gilt nur ohne Rutschen.
* **Der Mittler ist eine eigene Konstruktion.** Dass er an der Säule scheitert, zeigt, dass diese Regel bei genau aufgehobenen Etiketten scheitern kann, nicht, dass ein bestimmtes Verfahren aus der Literatur es tut. In den 80 festen Zufallslabyrinthen kommt der Fall nicht vor; in anderen Seeds kommt er vor (Gegenbeispiel Seed 500495, Test `test_der_mittler_scheitert_in_anderen_labyrinthen_am_nullvektor_aber_nicht_in_den_80_festen`).
* **Der Mittler ist nicht allgemein die Tabelle ohne Nullvektor** (Gegenbeispiel in `tests/test_eigenschaften_vge.py`: Norden 2, Osten 2, Süden 0, Westen 3: Mehrheit Westen, Mittler Norden). Getestet wird die wahre Aussage: Der Mittler wählt ein vorkommendes Etikett, außer beim Nullvektor, und hat in den Labyrinthen denselben Regret wie die Tabelle (0).
* **Die Säule hat keinen Baum.** Ein Baum der Tiefe 2 scheitert dort schon bei einem einzigen Modus (*k* = *N*), also zeigt sie dafür keine Vielgestalt-Aussage.
* **Der Anstieg beim Baum ist ein Befund, keine Erklärung.** Warum der Baum Tiefe 5 mit modus und wechsel steigt, mit mix nicht, zeigt keine Messung; „der Baum fasst Felder zusammen“ ist eine Vermutung.
* **Die Abweichung ist an den det-Experten gebunden.** „Abweichung“ heißt hier: andere Richtung als die kleinste optimale; mit einer anderen Auswahlregel des Referenz-Experten würde sich die Zahl ändern, der echte Fehler nicht.
* **Das Maß ist die eigene Verteilung des Lerners.** Gewichtet man mit den Besuchen des det-Experten, zählt man Fehler, die der Lerner nie begeht (Tabelle oben: 24 statt 0 Labyrinthe).
* **Der δ-Experte** (ein Experte, der einzelne Felder zufällig falsch beschriftet) ist nicht Teil der Demo.
* **DAgger-Beschriftung:** Die Aussagen der Demo „DAgger“ zur Heilung gelten für die Beschriftung mit der kleinsten optimalen Richtung (die Demo „DAgger“ wird dadurch nicht geändert); mit zufälliger Beschriftung ist DAgger für die Tabelle ohne Rutschen schlechter als Verhaltensklonen (oben).
* **Keine Aussage der Literatur zu gleich guten Aktionen wird getestet** (siehe Methodik).
* **Zufallsquelle SplitMix64** (eigene Implementierung): ausgelegt darauf, dass ein Zufalls-Seed auf Windows und Linux dieselben Labyrinthe und Läufe liefert; die Linux-CI ist für dieses Stück noch nicht gelaufen.

## Verifikation

Die Suite hat 219 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12, ist aber noch nicht gelaufen.

* **Kern gegen Handrechnung** (`tests/test_algorithm.py`): die Säule mit Brüchen (Rückgabe 2, Regret 42, *P*(*k*) = C(*N*, *k*)/2^*N*, erwartete Regrets), ein offenes 3 × 3-Raster von Hand (Gleichstände, 6 optimale Wege), *A*\*(*s*) gegen eine Breitensuche, die Zahl optimaler Wege gegen die Aufzählung aller Aktionsfolgen, der Mittler gegen die Geometrie.
* **Orakel** (`tests/test_oracle_vge.py`): Regret, Abweichung und echter Fehler (exakt) gegen 6000 Monte-Carlo-Läufe mit sechs Lernern ohne und mit 20 % Rutschen; die Läufe der Experten nutzen nur *A*\*(*s*); jede Politik ist eine Verteilung; der Baum mit Mischen wählt im Blatt die Richtung des Baums.
* **Eigenschaften** (`tests/test_eigenschaften_vge.py`): jedes Etikett liegt in *A*\*(*s*); alle Experten haben die Rückgabe des det-Experten; ohne Rutschen Regret 0 für Tabelle, 1-NN, Mischer, Mittler; Regret in den Tests nie unter −10⁻⁹ (getestet, nicht bewiesen: der Experte rechnet mit γ = 0,99, die Messung ohne Abzinsung, der Regret kann knapp unter 0 liegen), echter Fehler höchstens Abweichung (folgt aus *a*\*(*s*) ∈ *A*\*(*s*)); Mischer-Zeilen summieren zu 1.
* **Randfälle** (`tests/test_edge_cases.py`: Ecken des Reglerraums mit vier Lerner-Experten-Paaren, viele Seeds im kleinsten Raster, Permalink außerhalb der Grenzen), **Verdikte** (`tests/test_verdicts.py`: jeder Zweig, Gleichstände und Nenner 0), **Zahlen** (`tests/test_claims.py`), **Presets** (`tests/test_presets.py`).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an Minimum und Maximum, jeder Experte und Lerner, alle Minima und Maxima zugleich, die Säule), Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben) und Footer.
* **Keine Mutationstests** und keine Literatur-Tests (siehe Methodik).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `bewertung.py` | Rückgabe, Regret, Besuche, Fehlerraten (exakt aus Zustandsverteilungen) |
| `experte.py` | Value Iteration, Experte |
| `labyrinth.py` | Labyrinth, Übergangsmodell, Läufe |
| `lerner.py` | Tabelle, 1-NN, flacher Gini-Baum |
| `vge_algorithm.py` | Maße, Lernkurve, DAgger mit zufälliger Beschriftung |
| `vge_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `vge_evaluation.py` | Analyse eines Labyrinths, Messreihen, Verdikte |
| `vge_experte.py` | Menge der optimalen Richtungen, die vier Experten, Gleichstände |
| `vge_layout.py` | Fester Kopf (Stylesheet) |
| `vge_lerner.py` | Mischer, Mittler, Baum mit Mischen |
| `vge_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `vge_rng.py` | Zufallsquelle SplitMix64 |
| `vge_saeule.py` | Die Säule (Handrechnung) |
| `vge_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Handrechnung, Orakel, Eigenschaften, Randfälle, Verdikte, Zahlen, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Der δ-Experte** (zufällig falsche Beschriftungen): ein eigener Befund, würde das Stück verbreitern.
* **Eine Säule mit Baum:** siehe Grenzen.
* **Experten mit kontinuierlichen Aktionen oder Mischung aus mehreren Gaußglocken:** die Aktionen sind diskret, ein Mittelwert ist nur dann ein Problem, wenn er auf eine Richtung gerundet wird.
* **Neuronale Netze, Transformer oder implizite Modelle als Lerner:** die Lerner sind bewusst klein, damit jede Zahl nachrechenbar bleibt.
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
