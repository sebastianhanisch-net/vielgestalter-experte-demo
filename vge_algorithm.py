"""Kern: Lernen aus den Läufen eines vielgestaltigen Experten, Abweichung gegen echten Fehler, Lernkurven über feste Labyrinthe und DAgger mit zufälliger Beschriftung.

* **Regret** (`bewertung.py`): J_T(det-Experte) - J_T(Lerner), exakt aus Zustandsverteilungen. Alle Experten dieser Demo haben dieselbe Rückgabe wie der det-Experte (tests/test_eigenschaften_vge.py).
* **Abweichung** a(π): erwartete Zahl der Schritte vor dem Ziel, in denen der Lerner unter **seiner eigenen** Verteilung eine andere Aktion wählt als a*(s) des det-Experten.
* **Echter Fehler** f(π): erwartete Zahl der Schritte vor dem Ziel, in denen er unter seiner eigenen Verteilung eine Aktion außerhalb von A*(s) wählt. Es gilt f <= a.
* **Lernkurve:** Der Lerner lernt aus den ersten N Läufen des Experten (derselbe Zufallsstrom für alle N); Mittel über feste Labyrinthe.
* **DAgger** (Ross, Gordon und Bagnell 2011) hier nur für eine Frage: Was ändert sich, wenn der Experte beim Beschriften zufällig unter A*(s) wählt?"""

from dataclasses import dataclass

import numpy as np

import bewertung as B
import vge_constants as C
import vge_experte as X
from vge_lerner import lerne_vge, nullvektoren
from vge_rng import SplitMix64


@dataclass(frozen=True)
class Punkt:
    """Ein Lerner nach N Läufen des Experten, in einem Labyrinth."""
    n: int                    # Läufe des Experten
    paare: int                # beschriftete Paare (Zustand, Aktion)
    felder: int               # verschiedene beschriftete Felder
    widerspruch: int          # davon Felder mit mindestens zwei verschiedenen Etiketten
    nullvektoren: int         # Felder, auf denen sich die Etiketten genau aufheben (Nord gegen Süd, Ost gegen West)
    regret: float
    abweichung: float         # erwartete Schritte mit Aktion != a*(s), eigene Verteilung des Lerners
    fehler: float             # erwartete Schritte mit Aktion nicht in A*(s), eigene Verteilung des Lerners
    anteil: float             # Anteil der erwarteten Besuche vor dem Ziel auf Feldern ohne Beschriftung

    @property
    def ausfall(self) -> bool:
        return self.regret > B.AUSFALL_SCHWELLE

    @property
    def regret_null(self) -> bool:
        return self.regret <= C.REGRET_NULL

    @property
    def mit_abweichung(self) -> bool:
        return self.abweichung > 1e-9

    @property
    def mit_fehler(self) -> bool:
        return self.fehler > 1e-9


def auswertung(inst: X.Instanz, politik: np.ndarray) -> tuple:
    """(Regret, erwartete Besuche je Zustand vor dem Ziel) einer Politik; dieselbe Rechnung wie `bewertung.rueckgabe` und `bewertung.vor_dem_ziel`, mit einer Fortschreibung der Zustandsverteilung
    statt zweier (tests/test_algorithm.py vergleicht beides)."""
    lab = inst.lab
    verteilungen = B.verteilungen(lab, politik, inst.T)
    r_pi = (politik * lab.R).sum(axis=1)
    rueckgabe = float(sum(d @ r_pi for d in verteilungen))
    besuche = np.sum(verteilungen, axis=0)
    besuche[lab.ziel] = 0.0
    return inst.rueckgabe_experte - rueckgabe, besuche


def _abweichung_und_fehler(inst: X.Instanz, politik: np.ndarray, besuche: np.ndarray) -> tuple:
    S = inst.lab.n_zustaende
    abw = 1.0 - politik[np.arange(S), inst.aktion]
    abw[inst.lab.ziel] = 0.0
    fehler = 1.0 - (politik * inst.optimal).sum(axis=1)
    fehler[inst.lab.ziel] = 0.0
    return float(besuche @ abw), float(besuche @ fehler)


def masse(inst: X.Instanz, politik: np.ndarray) -> tuple:
    """(Regret, Abweichung, echter Fehler) einer Politik; Abweichung und Fehler unter der eigenen Verteilung der Politik, im Ziel zählt nichts."""
    regret, besuche = auswertung(inst, politik)
    return (regret,) + _abweichung_und_fehler(inst, politik, besuche)


def fehler_auf_det_pfad(inst: X.Instanz, politik: np.ndarray) -> float:
    """Das FALSCHE Maß, nur zum Vorführen: erwartete Schritte mit nicht optimaler Aktion, gewichtet mit den Besuchen des **det-Experten** statt mit den eigenen des Lerners.
    Es zählt auch Felder des det-Pfads, die der Lerner nie betritt (etwa weil er einen anderen optimalen Weg läuft) und auf denen sein Raten folgenlos bleibt."""
    besuche = B.vor_dem_ziel(inst.lab, inst.experte, inst.T)
    fehler = 1.0 - (politik * inst.optimal).sum(axis=1)
    fehler[inst.lab.ziel] = 0.0
    return float(besuche @ fehler)


def punkt(inst: X.Instanz, daten: list, laeufe: int, lerner: str) -> tuple:
    """(Politik, Punkt) des Lerners `lerner` nach den Paaren `daten` (aus `laeufe` Läufen)."""
    politik = lerne_vge(inst.lab, daten, lerner)
    z = np.zeros((inst.lab.n_zustaende, 4))
    for s, a in daten:
        z[s, a] += 1
    beschriftet = z.sum(axis=1) > 0
    regret, besuche = auswertung(inst, politik)
    abw, fehler = _abweichung_und_fehler(inst, politik, besuche)
    anteil = float(besuche[~beschriftet].sum() / besuche.sum())
    return politik, Punkt(laeufe, len(daten), int(beschriftet.sum()), int(((z > 0).sum(axis=1) >= 2).sum()), nullvektoren(inst.lab, daten), regret, abw, fehler, anteil)


def lernkurve_instanz(inst: X.Instanz, seed: int, experte: str, lerner: str, ns=C.NS) -> list:
    """Punkte für N in `ns`; die Läufe des Experten werden einmal gezogen und je N als Anfangsstück genommen."""
    laeufe = X.experten_laeufe(inst, experte, seed, max(ns))
    return [punkt(inst, [paar for l in laeufe[:n] for paar in l], n, lerner)[1] for n in ns]


def lernkurve_punkte(paare: list, experte: str, lerner: str, ns=C.NS) -> list:
    """Je Labyrinth die Punkte der Lernkurve: Liste (ein Eintrag je (Seed, Instanz)) von Listen von `Punkt`."""
    return [lernkurve_instanz(inst, seed, experte, lerner, ns) for seed, inst in paare]


def lernkurve(punkte: list, ns=C.NS) -> list:
    """Zeilen je N über alle Labyrinthe: mittlerer Regret, Ausfälle (Regret über der Schwelle), mittlere Felder, Zahl der Labyrinthe mit Regret 0 und darunter die mit Abweichung und mit echtem Fehler."""
    zeilen = []
    for i, n in enumerate(ns):
        p = [labyrinth[i] for labyrinth in punkte]
        null = [x for x in p if x.regret_null]
        zeilen.append({"n": n, "labyrinthe": len(p), "regret": float(np.mean([x.regret for x in p])), "ausfall": sum(x.ausfall for x in p),
                       "felder": float(np.mean([x.felder for x in p])), "widerspruch": float(np.mean([x.widerspruch / x.felder for x in p])),
                       "nullvektoren": float(np.mean([x.nullvektoren for x in p])),
                       "abweichung": float(np.mean([x.abweichung for x in p])), "fehler": float(np.mean([x.fehler for x in p])),
                       "regret_null": len(null), "null_mit_abweichung": sum(x.mit_abweichung for x in null), "null_mit_fehler": sum(x.mit_fehler for x in null),
                       "mit_abweichung": sum(x.mit_abweichung for x in p), "mit_fehler": sum(x.mit_fehler for x in p)})
    return zeilen


# --- DAgger mit zufälliger Beschriftung --------------------------------------------------------------------------------------------------------

def _lerner_lauf(inst: X.Instanz, politik: np.ndarray, rng: SplitMix64) -> list:
    """Zustände, die der Lerner allein auf einem Lauf besucht (ohne das Ziel), in der Reihenfolge der Besuche, höchstens T."""
    lab, s, zustaende = inst.lab, inst.lab.start, []
    for _ in range(inst.T):
        if s == lab.ziel:
            break
        zustaende.append(s)
        a = rng.choice(politik[s])
        s = rng.choice(lab.P[s, a])
    return zustaende


def dagger(inst: X.Instanz, seed: int, lerner: str, beschriftung: str, runden: int) -> list:
    """DAgger mit einem Lauf des Lerners je Runde (Runde 0: ein Lauf des Experten). `beschriftung`: "det" (der Experte nennt zu jedem besuchten Feld a*(s)) oder "mix"
    (er wählt zufällig unter A*(s); auch der erste Lauf stammt vom mix-Experten). Rückgabe: Liste je Runde 0 bis `runden` von (Regret, Anteil der Besuche auf Feldern ohne Beschriftung)."""
    typ = "det" if beschriftung == "det" else "mix"
    daten = list(X.experten_laeufe(inst, typ, seed, 1)[0])
    rng = SplitMix64(seed + C.LAUF_SEED_VERSATZ)
    rng_wahl = SplitMix64(seed + C.BESCHRIFTUNG_SEED_VERSATZ)
    ausgabe = []
    for k in range(runden + 1):
        politik = lerne_vge(inst.lab, daten, lerner)
        beschriftet = np.zeros(inst.lab.n_zustaende, dtype=bool)
        for s, _a in daten:
            beschriftet[s] = True
        regret, besuche = auswertung(inst, politik)
        ausgabe.append((regret, float(besuche[~beschriftet].sum() / besuche.sum())))
        if k < runden:
            for s in _lerner_lauf(inst, politik, rng):
                m = inst.mengen[s]
                daten.append((s, int(inst.aktion[s]) if beschriftung == "det" else int(m[rng_wahl.below(len(m))])))
    return ausgabe


def verhaltensklonen_aus_laeufen(inst: X.Instanz, seed: int, lerner: str, typ: str, ns: tuple) -> list:
    """Regret des Lerners nach 1 + k Läufen des Experten `typ` für jedes k in `ns`: der Vergleich für DAgger, das mit denselben Läufen des Experten beginnt."""
    laeufe = X.experten_laeufe(inst, typ, seed, 1 + max(ns))
    return [masse(inst, lerne_vge(inst.lab, [paar for l in laeufe[:1 + k] for paar in l], lerner))[0] for k in ns]


def dagger_tabelle(paare: list, lerner: str, ks=C.RUNDEN_DAGGER) -> list:
    """Zeilen je Verfahren über alle Labyrinthe: Regret im Mittel und Ausfälle nach den Runden `ks`. Verfahren: DAgger mit det- und mix-Beschriftung, Verhaltensklonen mit 1 + k Läufen des det- und des mix-Experten.
    Für DAgger zusätzlich: mittlerer Anteil der Besuche des Lerners auf Feldern ohne Beschriftung, Zahl der Labyrinthe mit Regret über 0,001 und davon die mit solchen Besuchen."""
    je = {"dagger_det": [], "dagger_mix": [], "klonen_det": [], "klonen_mix": []}
    luecke = {"dagger_det": [], "dagger_mix": []}
    for seed, inst in paare:
        for beschriftung in ("det", "mix"):
            runden = dagger(inst, seed, lerner, beschriftung, max(ks))
            je[f"dagger_{beschriftung}"].append([runden[k][0] for k in ks])
            luecke[f"dagger_{beschriftung}"].append([runden[k][1] for k in ks])
            je[f"klonen_{beschriftung}"].append(verhaltensklonen_aus_laeufen(inst, seed, lerner, beschriftung, ks))
    zeilen = []
    for name, werte in je.items():
        a = np.array(werte)
        zeile = {"verfahren": name, "ks": tuple(ks), "regret": [float(a[:, i].mean()) for i in range(len(ks))], "ausfall": [int((a[:, i] > B.AUSFALL_SCHWELLE).sum()) for i in range(len(ks))],
                 "labyrinthe": len(paare)}
        if name in luecke:
            u = np.array(luecke[name])
            zeile["anteil"] = [float(u[:, i].mean()) for i in range(len(ks))]
            zeile["positiv"] = [int((a[:, i] > 1e-3).sum()) for i in range(len(ks))]
            zeile["positiv_mit_luecke"] = [int(((a[:, i] > 1e-3) & (u[:, i] > 1e-9)).sum()) for i in range(len(ks))]
        zeilen.append(zeile)
    return zeilen
