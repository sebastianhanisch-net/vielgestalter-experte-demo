"""Lerner dieser Demo: die drei aus `lerner.py` (Tabelle, 1-NN, flacher Baum) und drei, die mit widersprüchlichen Etiketten anders umgehen.

* **Tabelle, 1-NN, Baum BaumK:** wie in `lerner.py`; bei Gleichstand der Etiketten gilt die Aktion mit dem kleinsten Index.
* **Mischer:** je gesehenem Zustand die **Häufigkeit** der Etiketten als Politik (zwei Etiketten je einmal: je 1/2); in einem nie gesehenen Zustand gleichverteilt (1/4).
* **Mittler:** je gesehenem Zustand der **Mittelwert der Richtungspfeile** der Etiketten, gerundet auf die nächste der vier Richtungen. Mit den Anteilen p_a der Etiketten ist das die Richtung a mit dem
  größten Netto-Anteil p_a - p_gegenüber (Norden gegen Süden, Osten gegen Westen). Heben sich die Etiketten genau auf (Nullvektor), gilt die Aktion mit dem kleinsten Index (Norden). Der Mittler ist eine
  eigene Konstruktion dieser Demo, keine Methode aus der Literatur; in einem nie gesehenen Zustand gleichverteilt (1/4).
* **BaumK-Mischer:** ein Baum wie BaumK (gleiche Aufteilungen), dessen Blatt aber die Häufigkeit der Etiketten im Blatt als Politik ausgibt statt der häufigsten Aktion.

Kurznamen: "Tabelle", "1-NN", "Baum3", "Baum5", "Mischer", "Mittler", "Baum5-Mischer" (allgemein "BaumK" und "BaumK-Mischer" für K = 1 bis 8). Eine Politik ist eine Matrix (S, 4)."""

import re

import numpy as np

from lerner import lerne

GEGEN = (2, 3, 0, 1)         # gegenüberliegende Richtung: Norden - Süden, Osten - Westen
_BAUM = re.compile(r"^Baum([1-8])(-Mischer)?$")


def zaehler(lab, daten: list) -> np.ndarray:
    """Häufigkeiten (S, 4) der Etiketten je Zustand."""
    z = np.zeros((lab.n_zustaende, 4))
    for s, a in daten:
        z[s, a] += 1
    return z


def _gini(markierungen: np.ndarray) -> float:
    if len(markierungen) == 0:
        return 0.0
    anteil = np.bincount(markierungen, minlength=4) / len(markierungen)
    return float(1.0 - (anteil ** 2).sum())


def baum_haeufigkeit(X: np.ndarray, y: np.ndarray, tiefe: int):
    """Derselbe gierige Gini-Baum wie `lerner.baum_anpassen` (gleiche Aufteilungen, gleiche Reihenfolge bei Gleichstand), aber das Blatt hält die Häufigkeiten der Etiketten.
    Knoten: ("blatt", Verteilung) oder ("knoten", Merkmal, Schwelle, links, rechts)."""

    def bauen(idx: np.ndarray, rest: int):
        lab = y[idx]
        haeufig = np.bincount(lab, minlength=4).astype(float)
        if rest == 0 or _gini(lab) == 0.0:
            return ("blatt", haeufig / haeufig.sum())
        beste = None
        for f in (0, 1):
            for schwelle in np.unique(X[idx, f])[:-1]:
                links = idx[X[idx, f] <= schwelle]
                rechts = idx[X[idx, f] > schwelle]
                punkte = (len(links) * _gini(y[links]) + len(rechts) * _gini(y[rechts])) / len(idx)
                if beste is None or punkte < beste[0] - 1e-12:
                    beste = (punkte, f, float(schwelle), links, rechts)
        if beste is None:
            return ("blatt", haeufig / haeufig.sum())
        _, f, schwelle, links, rechts = beste
        return ("knoten", f, schwelle, bauen(links, rest - 1), bauen(rechts, rest - 1))

    return bauen(np.arange(len(y)), tiefe)


def baum_verteilung(baum, x) -> np.ndarray:
    knoten = baum
    while knoten[0] == "knoten":
        knoten = knoten[3] if x[knoten[1]] <= knoten[2] else knoten[4]
    return knoten[1]


def mittler_aktion(z: np.ndarray) -> int:
    """Aktion des Mittlers aus den Häufigkeiten z (4,) der Etiketten eines Zustands: größter Netto-Anteil, bei Gleichstand der kleinste Index (also Norden beim Nullvektor)."""
    return int(np.argmax(z - z[list(GEGEN)]))


def ist_nullvektor(z: np.ndarray) -> bool:
    """Heben sich die Etiketten genau auf (Norden gegen Süden und Osten gegen Westen je gleich oft)?"""
    return bool(np.all(z - z[list(GEGEN)] == 0))


def nullvektoren(lab, daten: list) -> int:
    """Zahl der Zustände mit mindestens einem Etikett, in denen sich die Etiketten genau aufheben."""
    z = zaehler(lab, daten)
    return int(sum(ist_nullvektor(z[s]) for s in np.flatnonzero(z.sum(axis=1) > 0)))


def lerne_vge(lab, daten: list, name: str) -> np.ndarray:
    """Politik (S, 4) des Lerners `name` (Kurznamen siehe Modulkopf) aus den Paaren `daten` = [(Zustand, Aktion), ...]. Ohne Daten wählt jede Regel gleichverteilt."""
    S = lab.n_zustaende
    if name in ("Tabelle", "1-NN"):
        return lerne(lab, daten, name, 0)
    m = _BAUM.match(name)
    if m:
        tiefe = int(m.group(1))
        if not m.group(2):
            return lerne(lab, daten, "Baum", tiefe)
        if not daten:
            return np.full((S, 4), 0.25)
        X = lab.xy[[s for s, _a in daten]]
        y = np.array([a for _s, a in daten])
        baum = baum_haeufigkeit(X, y, tiefe)
        return np.array([baum_verteilung(baum, lab.xy[s]) for s in range(S)])
    z = zaehler(lab, daten)
    gesehen = z.sum(axis=1) > 0
    pol = np.full((S, 4), 0.25)
    if name == "Mischer":
        pol[gesehen] = z[gesehen] / z[gesehen].sum(axis=1, keepdims=True)
        return pol
    if name == "Mittler":
        for s in np.flatnonzero(gesehen):
            pol[s] = 0.0
            pol[s, mittler_aktion(z[s])] = 1.0
        return pol
    raise ValueError(f"Unbekannter Lerner: {name}")
