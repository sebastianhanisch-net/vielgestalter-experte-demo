"""Der vielgestaltige Experte: Welt, Menge der optimalen Aktionen A*(s) und die Auswahlregeln.

A*(s) = {a : Q*(s, a) >= max_b Q*(s, b) - GLEICHSTAND}, Q* aus der Value Iteration des Experten (`experte.py`, gamma = 0,99, GLEICHSTAND = 1e-6). Das Ziel hat kein A*.
Alle Experten dieser Demo wählen **nur** Aktionen aus A*(s); sie unterscheiden sich in der Regel, nach der sie unter mehreren wählen:

* **det**: die Aktion mit dem kleinsten Index (Norden, Osten, Süden, Westen); der Experte der Stücke 1 bis 4 (`Instanz.aktion`).
* **mix**: in jedem Schritt gleichverteilt unter A*(s), ohne Gedächtnis.
* **modus**: je Lauf eine feste Rangfolge: Modus A (Norden, Osten, Süden, Westen; wie det) oder Modus B (Westen, Süden, Osten, Norden); der Modus wird je Lauf mit 1/2 gezogen.
* **wechsel**: wie modus, aber der Modus kippt in jedem Schritt mit der Wahrscheinlichkeit `WECHSEL_WAHRSCHEINLICHKEIT`.

Jeder Lauf zieht zuerst einen Modus, auch der det- und der mix-Experte (der ihn nicht benutzt): Alle Experten starten mit demselben Seed und derselben ersten Ziehung. Danach verbrauchen det und modus
nur die Ziehungen der Übergänge (eine je Schritt), mix und wechsel zusätzlich eine je Schritt (Seed 100000, ohne Rutschen, 18 Schritte: 19, 19, 37 und 37 Ziehungen); mit Rutschen sehen sie deshalb verschiedene
Rutsch-Ziehungen. Die Zahlen der Messreihe lassen sich mit den Funktionen dieser Datei bit für bit wiederholen. Mit Rutschen weicht der Strom des det-Experten von dem der Stücke 1 bis 4 ab (gleiche Verteilung,
andere Stichprobe)."""

from dataclasses import dataclass

import numpy as np

import bewertung as B
import experte as E
import vge_constants as C
from labyrinth import Labyrinth, neues_labyrinth
from vge_rng import SplitMix64

PRIORITAET = {"A": (0, 1, 2, 3), "B": (3, 2, 1, 0)}


@dataclass(frozen=True)
class Instanz:
    """Welt mit ihrem Experten. `aktion` ist a*(s) des det-Experten, `optimal[s, a]` sagt, ob a in A*(s) liegt, `mengen[s]` ist A*(s) als Liste."""
    lab: Labyrinth
    T: int
    aktion: np.ndarray          # det-Experte: kleinste optimale Aktion je Zustand
    experte: np.ndarray         # einhot-Politik des det-Experten
    Q: np.ndarray               # Q*(s, a) aus der Value Iteration
    optimal: np.ndarray         # bool (S, 4); im Ziel überall False
    mengen: tuple               # A*(s) als Tupel von Aktionsindizes je Zustand (im Ziel leer)
    rueckgabe_experte: float    # J_T des det-Experten (alle Experten dieser Demo haben dieselbe)


def instanz_aus_labyrinth(lab: Labyrinth, T: int) -> Instanz:
    """Welt und Experte zu einem gegebenen Labyrinth: Value Iteration, A*(s), Rückgabe des det-Experten über T Schritte."""
    V, politik, _sweeps = E.value_iteration(lab.P, lab.R)
    Q = E.q_werte(lab.P, lab.R, V)
    optimal = Q >= Q.max(axis=1, keepdims=True) - E.GLEICHSTAND
    optimal[lab.ziel] = False
    mengen = tuple(tuple(int(a) for a in np.flatnonzero(optimal[s])) for s in range(lab.n_zustaende))
    einhot = E.einhot(politik)
    return Instanz(lab, T, politik, einhot, Q, optimal, mengen, B.rueckgabe(lab, einhot, T))


def baue_instanz(groesse: int, regal: int, seed: int, rutschen: int) -> Instanz:
    lab = neues_labyrinth(groesse, groesse, seed, regal / 100.0, rutschen / 100.0)
    return instanz_aus_labyrinth(lab, B.horizont(groesse, groesse))


def feste_instanzen(groesse: int, regal: int, rutschen: int, seeds=C.SWEEP_SEEDS) -> list:
    return [(seed, baue_instanz(groesse, regal, seed, rutschen)) for seed in seeds]


def waehle(menge, modus: str) -> int:
    """Erste Aktion der Rangfolge `modus` ("A" oder "B"), die in `menge` liegt."""
    for a in PRIORITAET[modus]:
        if a in menge:
            return a
    raise ValueError("leere Menge optimaler Aktionen")


def experten_lauf(inst: Instanz, typ: str, rng: SplitMix64) -> list:
    """Ein Lauf des Experten `typ` bis zum Ziel oder höchstens T Schritte; Rückgabe: Liste (Zustand, Aktion)."""
    lab, s, spur = inst.lab, inst.lab.start, []
    modus = "A" if rng.below(2) == 0 else "B"
    for _ in range(inst.T):
        if s == lab.ziel:
            break
        m = inst.mengen[s]
        if typ == "det":
            a = int(inst.aktion[s])
        elif typ == "mix":
            a = m[rng.below(len(m))]
        elif typ == "modus":
            a = waehle(m, modus)
        elif typ == "wechsel":
            if rng.random() < C.WECHSEL_WAHRSCHEINLICHKEIT:
                modus = "B" if modus == "A" else "A"
            a = waehle(m, modus)
        else:
            raise ValueError(f"Unbekannter Experte: {typ}")
        spur.append((s, int(a)))
        s = rng.choice(lab.P[s, a])
    return spur


def experten_laeufe(inst: Instanz, typ: str, seed: int, n: int) -> list:
    """`n` Läufe des Experten `typ`; Zufalls-Seed = Seed + Versatz. Ein kleineres n liefert die ersten Läufe eines größeren (die Datensätze wachsen ineinander)."""
    rng = SplitMix64(seed + C.DEMO_SEED_VERSATZ)
    return [experten_lauf(inst, typ, rng) for _ in range(n)]


def politik_aus_menge(inst: Instanz, regel: str) -> np.ndarray:
    """Politik (S, 4) eines Experten als Verteilung: "mix" gleichverteilt auf A*(s), "A" und "B" die Rangfolge (im Ziel Aktion Norden)."""
    pol = np.zeros((inst.lab.n_zustaende, 4))
    for s in range(inst.lab.n_zustaende):
        m = list(inst.mengen[s]) or [0]
        if regel == "mix":
            pol[s, m] = 1.0 / len(m)
        else:
            pol[s, waehle(m, regel)] = 1.0
    return pol


# --- Gleichstände ------------------------------------------------------------------------------------------------------------------------------

def anzahl_gleichstaende(inst: Instanz) -> int:
    """Zustände (ohne Ziel) mit mindestens zwei optimalen Aktionen."""
    return int((inst.optimal.sum(axis=1) >= 2).sum())


def gleichstaende_auf_pfad(inst: Instanz) -> int:
    """Gleichstands-Zustände, die der det-Experte vor dem Ziel besucht (erwartete Besuche > 0)."""
    besuche = B.vor_dem_ziel(inst.lab, inst.experte, inst.T)
    return int(((inst.optimal.sum(axis=1) >= 2) & (besuche > 1e-12)).sum())


def anzahl_optimaler_wege(inst: Instanz) -> int:
    """Nur ohne Rutschen: Zahl der verschiedenen optimalen Wege vom Start zum Ziel (Pfade im Graphen der optimalen Aktionen).
    Dort gibt es keine Schleifen, weil jede optimale Aktion, die nicht gegen eine Wand läuft, den Wert V strikt verbessert; Aktionen gegen die Wand sind nie optimal."""
    lab = inst.lab
    if lab.p != 0.0:
        raise ValueError("Die Zahl optimaler Wege ist nur ohne Rutschen definiert.")
    memo = {}

    def wege(s):
        if s == lab.ziel:
            return 1
        if s not in memo:
            memo[s] = 0                       # Schutz gegen eine Schleife; sie kommt bei optimalen Aktionen nicht vor (tests/test_algorithm.py zählt nach)
            memo[s] = sum(wege(t) for t in (int(np.argmax(lab.P[s, a])) for a in inst.mengen[s]) if t != s)
        return memo[s]
    return wege(lab.start)


def gleichstand_statistik(rutschen: int, groesse: int = C.DEFAULT_GROESSE, regal: int = C.DEFAULT_REGAL, seeds=C.SWEEP_SEEDS) -> dict:
    """Gleichstände über feste Labyrinthe: Mittel der Zustände (ohne Ziel), der Gleichstands-Zustände, der Gleichstände auf dem Pfad des det-Experten,
    Zahl der Labyrinthe mit mindestens einem Gleichstand auf dem Pfad, Mittel der Zustände mit gegenüberliegendem Paar optimaler Aktionen (insgesamt und im Besuchsband des mix-Experten)
    und (nur ohne Rutschen) die Zahl optimaler Wege je Labyrinth."""
    zustaende, gleich, pfad, wege, gegen, gegen_band = [], [], [], [], [], []
    for _seed, inst in feste_instanzen(groesse, regal, rutschen, seeds):
        zustaende.append(inst.lab.n_zustaende - 1)
        gleich.append(anzahl_gleichstaende(inst))
        pfad.append(gleichstaende_auf_pfad(inst))
        gegen.append(gegenueberliegende_gleichstaende(inst))
        gegen_band.append(gegenueberliegende_gleichstaende(inst, nur_band=True))
        if rutschen == 0:
            wege.append(anzahl_optimaler_wege(inst))
    return {"rutschen": rutschen, "labyrinthe": len(zustaende), "zustaende": float(np.mean(zustaende)), "gleichstaende": float(np.mean(gleich)), "auf_pfad": float(np.mean(pfad)),
            "labyrinthe_mit_pfad": int(sum(x > 0 for x in pfad)),
            "gegenueber": float(np.mean(gegen)), "gegenueber_im_band": float(np.mean(gegen_band)), "wege": wege}


def gegenueberliegende_gleichstaende(inst: Instanz, nur_band: bool = False) -> int:
    """Zustände, deren optimale Aktionen ein gegenüberliegendes Paar enthalten (Norden und Süden oder Osten und Westen). Mit `nur_band` nur Zustände, die der mix-Experte vor dem Ziel besucht
    (erwartete Besuche > 0); nur dort können sich Etiketten gegenüberliegender Richtungen im Datensatz aufheben."""
    opt = inst.optimal
    gegen = opt[:, 0] & opt[:, 2] | opt[:, 1] & opt[:, 3]
    if nur_band:
        gegen = gegen & (B.vor_dem_ziel(inst.lab, politik_aus_menge(inst, "mix"), inst.T) > 1e-12)
    return int(gegen.sum())
