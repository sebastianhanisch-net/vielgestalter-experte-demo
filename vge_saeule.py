"""Die Säule: eine Mini-Instanz, an der man von Hand sieht, wann ein Mittelwert-Lerner an gleich guten Wegen scheitert.

5 x 5, Regale (3,1), (3,2), (3,3) (Zeile, Spalte, von 0 gezählt, Zeile 0 oben), Start (4,2), Ziel (0,2), ohne Rutschen, T = 40. Norden am Start ist blockiert. Vom Start gehen zwei gleich lange Wege um die Säule:
links herum (Westen, Westen, Norden, Norden, Osten, Osten, Norden, Norden) und rechts herum (Osten, Osten, Norden, Norden, Norden, Norden, Westen, Westen), je 8 Schritte. Die Rückgabe des Experten
ist 7 · (-1) + 9 = 2. Am Start sind Osten und Westen optimal.

Der modus-Experte wählt je Lauf einen der beiden Wege: Modus A (Rangfolge Norden, Osten, Süden, Westen) geht rechts herum, Modus B (Westen, Süden, Osten, Norden) links herum. Die Politik des Lerners hängt
nur von k ab, der Zahl der Läufe im Modus B unter N Läufen (jeder Lauf ist deterministisch); k ist binomialverteilt: P(k) = C(N, k) / 2^N."""

from fractions import Fraction
from math import comb

import numpy as np

import bewertung as B
from labyrinth import aus_waenden
from vge_lerner import lerne_vge
from vge_experte import Instanz, instanz_aus_labyrinth, waehle

ZEILEN, SPALTEN = 5, 5
REGALE = ((3, 1), (3, 2), (3, 3))
START, ZIEL = (4, 2), (0, 2)
HORIZONT = 40
RUECKGABE_EXPERTE = Fraction(2)            # 7 Schritte à -1, dann +9
RUECKGABE_STEHEN = Fraction(-HORIZONT)     # T Schritte à -1 ohne Ziel: der Mittler bleibt am Start stehen
REGRET_STEHEN = RUECKGABE_EXPERTE - RUECKGABE_STEHEN   # 42


def baue_saeule() -> Instanz:
    wand = np.zeros((ZEILEN, SPALTEN), dtype=bool)
    for z in REGALE:
        wand[z] = True
    return instanz_aus_labyrinth(aus_waenden(wand, 0.0, start=START, ziel=ZIEL), HORIZONT)


def weg(inst: Instanz, modus: str) -> list:
    """Der deterministische Lauf im Modus "A" oder "B": Liste (Zustand, Aktion)."""
    lab, s, spur = inst.lab, inst.lab.start, []
    for _ in range(inst.T):
        if s == lab.ziel:
            break
        a = waehle(inst.mengen[s], modus)
        spur.append((s, a))
        s = int(np.argmax(lab.P[s, a]))
    return spur


def daten(inst: Instanz, n: int, k: int) -> list:
    """Paare aus n Läufen, davon k im Modus B (links herum) und n - k im Modus A (rechts herum)."""
    if not 0 <= k <= n:
        raise ValueError("k muss zwischen 0 und N liegen")
    return weg(inst, "A") * (n - k) + weg(inst, "B") * k


def regret(inst: Instanz, lerner: str, n: int, k: int) -> float:
    politik = lerne_vge(inst.lab, daten(inst, n, k), lerner)
    return B.bewerte(inst.lab, politik, inst.aktion, inst.experte, inst.T).regret


def wahrscheinlichkeit(n: int, k: int) -> Fraction:
    """P(k Läufe im Modus B unter N Läufen) = C(N, k) / 2^N."""
    return Fraction(comb(n, k), 2 ** n)


def erwarteter_regret(inst: Instanz, lerner: str, n: int) -> float:
    """Erwarteter Regret über die Wahl der Modi (Modus je Lauf mit 1/2): Summe über k von P(k) · Regret(k)."""
    return float(sum(float(wahrscheinlichkeit(n, k)) * regret(inst, lerner, n, k) for k in range(n + 1)))


def erwarteter_regret_mittler_formel(n: int) -> Fraction:
    """Geschlossene Form für den Mittler: Er scheitert genau bei k = N/2 (nur gerades N): 42 · C(N, N/2) / 2^N."""
    return REGRET_STEHEN * wahrscheinlichkeit(n, n // 2) if n % 2 == 0 else Fraction(0)


LERNER_SAEULE = ("Tabelle", "Mischer", "Mittler")
