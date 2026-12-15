"""Kennzahlen, Verdikt-Logik und Messreihen der Demo „Vielgestalter Experte“. Jedes Verdikt ist eine reine Funktion (Art, Text)."""

from dataclasses import dataclass

import numpy as np

import bewertung as B
import vge_algorithm as A
import vge_constants as C
import vge_experte as X
from vge_lerner import lerne_vge


@dataclass(frozen=True)
class Settings:
    groesse: int = C.DEFAULT_GROESSE
    regal: int = C.DEFAULT_REGAL            # Prozent
    seed: int = C.DEFAULT_SEED
    rutschen: int = C.DEFAULT_RUTSCHEN      # Prozent
    experte: int = C.DEFAULT_EXPERTE
    n: int = C.DEFAULT_N
    lerner: int = C.DEFAULT_LERNER

    @property
    def experte_kurz(self) -> str:
        return C.EXPERTEN_REGLER[self.experte]

    @property
    def lerner_kurz(self) -> str:
        return C.LERNER_KURZ[self.lerner]

    @property
    def lerner_name(self) -> str:
        return C.LERNER_NAMEN[self.lerner]


@dataclass(frozen=True)
class Analyse:
    inst: X.Instanz
    laeufe: list                  # die ersten N Läufe des Experten (Liste von Listen (Zustand, Aktion))
    politik: np.ndarray           # Politik des Lerners (S, 4)
    punkt: A.Punkt
    etiketten: np.ndarray         # Häufigkeiten (S, 4) der Etiketten je Zustand
    besuche: np.ndarray           # erwartete Besuche des Lerners je Zustand vor dem Ziel
    kurve: list                   # Punkte dieses Labyrinths für alle N in C.NS


def analysiere(settings: Settings) -> Analyse:
    inst = X.baue_instanz(settings.groesse, settings.regal, settings.seed, settings.rutschen)
    laeufe = X.experten_laeufe(inst, settings.experte_kurz, settings.seed, max(settings.n, max(C.NS)))
    gewaehlt = laeufe[: settings.n]
    politik, punkt = A.punkt(inst, [paar for l in gewaehlt for paar in l], settings.n, settings.lerner_kurz)
    etiketten = np.zeros((inst.lab.n_zustaende, 4))
    for l in gewaehlt:
        for s, a in l:
            etiketten[s, a] += 1
    besuche = B.vor_dem_ziel(inst.lab, politik, inst.T)
    kurve = A.lernkurve_instanz(inst, settings.seed, settings.experte_kurz, settings.lerner_kurz)
    return Analyse(inst, gewaehlt, politik, punkt, etiketten, besuche, kurve)


# --- Messreihen über feste Labyrinthe ---------------------------------------------------------------------------------------------------------

def punkte_bei_n(paare: list, experte: str, lerner: str, n: int) -> list:
    """Ein Punkt je Labyrinth bei genau N Läufen des Experten."""
    return [A.lernkurve_instanz(inst, seed, experte, lerner, ns=(n,))[0] for seed, inst in paare]


def zaehlung_bei_n(punkte: list) -> dict:
    """Zählungen über Labyrinthe bei einem N: Regret 0, Abweichung, echter Fehler (je Labyrinth; Abweichung und Fehler unter der eigenen Verteilung des Lerners)."""
    null = [x for x in punkte if x.regret_null]
    return {"labyrinthe": len(punkte), "regret_null": len(null), "null_mit_abweichung": sum(x.mit_abweichung for x in null), "null_mit_fehler": sum(x.mit_fehler for x in null),
            "mit_abweichung": sum(x.mit_abweichung for x in punkte), "mit_fehler": sum(x.mit_fehler for x in punkte),
            "regret": float(np.mean([x.regret for x in punkte]))}


# Die Fälle der Tabelle „Welche Lerner leiden?“: (Name, Lerner-Kurzname), fest 10 × 10 mit 22 % Regalen, ohne Rutschen
FAELLE_LERNER = (
    ("Tabelle", "Tabelle"), ("1-NN", "1-NN"), ("Mischer", "Mischer"), ("Mittler", "Mittler"),
    ("Baum, Tiefe 3", "Baum3"), ("Baum, Tiefe 5", "Baum5"), ("Baum, Tiefe 5, mit Mischen", "Baum5-Mischer"),
)


def faelle_kurven(rutschen: int = 0, experten=C.EXPERTEN_REGLER, seeds=C.SWEEP_SEEDS, groesse: int = C.DEFAULT_GROESSE, regal: int = C.DEFAULT_REGAL) -> list:
    """Lernkurven aller Lerner der Fälle für jeden Experten; jede Zeile {name, lerner, experte, zeilen}."""
    paare = X.feste_instanzen(groesse, regal, rutschen, seeds)
    ausgabe = []
    for name, kurz in FAELLE_LERNER:
        for typ in experten:
            ausgabe.append({"name": name, "lerner": kurz, "experte": typ, "zeilen": A.lernkurve(A.lernkurve_punkte(paare, typ, kurz))})
    return ausgabe


# --- Anzeige ----------------------------------------------------------------------------------------------------------------------------------

def zahl(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


def reihe_text(zeilen: list, schluessel: str, ns=C.NS) -> str:
    """Wert in den gezeigten N, z. B. „12,55 → 21,55 → 32,25 → 35,85 → 28,75“."""
    index = {z["n"]: z for z in zeilen}
    return " → ".join(zahl(index[n][schluessel]) for n in ns if n in index)


def laeufe_text(n: int) -> str:
    return f"{n} {'Lauf' if n == 1 else 'Läufe'} des Experten"


def laeufe_dativ(n: int) -> str:
    return f"{n} {'Lauf' if n == 1 else 'Läufen'} des Experten"


def labyrinthe_text(n: int) -> str:
    return f"{n} {'Labyrinth' if n == 1 else 'Labyrinthen'}"


# --- Verdikte (reine Funktionen: (Art, Text)) -----------------------------------------------------------------------------------------------

def art_der_kurve(zeilen: list) -> str:
    """Einstufung einer Lernkurve nach festen Regeln, vorab festgelegt: "null" (Regret in jedem N unter KURVE_NULL), "faellt" (Regret beim größten N unter KURVE_FAELLT mal dem beim kleinsten),
    "steigt" (über KURVE_STEIGT mal dem beim kleinsten N), sonst "flach"."""
    erste, letzte = zeilen[0]["regret"], zeilen[-1]["regret"]
    if all(z["regret"] < C.KURVE_NULL for z in zeilen):
        return "null"
    if letzte < C.KURVE_FAELLT * erste:
        return "faellt"
    if letzte > C.KURVE_STEIGT * erste:
        return "steigt"
    return "flach"


EINSTUFUNG = {"null": "Regret 0 in jedem N", "faellt": "fällt mit N", "steigt": "steigt mit N", "flach": "flach in N"}


def verdict_einzeln(experte: str, lerner_name: str, punkt: A.Punkt) -> tuple:
    """Verdikt für ein Labyrinth nach N Läufen des Experten: Regret, Abweichung von der Richtung des det-Experten und echter Fehler (Richtung außerhalb der optimalen)."""
    kopf = (f"{lerner_name}, {experte}-Experte, {laeufe_text(punkt.n)}: Regret {zahl(punkt.regret)}. Unter seiner eigenen Verteilung wählt der Lerner in {zahl(punkt.abweichung)} erwarteten Schritten "
            f"eine andere Richtung als der det-Experte, davon in {zahl(punkt.fehler)} eine, die nicht optimal ist (echter Fehler). ")
    felder = f"Der Datensatz hat {punkt.felder} beschriftete Felder, davon {punkt.widerspruch} mit mindestens zwei verschiedenen Etiketten. "
    if punkt.regret_null:
        if not punkt.mit_abweichung:
            return "success", kopf + felder + "Der Lerner wählt in jedem Schritt die Richtung des det-Experten und erzielt dieselbe Rückgabe."
        if not punkt.mit_fehler:
            return "success", kopf + felder + "Kein Regret, obwohl der Lerner abweicht: Jede Abweichung ist eine andere gleich gute Richtung, also kein Fehler."
        return "info", kopf + felder + "Der Regret ist 0 (höchstens 10⁻⁶), obwohl nicht optimale Richtungen vorkommen (Ursache hier nicht untersucht)."
    if punkt.mit_fehler:
        extra = f"Auf {punkt.nullvektoren} beschrifteten Feldern heben sich die Etiketten genau auf (Norden gegen Süden und Osten gegen Westen gleich oft). " if punkt.nullvektoren else ""
        return "warning", kopf + felder + extra + "Der Lerner wählt auch nicht optimale Richtungen, der Regret ist größer als 0. Woran es liegt, zeigt diese Messung nicht."
    return "info", kopf + felder + ("Der Lerner wählt nur Richtungen aus der Menge der optimalen, also keinen echten Fehler; ein Regret über 10⁻⁶ rührt dann vermutlich daher, dass der Experte mit Abzinsung "
                                    "γ = 0,99 optimiert und die Messung ohne Abzinsung über T Schritte zählt (Vermutung, nicht nachgemessen).")


def verdict_kurven(lerner_name: str, rutschen: int, je_experte: dict) -> tuple:
    """Verdikt für die Lernkurven der drei Experten (Zeilen aus `A.lernkurve`, Schlüssel: Experte)."""
    n_lab = next(iter(je_experte.values()))[0]["labyrinthe"]
    teile = []
    for typ, z in je_experte.items():
        teile.append(f"{typ} {zahl(z[0]['regret'])} → {zahl(z[-1]['regret'])} ({EINSTUFUNG[art_der_kurve(z)]})")
    kopf = f"{lerner_name}, Rutschen {rutschen} %, {n_lab} Labyrinthe, Regret im Mittel bei N = {C.NS[0]} → N = {C.NS[-1]}: " + "; ".join(teile) + ". "
    arten = {typ: art_der_kurve(z) for typ, z in je_experte.items()}
    if all(a == "null" for a in arten.values()):
        return "success", kopf + f"Bei N = {', '.join(str(n) for n in C.NS[:-1])} und {C.NS[-1]} ist der Regret für alle Experten unter {str(C.KURVE_NULL).replace('.', ',')}: Die Vielgestalt schadet diesem Lerner in diesen Labyrinthen nicht."
    if len(set(arten.values())) == 1:
        a = next(iter(arten.values()))
        return "info", kopf + f"Alle Experten werden gleich eingestuft ({EINSTUFUNG[a]}); die Mittel der Werte können sich trotzdem unterscheiden."
    steigend = [typ for typ, a in arten.items() if a == "steigt" and arten.get("det") != "steigt"]
    if steigend:
        return "warning", (kopf + f"Die Kurven werden verschieden eingestuft. Bei {' und '.join(steigend)} steigt der Regret mit N, beim det-Experten ({EINSTUFUNG[arten['det']]}) nicht: "
                           "Die Welt, die Rückgabe der Experten und der Lerner sind gleich, nur die Auswahl unter gleich guten Richtungen ist anders (mit Rutschen ziehen die Experten verschieden viele Zufallszahlen, die Stichproben sind dann nicht dieselben). Die Einstufung gilt für diese Labyrinthe (README: zweite Menge).")
    return "info", kopf + "Die Kurven werden verschieden eingestuft; keine steigt, ohne dass auch die des det-Experten steigt."


def verdict_masse(experte: str, lerner_name: str, n: int, z: dict) -> tuple:
    """Verdikt für die Zählung „Regret 0, aber Abweichung“ über Labyrinthe bei einem N (`zaehlung_bei_n`)."""
    m = z["labyrinthe"]
    kopf = (f"{lerner_name}, {experte}-Experte, N = {n}, {labyrinthe_text(m)}: Regret 0 in {z['regret_null']}; davon mit Abweichung von der det-Richtung in {z['null_mit_abweichung']}, davon mit echtem Fehler in {z['null_mit_fehler']}. "
            f"Über alle {m}: Abweichung in {z['mit_abweichung']}, echter Fehler in {z['mit_fehler']}. ")
    if z["null_mit_abweichung"] > 0 and z["null_mit_fehler"] == 0:
        return "success", kopf + "Wo der Lerner keinen Regret hat, weicht er trotzdem ab, aber nie mit einer nicht optimalen Richtung: Die Abweichung von der Richtung des Experten ist hier kein Maß für Fehler."
    if z["mit_abweichung"] == 0:
        return "info", kopf + "Der Lerner weicht in keinem Labyrinth von der Richtung des det-Experten ab; für die Frage Abweichung gegen Fehler gibt es hier nichts zu zeigen."
    if z["null_mit_fehler"] > 0:
        return "warning", kopf + "In einem Teil der Labyrinthe ohne Regret wählt der Lerner trotzdem nicht optimale Richtungen (ohne Kosten innerhalb des Horizonts)."
    return "info", kopf + "Kein Labyrinth hat zugleich Regret 0 und eine Abweichung; die Abweichung ist hier ein Zeichen für Regret."


def verdict_dagger(lerner_name: str, zeilen: list, k: int = 1) -> tuple:
    """Verdikt für die DAgger-Tabelle: Regret nach Runde k mit det- und mit zufälliger Beschriftung, und Verhaltensklonen mit den Läufen des mix-Experten."""
    je = {z["verfahren"]: z for z in zeilen}
    i = je["dagger_det"]["ks"].index(k)
    d, m, b = je["dagger_det"]["regret"][i], je["dagger_mix"]["regret"][i], je["klonen_mix"]["regret"][i]
    kopf = (f"{lerner_name}, nach {k} {'Runde' if k == 1 else 'Runden'}: Regret DAgger mit det-Beschriftung {zahl(d)}, mit zufälliger Beschriftung {zahl(m)}; "
            f"Verhaltensklonen mit {1 + k} Läufen des mix-Experten {zahl(b)}. ")
    if m > d + 1e-6 and m > b + 1e-6:
        return "warning", kopf + "Beschriftet der Experte zufällig unter gleich guten Richtungen, ist DAgger hier schlechter als mit der festen Beschriftung und schlechter als Verhaltensklonen mit derselben Zahl von Läufen."
    if m > d + 1e-6:
        return "info", kopf + "Mit zufälliger Beschriftung ist DAgger hier schlechter als mit der festen Beschriftung."
    return "info", kopf + "Mit zufälliger Beschriftung ist DAgger hier nicht schlechter als mit der festen."
