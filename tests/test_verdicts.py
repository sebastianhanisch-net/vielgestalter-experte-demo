"""Verdikte (reine Funktionen): jeder Zweig mit synthetischen Eingaben, damit die Regeln und die Aussagen genau getestet sind, auch Gleichstände und Nenner 0."""

import numpy as np
import pytest

import vge_algorithm as A
import vge_constants as C
import vge_evaluation as ev


def _zeilen(regrets, ausfaelle=None, n=40):
    ausfaelle = ausfaelle or [0] * len(regrets)
    return [{"n": k, "labyrinthe": n, "regret": r, "ausfall": a, "felder": 10.0, "widerspruch": 0.0} for k, r, a in zip(C.NS[: len(regrets)], regrets, ausfaelle)]


def _punkt(n=8, regret=0.0, abweichung=0.0, fehler=0.0, felder=10, widerspruch=2, nullvektoren=0):
    return A.Punkt(n, 30, felder, widerspruch, nullvektoren, regret, abweichung, fehler, 0.0)


# --- Einstufung der Kurve ---------------------------------------------------------------------------------------------------------------------

def test_art_der_kurve_null_faellt_steigt_flach_und_die_grenzen():
    assert ev.art_der_kurve(_zeilen([0.0, 0.0, 0.0])) == "null"
    assert ev.art_der_kurve(_zeilen([0.0, 0.0, 1e-8])) == "null"              # unter 0,001 in jedem N
    assert ev.art_der_kurve(_zeilen([0.0, 0.0, 0.002])) == "steigt"           # 0 → 0,002: letzter > 1,5 · erster
    assert ev.art_der_kurve(_zeilen([10.0, 5.0, 2.0])) == "faellt"
    assert ev.art_der_kurve(_zeilen([10.0, 20.0, 4.99])) == "faellt"          # 4,99 < 0,5 · 10, der mittlere Wert zählt nicht
    assert ev.art_der_kurve(_zeilen([10.0, 2.0, 5.0])) == "flach"             # genau die Hälfte zählt noch nicht als fallend
    assert ev.art_der_kurve(_zeilen([10.0, 5.0, 15.0])) == "flach"            # genau das 1,5-fache zählt noch nicht als steigend
    assert ev.art_der_kurve(_zeilen([10.0, 5.0, 15.01])) == "steigt"
    assert ev.art_der_kurve(_zeilen([12.55, 21.55, 32.25, 35.85, 28.75])) == "steigt"
    assert ev.art_der_kurve(_zeilen([34.2, 28.8, 25.2, 25.2, 27.0])) == "flach"


# --- Einzelnes Labyrinth ------------------------------------------------------------------------------------------------------------------------

def test_verdict_einzeln_alle_zweige():
    art, text = ev.verdict_einzeln("det", "Tabelle", _punkt(regret=0.0))
    assert art == "success" and "wählt in jedem Schritt die Richtung des det-Experten" in text and "Regret 0,00" in text
    art, text = ev.verdict_einzeln("mix", "Tabelle", _punkt(regret=0.0, abweichung=4.0))
    assert art == "success" and "Kein Regret, obwohl der Lerner abweicht" in text and "4,00 erwarteten Schritten" in text and "0,00 eine, die nicht optimal ist" in text
    art, text = ev.verdict_einzeln("mix", "Baum, Tiefe 5", _punkt(regret=0.0, abweichung=3.0, fehler=1.0))
    assert art == "info" and "Der Regret ist 0" in text and "obwohl nicht optimale Richtungen vorkommen" in text
    art, text = ev.verdict_einzeln("modus", "Baum, Tiefe 5", _punkt(regret=72.0, abweichung=5.0, fehler=4.0))
    assert art == "warning" and "72,00" in text and "nicht optimale Richtungen" in text and "heben sich" not in text
    art, text = ev.verdict_einzeln("modus", "Mittler", _punkt(regret=42.0, abweichung=1.0, fehler=1.0, nullvektoren=2))
    assert art == "warning" and "Auf 2 beschrifteten Feldern heben sich die Etiketten genau auf" in text
    art, text = ev.verdict_einzeln("mix", "Tabelle", _punkt(regret=0.5, abweichung=2.0, fehler=0.0))
    assert art == "info" and "keinen echten Fehler" in text and "Vermutung, nicht nachgemessen" in text


def test_verdict_einzeln_regret_an_der_grenze_null():
    assert ev.verdict_einzeln("det", "Tabelle", _punkt(regret=C.REGRET_NULL))[0] == "success"       # genau 1e-6 zählt als Regret 0
    assert ev.verdict_einzeln("det", "Tabelle", _punkt(regret=2 * C.REGRET_NULL))[0] == "info"      # darüber, ohne Fehler und ohne Abweichung: der Abzinsungs-Hinweis


def test_verdict_einzeln_nennt_laeufe_im_singular_und_plural():
    assert "1 Lauf des Experten" in ev.verdict_einzeln("det", "Tabelle", _punkt(n=1))[1]
    assert "8 Läufe des Experten" in ev.verdict_einzeln("det", "Tabelle", _punkt(n=8))[1]


# --- Kurven der drei Experten -----------------------------------------------------------------------------------------------------------------

def test_verdict_kurven_alle_zweige():
    null = _zeilen([0.0, 0.0, 0.0])
    art, text = ev.verdict_kurven("Tabelle", 0, {"det": null, "mix": null, "modus": null})
    assert art == "success" and "für alle Experten unter 0,001" in text and "Bei N = 1, 3, 8, 21 und 55" in text and "Rutschen 0 %" in text and "40 Labyrinthe" in text
    fall = _zeilen([10.0, 5.0, 2.0])
    art, text = ev.verdict_kurven("Tabelle", 10, {"det": fall, "mix": fall, "modus": fall})
    assert art == "info" and "Alle Experten werden gleich eingestuft (fällt mit N)" in text
    flach, steigt = _zeilen([10.0, 10.0, 11.0]), _zeilen([10.0, 20.0, 30.0])
    art, text = ev.verdict_kurven("Baum, Tiefe 5", 0, {"det": flach, "mix": flach, "modus": steigt})
    assert art == "warning" and "Bei modus steigt der Regret mit N, beim det-Experten (flach in N) nicht" in text
    art, text = ev.verdict_kurven("Baum, Tiefe 5", 0, {"det": flach, "mix": steigt, "modus": steigt})
    assert art == "warning" and "Bei mix und modus steigt" in text
    art, text = ev.verdict_kurven("Baum, Tiefe 5", 0, {"det": steigt, "mix": flach, "modus": fall})
    assert art == "info" and "keine steigt, ohne dass auch die des det-Experten steigt" in text
    art, text = ev.verdict_kurven("Baum, Tiefe 5", 0, {"det": null, "mix": steigt, "modus": null})
    assert art == "warning" and "beim det-Experten (Regret 0 in jedem N) nicht" in text


# --- Zählung Abweichung gegen Fehler --------------------------------------------------------------------------------------------------------

def _z(m=40, null=40, null_abw=34, null_fehler=0, abw=34, fehler=0):
    return {"labyrinthe": m, "regret_null": null, "null_mit_abweichung": null_abw, "null_mit_fehler": null_fehler, "mit_abweichung": abw, "mit_fehler": fehler, "regret": 0.0}


def test_verdict_masse_alle_zweige():
    art, text = ev.verdict_masse("mix", "Tabelle", 8, _z())
    assert art == "success" and "Regret 0 in 40; davon mit Abweichung von der det-Richtung in 34, davon mit echtem Fehler in 0" in text and "kein Maß für Fehler" in text
    art, text = ev.verdict_masse("det", "Tabelle", 8, _z(null_abw=0, abw=0))
    assert art == "info" and "weicht in keinem Labyrinth" in text
    art, text = ev.verdict_masse("mix", "Baum, Tiefe 5", 8, _z(null=26, null_abw=23, null_fehler=1, abw=37, fehler=14))
    assert art == "warning" and "nicht optimale Richtungen" in text
    art, text = ev.verdict_masse("mix", "Baum, Tiefe 5", 8, _z(null=20, null_abw=0, null_fehler=0, abw=10, fehler=10))
    assert art == "info" and "ein Zeichen für Regret" in text
    assert "1 Labyrinth:" in ev.verdict_masse("mix", "Tabelle", 8, _z(m=1, null=1, null_abw=1, abw=1))[1]


# --- DAgger -------------------------------------------------------------------------------------------------------------------------------------

def _dz(det, mix, klonen_mix):
    ks = C.RUNDEN_DAGGER
    return [{"verfahren": "dagger_det", "ks": ks, "regret": [0.0, det, 0.0, 0.0, 0.0]}, {"verfahren": "dagger_mix", "ks": ks, "regret": [0.0, mix, 0.0, 0.0, 0.0]},
            {"verfahren": "klonen_mix", "ks": ks, "regret": [0.0, klonen_mix, 0.0, 0.0, 0.0]}]


def test_verdict_dagger_alle_zweige():
    art, text = ev.verdict_dagger("Tabelle", _dz(0.0, 27.69, 0.0))
    assert art == "warning" and "27,69" in text and "schlechter als Verhaltensklonen" in text and "nach 1 Runde:" in text and "mit 2 Läufen des mix-Experten" in text
    art, text = ev.verdict_dagger("Tabelle", _dz(1.0, 5.0, 9.0))
    assert art == "info" and text.endswith("schlechter als mit der festen Beschriftung.") and "schlechter als Verhaltensklonen" not in text
    art, text = ev.verdict_dagger("Tabelle", _dz(5.0, 5.0, 5.0))
    assert art == "info" and "nicht schlechter" in text                                # Gleichstand: kein „schlechter“
    art, text = ev.verdict_dagger("Tabelle", _dz(5.0, 4.0, 3.0))
    assert art == "info" and "nicht schlechter" in text
    art, text = ev.verdict_dagger("Tabelle", _dz(0.0, 3.0, 0.0), k=2)
    assert "nach 2 Runden:" in text


# --- Zahlenformat ---------------------------------------------------------------------------------------------------------------------------------

def test_zahlen_im_deutschen_format_und_reihe_text():
    assert ev.zahl(3.14159) == "3,14" and ev.zahl(0.0) == "0,00" and ev.zahl(0.005, 3) == "0,005" and ev.prozent(0.056) == "5,6 %" and ev.prozent(0.0) == "0,0 %"
    assert ev.reihe_text(_zeilen([1.0, 2.0, 3.0, 4.0, 5.0]), "regret") == "1,00 → 2,00 → 3,00 → 4,00 → 5,00"
    assert ev.reihe_text([{"n": 1, "regret": 2.0}, {"n": 8, "regret": 1.0}], "regret") == "2,00 → 1,00"      # fehlende N werden übersprungen
    assert ev.laeufe_text(1) == "1 Lauf des Experten" and ev.laeufe_text(3) == "3 Läufe des Experten" and ev.laeufe_dativ(3) == "3 Läufen des Experten" and ev.laeufe_dativ(1) == "1 Lauf des Experten"
    assert ev.labyrinthe_text(1) == "1 Labyrinth" and ev.labyrinthe_text(40) == "40 Labyrinthen"


def test_settings_standard_und_namen():
    s = ev.Settings()
    assert (s.experte_kurz, s.lerner_kurz, s.lerner_name) == ("mix", "Tabelle", "Tabelle")
    assert [ev.Settings(lerner=i).lerner_kurz for i in range(7)] == list(C.LERNER_KURZ) and len(C.LERNER_NAMEN) == len(C.LERNER_KURZ) == C.LERNER_MAX - C.LERNER_MIN + 1
    assert [ev.Settings(experte=i).experte_kurz for i in range(3)] == ["det", "mix", "modus"]
