"""Jede Zahl der README und der App (DEMO-PLAYBOOK §4): hier nachgerechnet über dieselben Funktionen wie in der App.

Messbasis, wenn nichts anderes steht: 40 feste Labyrinthe (10 × 10, 22 % Regale), **Haupt**menge = Zufalls-Seeds 100000 bis 100039, **Hold-out**menge = Zufalls-Seeds 200000 bis 200039; Regret im Mittel über die Labyrinthe,
exakt aus den Zustandsverteilungen, N = 1, 3, 8, 21, 55 Läufe des Experten (Verhaltensklonen); „Ausfall“ = Regret über 5. Eine Aussage über eine Lernkurve steht nur dort, wo beide Mengen dieselbe Einstufung haben.
Alle Läufe der Experten ziehen aus SplitMix64 (Zufalls-Seed + Versatz); ein Lauf zieht zuerst einen Modus, deshalb unterscheidet sich der Strom des det-Experten mit Rutschen von dem der Stücke 1 bis 4."""

import functools

import numpy as np
import pytest

import vge_algorithm as A
import vge_constants as C
import vge_evaluation as ev
import vge_experte as X
import vge_rng
import vge_saeule as SA

Z = ev.zahl
MENGEN = {"Haupt": C.SWEEP_SEEDS, "Hold-out": C.HOLDOUT_SEEDS}
EXPERTEN = C.EXPERTEN_ALLE


@functools.lru_cache(maxsize=None)
def paare(rutschen, menge):
    return X.feste_instanzen(10, 22, rutschen, MENGEN[menge])


@functools.lru_cache(maxsize=None)
def punkte(rutschen, menge, experte, lerner):
    return A.lernkurve_punkte(paare(rutschen, menge), experte, lerner)


def reihe(rutschen, menge, experte, lerner):
    return A.lernkurve(punkte(rutschen, menge, experte, lerner))


def regrets(z):
    return " ".join(Z(x["regret"]) for x in z)


# --- Gleichstände ----------------------------------------------------------------------------------------------------------------------------

def test_gleichstaende_in_den_40_labyrinthen_haupt_und_hold_out():
    erwartet = {
        # (Menge, Rutschen): Felder ohne Ziel, Gleichstände je Labyrinth, davon auf dem Weg des det-Experten, Labyrinthe mit Gleichstand auf dem Weg, gegenüberliegende im Labyrinth, im Besuchsband des mix-Experten
        ("Haupt", 0): (76.7, 33.825, 6.025, 40, 1.125, 0.0), ("Haupt", 5): (76.7, 0.875, 0.675, 20, 0.0, 0.0), ("Haupt", 10): (76.7, 0.85, 0.65, 19, 0.0, 0.0), ("Haupt", 20): (76.7, 0.8, 0.6, 18, 0.0, 0.0),
        ("Hold-out", 0): (77.1, 34.375, 6.5, 40, 0.9, 0.0), ("Hold-out", 5): (77.1, 0.7, 0.6, 17, 0.0, 0.0), ("Hold-out", 10): (77.1, 0.65, 0.55, 17, 0.0, 0.0), ("Hold-out", 20): (77.1, 0.6, 0.5, 15, 0.0, 0.0),
    }
    for (menge, rutschen), (zust, gleich, pfad, mit_pfad, gegen, band) in erwartet.items():
        st = X.gleichstand_statistik(rutschen, seeds=MENGEN[menge])
        assert (st["zustaende"], st["gleichstaende"], st["auf_pfad"], st["labyrinthe_mit_pfad"], st["gegenueber"], st["gegenueber_im_band"]) == pytest.approx((zust, gleich, pfad, mit_pfad, gegen, band), abs=1e-9), (menge, rutschen)


def test_optimale_wege_ohne_rutschen():
    for menge, (kleinste, median, groesste) in (("Haupt", (18, 324, 5704)), ("Hold-out", (12, 623, 6679))):
        wege = X.gleichstand_statistik(0, seeds=MENGEN[menge])["wege"]
        assert (min(wege), int(np.median(wege)), max(wege), sum(w >= 2 for w in wege), len(wege)) == (kleinste, median, groesste, 40, 40), menge


# --- Ohne Rutschen: Tabelle, 1-NN, Mischer, Mittler -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("menge", MENGEN)
def test_ohne_rutschen_haben_tabelle_1nn_mischer_und_mittler_bei_jedem_experten_und_jedem_n_regret_0(menge):
    for lerner in ("Tabelle", "1-NN", "Mischer", "Mittler"):
        for experte in EXPERTEN:
            z = reihe(0, menge, experte, lerner)
            assert [x["regret"] for x in z] == pytest.approx([0.0] * 5, abs=1e-9) and [x["ausfall"] for x in z] == [0] * 5, (menge, lerner, experte)
            assert [x["nullvektoren"] for x in z] == [0.0] * 5, (menge, lerner, experte)           # nie heben sich Etiketten genau auf
            assert [x["mit_fehler"] for x in z] == [0] * 5 and ev.art_der_kurve(z) == "null"


def test_anteil_der_felder_mit_mindestens_zwei_etiketten_und_beschriftete_felder_bei_n_55():
    erwartet = {  # Experte: (Haupt: Felder, Anteil in %), (Hold-out: Felder, Anteil in %)
        "det": ((18.2, 0.0), (18.1, 0.0)), "mix": ((45.1, 42.2), (48.2, 42.6)), "modus": ((31.6, 5.1), (32.5, 4.3)), "wechsel": ((45.4, 37.1), (48.8, 38.2)),
    }
    for experte, je_menge in erwartet.items():
        for menge, (felder, anteil) in zip(MENGEN, je_menge):
            x = reihe(0, menge, experte, "Tabelle")[-1]
            assert (round(x["felder"], 1), round(100 * x["widerspruch"], 1)) == (felder, anteil), (experte, menge)


# --- Ohne Rutschen: die Bäume --------------------------------------------------------------------------------------------------------------

BAEUME = {  # (Lerner, Experte): (Haupt: Regret-Reihe, Ausfälle N=1 → 55, Einstufung), (Hold-out: ...)
    ("Baum5", "det"): (("23,25 23,25 23,25 23,25 23,25", 13, 13, "flach"), ("14,40 14,40 14,40 14,40 14,40", 8, 8, "flach")),
    ("Baum5", "mix"): (("34,20 28,80 25,20 25,20 27,00", 19, 15, "flach"), ("30,55 28,80 23,35 12,60 19,80", 17, 11, "flach")),
    ("Baum5", "modus"): (("12,55 21,55 32,25 35,85 28,75", 7, 16, "steigt"), ("12,60 30,60 25,15 19,75 26,95", 7, 15, "steigt")),
    ("Baum5", "wechsel"): (("19,75 28,75 37,75 36,00 41,25", 11, 23, "steigt"), ("17,95 21,60 37,75 39,55 35,95", 10, 20, "steigt")),
    ("Baum3", "det"): (("55,60 55,60 55,60 55,60 55,60", 31, 31, "flach"), ("39,55 39,55 39,55 39,55 39,55", 22, 22, "flach")),
    ("Baum3", "mix"): (("64,60 61,00 53,80 57,40 55,60", 36, 31, "flach"), ("50,35 48,55 53,95 55,75 53,95", 28, 30, "flach")),
    ("Baum3", "modus"): (("53,80 61,00 62,80 64,60 61,00", 30, 34, "flach"), ("35,95 50,35 48,55 53,95 57,55", 20, 32, "steigt")),
    ("Baum3", "wechsel"): (("50,20 53,80 52,00 59,20 59,20", 28, 33, "flach"), ("48,55 52,15 53,95 53,95 52,15", 27, 29, "flach")),
    ("Baum5-Mischer", "det"): (("2,13 2,13 2,13 2,13 2,13", 3, 3, "flach"), ("1,53 1,53 1,53 1,53 1,53", 4, 4, "flach")),
    ("Baum5-Mischer", "mix"): (("5,64 10,75 5,46 7,99 6,99", 7, 19, "flach"), ("5,07 8,05 7,60 6,51 7,84", 9, 17, "steigt")),
    ("Baum5-Mischer", "modus"): (("1,93 9,34 10,68 11,23 11,40", 3, 21, "steigt"), ("1,84 9,85 9,75 9,71 11,85", 4, 25, "steigt")),
    ("Baum5-Mischer", "wechsel"): (("2,41 10,44 8,48 6,72 7,05", 5, 22, "steigt"), ("1,41 8,48 10,55 12,32 11,17", 2, 23, "steigt")),
}


@pytest.mark.parametrize("lerner,experte", list(BAEUME))
def test_baeume_ohne_rutschen_beide_mengen(lerner, experte):
    for menge, (reihe_erwartet, aus1, aus55, art) in zip(MENGEN, BAEUME[(lerner, experte)]):
        z = reihe(0, menge, experte, lerner)
        assert regrets(z) == reihe_erwartet and (z[0]["ausfall"], z[-1]["ausfall"]) == (aus1, aus55) and ev.art_der_kurve(z) == art, (menge, lerner, experte)


def test_die_einstufung_gilt_nur_dort_wo_beide_mengen_gleich_sind():
    """Die Aussagen der README stehen nur für diese Zellen: Baum5 det flach, mix flach, modus steigt, wechsel steigt; Baum3 det, mix, wechsel flach; Baum5-Mischer det flach, modus und wechsel steigt.
    Ohne Aussage bleiben Baum3/modus (Haupt flach, Hold-out steigt) und Baum5-Mischer/mix (Haupt flach, Hold-out steigt)."""
    gleich, verschieden = set(), set()
    for (lerner, experte), (haupt, hold) in BAEUME.items():
        (gleich if haupt[3] == hold[3] else verschieden).add((lerner, experte))
    assert verschieden == {("Baum3", "modus"), ("Baum5-Mischer", "mix")}
    assert {k: BAEUME[k][0][3] for k in gleich if k[0] == "Baum5"} == {("Baum5", "det"): "flach", ("Baum5", "mix"): "flach", ("Baum5", "modus"): "steigt", ("Baum5", "wechsel"): "steigt"}


def test_viele_felder_mit_widerspruch_gehen_nicht_mit_steigender_kurve_zusammen():
    """Keine Dosis-Wirkung: mix hat bei N = 55 den größten Anteil (42,2 % und 42,6 %) und eine flache Baum5-Kurve; modus den kleinsten (5,1 % und 4,3 %) und eine steigende."""
    anteil = {(e, m): reihe(0, m, e, "Tabelle")[-1]["widerspruch"] for e in ("mix", "modus") for m in MENGEN}
    assert anteil[("mix", "Haupt")] > 0.4 > anteil[("modus", "Haupt")] and anteil[("mix", "Hold-out")] > 0.4 > anteil[("modus", "Hold-out")]
    assert BAEUME[("Baum5", "mix")][0][3] == BAEUME[("Baum5", "mix")][1][3] == "flach" and BAEUME[("Baum5", "modus")][0][3] == BAEUME[("Baum5", "modus")][1][3] == "steigt"


# --- Regret 0 mit Abweichung --------------------------------------------------------------------------------------------------------------

ZAEHLUNG = {  # (Menge, Experte, Lerner, N): (Regret 0, davon mit Abweichung, davon mit echtem Fehler)
    ("Haupt", "det", "Tabelle", 8): (40, 0, 0), ("Haupt", "mix", "Tabelle", 8): (40, 34, 0), ("Haupt", "mix", "Tabelle", 55): (40, 39, 0), ("Haupt", "modus", "Tabelle", 8): (40, 13, 0),
    ("Haupt", "modus", "Tabelle", 55): (40, 21, 0), ("Haupt", "wechsel", "Tabelle", 8): (40, 22, 0), ("Haupt", "wechsel", "Tabelle", 55): (40, 22, 0),
    ("Hold-out", "mix", "Tabelle", 8): (40, 36, 0), ("Hold-out", "mix", "Tabelle", 55): (40, 38, 0), ("Hold-out", "modus", "Tabelle", 8): (40, 19, 0), ("Hold-out", "modus", "Tabelle", 55): (40, 15, 0),
    ("Hold-out", "wechsel", "Tabelle", 8): (40, 16, 0), ("Hold-out", "wechsel", "Tabelle", 55): (40, 25, 0),
    ("Haupt", "det", "Baum5", 8): (27, 1, 0), ("Hold-out", "det", "Baum5", 8): (32, 0, 0), ("Haupt", "det", "Baum3", 8): (9, 1, 0), ("Hold-out", "det", "Baum3", 8): (18, 5, 0),
    ("Haupt", "mix", "Baum5", 8): (26, 23, 0), ("Haupt", "mix", "Baum5", 55): (25, 25, 0), ("Hold-out", "mix", "Baum5", 8): (27, 24, 0), ("Hold-out", "mix", "Baum5", 55): (29, 28, 0),
    ("Haupt", "modus", "Baum5", 8): (22, 12, 0), ("Haupt", "modus", "Baum5", 55): (24, 17, 0), ("Hold-out", "modus", "Baum5", 8): (26, 14, 0), ("Hold-out", "modus", "Baum5", 55): (25, 16, 0),
}


@pytest.mark.parametrize("schluessel", list(ZAEHLUNG))
def test_regret_0_mit_abweichung_und_mit_echtem_fehler(schluessel):
    menge, experte, lerner, n = schluessel
    z = ev.zaehlung_bei_n(ev.punkte_bei_n(paare(0, menge), experte, lerner, n))
    assert (z["regret_null"], z["null_mit_abweichung"], z["null_mit_fehler"]) == ZAEHLUNG[schluessel]


def test_tabelle_hat_in_keinem_labyrinth_einen_echten_fehler_und_baeume_nie_bei_regret_0():
    for menge in MENGEN:
        for experte in EXPERTEN:
            for n in (8, 55):
                z = ev.zaehlung_bei_n(ev.punkte_bei_n(paare(0, menge), experte, "Tabelle", n))
                assert z["mit_fehler"] == 0, (menge, experte, n)
                for lerner in ("Baum3", "Baum5"):
                    zb = ev.zaehlung_bei_n(ev.punkte_bei_n(paare(0, menge), experte, lerner, n))
                    assert zb["null_mit_fehler"] == 0 and zb["mit_fehler"] > 0, (menge, experte, lerner, n)


def test_das_falsche_mass_zaehlt_auf_dem_pfad_des_det_experten_fehler_wo_keiner_ist():
    """Tabelle, mix-Experte: echter Fehler in 0 von 40 Labyrinthen, das falsche Maß (Besuche des det-Experten) zählt Fehler in 24 (N = 8, beide Mengen) und in 4 (Haupt) bzw. 6 (Hold-out) bei N = 55."""
    erwartet = {("Haupt", 8): 24, ("Hold-out", 8): 24, ("Haupt", 55): 4, ("Hold-out", 55): 6}
    for (menge, n), anzahl in erwartet.items():
        falsch = 0
        for seed, inst in paare(0, menge):
            laeufe = X.experten_laeufe(inst, "mix", seed, n)
            politik, p = A.punkt(inst, [x for l in laeufe for x in l], n, "Tabelle")
            assert not p.mit_fehler
            falsch += A.fehler_auf_det_pfad(inst, politik) > 1e-9
        assert falsch == anzahl, (menge, n)


# --- Mit Rutschen ----------------------------------------------------------------------------------------------------------------------------

TABELLE_10 = {  # (Menge, Experte): Regret-Reihe der Tabelle bei 10 % Rutschen
    ("Haupt", "det"): "11,39 5,05 3,12 1,25 0,33", ("Haupt", "mix"): "9,94 5,39 2,90 1,24 0,32", ("Haupt", "modus"): "11,55 5,02 3,07 1,32 0,31", ("Haupt", "wechsel"): "9,94 5,18 2,85 1,21 0,32",
    ("Hold-out", "det"): "14,48 4,73 3,11 1,34 0,31", ("Hold-out", "mix"): "14,13 5,15 2,94 1,17 0,36", ("Hold-out", "modus"): "14,20 4,68 3,02 1,38 0,31", ("Hold-out", "wechsel"): "14,03 5,12 2,88 1,20 0,36",
}


def test_mit_10_prozent_rutschen_faellt_die_tabelle_bei_jedem_experten_in_beiden_mengen():
    for (menge, experte), erwartet in TABELLE_10.items():
        z = reihe(10, menge, experte, "Tabelle")
        assert regrets(z) == erwartet and ev.art_der_kurve(z) == "faellt", (menge, experte)


def test_mit_10_prozent_rutschen_fallen_1nn_mischer_mittler_und_die_baeume_bleiben_flach():
    for menge in MENGEN:
        for experte in EXPERTEN:
            for lerner in ("1-NN", "Mischer", "Mittler"):
                assert ev.art_der_kurve(reihe(10, menge, experte, lerner)) == "faellt", (menge, experte, lerner)
            for lerner in ("Baum3", "Baum5"):
                assert ev.art_der_kurve(reihe(10, menge, experte, lerner)) == "flach", (menge, experte, lerner)


def test_mit_10_prozent_rutschen_haben_nur_wenige_felder_zwei_etiketten():
    for menge, grenze in (("Haupt", 1.6), ("Hold-out", 0.8)):
        for experte in EXPERTEN:
            anteil = max(100 * x["widerspruch"] for x in reihe(10, menge, experte, "Tabelle"))
            assert anteil <= grenze + 1e-9, (menge, experte)
    assert max(100 * x["widerspruch"] for x in reihe(10, "Haupt", "det", "Tabelle")) == 0.0          # det: nie zwei Etiketten (Experte wählt immer dieselbe Richtung)


def test_mit_10_prozent_rutschen_wird_baum_mit_mischen_beim_det_und_modus_experten_fallend_bei_mix_und_wechsel_uneinheitlich():
    for experte in ("det", "modus"):
        assert {ev.art_der_kurve(reihe(10, m, experte, "Baum5-Mischer")) for m in MENGEN} == {"faellt"}, experte
    for experte in ("mix", "wechsel"):
        assert len({ev.art_der_kurve(reihe(10, m, experte, "Baum5-Mischer")) for m in MENGEN}) == 2, experte


# --- Säule -----------------------------------------------------------------------------------------------------------------------------------

def test_saeule_zahlen():
    inst = SA.baue_saeule()
    erwartet = {2: 21.0, 4: 15.75, 6: 13.125, 8: 11.484375, 10: 10.3359375}
    for n, regret in erwartet.items():
        assert SA.erwarteter_regret(inst, "Mittler", n) == pytest.approx(regret, abs=1e-9)
        assert SA.erwarteter_regret(inst, "Tabelle", n) == pytest.approx(0.0, abs=1e-9) and SA.erwarteter_regret(inst, "Mischer", n) == pytest.approx(0.0, abs=1e-9)
        assert float(SA.erwarteter_regret_mittler_formel(n)) == regret
    assert all(SA.erwarteter_regret(inst, "Mittler", n) == pytest.approx(0.0, abs=1e-9) for n in (1, 3, 5, 7, 9))
    assert SA.REGRET_STEHEN == 42 and SA.RUECKGABE_EXPERTE == 2 and SA.HORIZONT == 40


# --- DAgger ----------------------------------------------------------------------------------------------------------------------------------

DAGGER = {  # (Menge, Rutschen, Lerner): {Verfahren: (Regret-Reihe über Runden 0, 1, 2, 5, 10, Ausfälle)}
    ("Haupt", 0, "Tabelle"): {"dagger_det": ("0,00 0,00 0,00 0,00 0,00", [0, 0, 0, 0, 0]), "dagger_mix": ("0,00 27,69 19,05 5,65 3,40", [0, 31, 27, 10, 7]),
                              "klonen_det": ("0,00 0,00 0,00 0,00 0,00", [0, 0, 0, 0, 0]), "klonen_mix": ("0,00 0,00 0,00 0,00 0,00", [0, 0, 0, 0, 0])},
    ("Hold-out", 0, "Tabelle"): {"dagger_det": ("0,00 0,00 0,00 0,00 0,00", [0, 0, 0, 0, 0]), "dagger_mix": ("0,00 29,28 22,10 6,30 1,41", [0, 34, 29, 9, 4]),
                                 "klonen_det": ("0,00 0,00 0,00 0,00 0,00", [0, 0, 0, 0, 0]), "klonen_mix": ("0,00 0,00 0,00 0,00 0,00", [0, 0, 0, 0, 0])},
    ("Haupt", 0, "Baum5"): {"dagger_det": ("23,25 8,85 10,65 5,40 0,00", [13, 5, 6, 3, 0]), "dagger_mix": ("34,20 35,85 37,65 28,80 19,80", [19, 20, 21, 16, 11]),
                            "klonen_det": ("23,25 23,25 23,25 23,25 23,25", [13, 13, 13, 13, 13]), "klonen_mix": ("34,20 32,30 28,80 30,60 30,60", [19, 18, 16, 17, 17])},
    ("Hold-out", 0, "Baum5"): {"dagger_det": ("14,40 5,40 5,40 1,80 1,80", [8, 3, 3, 1, 1]), "dagger_mix": ("30,55 34,20 32,40 23,40 12,55", [17, 19, 18, 13, 7]),
                               "klonen_det": ("14,40 14,40 14,40 14,40 14,40", [8, 8, 8, 8, 8]), "klonen_mix": ("30,55 27,00 28,80 18,00 21,55", [17, 15, 16, 10, 12])},
    ("Haupt", 10, "Tabelle"): {"dagger_det": ("11,39 8,29 7,71 4,91 2,57", [35, 27, 23, 15, 4]), "dagger_mix": ("9,94 9,14 6,51 4,62 2,56", [35, 31, 26, 17, 5]),
                               "klonen_det": ("11,39 6,10 5,05 3,74 2,39", [35, 29, 20, 5, 1]), "klonen_mix": ("9,94 5,92 5,39 3,68 2,31", [35, 27, 21, 6, 0])},
    ("Hold-out", 10, "Tabelle"): {"dagger_det": ("14,48 11,12 8,69 5,03 3,11", [38, 32, 30, 18, 5]), "dagger_mix": ("14,13 11,03 8,54 5,41 3,47", [38, 34, 30, 17, 9]),
                                  "klonen_det": ("14,48 5,90 4,73 3,60 2,54", [38, 26, 13, 6, 2]), "klonen_mix": ("14,13 6,24 5,15 3,62 2,25", [38, 28, 22, 7, 1])},
}


@functools.lru_cache(maxsize=None)
def dagger_zeilen(menge, rutschen, lerner):
    return {z["verfahren"]: z for z in A.dagger_tabelle(paare(rutschen, menge), lerner)}


@pytest.mark.parametrize("schluessel", list(DAGGER))
def test_dagger_tabellen(schluessel):
    zeilen = dagger_zeilen(*schluessel)
    for verfahren, (reihe_erwartet, ausfall) in DAGGER[schluessel].items():
        assert " ".join(Z(x) for x in zeilen[verfahren]["regret"]) == reihe_erwartet and zeilen[verfahren]["ausfall"] == ausfall, (schluessel, verfahren)


def test_dagger_mix_beschriftung_luecken_ohne_rutschen():
    """Tabelle, ohne Rutschen: Anteil der Besuche des Lerners auf Feldern ohne Beschriftung in den Runden 0, 1, 2, 5, 10; Labyrinthe mit Regret über 0,001 und davon die mit solchen Besuchen."""
    erwartet = {"Haupt": (["0,0 %", "50,8 %", "40,2 %", "13,5 %", "9,0 %"], [0, 33, 29, 17, 10]), "Hold-out": (["0,0 %", "55,6 %", "45,1 %", "14,1 %", "4,1 %"], [0, 35, 33, 15, 4])}
    for menge, (anteil, positiv) in erwartet.items():
        z = dagger_zeilen(menge, 0, "Tabelle")
        assert [ev.prozent(x) for x in z["dagger_mix"]["anteil"]] == anteil and z["dagger_mix"]["positiv"] == positiv and z["dagger_mix"]["positiv_mit_luecke"] == positiv
        assert z["dagger_det"]["anteil"] == [0.0] * 5 and z["dagger_det"]["positiv"] == [0] * 5


def test_dagger_runde_0_mit_det_beschriftung_ist_die_zahl_aus_stueck_3_fuer_den_baum():
    """Demo „DAgger“ (README): Baum Tiefe 5, ohne Rutschen, Regret 23,25 → 8,85 → 10,65 → 5,40 → 0,00, Ausfälle 13 → 5 → 6 → 3 → 0: dieselben Zahlen (ohne Rutschen unabhängig vom Zufallsstrom der Läufe)."""
    z = dagger_zeilen("Haupt", 0, "Baum5")["dagger_det"]
    assert [Z(x) for x in z["regret"]] == ["23,25", "8,85", "10,65", "5,40", "0,00"] and z["ausfall"] == [13, 5, 6, 3, 0]


# --- Standardfall und Presets --------------------------------------------------------------------------------------------------------------

def test_standardfall_und_presets_der_app():
    def analyse(name):
        p = C.PRESETS[name]
        return ev.analysiere(ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["experte"], p["n"], p["lerner"]))
    a = analyse("Standardfall: Mix-Experte, Tabelle")
    assert (a.punkt.felder, a.punkt.widerspruch, Z(a.punkt.regret), Z(a.punkt.abweichung), Z(a.punkt.fehler), a.inst.lab.n_zustaende) == (37, 8, "0,00", "4,00", "0,00", 83)
    assert X.anzahl_gleichstaende(a.inst) == 39 and X.gleichstaende_auf_pfad(a.inst) == 7
    a = analyse("Der Baum stolpert: Modus-Experte")
    assert (a.punkt.felder, Z(a.punkt.regret), Z(a.punkt.abweichung), Z(a.punkt.fehler)) == (33, "72,00", "75,00", "75,00")
    assert [Z(x.regret) for x in a.kurve] == ["0,00", "72,00", "0,00", "72,00", "72,00"]              # ein einzelnes Labyrinth: nicht monoton
    a = analyse("Baum mit Mischen: Modus-Experte")
    assert (Z(a.punkt.regret), Z(a.punkt.abweichung), Z(a.punkt.fehler)) == ("8,70", "11,81", "9,24")
    a = analyse("Mit Rutschen: wenige Gleichstände")
    assert (Z(a.punkt.regret), X.anzahl_gleichstaende(a.inst)) == ("2,09", 1) and [Z(x.regret) for x in a.kurve] == ["28,01", "5,62", "2,09", "0,70", "0,08"]


# --- Nachprüfung durch eine unabhängige Aussagenprüfung --------------------------------------------------------------------------------------
# Neue Zahlen der README: Ziehungen je Lauf, ein Gegenbeispiel zum Mittler außerhalb der 80 festen Labyrinthe, Verläufe der Bäume.

class _ZaehlendeQuelle(vge_rng.SplitMix64):
    """SplitMix64, der die Ziehungen zählt (jede Zufallszahl ruft `next_u64` genau einmal auf)."""
    def __init__(self, seed):
        super().__init__(seed)
        self.gezogen = 0

    def next_u64(self):
        self.gezogen += 1
        return super().next_u64()


def test_die_experten_verbrauchen_je_lauf_verschieden_viele_zufallszahlen():
    """det und modus: ein Modus + eine Ziehung je Schritt (Übergang), mix und wechsel: ein Modus + zwei Ziehungen je Schritt. Seed 100000, ohne Rutschen: 18 Schritte, also 19, 19, 37, 37."""
    for seed in C.SWEEP_SEEDS[:10]:
        inst = X.baue_instanz(10, 22, seed, 0)
        for typ, je_schritt in (("det", 1), ("modus", 1), ("mix", 2), ("wechsel", 2)):
            rng = _ZaehlendeQuelle(seed + C.DEMO_SEED_VERSATZ)
            lauf = X.experten_lauf(inst, typ, rng)
            assert rng.gezogen == 1 + je_schritt * len(lauf), (seed, typ)
    inst = X.baue_instanz(10, 22, 100000, 0)
    gezogen = {}
    for typ in EXPERTEN:
        rng = _ZaehlendeQuelle(100000 + C.DEMO_SEED_VERSATZ)
        assert len(X.experten_lauf(inst, typ, rng)) == 18, typ
        gezogen[typ] = rng.gezogen
    assert gezogen == {"det": 19, "mix": 37, "modus": 19, "wechsel": 37}


def test_der_mittler_scheitert_in_anderen_labyrinthen_am_nullvektor_aber_nicht_in_den_80_festen():
    """Gegenbeispiel: Seed 500495 (10 × 10, 22 %, ohne Rutschen), mix-Experte, Mittler, N = 4: Regret 70,00, ein Feld mit ausgeglichenen Etiketten.
    In den 80 festen Labyrinthen kommt das nicht vor (Nullvektoren 0, test oben); der Seed gehört keiner der beiden Mengen an."""
    assert 500495 not in C.SWEEP_SEEDS and 500495 not in C.HOLDOUT_SEEDS
    a = ev.analysiere(ev.Settings(10, 22, 500495, 0, C.EXPERTEN_REGLER.index("mix"), 4, C.LERNER_KURZ.index("Mittler")))
    assert Z(a.punkt.regret) == "70,00" and a.punkt.nullvektoren == 1
    assert Z(ev.analysiere(ev.Settings(10, 22, 500495, 0, C.EXPERTEN_REGLER.index("mix"), 4, C.LERNER_KURZ.index("Tabelle"))).punkt.regret) == "0,00"


def test_baum5_mix_sinkt_bleibt_aber_ueber_der_haelfte_und_modus_ist_nicht_monoton():
    """Einstufung „flach“ heißt: N = 55 liegt zwischen der Hälfte und dem 1,5-fachen von N = 1; die Verläufe dazwischen sind nicht monoton (modus: Maximum bei N = 21 bzw. N = 3)."""
    for menge in MENGEN:
        z = [x["regret"] for x in reihe(0, menge, "mix", "Baum5")]
        assert 0.5 * z[0] < z[-1] < z[0], menge
        m = [x["regret"] for x in reihe(0, menge, "modus", "Baum5")]
        assert max(m) > m[-1] and m[-1] > 1.5 * m[0], menge
    assert [int(np.argmax([x["regret"] for x in reihe(0, menge, "modus", "Baum5")])) for menge in MENGEN] == [3, 1]
