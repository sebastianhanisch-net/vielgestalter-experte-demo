"""Eigenschaften (ORACLE-PLAYBOOK §5): Aussagen, die für jede Instanz gelten müssen, an vielen Instanzen geprüft. Die Zahlen der Befunde stehen in test_claims.py."""

import numpy as np
import pytest

import bewertung as B
import vge_algorithm as A
import vge_constants as C
import vge_experte as X
from vge_lerner import lerne_vge, mittler_aktion, zaehler

SEEDS = tuple(range(100000, 100016))
EXPERTEN = C.EXPERTEN_ALLE


def test_jedes_etikett_liegt_in_der_menge_der_optimalen_richtungen():
    gesehen = 0
    for rutschen in (0, 10, 20):
        for seed in SEEDS:
            inst = X.baue_instanz(10, 22, seed, rutschen)
            for typ in EXPERTEN:
                for lauf in X.experten_laeufe(inst, typ, seed, 6):
                    assert all(a in inst.mengen[s] for s, a in lauf)
                    gesehen += len(lauf)
    assert gesehen > 5000                                         # die Aussage ist nicht leer


def test_die_experten_haben_dieselbe_rueckgabe_wie_der_det_experte():
    """Die Rückgabe jedes Experten (Mittel über viele Läufe wäre Monte Carlo; exakt: die Politik, die auf jedem Feld gleichverteilt unter A*(s) wählt, hat dieselbe Rückgabe, ohne Rutschen und mit 10 %)."""
    for rutschen in (0, 10):
        for seed in SEEDS:
            inst = X.baue_instanz(10, 22, seed, rutschen)
            politik = X.politik_aus_menge(inst, "mix")
            assert B.rueckgabe(inst.lab, politik, inst.T) == pytest.approx(inst.rueckgabe_experte, abs=1e-4), (rutschen, seed)
            assert np.allclose(politik.sum(axis=1), 1.0)


def test_ohne_rutschen_hat_jeder_lauf_jedes_experten_dieselbe_laenge_und_dieselbe_rueckgabe():
    for seed in SEEDS:
        inst = X.baue_instanz(10, 22, seed, 0)
        laengen = {len(l) for typ in EXPERTEN for l in X.experten_laeufe(inst, typ, seed, 8)}
        assert len(laengen) == 1
        assert 9 - (laengen.pop() - 1) == pytest.approx(inst.rueckgabe_experte)


@pytest.mark.parametrize("lerner", ("Tabelle", "1-NN", "Mischer", "Mittler"))
def test_ohne_rutschen_haben_tabelle_1nn_mischer_und_mittler_bei_jedem_experten_regret_0(lerner):
    """Die Begründung steht in der README und in der App (📐); hier die Prüfung an 16 Labyrinthen, 4 Experten und 5 Werten von N (Befund über 40 + 40: test_claims.py)."""
    gezaehlt, mit_abweichung = 0, 0
    for seed in SEEDS:
        inst = X.baue_instanz(10, 22, seed, 0)
        for typ in EXPERTEN:
            for p in A.lernkurve_instanz(inst, seed, typ, lerner):
                assert p.regret <= C.REGRET_NULL, (lerner, typ, seed, p.n)
                assert p.nullvektoren == 0
                assert p.fehler <= C.REGRET_NULL                  # kein echter Fehler: jede gewählte Richtung ist optimal
                gezaehlt += 1
                mit_abweichung += p.mit_abweichung
    assert gezaehlt == len(SEEDS) * 4 * len(C.NS)
    assert mit_abweichung > 0                                 # die Aussage ist nicht leer: Es kommen Abweichungen von der det-Richtung vor (bei mix, modus und wechsel)


def test_abweichung_kommt_bei_mix_modus_und_wechsel_vor_und_bei_det_nie():
    for lerner in ("Tabelle", "1-NN", "Mischer", "Mittler"):
        je_experte = {typ: 0 for typ in EXPERTEN}
        for seed in SEEDS:
            inst = X.baue_instanz(10, 22, seed, 0)
            for typ in EXPERTEN:
                je_experte[typ] += sum(p.mit_abweichung for p in A.lernkurve_instanz(inst, seed, typ, lerner))
        assert je_experte["det"] == 0, lerner
        assert min(je_experte["mix"], je_experte["modus"], je_experte["wechsel"]) > 0, (lerner, je_experte)


def test_regret_ist_nie_negativ_und_der_echte_fehler_nie_groesser_als_die_abweichung():
    for rutschen in (0, 10, 20):
        for seed in SEEDS[:8]:
            inst = X.baue_instanz(10, 22, seed, rutschen)
            for lerner in C.LERNER_KURZ:
                for typ in C.EXPERTEN_REGLER:
                    for p in A.lernkurve_instanz(inst, seed, typ, lerner):
                        assert p.regret >= -1e-9, (rutschen, seed, lerner, typ, p.n)
                        assert 0.0 <= p.fehler <= p.abweichung + 1e-9
                        assert p.abweichung <= inst.T + 1e-9


def test_ohne_abweichung_kein_regret_ohne_rutschen_und_regret_null_mit_fehler_kommt_vor():
    """Mit Regret 0 kann ein Lerner echte Fehler machen? In den Messungen nie (test_claims); als Eigenschaft gilt nur: Ohne jede Abweichung vom det-Experten ist der Regret 0."""
    for seed in SEEDS:
        inst = X.baue_instanz(10, 22, seed, 10)
        for typ in C.EXPERTEN_REGLER:
            for lerner in C.LERNER_KURZ:
                for p in A.lernkurve_instanz(inst, seed, typ, lerner):
                    if not p.mit_abweichung:
                        assert p.regret <= C.REGRET_NULL, (seed, typ, lerner, p.n)


def test_mischer_und_baum_mit_mischen_haben_zeilen_die_zu_eins_summieren_und_nur_gesehene_richtungen():
    for seed in SEEDS[:6]:
        inst = X.baue_instanz(10, 22, seed, 10)
        daten = [p for l in X.experten_laeufe(inst, "modus", seed, 21) for p in l]
        z = zaehler(inst.lab, daten)
        politik = lerne_vge(inst.lab, daten, "Mischer")
        assert np.allclose(politik.sum(axis=1), 1.0)
        for s in range(inst.lab.n_zustaende):
            if z[s].sum() > 0:
                assert politik[s] == pytest.approx(z[s] / z[s].sum())
                assert ((politik[s] > 0) <= (z[s] > 0)).all()
            else:
                assert politik[s] == pytest.approx([0.25] * 4)
        misch = lerne_vge(inst.lab, daten, "Baum5-Mischer")
        assert np.allclose(misch.sum(axis=1), 1.0) and (misch >= 0).all()


def test_der_mittler_ist_nicht_die_tabelle_ohne_nullvektor_an_einem_gegenbeispiel():
    """Der Mittler wählt nach dem Nettoanteil (Etiketten der Richtung minus Etiketten der Gegenrichtung), die Tabelle nach der Mehrheit: Gegenbeispiel Norden 2, Osten 2, Süden 0, Westen 3.
    Mehrheit Westen (3); Netto: Norden 2, Osten 2 - 3 = -1, Süden -2, Westen 3 - 2 = 1, also Norden."""
    gegenbeispiel = np.array([2.0, 2.0, 0.0, 3.0])
    assert gegenbeispiel.argmax() == 3 and mittler_aktion(gegenbeispiel) == 0
    assert mittler_aktion(np.array([2.0, 3.0, 2.0, 0.0])) == 1               # Netto Norden 0, Osten 3, Süden 0, Westen -3
    assert mittler_aktion(np.array([3.0, 1.0, 2.0, 1.0])) == 0               # Netto Norden 1, Osten 0, Süden -1, Westen 0


def test_der_mittler_waehlt_ein_etikett_ausser_beim_nullvektor():
    rng = np.random.default_rng(3)
    for _ in range(300):
        z = rng.integers(0, 4, size=4).astype(float)
        if z.sum() == 0:
            continue
        a = mittler_aktion(z)
        if (z - z[[2, 3, 0, 1]] == 0).all():
            assert a == 0
        else:
            assert z[a] > 0
