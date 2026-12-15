"""Randfälle (DEMO-PLAYBOOK §1d): die Ecken des Reglerraums und kleine, degenerierte Eingaben."""

import itertools

import numpy as np
import pytest

import vge_algorithm as A
import vge_constants as C
import vge_evaluation as ev
import vge_experte as X
from vge_lerner import lerne_vge


@pytest.mark.parametrize("groesse,regal,rutschen,n", list(itertools.product((C.GROESSE_MIN, C.GROESSE_MAX), (C.REGAL_MIN, C.REGAL_MAX), (0, C.RUTSCHEN_MAX), (C.N_MIN, C.N_MAX))))
def test_jede_ecke_des_reglerraums_laeuft_durch(groesse, regal, rutschen, n):
    for experte, lerner in ((0, 0), (1, 5), (2, 6), (2, 3)):
        a = ev.analysiere(ev.Settings(groesse, regal, 1, rutschen, experte, n, lerner))
        p = a.punkt
        assert np.isfinite(p.regret) and p.regret >= -1e-9 and 0.0 <= p.anteil <= 1.0 and p.paare >= p.felder >= 1 and 0.0 <= p.fehler <= p.abweichung + 1e-9
        assert len(a.kurve) == len(C.NS) and p.n == n and a.politik.shape == (a.inst.lab.n_zustaende, 4)


def test_viele_seeds_im_kleinsten_raster():
    for seed in range(60):
        for experte in (0, 1, 2):
            a = ev.analysiere(ev.Settings(C.GROESSE_MIN, 35, seed, 20, experte, 3, 5))
            assert a.inst.lab.n_zustaende >= 2 and np.isfinite(a.punkt.regret)


def test_lernkurve_mit_einer_instanz_und_einem_n():
    paare = X.feste_instanzen(6, 22, 0, seeds=(100000,))
    z = A.lernkurve(A.lernkurve_punkte(paare, "mix", "Baum3", ns=(1,)), ns=(1,))
    assert len(z) == 1 and z[0]["labyrinthe"] == 1 and z[0]["n"] == 1
    assert ev.art_der_kurve(z) in ("null", "flach")


def test_dagger_mit_einem_labyrinth_und_einer_runde():
    paare = X.feste_instanzen(6, 22, 0, seeds=(100000,))
    zeilen = A.dagger_tabelle(paare, "Tabelle", ks=(1,))
    assert [z["verfahren"] for z in zeilen] == ["dagger_det", "dagger_mix", "klonen_det", "klonen_mix"] and all(z["labyrinthe"] == 1 and len(z["regret"]) == 1 for z in zeilen)


def test_lerner_ohne_daten_waehlen_gleichverteilt():
    inst = X.baue_instanz(6, 22, 100000, 0)
    for name in C.LERNER_KURZ:
        politik = lerne_vge(inst.lab, [], name)
        assert politik == pytest.approx(np.full((inst.lab.n_zustaende, 4), 0.25)), name


def test_die_instanz_hat_immer_ein_erreichbares_ziel_und_jeder_experte_erreicht_es_ohne_rutschen():
    for seed in (0, 1, 999999):
        inst = X.baue_instanz(C.GROESSE_MAX, C.REGAL_MAX, seed, 0)
        assert inst.lab.ziel != inst.lab.start
        for typ in C.EXPERTEN_ALLE:
            lauf = X.experten_laeufe(inst, typ, seed, 1)[0]
            assert 0 < len(lauf) <= inst.T


def test_permalink_werte_ausserhalb_der_grenzen_werden_abgefangen():
    """Eine Adresse mit Werten außerhalb der Regler-Grenzen oder mit Text darf die App nicht beenden (`load_permalink_settings`)."""
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    app = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app, default_timeout=300)
    at.query_params["experte"] = "7"
    at.query_params["lerner"] = "abc"
    at.query_params["n"] = "999"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    # Werte über der Grenze werden auf die Grenze gesetzt, Text wird ignoriert (Standardwert)
    assert at.sidebar.selectbox(key="experte_select").value == C.EXPERTE_MAX and at.sidebar.selectbox(key="lerner_select").value == C.DEFAULT_LERNER
    assert at.sidebar.slider(key="n_slider").value == C.N_MAX
