"""Orakel (ORACLE-PLAYBOOK): unabhängige Rechenwege für die Bausteine dieser Demo.

* Regret, Abweichung und echter Fehler (exakt aus den Zustandsverteilungen) gegen Monte-Carlo-Läufe des Lerners.
* Die Läufe der Experten gegen die Menge A*(s); die Politik jedes Lerners ist je Zustand eine Verteilung.
* Der Baum mit Mischen wählt im Blatt die häufigste Richtung wie der Baum.
"""

import numpy as np
import pytest

import vge_algorithm as A
import vge_constants as C
import vge_experte as X
from vge_lerner import lerne_vge
from vge_rng import SplitMix64


def _simuliere(inst, politik, n, seed):
    """n Läufe des Lerners allein: (mittlere Rückgabe, Standardfehler, Anteil der Schritte mit Aktion != a*(s), Anteil der Schritte mit Aktion nicht in A*(s)), je Schritt vor dem Ziel;
    die Anteile werden mit der Zahl der Läufe in erwartete Schritte je Lauf umgerechnet."""
    lab, rng = inst.lab, SplitMix64(seed)
    rueck, abw, fehler = [], 0, 0
    for _ in range(n):
        s, r = lab.start, 0.0
        for _t in range(inst.T):
            if s == lab.ziel:
                break
            a = rng.choice(politik[s])
            abw += a != inst.aktion[s]
            fehler += a not in inst.mengen[s]
            t = rng.choice(lab.P[s, a])
            r += 9.0 if t == lab.ziel else -1.0
            s = t
        rueck.append(r)
    return float(np.mean(rueck)), float(np.std(rueck) / np.sqrt(n)), abw / n, fehler / n


@pytest.mark.parametrize("lerner", ("Tabelle", "1-NN", "Baum3", "Mischer", "Mittler", "Baum5-Mischer"))
@pytest.mark.parametrize("rutschen", (0, 20))
def test_regret_abweichung_und_fehler_gegen_monte_carlo(lerner, rutschen):
    inst = X.baue_instanz(6, 22, 100003, rutschen)
    laeufe = X.experten_laeufe(inst, "mix", 100003, 2)
    politik = lerne_vge(inst.lab, [p for l in laeufe for p in l], lerner)
    regret, abw, fehler = A.masse(inst, politik)
    mittel, se, abw_mc, fehler_mc = _simuliere(inst, politik, 6000, 4711)
    assert abs((inst.rueckgabe_experte - regret) - mittel) <= 5 * se + 0.02, (mittel, inst.rueckgabe_experte - regret, se)
    assert abs(abw_mc - abw) <= 0.1 + 0.03 * abw, (abw_mc, abw)
    assert abs(fehler_mc - fehler) <= 0.1 + 0.03 * fehler, (fehler_mc, fehler)


def test_der_monte_carlo_vergleich_ist_nicht_leer():
    """In dem Fall oben kommen Abweichung und Fehler vor, sonst prüfte der Vergleich nur 0 gegen 0."""
    inst = X.baue_instanz(6, 22, 100003, 20)
    laeufe = X.experten_laeufe(inst, "mix", 100003, 2)
    politik = lerne_vge(inst.lab, [p for l in laeufe for p in l], "Baum3")
    regret, abw, fehler = A.masse(inst, politik)
    assert abw > 0.5 and fehler > 0.5 and regret > 1.0


@pytest.mark.parametrize("typ", C.EXPERTEN_ALLE)
def test_die_laeufe_der_experten_nutzen_nur_optimale_richtungen(typ):
    for rutschen in (0, 10):
        inst = X.baue_instanz(10, 22, 100005, rutschen)
        for lauf in X.experten_laeufe(inst, typ, 100005, 20):
            assert all(a in inst.mengen[s] for s, a in lauf) and lauf[0][0] == inst.lab.start


def test_mix_und_modus_nutzen_wirklich_mehrere_richtungen_und_det_nur_eine():
    inst = X.baue_instanz(10, 22, 100005, 0)
    gesehen = {}
    for typ in ("det", "mix", "modus", "wechsel"):
        zaehl = {}
        for lauf in X.experten_laeufe(inst, typ, 100005, 55):
            for s, a in lauf:
                zaehl.setdefault(s, set()).add(a)
        gesehen[typ] = sum(len(v) >= 2 for v in zaehl.values())
    assert gesehen["det"] == 0 and gesehen["mix"] > 3 and gesehen["modus"] > 0 and gesehen["wechsel"] > 3


def test_jede_politik_ist_eine_verteilung_je_zustand():
    inst = X.baue_instanz(10, 22, 100005, 10)
    laeufe = X.experten_laeufe(inst, "mix", 100005, 55)
    for name in C.LERNER_KURZ:
        for n in (1, 5, 55):
            politik = lerne_vge(inst.lab, [p for l in laeufe[:n] for p in l], name)
            assert politik.shape == (inst.lab.n_zustaende, 4) and np.allclose(politik.sum(axis=1), 1.0) and (politik >= 0).all(), (name, n)


def test_der_baum_mit_mischen_hat_als_haeufigste_richtung_im_blatt_die_richtung_des_baums():
    inst = X.baue_instanz(10, 22, 100007, 0)
    daten = [p for l in X.experten_laeufe(inst, "mix", 100007, 20) for p in l]
    baum = lerne_vge(inst.lab, daten, "Baum5")
    mischen = lerne_vge(inst.lab, daten, "Baum5-Mischer")
    for s in range(inst.lab.n_zustaende):
        assert mischen[s][baum[s].argmax()] == pytest.approx(mischen[s].max()), s            # die Richtung des Baums hat im Blatt die größte Häufigkeit (bei Gleichstand ist sie eine davon)
