"""Kern gegen Handrechnung und unabhängige Gegenproben (DEMO-PLAYBOOK §1b): die Säule mit Brüchen, ein offenes 3 × 3-Raster, die Menge der optimalen Richtungen gegen eine Breitensuche,
die Zahl optimaler Wege gegen eine Aufzählung aller Aktionsfolgen, der Mittler gegen die Geometrie, der Mischer und der Baum mit Mischen an einem Gang."""

import itertools
from collections import deque
from fractions import Fraction
from math import comb

import numpy as np
import pytest

import bewertung as B
import vge_algorithm as A
import vge_experte as X
import vge_saeule as SA
from labyrinth import NORD, OST, SUED, WEST, aus_waenden, ziehe_wand
from vge_lerner import baum_haeufigkeit, lerne_vge, mittler_aktion, nullvektoren, zaehler

RICHTUNG = {NORD: (-1, 0), OST: (0, 1), SUED: (1, 0), WEST: (0, -1)}


# --- Die Säule von Hand ------------------------------------------------------------------------------------------------------------------------

def test_die_saeule_hat_22_felder_und_am_start_sind_osten_und_westen_optimal():
    inst = SA.baue_saeule()
    assert inst.lab.n_zustaende == 22 and inst.lab.zellen[inst.lab.start] == (4, 2) and inst.lab.zellen[inst.lab.ziel] == (0, 2)
    assert inst.mengen[inst.lab.start] == (OST, WEST)               # Norden ist blockiert (Regal bei (3,2)), Süden ist der Rand
    mit = {inst.lab.zellen[s]: m for s, m in enumerate(inst.mengen) if len(m) >= 2}
    assert len(mit) == 9                                            # von Hand: je vier Felder links und rechts der Säule (Norden oder Osten bzw. Westen), dazu der Start
    assert [z for z, m in mit.items() if set(m) == {OST, WEST}] == [(4, 2)]      # gegenüberliegende Richtungen: nur am Start


def test_die_beiden_wege_der_saeule_sind_je_acht_schritte_und_die_rueckgabe_ist_zwei():
    inst = SA.baue_saeule()
    rechts = [a for _s, a in SA.weg(inst, "A")]
    links = [a for _s, a in SA.weg(inst, "B")]
    assert rechts == [OST, OST, NORD, NORD, NORD, NORD, WEST, WEST]
    assert links == [WEST, WEST, NORD, NORD, OST, OST, NORD, NORD]
    assert B.rueckgabe(inst.lab, inst.experte, SA.HORIZONT) == pytest.approx(float(7 * Fraction(-1) + 9)) == pytest.approx(2.0)
    assert SA.RUECKGABE_EXPERTE == 2 and SA.REGRET_STEHEN == 42 == 2 - (-40)


@pytest.mark.parametrize("n", range(2, 11, 2))
def test_der_mittler_bleibt_bei_ausgeglichenen_etiketten_stehen_regret_42(n):
    inst = SA.baue_saeule()
    daten = SA.daten(inst, n, n // 2)
    z = zaehler(inst.lab, daten)[inst.lab.start]
    assert z[OST] == z[WEST] == n // 2 and z[NORD] == z[SUED] == 0           # von Hand: je N/2 Etiketten Osten und Westen
    assert mittler_aktion(z) == NORD                                          # Nullvektor: kleinster Index
    politik = lerne_vge(inst.lab, daten, "Mittler")
    assert politik[inst.lab.start].argmax() == NORD
    # Norden am Start läuft gegen das Regal: der Roboter bleibt in allen 40 Schritten stehen, Rückgabe 40 · (-1)
    assert B.rueckgabe(inst.lab, politik, SA.HORIZONT) == pytest.approx(-40.0)
    assert SA.regret(inst, "Mittler", n, n // 2) == pytest.approx(2 - (-40))


@pytest.mark.parametrize("n", range(1, 11))
def test_tabelle_und_mischer_haben_in_der_saeule_bei_jedem_k_regret_0_der_mittler_nur_bei_ausgeglichenen_etiketten(n):
    inst = SA.baue_saeule()
    for k in range(n + 1):
        assert SA.regret(inst, "Tabelle", n, k) == pytest.approx(0.0, abs=1e-9), (n, k)
        assert SA.regret(inst, "Mischer", n, k) == pytest.approx(0.0, abs=1e-9), (n, k)
        assert SA.regret(inst, "1-NN", n, k) == pytest.approx(0.0, abs=1e-9), (n, k)
        erwartet = 42.0 if 2 * k == n else 0.0
        assert SA.regret(inst, "Mittler", n, k) == pytest.approx(erwartet, abs=1e-9), (n, k)


def test_die_tabelle_waehlt_bei_gleichstand_osten_und_geht_rechts_herum():
    inst = SA.baue_saeule()
    politik = lerne_vge(inst.lab, SA.daten(inst, 4, 2), "Tabelle")
    assert politik[inst.lab.start].argmax() == OST                            # Gleichstand der Etiketten: kleinster Index, Osten (1) vor Westen (3)


@pytest.mark.parametrize("n,erwartet", ((2, Fraction(21)), (4, Fraction(63, 4)), (6, Fraction(105, 8))))
def test_erwarteter_regret_des_mittlers_mit_bruechen_von_hand(n, erwartet):
    # 42 · C(N, N/2) / 2^N: N = 2: 42 · 2/4 = 21; N = 4: 42 · 6/16 = 63/4 = 15,75; N = 6: 42 · 20/64 = 105/8 = 13,125
    inst = SA.baue_saeule()
    ueber_k = sum(Fraction(comb(n, k), 2 ** n) * Fraction(round(SA.regret(inst, "Mittler", n, k))) for k in range(n + 1))
    assert ueber_k == erwartet == SA.erwarteter_regret_mittler_formel(n)
    assert SA.erwarteter_regret(inst, "Mittler", n) == pytest.approx(float(erwartet))


def test_erwarteter_regret_der_formel_gilt_fuer_jedes_n_bis_10():
    inst = SA.baue_saeule()
    for n in range(1, 11):
        formel = SA.erwarteter_regret_mittler_formel(n)
        assert formel == (Fraction(0) if n % 2 else 42 * Fraction(comb(n, n // 2), 2 ** n))
        assert SA.erwarteter_regret(inst, "Mittler", n) == pytest.approx(float(formel))
        assert sum(SA.wahrscheinlichkeit(n, k) for k in range(n + 1)) == 1


# --- Offenes 3 x 3-Raster von Hand -------------------------------------------------------------------------------------------------------------

def test_offenes_raster_3x3_gleichstaende_und_wege_von_hand():
    """Start (2,0), Ziel (0,2): Auf den vier Feldern (1,0), (1,1), (2,0), (2,1) sind Norden und Osten optimal; es gibt C(4,2) = 6 kürzeste Wege."""
    inst = X.instanz_aus_labyrinth(aus_waenden(np.zeros((3, 3), dtype=bool), 0.0), 12)
    lab = inst.lab
    mit_gleichstand = {lab.zellen[s] for s in range(lab.n_zustaende) if len(inst.mengen[s]) >= 2}
    assert mit_gleichstand == {(1, 0), (1, 1), (2, 0), (2, 1)}
    assert all(inst.mengen[s] == (NORD, OST) for s in range(lab.n_zustaende) if lab.zellen[s] in mit_gleichstand)
    assert X.anzahl_gleichstaende(inst) == 4 and X.anzahl_optimaler_wege(inst) == comb(4, 2) == 6
    assert X.gleichstaende_auf_pfad(inst) == 2            # der det-Weg (Norden, Norden, Osten, Osten) betritt (2,0) und (1,0); (2,1) und (1,1) betritt er nicht
    assert X.gegenueberliegende_gleichstaende(inst) == 0


def test_gegenueberliegende_gleichstaende_im_labyrinth_mit_zwei_gleich_langen_wegen():
    inst = SA.baue_saeule()
    assert X.gegenueberliegende_gleichstaende(inst) == 1 and X.gegenueberliegende_gleichstaende(inst, nur_band=True) == 1     # nur der Start: Osten und Westen
    # von Hand: je Seite Westen, Westen, Norden, Norden (erzwungen), dann von (2,0) zwei Norden und zwei Osten in beliebiger Reihenfolge: C(4,2) = 6; zwei Seiten: 12
    assert X.anzahl_optimaler_wege(inst) == 2 * comb(4, 2) == 12


# --- Orakel: A*(s) und die Zahl der Wege gegen unabhängige Rechnungen ---------------------------------------------------------------------------

def _abstaende_zum_ziel(wand, ziel):
    """Breitensuche vom Ziel über alle freien Zellen; Abstand in Schritten."""
    zeilen, spalten = wand.shape
    abstand = {ziel: 0}
    schlange = deque([ziel])
    while schlange:
        r, c = schlange.popleft()
        for dr, dc in RICHTUNG.values():
            t = (r + dr, c + dc)
            if 0 <= t[0] < zeilen and 0 <= t[1] < spalten and not wand[t] and t not in abstand:
                abstand[t] = abstand[(r, c)] + 1
                schlange.append(t)
    return abstand


@pytest.mark.parametrize("seed", range(100000, 100012))
def test_die_menge_der_optimalen_richtungen_ohne_rutschen_ist_die_menge_der_richtungen_die_den_abstand_verkleinern(seed):
    inst = X.baue_instanz(10, 22, seed, 0)
    lab = inst.lab
    abstand = _abstaende_zum_ziel(lab.wand, lab.zellen[lab.ziel])
    for s, (r, c) in enumerate(lab.zellen):
        if s == lab.ziel:
            assert inst.mengen[s] == ()
            continue
        erwartet = tuple(a for a in range(4) if abstand.get((r + RICHTUNG[a][0], c + RICHTUNG[a][1]), 10 ** 9) == abstand[(r, c)] - 1)
        assert inst.mengen[s] == erwartet, (seed, (r, c))


def _wege_durch_aufzaehlung(lab, laenge):
    """Zahl der Aktionsfolgen der Länge `laenge`, die vom Start das Ziel erreichen (Wand und Rand: stehen bleiben). Folgen der kürzesten Länge sind genau die kürzesten Wege."""
    ziel = lab.zellen[lab.ziel]
    index = {z: i for i, z in enumerate(lab.zellen)}
    anzahl = 0
    for folge in itertools.product(range(4), repeat=laenge):
        s = lab.zellen[lab.start]
        for a in folge:
            t = (s[0] + RICHTUNG[a][0], s[1] + RICHTUNG[a][1])
            s = t if t in index else s
        anzahl += s == ziel
    return anzahl


@pytest.mark.parametrize("groesse,regal,seed", ((4, 10, 1), (4, 25, 422), (5, 15, 3), (5, 22, 7)))
def test_die_zahl_optimaler_wege_stimmt_mit_der_aufzaehlung_aller_aktionsfolgen(groesse, regal, seed):
    wand = ziehe_wand(groesse, groesse, seed, regal / 100.0)
    inst = X.instanz_aus_labyrinth(aus_waenden(wand, 0.0), 40)
    abstand = _abstaende_zum_ziel(wand, (0, groesse - 1))[(groesse - 1, 0)]
    # Die Folgen genau der Länge „Abstand“, die das Ziel erreichen, sind kürzeste Wege: Sie können nicht stehenbleiben (sonst wäre der Weg kürzer als der Abstand)
    assert _wege_durch_aufzaehlung(inst.lab, abstand) == X.anzahl_optimaler_wege(inst)


def test_die_zahl_der_wege_ist_nur_ohne_rutschen_definiert():
    with pytest.raises(ValueError):
        X.anzahl_optimaler_wege(X.baue_instanz(6, 22, 100000, 10))


# --- Die Läufe der Experten ---------------------------------------------------------------------------------------------------------------------

def test_der_det_experte_laeuft_ohne_rutschen_genau_einen_kuerzesten_weg_die_anderen_sind_optimale_wege():
    inst = X.baue_instanz(10, 22, 100003, 0)
    abstand = _abstaende_zum_ziel(inst.lab.wand, inst.lab.zellen[inst.lab.ziel])
    start = inst.lab.zellen[inst.lab.start]
    for typ in ("det", "mix", "modus", "wechsel"):
        for lauf in X.experten_laeufe(inst, typ, 100003, 6):
            assert len(lauf) == abstand[start] and lauf[0][0] == inst.lab.start
            assert [abstand[inst.lab.zellen[s]] for s, _a in lauf] == list(range(abstand[start], 0, -1))      # jeder Schritt verkleinert den Abstand um 1
    assert len({tuple(l) for l in X.experten_laeufe(inst, "det", 100003, 6)}) == 1
    assert len({tuple(l) for l in X.experten_laeufe(inst, "mix", 100003, 12)}) > 1


def test_modus_a_ist_der_det_experte_und_modus_b_waehlt_die_umgekehrte_rangfolge():
    inst = X.baue_instanz(10, 22, 100003, 0)
    assert all(X.waehle(m, "A") == inst.aktion[s] for s, m in enumerate(inst.mengen) if m)
    assert X.waehle((NORD, OST, SUED), "B") == SUED and X.waehle((NORD, OST), "B") == OST and X.waehle((NORD, WEST), "B") == WEST and X.waehle((OST, SUED), "A") == OST
    with pytest.raises(ValueError):
        X.waehle((), "A")


# --- Maße ---------------------------------------------------------------------------------------------------------------------------------------

def test_masse_und_auswertung_stimmen_mit_bewertung_ueberein():
    for seed, p in ((100001, 0), (100002, 10), (100004, 20)):
        inst = X.baue_instanz(10, 22, seed, p)
        laeufe = X.experten_laeufe(inst, "mix", seed, 5)
        for name in ("Tabelle", "1-NN", "Baum3", "Mischer", "Mittler", "Baum5-Mischer"):
            politik = lerne_vge(inst.lab, [x for l in laeufe for x in l], name)
            regret, abw, fehler = A.masse(inst, politik)
            bew = B.bewerte(inst.lab, politik, inst.aktion, inst.experte, inst.T)
            assert regret == bew.regret and 0.0 <= fehler <= abw + 1e-12
            besuche = B.vor_dem_ziel(inst.lab, politik, inst.T)
            nicht_det = 1.0 - politik[np.arange(inst.lab.n_zustaende), inst.aktion]
            nicht_det[inst.lab.ziel] = 0.0
            assert abw == pytest.approx(float(besuche @ nicht_det))


def test_abweichung_und_fehler_an_der_saeule_von_hand():
    """Daten nur vom Weg links herum (k = N): Die Tabelle läuft links herum. Der det-Experte geht rechts herum (Osten am Start): Die Tabelle weicht am Start ab (Westen), das ist optimal, also kein Fehler."""
    inst = SA.baue_saeule()
    politik = lerne_vge(inst.lab, SA.daten(inst, 3, 3), "Tabelle")
    regret, abw, fehler = A.masse(inst, politik)
    assert regret == pytest.approx(0.0, abs=1e-9) and fehler == pytest.approx(0.0, abs=1e-12)
    # Von Hand: Auf dem Weg links herum (Westen, Westen, Norden, Norden, Osten, Osten, Norden, Norden) weicht die Tabelle von a*(s) des det-Experten (kleinster Index unter den optimalen) an drei Feldern ab:
    # am Start (4,2) Westen statt Osten, auf (2,0) Osten statt Norden und auf (2,1) Osten statt Norden (dort sind Norden und Osten gleich weit vom Ziel). Jedes Feld wird einmal betreten.
    assert abw == pytest.approx(3.0)


# --- Lerner: Mittler gegen die Geometrie, Mischer und Baum mit Mischen an einem Gang ------------------------------------------------------------

def test_der_mittler_ist_der_auf_die_naechste_richtung_gerundete_mittelwert_der_pfeile():
    rng = np.random.default_rng(0)
    for _ in range(500):
        z = rng.integers(0, 5, size=4).astype(float)
        if z.sum() == 0:
            continue
        summe = sum(z[a] * np.array(RICHTUNG[a]) for a in range(4))                  # Summe der Richtungspfeile (ganze Zahlen, exakt)
        punkte = [int(summe @ np.array(RICHTUNG[a])) for a in range(4)]               # Skalarprodukt mit jeder Richtung: größtes = nächste Richtung
        assert mittler_aktion(z) == int(np.argmax(punkte))
        assert (summe == 0).all() == (mittler_aktion(z) == NORD and max(punkte) == 0)


def test_der_mittler_von_hand_an_drei_faellen():
    assert mittler_aktion(np.array([2.0, 1.0, 0.0, 0.0])) == NORD                    # Netto N 2, O 1
    assert mittler_aktion(np.array([1.0, 2.0, 0.0, 1.0])) == NORD                    # Pfeilsumme (−1, 1): Norden und Osten gleich weit, kleinster Index
    assert mittler_aktion(np.array([0.0, 3.0, 1.0, 0.0])) == OST                     # Pfeilsumme (1, 3): Osten am nächsten
    z = np.array([[0.0, 2.0, 0.0, 2.0]])
    assert mittler_aktion(z[0]) == NORD and nullvektoren(SA.baue_saeule().lab, [(0, OST), (0, WEST)]) == 1


def test_der_mittler_waehlt_ein_vorkommendes_etikett_ausser_beim_nullvektor():
    rng = np.random.default_rng(1)
    for _ in range(500):
        z = rng.integers(0, 4, size=4).astype(float)
        if z.sum() == 0:
            continue
        a = mittler_aktion(z)
        if (z - z[[2, 3, 0, 1]] == 0).all():
            assert a == NORD
        else:
            assert z[a] > 0


@pytest.fixture
def gang_daten(gang):
    """Gang aus vier Feldern (0 bis 3, Ziel 3): auf Feld 0 zweimal Osten und einmal Westen, auf den Feldern 1 und 2 je einmal Osten."""
    return gang, [(0, OST), (0, OST), (0, WEST), (1, OST), (2, OST)]


def test_der_mischer_gibt_die_haeufigkeit_der_etiketten_aus(gang_daten):
    lab, daten = gang_daten
    politik = lerne_vge(lab, daten, "Mischer")
    assert politik[0] == pytest.approx([0, 2 / 3, 0, 1 / 3]) and politik[1] == pytest.approx([0, 1, 0, 0])
    assert politik[3] == pytest.approx([0.25] * 4)                                    # Ziel: nie beschriftet
    assert lerne_vge(lab, daten, "Tabelle")[0].argmax() == OST


def test_der_baum_mit_mischen_gibt_im_blatt_die_haeufigkeit_aus_der_baum_die_haeufigste(gang_daten):
    """Von Hand, Tiefe 1: Aufteilung bei Spalte <= 0 (gewichtetes Gini 3/5 · 4/9 = 4/15 gegen 4/5 · 3/8 = 3/10 bei Spalte <= 1). Links Osten 2/3, Westen 1/3, rechts nur Osten."""
    lab, daten = gang_daten
    X_ = lab.xy[[s for s, _a in daten]]
    y = np.array([a for _s, a in daten])
    baum = baum_haeufigkeit(X_, y, 1)
    assert baum[0] == "knoten" and baum[1] == 1 and baum[2] == 0.0
    assert baum[3][1] == pytest.approx([0, 2 / 3, 0, 1 / 3]) and baum[4][1] == pytest.approx([0, 1, 0, 0])
    politik = lerne_vge(lab, daten, "Baum1-Mischer")
    assert politik[0] == pytest.approx([0, 2 / 3, 0, 1 / 3]) and all(politik[s] == pytest.approx([0, 1, 0, 0]) for s in (1, 2, 3))
    assert lerne_vge(lab, daten, "Baum1")[0].argmax() == OST


def test_unbekannte_und_leere_lerner(gang):
    with pytest.raises(ValueError):
        lerne_vge(gang, [(0, OST)], "Orakel")
    for name in ("Tabelle", "1-NN", "Mischer", "Mittler", "Baum3", "Baum5-Mischer"):
        assert lerne_vge(gang, [], name) == pytest.approx(np.full((4, 4), 0.25)), name


# --- DAgger ---------------------------------------------------------------------------------------------------------------------------------------

def test_dagger_mit_det_beschriftung_reproduziert_die_zahlen_aus_stueck_3_fuer_den_baum_ohne_rutschen():
    """Demo „DAgger“ (README): Baum Tiefe 5, ohne Rutschen, 40 Labyrinthe, Runden 0, 1, 2, 5, 10: 23,25 → 8,85 → 10,65 → 5,40 → 0,00."""
    z = next(r for r in A.dagger_tabelle(X.feste_instanzen(10, 22, 0), "Baum5") if r["verfahren"] == "dagger_det")
    assert [f"{x:.2f}" for x in z["regret"]] == ["23.25", "8.85", "10.65", "5.40", "0.00"] and z["ausfall"] == [13, 5, 6, 3, 0]


def test_runde_0_von_dagger_ist_verhaltensklonen_mit_einem_lauf_des_experten():
    inst = X.baue_instanz(10, 22, 100003, 0)
    for beschriftung in ("det", "mix"):
        r0 = A.dagger(inst, 100003, "Baum5", beschriftung, 1)[0][0]
        k = A.lernkurve_instanz(inst, 100003, beschriftung, "Baum5", ns=(1,))[0]
        assert r0 == k.regret
