"""End-to-end Smoke-Test via Streamlits AppTest: lädt app.py mit den Standardeinstellungen, klickt jeden Button, fährt jeden Regler an seine Grenzen, wählt jeden Experten und jeden Lerner
und prüft, dass kein Python-Fehler auftritt (insbesondere `StreamlitDuplicateElementId` bei mehreren `st.plotly_chart` ohne eindeutiges key= und `StreamlitAPIException` bei Reglern mit berechneten Grenzen)."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import vge_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert len(labels) >= len(C.PRESETS) + 1, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert len(labels) == 6, labels                                     # vier Regler der Seitenleiste (Kante, Regale, Rutschen, N) und die zwei der Säule
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_jeder_lerner_und_jeder_experte_der_auswahl_laeuft_durch():
    for lerner in range(C.LERNER_MIN, C.LERNER_MAX + 1):
        at = _fresh_app()
        at.sidebar.selectbox(key="lerner_select").set_value(lerner).run(timeout=TIMEOUT)
        assert not at.exception, (lerner, [str(e) for e in at.exception])
    for experte in range(C.EXPERTE_MIN, C.EXPERTE_MAX + 1):
        at = _fresh_app()
        at.sidebar.selectbox(key="experte_select").set_value(experte).run(timeout=TIMEOUT)
        assert not at.exception, (experte, [str(e) for e in at.exception])


def test_alle_regler_zugleich_am_minimum_und_am_maximum():
    """Eckfall-Matrix (DEMO-PLAYBOOK §1d): die Kombination aller Minima und aller Maxima der Seitenleiste."""
    for kante in ("min", "max"):
        at = _fresh_app()
        for s in at.sidebar.slider:
            s.set_value(s.min if kante == "min" else s.max)
        at.sidebar.selectbox(key="lerner_select").set_value(C.LERNER_MIN if kante == "min" else C.LERNER_MAX)
        at.sidebar.selectbox(key="experte_select").set_value(C.EXPERTE_MIN if kante == "min" else C.EXPERTE_MAX)
        at.sidebar.number_input(key="seed_input").set_value(0 if kante == "min" else C.SEED_MAX)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (kante, [str(e) for e in at.exception])


def test_die_seite_zeigt_alle_abschnitte_und_verdikte():
    at = _fresh_app()
    ueberschriften = [m.value for m in at.markdown]
    assert any(u.startswith("## 1️⃣ Tabelle nach 8 Läufen des Experten (Experte mix)") for u in ueberschriften) and any("Lernkurve in diesem Labyrinth" in u for u in ueberschriften)
    titel = [s.value for s in at.subheader]
    for erwartet in ("🔬 Wie viele Gleichstände gibt es?", "🔬 Experiment: Fällt oder steigt die Lernkurve?", "🧭 Welche Lerner leiden?", "🔬 Abweichung gegen echten Fehler",
                     "🏛️ Die Säule: wo ein Mittelwert scheitert", "🔁 DAgger mit zufälliger Beschriftung", "🚧 Wo die Annahmen enden"):
        assert erwartet in titel, erwartet
    expander = [e.label for e in at.expander]
    for erwartet in ("So ist die Demo aufgebaut", "🧮 Beispiel von Hand: die Säule", "📐 Mathematische Formulierung"):
        assert erwartet in expander, erwartet
    assert len(at.metric) == 4 and len(at.warning) + len(at.info) + len(at.success) >= 6


def test_standardfall_zeigt_regret_null_mit_abweichung_ohne_fehler():
    at = _fresh_app()
    werte = {m.label: m.value for m in at.metric}
    assert werte["Regret"] == "0,00" and werte["Echter Fehler (Schritte)"] == "0,00" and float(werte["Abweichung (Schritte)"].replace(",", ".")) > 0
    assert any("Kein Regret, obwohl der Lerner abweicht" in s.value for s in at.success)


def test_die_saeule_zeigt_bei_n_4_und_k_2_den_regret_42_des_mittlers():
    at = _fresh_app()
    at.slider(key="saeule_n").set_value(4).run(timeout=TIMEOUT)
    at.slider(key="saeule_k_4").set_value(2).run(timeout=TIMEOUT)
    assert not at.exception
    assert any("Regret 42,00" in w.value and "Rückgabe −40 statt 2" in w.value for w in at.warning)
    at.slider(key="saeule_k_4").set_value(1).run(timeout=TIMEOUT)
    assert not any("Regret 42,00" in w.value for w in at.warning) and any("nicht ausgeglichen" in s.value for s in at.success)
    at.slider(key="saeule_n").set_value(7).run(timeout=TIMEOUT)               # ungerades N: nie ausgeglichen, für jedes k
    for k in range(8):
        at.slider(key="saeule_k_7").set_value(k).run(timeout=TIMEOUT)
        assert not at.exception and not any("heben sich genau auf" in w.value for w in at.warning), k


def test_preset_klick_setzt_experte_und_lerner():
    at = _fresh_app()
    at.sidebar.button(key="preset_Baum mit Mischen: Modus-Experte").click().run(timeout=TIMEOUT)
    assert not at.exception
    assert at.sidebar.selectbox(key="experte_select").value == 2 and at.sidebar.selectbox(key="lerner_select").value == 6 and at.sidebar.slider(key="n_slider").value == 55
    assert any(m.value.startswith("## 1️⃣ Baum, Tiefe 5, mit Mischen nach 55 Läufen des Experten (Experte modus)") for m in at.markdown)


@pytest.mark.parametrize("rutschen", (0, 20))
def test_das_experiment_rechnet_mit_und_ohne_rutschen(rutschen):
    at = _fresh_app()
    at.sidebar.slider(key="rutschen_slider").set_value(rutschen).run(timeout=TIMEOUT)
    assert not at.exception and any("Rutschen " + str(rutschen) + " %" in (i.value if hasattr(i, "value") else "") for i in list(at.info) + list(at.success) + list(at.warning))
