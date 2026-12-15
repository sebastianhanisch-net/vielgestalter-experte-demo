"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset rechnet und zeigt den beschriebenen Befund."""

import vge_constants as C
import vge_evaluation as ev
import vge_presets as P


def _settings(p):
    return ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["experte"], p["n"], p["lerner"])


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.lo <= preset[key] <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    assert _settings(C.PRESETS[next(iter(C.PRESETS))]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_jedes_preset_rechnet_und_zeigt_den_beschriebenen_befund():
    for name, p in C.PRESETS.items():
        a = ev.analysiere(_settings(p))
        assert a.punkt.n == p["n"] and len(a.kurve) == len(C.NS), name
    # Standardfall: Tabelle lernt aus mix-Läufen, weicht ab, kein echter Fehler, Regret 0 (Zahlen: test_claims.py)
    a = ev.analysiere(_settings(C.PRESETS["Standardfall: Mix-Experte, Tabelle"]))
    assert a.punkt.regret_null and a.punkt.mit_abweichung and not a.punkt.mit_fehler
    # Der Baum stolpert: Regret über dem Ausfall-Wert bei N = 55, und er steigt in diesem Labyrinth von N = 1 nach N = 55 nicht von selbst (nur der Mittel über 40 Labyrinthe steigt)
    a = ev.analysiere(_settings(C.PRESETS["Der Baum stolpert: Modus-Experte"]))
    assert a.punkt.ausfall and a.punkt.mit_fehler
    a = ev.analysiere(_settings(C.PRESETS["Baum mit Mischen: Modus-Experte"]))
    assert a.punkt.regret < 72.0 and a.punkt.regret_null is False
    a = ev.analysiere(_settings(C.PRESETS["Mit Rutschen: wenige Gleichstände"]))
    assert a.punkt.n == 8 and a.inst.lab.p == 0.1


def test_preset_hilfe_nennt_nur_belegte_zahlen():
    """Die Hilfetexte der Presets nennen keine Zahl, die nicht in test_claims.py steht (30, 5, 10 % und 40 stehen dort)."""
    import re
    erlaubt = {"5", "10", "30", "40"}
    for name, text in C.PRESET_HELP.items():
        assert set(re.findall(r"\d+", text)) <= erlaubt, (name, text)
