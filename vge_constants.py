"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

GROESSE_MIN, GROESSE_MAX, DEFAULT_GROESSE = 4, 12, 10        # Kantenlänge des quadratischen Rasters
REGAL_MIN, REGAL_MAX, DEFAULT_REGAL = 10, 35, 22              # Wahrscheinlichkeit je Feld, ein Regal zu sein, in Prozent
SEED_MAX, DEFAULT_SEED = 999999, 55                           # Zufalls-Seed des Standardfalls (tests/test_claims.py)
RUTSCHEN_MIN, RUTSCHEN_MAX, DEFAULT_RUTSCHEN = 0, 20, 0      # Rutschwahrscheinlichkeit p in Prozent; Standard 0: dort gibt es die meisten gleich guten Aktionen
N_MIN, N_MAX, DEFAULT_N = 1, 55, 8                            # Läufe des Experten, aus denen der Lerner lernt

# Experte als Index (damit der Permalink eine Zahl ist): 0 det, 1 mix, 2 modus. „wechsel“ gibt es nur in den Messungen.
EXPERTE_MIN, EXPERTE_MAX, DEFAULT_EXPERTE = 0, 2, 1
EXPERTEN_REGLER = ("det", "mix", "modus")
EXPERTEN_ALLE = ("det", "mix", "modus", "wechsel")
EXPERTEN_NAMEN = {
    "det": "det (immer die kleinste optimale Richtung)",
    "mix": "mix (jeden Schritt zufällig unter den optimalen)",
    "modus": "modus (je Lauf eine feste Rangfolge)",
    "wechsel": "wechsel (Rangfolge kippt je Schritt mit 0,1)",
}
WECHSEL_WAHRSCHEINLICHKEIT = 0.1

# Lerner als Index: 0 Tabelle, 1 1-NN, 2 Baum Tiefe 3, 3 Baum Tiefe 5, 4 Mischer, 5 Mittler, 6 Baum Tiefe 5 mit Mischen
LERNER_MIN, LERNER_MAX, DEFAULT_LERNER = 0, 6, 0
LERNER_KURZ = ("Tabelle", "1-NN", "Baum3", "Baum5", "Mischer", "Mittler", "Baum5-Mischer")
LERNER_NAMEN = ("Tabelle", "1-NN", "Baum, Tiefe 3", "Baum, Tiefe 5", "Mischer", "Mittler", "Baum, Tiefe 5, mit Mischen")

NS = (1, 3, 8, 21, 55)                                        # Läufe des Experten in den Lernkurven
SWEEP_SEEDS = tuple(range(100000, 100040))                    # feste Labyrinthe aller Messreihen: nie ein einzelner Seed als Befund
HOLDOUT_SEEDS = tuple(range(200000, 200040))                  # zweite Menge: eine Aussage über Lernkurven gilt nur, wenn sie in beiden Mengen gleich ausfällt
DEMO_SEED_VERSATZ = 1_000_000                                 # die Läufe des Experten ziehen aus Zufalls-Seed + Versatz
LAUF_SEED_VERSATZ = 2_000_000                                 # die Läufe des Lerners (DAgger) ziehen aus Zufalls-Seed + doppeltem Versatz
BESCHRIFTUNG_SEED_VERSATZ = 3_000_000                         # die zufällige Wahl der Beschriftung (mix) in DAgger zieht aus Zufalls-Seed + dreifachem Versatz
KURVE_FAELLT = 0.5                                            # Verdikt „fällt“: Regret bei N = 55 unter diesem Anteil des Regrets bei N = 1
KURVE_STEIGT = 1.5                                            # Verdikt „steigt“: Regret bei N = 55 über diesem Vielfachen des Regrets bei N = 1
KURVE_NULL = 1e-3                                             # Verdikt „null“: Regret in jedem N unter dieser Schwelle
REGRET_NULL = 1e-6                                            # „Regret 0“ in den Zählungen (Rechengenauigkeit der Rückgabe, nicht der Messkonvention)
RUNDEN_DAGGER = (0, 1, 2, 5, 10)                              # Runden von DAgger in der Tabelle

COLOR_OPTIMAL = "#2F6B65"       # gewählte Richtung = die Richtung des det-Experten
COLOR_ANDERE = "#4c78a8"        # gewählte Richtung ist optimal, aber nicht die des det-Experten (Abweichung, kein Fehler)
COLOR_FALSCH = "#C0392B"        # gewählte Richtung ist nicht optimal (echter Fehler)
COLOR_UNBEKANNT = "#8a8a8a"
COLOR_LINE = "#4c78a8"
COLOR_REGAL = "#8d6e63"
COLOR_FREI = "#f4f1ea"
COLOR_UNERREICHBAR = "#cfcfcf"
COLOR_BESCHRIFTET = "#d6e6f5"   # Feld steht im Datensatz, alle Etiketten gleich
COLOR_WIDERSPRUCH = "#f7d9a8"   # Feld steht im Datensatz mit mindestens zwei verschiedenen Etiketten
EXPERTEN_FARBEN = {"det": "#2F6B65", "mix": "#E67E22", "modus": "#8e44ad", "wechsel": "#7f8c8d"}

PRESETS = {
    "Standardfall: Mix-Experte, Tabelle": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "experte": 1, "n": 8, "lerner": 0,
    },
    "Der Baum stolpert: Modus-Experte": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "experte": 2, "n": 55, "lerner": 3,
    },
    "Baum mit Mischen: Modus-Experte": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "experte": 2, "n": 55, "lerner": 6,
    },
    "Mit Rutschen: wenige Gleichstände": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "experte": 1, "n": 8, "lerner": 0,
    },
}
PRESET_HELP = {
    "Standardfall: Mix-Experte, Tabelle": "Ohne Rutschen wählt der Mix-Experte in jedem Schritt zufällig unter den optimalen Richtungen. Die Tabelle lernt daraus und weicht von der Richtung des det-Experten ab, ohne einen Fehler zu machen (siehe die Zählung „Abweichung gegen echten Fehler“).",
    "Der Baum stolpert: Modus-Experte": "Der Modus-Experte wählt je Lauf eine feste Rangfolge der optimalen Richtungen. Ein Baum der Tiefe 5 fasst Felder zusammen (vermutete, nicht nachgemessene Ursache); über 40 Labyrinthe steigt sein Regret vom kleinsten zum größten N, in beiden Mengen der README (Experiment unten).",
    "Baum mit Mischen: Modus-Experte": "Derselbe Experte, aber der Baum gibt je Blatt die Häufigkeit der Etiketten als Politik aus statt der häufigsten Richtung. Die Tabelle „Welche Lerner leiden?“ zeigt den Vergleich mit dem gewöhnlichen Baum.",
    "Mit Rutschen: wenige Gleichstände": "Mit 10 % Rutschen hat ein Labyrinth im Mittel unter einem Feld mit zwei gleich guten Richtungen (ohne Rutschen mehr als 30, Tabelle „Wie viele Gleichstände gibt es?“). Die Lernkurven der Tabelle werden für alle Experten gleich eingestuft.",
}
