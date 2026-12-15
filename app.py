"""Vielgestalter Experte: Abweichung ist kein Fehler - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Sechstes Stück der Reihe „Imitation Learning“. Im Labyrinth ohne Rutschen gibt es oft mehrere gleich gute Richtungen. Die Demo zeigt, was ein Experte, der unter ihnen wählt, für verschiedene Lerner bedeutet:
wo die Abweichung von der Richtung des Experten kein Fehler ist (Tabelle, 1-NN, Mischer), wo sie schadet (flacher Baum), wo ein Mittelwert scheitert (nur in der konstruierten Säule)
und was sie bei DAgger ändert.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import bewertung as B
import vge_algorithm as A
import vge_constants as C
import vge_evaluation as ev
import vge_experte as X
import vge_saeule as SA
from vge_layout import dunkles_design, kopf_css
from vge_lerner import lerne_vge
from vge_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from vge_visualization import build_abweichung_fehler, build_ausfaelle, build_karte, build_lernkurven, build_saeule_karte

st.set_page_config(page_title="Vielgestalter Experte – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=16)
def _analyse(settings):
    return ev.analysiere(settings)


@st.cache_resource(show_spinner=False, max_entries=6)
def _instanzen(groesse, regal, rutschen):
    return X.feste_instanzen(groesse, regal, rutschen)


@st.cache_data(show_spinner=False, max_entries=8)
def _kurven40(groesse, regal, rutschen, lerner):
    """Lernkurven der drei wählbaren Experten über 40 feste Labyrinthe: Experte -> Zeilen."""
    paare = _instanzen(groesse, regal, rutschen)
    return {typ: A.lernkurve(A.lernkurve_punkte(paare, typ, C.LERNER_KURZ[lerner])) for typ in C.EXPERTEN_REGLER}


@st.cache_data(show_spinner=False, max_entries=8)
def _punkte_n(groesse, regal, rutschen, experte, lerner, n):
    return ev.punkte_bei_n(_instanzen(groesse, regal, rutschen), C.EXPERTEN_REGLER[experte], C.LERNER_KURZ[lerner], n)


@st.cache_data(show_spinner=False)
def _gleichstaende():
    return [X.gleichstand_statistik(p) for p in (0, 5, 10, 20)]


@st.cache_data(show_spinner=False)
def _faelle():
    return ev.faelle_kurven(rutschen=0)


@st.cache_data(show_spinner=False)
def _dagger(lerner_kurz):
    return A.dagger_tabelle(X.feste_instanzen(C.DEFAULT_GROESSE, C.DEFAULT_REGAL, 0), lerner_kurz)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in vge_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔀 Vielgestalter Experte: Abweichung ist kein Fehler")
st.markdown(
    """
In den ersten Stücken zeigt der Experte auf jedem Feld **eine** Richtung. Im Labyrinth ohne Rutschen gibt es aber oft **mehrere gleich gute**: Zwei Wege um ein Regal sind gleich lang. Ein Experte, der unter ihnen wählt,
erzielt dieselbe Rückgabe wie der aus den Stücken 1 bis 4, seine Läufe sehen aber verschieden aus. Die Kernfrage: **Ist die Abweichung von der Richtung des Experten schon ein Fehler?**
Gemessen wird sie an der Frage, ob die gewählte Richtung **optimal** ist, nicht daran, ob sie dieselbe ist wie die des Experten.
Dies ist das sechste Stück einer Reihe zum **Lernen aus Demonstrationen** (Imitation Learning); es baut auf „Verhaltensklonen“, „Verteilungsverschiebung“, „DAgger“, „Wie viele Demonstrationen reichen?“ und „Kausale Verwechslung“ auf.

Weiter unten: die **Gleichstände** im Labyrinth, die **Lernkurven der drei Experten** über 40 feste Labyrinthe, **Abweichung gegen echten Fehler**, die Tabelle **🧭 Welche Lerner leiden?**,
die **🏛️ Säule** (wo ein Mittelwert scheitert), **🔁 DAgger mit zufälliger Beschriftung**, ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Optimale Richtungen:** Der Experte (Value Iteration mit γ = 0,99) kennt auf jedem Feld $s$ die Menge $A^*(s)$ der Richtungen, deren Wert höchstens $10^{-6}$ unter dem besten liegt. Hat sie mehrere Elemente, ist das ein **Gleichstand**.
2. **Drei Experten, alle optimal:** **det** wählt die kleinste Richtung (Norden vor Osten vor Süden vor Westen; der Experte der Stücke 1 bis 4), **mix** wählt in jedem Schritt zufällig unter $A^*(s)$,
   **modus** wählt je Lauf eine feste Rangfolge (Norden, Osten, Süden, Westen oder die umgekehrte), die er mit 1/2 zieht. Alle haben dieselbe Rückgabe wie det (Prüfung in `tests/test_eigenschaften_vge.py`).
3. **Lerner:** Tabelle, 1-NN, flacher Baum (Tiefe 3 und 5), dazu drei, die mit **widersprüchlichen Etiketten** anders umgehen: **Mischer** (Politik = Häufigkeit der Etiketten), **Mittler** (Mittelwert der Richtungspfeile, auf die nächste Richtung gerundet)
   und **Baum mit Mischen** (die Blätter geben die Häufigkeit der Etiketten aus).
4. **Gemessen wird:** der **Regret** gegen den det-Experten (exakt aus Zustandsverteilungen), die **Abweichung** (erwartete Schritte, in denen der Lerner eine andere Richtung wählt als der det-Experte) und der **echte Fehler**
   (erwartete Schritte mit einer Richtung außerhalb von $A^*(s)$), beide unter der **eigenen** Verteilung des Lerners. Ein **Ausfall** ist ein Regret über 5 (eine Messkonvention dieser Linie).
5. **Die Einstufung der Lernkurven** steht vorab fest: „null“, wenn der Regret in jedem N unter 0,001 liegt, sonst „fällt“ (Regret bei N = 55 unter der Hälfte des Regrets bei N = 1), „steigt“ (über dem 1,5-fachen) oder „flach“.

*Abgrenzung:* Der Lerner lernt hier nur aus Läufen des Experten (Verhaltensklonen); DAgger kommt nur im letzten Abschnitt vor, mit der Frage, was eine zufällige Wahl beim Beschriften ändert.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🗺️ Labyrinth")
    groesse = st.slider("Kantenlänge des Rasters", *bounds("groesse_slider"), key="groesse_slider", help="Das Labyrinth ist quadratisch; der Start liegt unten links, die Packstation oben rechts.")
    regal = st.slider("Regale in % der Felder", *bounds("regal_slider"), key="regal_slider", help="Wahrscheinlichkeit, mit der ein Feld ein Regal ist (der tatsächliche Anteil schwankt je Labyrinth). Ein Labyrinth wird so lange neu gezogen, bis die Packstation erreichbar ist.")
    rutschen = st.slider("Rutschen in % der Schritte", *bounds("rutschen_slider"), key="rutschen_slider",
                         help="Mit dieser Wahrscheinlichkeit läuft der Roboter statt in die gewählte Richtung in eine der beiden Querrichtungen. Ohne Rutschen gibt es die meisten gleich guten Richtungen; mit Rutschen kaum noch (Tabelle „Wie viele Gleichstände gibt es?“).")
    seed = st.number_input("Zufalls-Seed des Labyrinths", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neues Labyrinth", width="stretch", on_click=randomize_seed)
    st.header("🎓 Experte und Lerner")
    experte = st.selectbox("Experte", options=list(range(C.EXPERTE_MIN, C.EXPERTE_MAX + 1)), format_func=lambda i: C.EXPERTEN_NAMEN[C.EXPERTEN_REGLER[i]], key="experte_select",
                           help="Alle drei wählen nur unter den optimalen Richtungen und haben dieselbe Rückgabe. det: immer die kleinste Richtung. mix: jeden Schritt zufällig. modus: je Lauf eine feste Rangfolge.")
    lerner = st.selectbox("Lerner", options=list(range(C.LERNER_MIN, C.LERNER_MAX + 1)), format_func=lambda i: C.LERNER_NAMEN[i], key="lerner_select",
                          help="Tabelle: häufigste Richtung je Feld. 1-NN: Richtung des nächsten beschrifteten Felds. Baum: Entscheidungsbaum auf Zeile und Spalte. Mischer: Häufigkeit der Etiketten als Politik. "
                               "Mittler: Mittelwert der Richtungspfeile, gerundet. Baum mit Mischen: Blätter geben die Häufigkeit der Etiketten aus.")
    n = st.slider("Läufe des Experten N", *bounds("n_slider"), key="n_slider", help="Aus wie vielen Läufen des Experten der Lerner lernt. Die Lernkurven unten rechnen immer N = 1 bis 55.")

sync_query_params({"groesse_slider": int(groesse), "regal_slider": int(regal), "seed_input": int(seed), "rutschen_slider": int(rutschen),
                   "experte_select": int(experte), "n_slider": int(n), "lerner_select": int(lerner)})

settings = ev.Settings(int(groesse), int(regal), int(seed), int(rutschen), int(experte), int(n), int(lerner))
a = _analyse(settings)
inst, lab = a.inst, a.inst.lab
S = lab.n_zustaende
p = a.punkt

# --- 1. Ein Labyrinth ------------------------------------------------------------------------------------------------------------------------

st.markdown(f"## 1️⃣ {settings.lerner_name} nach {ev.laeufe_dativ(settings.n)} (Experte {settings.experte_kurz})")
beschriftet = a.etiketten.sum(axis=1) > 0
unbekannt = np.zeros(S, dtype=bool)
if settings.lerner_kurz in ("Tabelle", "Mischer", "Mittler"):
    unbekannt = ~beschriftet
    unbekannt[lab.ziel] = False
st.plotly_chart(build_karte(inst, a.etiketten, a.politik, unbekannt, a.laeufe), width="stretch", key="karte")
gleich = X.anzahl_gleichstaende(inst)
st.caption(
    "Hintergrund: hellblau = das Feld steht im Datensatz, **orange = mit mindestens zwei verschiedenen Etiketten**. Pfeile: Regel des Lerners. **Grün**: die Richtung des det-Experten. **Blau**: eine andere, aber optimale Richtung "
    "(Abweichung, kein Fehler). **Rot**: eine nicht optimale Richtung (echter Fehler). Graues „?“: nie beschriftet, der Lerner wählt gleichverteilt. Mehrere Pfeile: der Lerner wählt zufällig unter ihnen. "
    "Dünne Linien: die ersten bis zu fünf Läufe des Experten. "
    f"In diesem Labyrinth haben {gleich} von {S - 1} Feldern mehrere optimale Richtungen, {X.gleichstaende_auf_pfad(inst)} davon liegen auf dem Weg des det-Experten."
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Regret", ev.zahl(p.regret), delta=f"Ausfall: {'ja' if p.ausfall else 'nein'}", delta_color="off")
m2.metric("Abweichung (Schritte)", ev.zahl(p.abweichung), delta="andere Richtung als der det-Experte", delta_color="off")
m3.metric("Echter Fehler (Schritte)", ev.zahl(p.fehler), delta="Richtung nicht optimal", delta_color="off")
m4.metric("Beschriftete Felder", f"{p.felder} von {S - 1}", delta=f"davon {p.widerspruch} mit widersprüchlichen Etiketten", delta_color="off")
kind, text = ev.verdict_einzeln(settings.experte_kurz, settings.lerner_name, p)
getattr(st, kind)(text)

st.markdown("## 2️⃣ Lernkurve in diesem Labyrinth")
zeilen1 = [{"n": x.n, "regret": x.regret} for x in a.kurve]
st.plotly_chart(build_lernkurven({settings.experte_kurz: zeilen1}, titel_y="Regret in diesem Labyrinth", markiere=settings.n), width="stretch", key="kurve1")
tabelle = [{"Läufe des Experten N": x.n, "beschriftete Felder": x.felder, "davon widersprüchlich": x.widerspruch, "Abweichung": ev.zahl(x.abweichung), "echter Fehler": ev.zahl(x.fehler), "Regret": ev.zahl(x.regret)} for x in a.kurve]
st.dataframe(tabelle, hide_index=True, width="stretch", height=min(35 * (len(tabelle) + 1) + 3, 260))
st.caption("Ein einzelnes Labyrinth schwankt stark; entscheidend sind die Experimente über 40 Labyrinthe weiter unten.")

st.markdown("---")

# --- Experiment 1: Gleichstände ---------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wie viele Gleichstände gibt es?")
st.caption("40 feste Labyrinthe (Zufalls-Seeds 100000 bis 100039), **fest** 10 × 10 mit 22 % Regalen, unabhängig von der Seitenleiste. Ein Feld hat einen Gleichstand, wenn mindestens zwei Richtungen optimal sind (Ziel ausgenommen).")
with st.spinner("Zähle Gleichstände …"):
    stat = _gleichstaende()
tabelle = []
for g in stat:
    wege = g["wege"]
    tabelle.append({"Rutschen": f"{g['rutschen']} %", "Felder (ohne Ziel)": ev.zahl(g["zustaende"], 1), "mit Gleichstand": ev.zahl(g["gleichstaende"], 1), "davon auf dem Weg des det-Experten": ev.zahl(g["auf_pfad"], 2),
                    "Labyrinthe mit Gleichstand auf dem Weg": f"{g['labyrinthe_mit_pfad']} von {g['labyrinthe']}",
                    "optimale Wege Start–Ziel": (f"mindestens 2 in {sum(w >= 2 for w in wege)} von {len(wege)}; Median {int(np.median(wege))} (kleinste {min(wege)}, größte {max(wege)})" if wege else "nur ohne Rutschen definiert")})
st.dataframe(tabelle, hide_index=True, width="stretch")
st.caption(
    f"Ohne Rutschen hat jedes der 40 Labyrinthe mindestens zwei optimale Wege. Mit Rutschen bleiben im Mittel {ev.zahl(stat[1]['gleichstaende'], 2)} bis {ev.zahl(stat[3]['gleichstaende'], 2)} Felder mit Gleichstand je Labyrinth (5 bis 20 %). "
    f"Felder, auf denen gegenüberliegende Richtungen (Norden und Süden oder Osten und Westen) beide optimal sind, gibt es ohne Rutschen im ganzen Labyrinth im Mittel {ev.zahl(stat[0]['gegenueber'], 2)} je Labyrinth, "
    f"auf den Feldern, die der mix-Experte besucht, {ev.zahl(stat[0]['gegenueber_im_band'], 2)}."
)

st.markdown("---")

# --- Experiment 2: Lernkurven der Experten ----------------------------------------------------------------------------------------------------

inst40 = _instanzen(settings.groesse, settings.regal, settings.rutschen)
st.subheader("🔬 Experiment: Fällt oder steigt die Lernkurve?")
st.caption(
    f"{len(inst40)} feste Labyrinthe (Zufalls-Seeds {C.SWEEP_SEEDS[0]} bis {C.SWEEP_SEEDS[-1]}) mit der Kantenlänge, dem Regalanteil und dem Rutschen aus der Seitenleiste; in jedem lernt {settings.lerner_name} "
    f"aus den ersten N Läufen des det-, des mix- und des modus-Experten. Ein **Ausfall** ist ein Regret über {B.AUSFALL_SCHWELLE:.0f} (eine Messkonvention dieser Linie, keine Größe aus der Literatur)."
)
with st.spinner("Rechne die Lernkurven …"):
    kurven = _kurven40(settings.groesse, settings.regal, settings.rutschen, settings.lerner)
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Regret im Mittel über die Labyrinthe**")
    st.plotly_chart(build_lernkurven(kurven, markiere=settings.n), width="stretch", key="kurve40")
with c2:
    st.markdown("**Ausfälle**")
    st.plotly_chart(build_ausfaelle(kurven), width="stretch", key="ausfaelle40")
tabelle = [{"Experte": typ, "Regret bei N = 1, 3, 8, 21, 55": ev.reihe_text(z, "regret"), "Ausfälle N = 1 → 55": f"{z[0]['ausfall']} → {z[-1]['ausfall']} von {z[0]['labyrinthe']}",
            "Felder mit ≥ 2 Etiketten bei N = 55": ev.prozent(z[-1]["widerspruch"]), "Kurve": ev.EINSTUFUNG[ev.art_der_kurve(z)]} for typ, z in kurven.items()]
st.dataframe(tabelle, hide_index=True, width="stretch")
kind, text = ev.verdict_kurven(settings.lerner_name, settings.rutschen, kurven)
getattr(st, kind)(text)
st.caption(
    f"Die Einstufung folgt einer Regel, die vor der Messung feststand: „null“ bei Regret unter {C.KURVE_NULL:g} in jedem N; „fällt“, wenn der Regret bei N = {C.NS[-1]} unter {C.KURVE_FAELLT:.0%} des Regrets bei N = {C.NS[0]} liegt; "
    f"„steigt“ über dem {C.KURVE_STEIGT:g}-fachen; sonst „flach“. Es ist eine Einstufung, kein Test; sie gilt für diese 40 Labyrinthe (die README prüft eine zweite Menge von 40)."
)

st.markdown("---")

# --- Welche Lerner leiden? ---------------------------------------------------------------------------------------------------------------------

st.subheader("🧭 Welche Lerner leiden?")
st.caption("Sieben Lerner, drei Experten, je 40 feste Labyrinthe, **fest** 10 × 10 mit 22 % Regalen **ohne Rutschen**, unabhängig von der Seitenleiste. Regret im Mittel bei N = 1 → N = 55 und die Einstufung nach der Regel oben.")
with st.spinner("Rechne sieben Lerner mit drei Experten …"):
    faelle = _faelle()
zeilen_fall = {}
for f in faelle:
    zeilen_fall.setdefault(f["name"], {})[f["experte"]] = f["zeilen"]
tabelle = []
for name, je in zeilen_fall.items():
    zeile = {"Lerner": name}
    for typ in C.EXPERTEN_REGLER:
        z = je[typ]
        zeile[typ] = f"{ev.zahl(z[0]['regret'])} → {ev.zahl(z[-1]['regret'])} ({ev.EINSTUFUNG[ev.art_der_kurve(z)]})"
    tabelle.append(zeile)
st.dataframe(tabelle, hide_index=True, width="stretch")
st.markdown(
    """
Wie die Zeilen zusammenpassen: **Tabelle, 1-NN, Mischer und Mittler** erreichen in jedem N den Regret 0, bei jedem Experten. (Der Mittler nur, solange sich Etiketten nicht genau aufheben; das kommt in diesen 40 festen Labyrinthen nicht vor, in anderen Seeds schon: Abschnitt „Säule“.) Das hat eine einfache Begründung (📐): Ohne Rutschen führt jede optimale Richtung auf einem kürzesten Weg zum Ziel,
und jede Richtung, die diese Lerner auf einem beschrifteten Feld wählen, stand als Etikett im Datensatz; der Lauf, der sie gewählt hat, hat danach das Folgefeld besucht und beschriftet. Beim **flachen Baum** gilt das nicht: Ein Blatt
fasst Felder zusammen, die er nie gesehen hat, und wählt dort eine Richtung, die dort nicht optimal sein muss. Beim **Baum der Tiefe 5** steigt der Regret nach der Einstufungsregel (N = 55 gegen N = 1, nicht der ganze Verlauf), wenn der Experte je Lauf eine feste Rangfolge zieht (modus) oder sie je Schritt wechselt (wechsel, nur in der README); beim det- und beim mix-Experten liegt er nach dieser Regel flach, bei mix sinkt der Mittelwert, bleibt aber über der Hälfte (in der README mit einer zweiten Menge von 40 Labyrinthen geprüft).
Der **Baum mit Mischen** hat schon beim det-Experten einen kleineren mittleren Regret als der Baum (Zeile det der beiden Baum-Zeilen mit Tiefe 5): Sein Vorteil hängt nicht an der Vielgestalt.
"""
)

st.markdown("---")

# --- Abweichung gegen echten Fehler -------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Abweichung gegen echten Fehler")
st.caption(
    f"Bei N = {settings.n} Läufen des {settings.experte_kurz}-Experten und {settings.lerner_name} (Einstellungen der Seitenleiste): je Labyrinth die **Abweichung** (andere Richtung als der det-Experte) und der **echte Fehler** "
    "(nicht optimale Richtung), beide in erwarteten Schritten unter der eigenen Verteilung des Lerners. Liegt ein Punkt auf der waagerechten Achse, weicht der Lerner ab, ohne einen Fehler zu machen."
)
with st.spinner("Rechne 40 Labyrinthe …"):
    punkte_n = _punkte_n(settings.groesse, settings.regal, settings.rutschen, settings.experte, settings.lerner, settings.n)
st.plotly_chart(build_abweichung_fehler(punkte_n), width="stretch", key="abweichung")
zaehl = ev.zaehlung_bei_n(punkte_n)
kind, text = ev.verdict_masse(settings.experte_kurz, settings.lerner_name, settings.n, zaehl)
getattr(st, kind)(text)
st.caption(
    "Warum unter der **eigenen** Verteilung? Gewichtet man mit den Besuchen des det-Experten, zählt auch das Raten auf Feldern, die der Lerner nie betritt, als Fehler: Bei der Tabelle mit dem mix-Experten und N = 8 "
    "wäre das in 24 von 40 Labyrinthen der Fall, obwohl sie in keinem einen echten Fehler macht (README)."
)

st.markdown("---")

# --- Säule -------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🏛️ Die Säule: wo ein Mittelwert scheitert")
st.markdown(
    """
Ein **konstruiertes** Beispiel, kein Zufallsbefund: ein Labyrinth mit einer Säule aus drei Regalen, Start unten, Ziel oben, ohne Rutschen. Norden ist am Start blockiert; links herum und rechts herum sind gleich lang (je 8 Schritte), am Start sind
**Westen und Osten** optimal. Der modus-Experte wählt je Lauf einen der beiden Wege. Aus $N$ Läufen gehen $k$ links herum; die Etiketten am Start sind genau dann ausgeglichen, wenn $k = N/2$.
In den 40 festen Zufallslabyrinthen sind auf den Feldern, die der mix-Experte besucht, nie gegenüberliegende Richtungen beide optimal (Tabelle „Wie viele Gleichstände gibt es?“); dort können sich die Etiketten nicht genau aufheben. In anderen Labyrinthen kommt es vor: Mit dem Seed 500495 (10 × 10, 22 %, ohne Rutschen, mix-Experte, Mittler, N = 4) hat der Mittler den Regret 70,00.
"""
)
saeule = SA.baue_saeule()
sc1, sc2 = st.columns(2)
n_s = sc1.slider("Läufe N", 2, 10, 4, key="saeule_n", help="Wie viele Läufe des modus-Experten der Lerner sieht.")
k_s = sc2.slider("davon links herum (Modus B)", 0, int(n_s), int(n_s) // 2, key=f"saeule_k_{int(n_s)}", help="Die übrigen Läufe gehen rechts herum (Modus A). Bei N/2 sind die Etiketten am Start genau ausgeglichen.")
n_s, k_s = int(n_s), int(k_s)
spalten = st.columns(3)
regrets_s = {}
for spalte, name in zip(spalten, SA.LERNER_SAEULE):
    politik_s = lerne_vge(saeule.lab, SA.daten(saeule, n_s, k_s), name)
    regrets_s[name] = SA.regret(saeule, name, n_s, k_s)
    with spalte:
        st.plotly_chart(build_saeule_karte(saeule, politik_s, f"{name}: Regret {ev.zahl(regrets_s[name])}"), width="stretch", key=f"saeule_{name}")
if regrets_s["Mittler"] > 0:
    st.warning(f"N = {n_s}, davon {k_s} links herum: Die Etiketten am Start heben sich genau auf (Osten und Westen mit je {k_s} Etiketten). Der Mittler bildet den Mittelwert Null, wählt dann Norden, läuft gegen das Regal und bleibt stehen: "
               f"Rückgabe −{SA.HORIZONT} statt 2, Regret {ev.zahl(regrets_s['Mittler'])}. Tabelle (Regret {ev.zahl(regrets_s['Tabelle'])}) und Mischer ({ev.zahl(regrets_s['Mischer'])}) wählen eine Richtung, die als Etikett vorkommt.")
else:
    st.success(f"N = {n_s}, davon {k_s} links herum: Die Etiketten am Start sind nicht ausgeglichen; Regret von Tabelle {ev.zahl(regrets_s['Tabelle'])}, Mischer {ev.zahl(regrets_s['Mischer'])} und Mittler {ev.zahl(regrets_s['Mittler'])}.")
zeilen_s = []
for k in range(n_s + 1):
    w = SA.wahrscheinlichkeit(n_s, k)
    zeilen_s.append({"k (links herum)": str(k), "Wahrscheinlichkeit": f"{w.numerator}/{w.denominator}", **{f"Regret {name}": ev.zahl(SA.regret(saeule, name, n_s, k)) for name in SA.LERNER_SAEULE}})
erw = {name: SA.erwarteter_regret(saeule, name, n_s) for name in SA.LERNER_SAEULE}
zeilen_s.append({"k (links herum)": "erwartet", "Wahrscheinlichkeit": "1", **{f"Regret {name}": ev.zahl(erw[name]) for name in SA.LERNER_SAEULE}})
st.dataframe(zeilen_s, hide_index=True, width="stretch", height=min(35 * (len(zeilen_s) + 1) + 3, 460))
formel = SA.erwarteter_regret_mittler_formel(n_s)
st.caption(f"Erwarteter Regret des Mittlers über die zufällige Wahl der Wege (der Modus je Lauf mit 1/2): bei geradem N gleich 42 · C(N, N/2) / 2^N, hier {formel.numerator}/{formel.denominator} = {ev.zahl(float(formel))}; bei ungeradem N gleich 0. "
           "Die Zahl hängt an der Regel „Nullvektor: Norden“ des Mittlers, einer eigenen Konstruktion dieser Demo.")

with st.expander("🧮 Beispiel von Hand: die Säule"):
    st.markdown(
        """
Das Labyrinth ist 5 × 5, Regale in Zeile 3 (Spalten 1 bis 3; Zeilen und Spalten von 0 gezählt, Zeile 0 oben), Start (4,2), Ziel (0,2), ohne Rutschen, $T = 40$.

* **Links herum** (Westen, Westen, Norden, Norden, Osten, Osten, Norden, Norden) und **rechts herum** (Osten, Osten, Norden, Norden, Norden, Norden, Westen, Westen) sind je 8 Schritte. Rückgabe des Experten: $7 \\cdot (-1) + 9 = 2$.
* Bei $k = N/2$ Läufen links und $N/2$ rechts steht am Start je $N/2$ mal Westen und Osten. **Tabelle:** gleich viele Etiketten, es gilt die kleinste Richtung, Osten; sie geht rechts herum, Regret 0. **Mischer:** je 1/2 Westen und Osten, beide Wege haben Regret 0.
* **Mittler:** Mittelwert der Pfeile $\\tfrac{N}{2}\\,(0,-1) + \\tfrac{N}{2}\\,(0,1) = (0,0)$, der Nullvektor; die Regel wählt Norden, dort steht ein Regal, der Roboter bleibt stehen. Rückgabe $40 \\cdot (-1) = -40$, **Regret $2 - (-40) = 42$**.
* Die Zahl $k$ der Läufe links ist binomialverteilt, $P(k) = \\binom{N}{k} / 2^N$. Der Mittler scheitert nur bei $k = N/2$, also ist sein erwarteter Regret $42 \\cdot \\binom{N}{N/2} / 2^N$: für $N = 2$ gleich $42 \\cdot 2/4 = 21$, für $N = 4$ gleich $42 \\cdot 6/16 = 15{,}75$, für ungerades $N$ gleich 0.

Der Test `tests/test_algorithm.py` rechnet das mit Brüchen nach.
        """
    )

st.markdown("---")

# --- DAgger ------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔁 DAgger mit zufälliger Beschriftung")
st.caption(
    "40 feste Labyrinthe, **fest** 10 × 10 mit 22 % Regalen **ohne Rutschen**. DAgger (ein Lauf des Lerners je Runde, Runde 0 = ein Lauf des Experten): Der Experte beschriftet jedes Feld, das der Lerner besucht. "
    "**det:** er nennt immer dieselbe Richtung. **mix:** er wählt jedes Mal zufällig unter den optimalen. Zum Vergleich Verhaltensklonen mit 1 + k Läufen des jeweiligen Experten."
)
NAMEN_DAGGER = {"dagger_det": "DAgger, det beschriftet", "dagger_mix": "DAgger, mix beschriftet", "klonen_det": "Verhaltensklonen, det-Läufe", "klonen_mix": "Verhaltensklonen, mix-Läufe"}
for lerner_kurz, lerner_name in (("Tabelle", "Tabelle"), ("Baum5", "Baum, Tiefe 5")):
    with st.spinner(f"Rechne DAgger mit {lerner_name} …"):
        dz = _dagger(lerner_kurz)
    st.markdown(f"**{lerner_name}:** Regret im Mittel (Ausfälle von 40) nach Runde {', '.join(str(k) for k in dz[0]['ks'])}")
    tabelle = [{"Verfahren": NAMEN_DAGGER[z["verfahren"]], **{f"Runde {k}": f"{ev.zahl(r)} ({au})" for k, r, au in zip(z["ks"], z["regret"], z["ausfall"])}} for z in dz]
    st.dataframe(tabelle, hide_index=True, width="stretch")
    kind, text = ev.verdict_dagger(lerner_name, dz, 1)
    getattr(st, kind)(text)
    if lerner_kurz == "Tabelle":
        mix = next(z for z in dz if z["verfahren"] == "dagger_mix")
        st.caption(
            f"Bei der Tabelle liegen in Runde 1 im Mittel {ev.prozent(mix['anteil'][1])} der Besuche des Lerners auf Feldern ohne Beschriftung; in allen {mix['positiv'][1]} Labyrinthen mit Regret über 0,001 gibt es solche Besuche "
            f"({mix['positiv_mit_luecke'][1]} von {mix['positiv'][1]}). Eine Deutung (nicht einzeln nachgemessen): Eine zufällige Beschriftung kann die Mehrheit auf einem Feld auf eine andere gleich gute Richtung kippen, deren Folgefeld nie beschriftet wurde."
        )

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Ohne Rutschen** | Mit Rutschen gibt es kaum Gleichstände (Tabelle oben); bei 10 % Rutschen werden für Tabelle, 1-NN, Mischer, Mittler und die Bäume der Tiefe 3 und 5 alle Experten gleich eingestuft (README: Tabelle fällt, Baum Tiefe 5 und 3 bleiben flach), beim Baum mit Mischen nicht. Der Abschnitt „Säule“ gilt nur ohne Rutschen. | – |
| **Gleich gut heißt: höchstens 10⁻⁶ unter dem Besten** | Beinahe gleich gute Richtungen (etwas schlechter, aber nicht optimal) sind nicht untersucht; ein Experte, der sie wählt, wäre selbst nicht mehr optimal. | – |
| **Der Experte wählt nur optimale Richtungen** | Ein Experte, der sich irrt oder rauscht, ist nicht untersucht. | – |
| **Die Auswahlregel ist neutral** | Sie ist Teil des Experten: Der mittlere Regret von 23,25 für den Baum der Tiefe 5 ohne Rutschen (Stücke 1 bis 4) gilt für die Regel „kleinste Richtung“; mit der Regel mix ist er bei N = 55 ein anderer (README). | – |
| **Ein Labyrinthtyp** | Die Zahlen gelten für 10 × 10 mit 22 % Regalen und je 40 Labyrinthen in zwei Mengen; andere Welten sind nicht gedeckt. Signifikanztests gibt es nicht. | – |
| **Der Mittler entspricht einem Verfahren aus der Literatur** | Nein: eine eigene Konstruktion dieser Demo. Dass er an der Säule scheitert, sagt nichts über ein bestimmtes Verfahren aus der Literatur. | – |
| **Der Baum scheitert wegen widersprüchlicher Etiketten** | Nur eine Vermutung: Bei N = 55 haben im Mittel 42,2 % der beschrifteten Felder zwei Etiketten beim mix-Experten (Regret des Baums Tiefe 5 flach), 5,1 % beim modus-Experten (steigt) und 37,1 % beim wechsel-Experten (steigt; Messungen der README). Einen einfachen Zusammenhang mit dem Anteil zeigt das nicht. | – |
| **DAgger beschriftet immer mit derselben Richtung** | In der Demo „DAgger“ nennt der Experte auf jedem Feld die kleinste optimale Richtung; die Aussagen dort gelten für diese Beschriftung. Mit zufälliger Beschriftung ist DAgger für die Tabelle ohne Rutschen schlechter als Verhaltensklonen (Abschnitt oben). | Stück „DAgger“ |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind das Labyrinth als Modell (Übergänge $P(t \mid s, a)$, Belohnung $r(s, a)$), $Q^*(s,a)$ aus der Value Iteration mit $\gamma = 0{,}99$ und die Menge der optimalen Richtungen
$$A^*(s) = \{a : Q^*(s,a) \ge \max_b Q^*(s,b) - 10^{-6}\}.$$
Ein Experte wählt in jedem Schritt eine Richtung aus $A^*(s)$: **det** die mit dem kleinsten Index $a^*(s)$, **mix** gleichverteilt, **modus** je Lauf nach einer Rangfolge. Der Lerner sieht $N$ Läufe, also Paare $\mathcal D_N = \{(s, a)\}$
mit $n(s,a)$ Etiketten $a$ auf dem Feld $s$, und bildet eine Politik $\hat\pi$. Gesucht: wie viel er gegenüber dem det-Experten verschenkt, und ob seine Abweichungen Fehler sind.

**Maße.** Mit $\rho_{\hat\pi}(s)$ der erwarteten Zahl der Besuche von $s$ vor dem Ziel unter $\hat\pi$ und der Rückgabe $J_T$ über $T$ Schritte ohne Abzinsung:
$$\text{Regret} = J_T(\pi_{\text{det}}) - J_T(\hat\pi),\quad
\text{Abweichung} = \sum_s \rho_{\hat\pi}(s)\,\bigl(1 - \hat\pi(a^*(s)\mid s)\bigr),\quad
\text{echter Fehler} = \sum_s \rho_{\hat\pi}(s)\,\Bigl(1 - \sum_{a \in A^*(s)} \hat\pi(a \mid s)\Bigr).$$
Da $a^*(s) \in A^*(s)$ gilt, ist der echte Fehler höchstens so groß wie die Abweichung.

**Lerner.** Mit $p_a = n(s,a)/n(s)$ und $\bar a$ der gegenüberliegenden Richtung (Norden–Süden, Osten–Westen): **Tabelle** wählt $\arg\max_a n(s,a)$, **Mischer** $\hat\pi(a \mid s) = p_a$, **Mittler** $\arg\max_a (p_a - p_{\bar a})$; bei
Gleichstand gilt der kleinste Index, beim Nullvektor ($p_a = p_{\bar a}$ für alle $a$) also Norden. Der Mittler ist der auf die nächste Richtung gerundete Mittelwert der Richtungspfeile; er ist eine eigene Konstruktion dieser Demo.
**Baum mit Mischen:** derselbe Baum wie der flache Baum, das Blatt gibt $p_a$ der Etiketten im Blatt aus.

**Warum Tabelle, Mischer und Mittler ohne Rutschen Regret 0 haben (Begründung, kein Zitat).** Ohne Rutschen ist $A^*(s)$ die Menge der Richtungen, die den Abstand zum Ziel um einen Schritt verkleinern.
Jedes Etikett $a \in A^*(s)$ stammt aus einem Lauf, der danach das Feld $s' = $ Folgefeld von $(s,a)$ besucht und dort beschriftet hat (oder das Ziel erreicht). Wählt der Lerner auf $s$ nur Richtungen, die als Etikett vorkommen,
bleibt er auf beschrifteten Feldern und verkleinert den Abstand in jedem Schritt: Er braucht so viele Schritte wie der Experte. Das gilt für die Tabelle, den Mischer und den Mittler außer beim Nullvektor (dort wählt er Norden, das kein Etikett sein muss).

**Säule.** $P(k) = \binom{N}{k}/2^N$ für $k$ Läufe im Modus B. Der Mittler hat Regret $2 - (-T) = 42$ bei $k = N/2$ und sonst 0, sein erwarteter Regret ist also $42 \binom{N}{N/2} / 2^N$ (gerades $N$) und 0 (ungerades $N$).

**Literatur.** Ross, Gordon und Bagnell (2011, Theorem 2.2) wird hier nicht herangezogen: Die Demo überträgt es **nicht** auf Experten mit mehreren gleich guten Richtungen und prüft keinen Satz daraus.
Zu mehreren gleich guten Aktionen in der Imitation gibt es Arbeiten wie Florence et al. (2021, „Implicit Behavioral Cloning“, arXiv 2109.00137) und Shafiullah et al. (2022, „Behavior Transformers“, arXiv 2206.11251); beide wurden
nicht im Volltext gelesen; diese Demo behauptet nichts über ihren Inhalt und testet nichts daraus.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
