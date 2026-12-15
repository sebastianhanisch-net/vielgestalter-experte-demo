"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import vge_constants as C
from labyrinth import AKTION_NAMEN, AKTION_PFEILE

# 0 frei, 1 Regal, 2 nie erreichbare freie Zelle, 3 Feld steht im Datensatz (alle Etiketten gleich), 4 Feld steht im Datensatz mit mindestens zwei verschiedenen Etiketten
_FELDER = [[0.0, C.COLOR_FREI], [0.2, C.COLOR_FREI], [0.2, C.COLOR_REGAL], [0.4, C.COLOR_REGAL], [0.4, C.COLOR_UNERREICHBAR], [0.6, C.COLOR_UNERREICHBAR],
           [0.6, C.COLOR_BESCHRIFTET], [0.8, C.COLOR_BESCHRIFTET], [0.8, C.COLOR_WIDERSPRUCH], [1.0, C.COLOR_WIDERSPRUCH]]
_LAUF_FARBEN = ("#1f77b4", "#d62728", "#9467bd", "#8c564b", "#17becf")
MAX_SPUREN = 5


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _felder(lab, etiketten) -> np.ndarray:
    z = np.where(lab.wand, 1.0, 2.0)
    for r, c in lab.zellen:
        z[r, c] = 0.0
    for s in range(lab.n_zustaende):
        if etiketten is not None and etiketten[s].sum() > 0:
            r, c = lab.zellen[s]
            z[r, c] = 4.0 if (etiketten[s] > 0).sum() >= 2 else 3.0
    return z


def _schriftgroesse(lab, glyphen: int) -> int:
    basis = 26 if lab.zeilen <= 6 else 22 if lab.zeilen <= 8 else 18 if lab.zeilen <= 10 else 15
    return basis if glyphen <= 1 else max(basis - 6, 9)


def richtungen(zeile: np.ndarray) -> tuple:
    """Aktionen mit positiver Wahrscheinlichkeit, aufsteigend."""
    return tuple(int(a) for a in np.flatnonzero(zeile > 1e-9))


def farbe_der_wahl(gewaehlt: tuple, optimal: tuple, aktion_det: int) -> str:
    """Grün: nur die Richtung des det-Experten; blau: nur optimale Richtungen, darunter eine andere als die des det-Experten (Abweichung, kein Fehler); rot: mindestens eine nicht optimale Richtung."""
    if not set(gewaehlt) <= set(optimal):
        return C.COLOR_FALSCH
    return C.COLOR_OPTIMAL if gewaehlt == (aktion_det,) else C.COLOR_ANDERE


def build_karte(inst, etiketten, politik, unbekannt, laeufe):
    """Karte des Labyrinths. Hintergrund: hellblau = Feld steht im Datensatz, orange = mit mindestens zwei verschiedenen Etiketten; Pfeile: Regel des Lerners (grün = Richtung des det-Experten,
    blau = andere optimale Richtung, rot = nicht optimale Richtung, graues „?“ = nie beschriftet); dünne farbige Linien: die ersten Läufe des Experten."""
    lab = inst.lab
    S = lab.n_zustaende
    xs = [c for _r, c in lab.zellen]
    ys = [r for r, _c in lab.zellen]
    texte, farben, hover, glyphen = [], [], [], []
    for s in range(S):
        zelle = f"Zelle ({ys[s] + 1}, {xs[s] + 1})"
        if s == lab.ziel:
            texte.append("Z"); farben.append(C.COLOR_OPTIMAL); hover.append("Ziel (Packstation)"); glyphen.append(1)
            continue
        optimal = inst.mengen[s]
        et = ", ".join(f"{AKTION_PFEILE[a]} {int(etiketten[s, a])}" for a in range(4) if etiketten[s, a] > 0) or "keine"
        opt = " ".join(AKTION_PFEILE[a] for a in optimal)
        if unbekannt[s]:
            texte.append("?"); farben.append(C.COLOR_UNBEKANNT); glyphen.append(1)
            hover.append(f"{zelle}: nie beschriftet, der Lerner wählt gleichverteilt; optimal: {opt}")
            continue
        gewaehlt = richtungen(politik[s])
        texte.append("".join(AKTION_PFEILE[a] for a in gewaehlt))
        farben.append(farbe_der_wahl(gewaehlt, optimal, int(inst.aktion[s])))
        glyphen.append(len(gewaehlt))
        wahl = ", ".join(f"{AKTION_NAMEN[a]} {politik[s, a]:.2f}" for a in gewaehlt)
        hover.append(f"{zelle}: Lerner: {wahl}; optimal: {opt}; Etiketten: {et}")
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=_felder(lab, etiketten), x=list(range(lab.spalten)), y=list(range(lab.zeilen)), zmin=-0.5, zmax=4.5, colorscale=_FELDER,
                             showscale=False, hoverinfo="skip", xgap=2, ygap=2))
    for j, lauf in enumerate(laeufe[:MAX_SPUREN]):
        zust = [s for s, _a in lauf]
        if len(lauf) < inst.T:
            zust = zust + [lab.ziel]
        versatz = (j - (MAX_SPUREN - 1) / 2) * 0.07
        fig.add_trace(go.Scatter(x=[xs[s] + versatz for s in zust], y=[ys[s] + versatz for s in zust], mode="lines", line=dict(color=_LAUF_FARBEN[j], width=2),
                                 opacity=0.6, name="Läufe des Experten (bis zu 5)", legendgroup="spuren", showlegend=(j == 0), hoverinfo="skip"))
    groesste = max(glyphen)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=texte, textfont=dict(size=_schriftgroesse(lab, groesste), color=farben), hovertext=hover, hoverinfo="text", showlegend=False))
    for s, farbe, name in ((lab.start, "#2c5aa0", "Start"), (lab.ziel, "#2F6B65", "Ziel")):
        fig.add_trace(go.Scatter(x=[xs[s]], y=[ys[s]], mode="markers", marker=dict(symbol="square-open", size=40 if lab.zeilen <= 6 else 34 if lab.zeilen <= 10 else 28,
                                 color=farbe, line=dict(width=3)), name=name, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[-0.5, lab.spalten - 0.5], y=[-0.5, lab.zeilen - 0.5], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.05), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, constrain="domain", fixedrange=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, autorange="reversed", scaleanchor="x", fixedrange=True)
    return fig


def build_saeule_karte(inst, politik, titel: str):
    """Kleine Karte der Säule: Pfeile der Regel des Lerners auf den Feldern der beiden Wege (Feld ohne Beschriftung: leer); Farben wie in `build_karte`."""
    lab = inst.lab
    xs = [c for _r, c in lab.zellen]
    ys = [r for r, _c in lab.zellen]
    texte, farben, hover = [], [], []
    for s in range(lab.n_zustaende):
        if s == lab.ziel:
            texte.append("Z"); farben.append(C.COLOR_OPTIMAL); hover.append("Ziel")
            continue
        if np.allclose(politik[s], 0.25):
            texte.append(""); farben.append(C.COLOR_UNBEKANNT); hover.append(f"Zelle ({ys[s] + 1}, {xs[s] + 1}): nie beschriftet")
            continue
        gewaehlt = richtungen(politik[s])
        texte.append("".join(AKTION_PFEILE[a] for a in gewaehlt))
        farben.append(farbe_der_wahl(gewaehlt, inst.mengen[s], int(inst.aktion[s])))
        hover.append(f"Zelle ({ys[s] + 1}, {xs[s] + 1}): " + ", ".join(f"{AKTION_NAMEN[a]} {politik[s, a]:.2f}" for a in gewaehlt))
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=_felder(lab, None), x=list(range(lab.spalten)), y=list(range(lab.zeilen)), zmin=-0.5, zmax=4.5, colorscale=_FELDER, showscale=False, hoverinfo="skip", xgap=2, ygap=2))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=texte, textfont=dict(size=22, color=farben), hovertext=hover, hoverinfo="text", showlegend=False))
    fig.add_trace(go.Scatter(x=[xs[lab.start]], y=[ys[lab.start]], mode="markers", marker=dict(symbol="square-open", size=44, color="#2c5aa0", line=dict(width=3)), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[-0.5, lab.spalten - 0.5], y=[-0.5, lab.zeilen - 0.5], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=300, margin=dict(l=5, r=5, t=28, b=5), title=dict(text=titel, font=dict(size=14)), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, constrain="domain", fixedrange=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, autorange="reversed", scaleanchor="x", fixedrange=True)
    return fig


def _log_achse(fig, ns):
    fig.update_xaxes(title_text="Läufe des Experten N (logarithmische Achse)", type="log", tickvals=list(ns), ticktext=[str(n) for n in ns])


def build_lernkurven(je_experte: dict, titel_y="Regret im Mittel", markiere=None):
    """Regret über der Zahl der Läufe des Experten, eine Linie je Experte. `je_experte`: Experte -> Zeilen {n, regret}."""
    fig = go.Figure()
    ns = None
    for typ, zeilen in je_experte.items():
        ns = [z["n"] for z in zeilen]
        fig.add_trace(go.Scatter(x=ns, y=[z["regret"] for z in zeilen], mode="lines+markers", name=typ, line=dict(color=C.EXPERTEN_FARBEN[typ], width=3),
                                 hovertemplate=f"{typ}, N = %{{x}}: Regret %{{y:.2f}}<extra></extra>"))
    if markiere is not None and markiere in (ns or []):
        fig.add_vline(x=markiere, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    _log_achse(fig, ns or C.NS)
    fig.update_yaxes(title_text=titel_y, rangemode="tozero")
    return _base(fig)


def build_ausfaelle(je_experte: dict):
    """Ausfälle (Regret über der Schwelle) je Zahl der Läufe, gruppiert nach Experte."""
    fig = go.Figure()
    n_lab = 0
    for typ, zeilen in je_experte.items():
        n_lab = zeilen[0]["labyrinthe"]
        fig.add_trace(go.Bar(x=[str(z["n"]) for z in zeilen], y=[z["ausfall"] for z in zeilen], name=typ, marker_color=C.EXPERTEN_FARBEN[typ],
                             hovertemplate=f"{typ}, N = %{{x}}: %{{y}} Ausfälle<extra></extra>"))
    fig.update_xaxes(title_text="Läufe des Experten N", type="category")
    fig.update_yaxes(title_text=f"Ausfälle (von {n_lab} Labyrinthen)", range=[0, max(n_lab, 1)])
    fig.update_layout(barmode="group")
    return _base(fig)


def build_abweichung_fehler(punkte: list):
    """Je Labyrinth ein Punkt: Abweichung von der Richtung des det-Experten (x) gegen echten Fehler (y), beide in erwarteten Schritten unter der eigenen Verteilung des Lerners.
    Auf der x-Achse liegen die Labyrinthe, in denen der Lerner abweicht, ohne einen Fehler zu machen."""
    fig = go.Figure()
    for null, name, farbe in ((True, "Regret 0", C.COLOR_OPTIMAL), (False, "Regret über 0", C.COLOR_FALSCH)):
        sel = [p for p in punkte if p.regret_null == null]
        fig.add_trace(go.Scatter(x=[p.abweichung for p in sel], y=[p.fehler for p in sel], mode="markers", name=name, marker=dict(color=farbe, size=8, opacity=0.65),
                                 hovertemplate="Abweichung %{x:.2f}, echter Fehler %{y:.2f}<extra></extra>"))
    hoch = max([p.abweichung for p in punkte] + [1.0])
    fig.add_trace(go.Scatter(x=[0, hoch], y=[0, hoch], mode="lines", line=dict(color="rgba(120,120,120,0.8)", dash="dot"), name="Fehler = Abweichung", hoverinfo="skip"))
    fig.update_xaxes(title_text="Abweichung von der Richtung des det-Experten (erwartete Schritte)", rangemode="tozero")
    fig.update_yaxes(title_text="Echter Fehler: nicht optimale Richtung (erwartete Schritte)", rangemode="tozero")
    return _base(fig, 360)
