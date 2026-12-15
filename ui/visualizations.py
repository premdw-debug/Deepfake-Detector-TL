"""Plotly charts. Colours match the verdict bands so the chart and the wording always agree."""
from __future__ import annotations

import plotly.graph_objects as go

from config.settings import SETTINGS


def score_bars(scores: dict[str, float], title: str = "") -> go.Figure:
    """One horizontal marker per model on a 0-1 axis, with the three verdict bands shaded behind it.

    `scores` maps model label -> raw fake score (uncalibrated softmax output).
    """
    lo, hi = SETTINGS.uncertain_low, SETTINGS.uncertain_high
    fig = go.Figure()
    for x0, x1, colour in ((0, lo, "rgba(20,184,166,.22)"), (lo, hi, "rgba(245,158,11,.22)"), (hi, 1, "rgba(244,63,94,.22)")):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=colour, line_width=0, layer="below")
    labels = list(scores)
    fig.add_trace(go.Scatter(
        x=[scores[k] for k in labels], y=labels, mode="markers+text", text=[f"{scores[k]:.3f}" for k in labels],
        textposition="top center", marker=dict(size=16, color="#e6e9f2", line=dict(width=2, color="#2dd4bf")),
        hovertemplate="%{y}: raw fake score %{x:.3f}<extra></extra>"))
    fig.update_layout(
        template="plotly_dark", title=title, height=110 + 55 * len(labels), margin=dict(l=10, r=10, t=40 if title else 10, b=40),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
        xaxis=dict(range=[0, 1], title="raw model score for 'fake' (uncalibrated)", gridcolor="#243055"),
        yaxis=dict(autorange="reversed"))
    return fig


def video_timeline(series: dict[str, list[tuple[float, float]]]) -> go.Figure:
    """Suspicious-score timeline: x = time in the video, y = that frame's highest face score, one line per model."""
    lo, hi = SETTINGS.uncertain_low, SETTINGS.uncertain_high
    fig = go.Figure()
    for y0, y1, colour in ((0, lo, "rgba(20,184,166,.18)"), (lo, hi, "rgba(245,158,11,.18)"), (hi, 1, "rgba(244,63,94,.18)")):
        fig.add_hrect(y0=y0, y1=y1, fillcolor=colour, line_width=0, layer="below")
    for label, pts in series.items():
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name=label,
                                 hovertemplate="%{x:.1f}s: raw fake score %{y:.3f}<extra>" + label + "</extra>"))
    fig.update_layout(template="plotly_dark", height=340, margin=dict(l=10, r=10, t=10, b=40),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(title="time in video (s)", gridcolor="#243055"),
                      yaxis=dict(title="highest fake score in frame (uncalibrated)", range=[0, 1], gridcolor="#243055"),
                      legend=dict(orientation="h", y=1.12))
    return fig
