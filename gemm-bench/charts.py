# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Small SVG chart helpers for the report: log-scale scatter / line panels with hover tooltips (``data-tip``),
colored through CSS custom properties so that the page's light and dark themes apply."""

from __future__ import annotations

import html
import math

W, H = 340, 250
PAD_L, PAD_R, PAD_T, PAD_B = 52, 12, 26, 40


def _log_ticks(lo: float, hi: float) -> list[float]:
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    return [10.0**e for e in range(a, b + 1)]


def _fmt_tick(v: float) -> str:
    e = round(math.log10(v))
    if -2 <= e <= 4:
        return f"{v:g}"
    return f"1e{e}"


def panel(title: str, series: list[dict], xlabel: str, ylabel: str, *, xlog=True, ylog=True, hline=None,
          xlim=None, ylim=None, yticks=None) -> str:
    """One chart panel. ``series``: [{name, cls, points: [(x, y, tip)], line: bool, front: [(x, y)] | None}]."""
    xs = [p[0] for s in series for p in s["points"]]
    ys = [p[1] for s in series for p in s["points"]]
    if not xs:
        return ""
    x0, x1 = xlim or (min(xs) / 1.5, max(xs) * 1.5)
    y0, y1 = ylim or (min(ys) / 3, max(ys) * 3)
    fx = (lambda v: math.log10(v)) if xlog else (lambda v: v)
    fy = (lambda v: math.log10(v)) if ylog else (lambda v: v)

    def X(v):
        return PAD_L + (fx(v) - fx(x0)) / (fx(x1) - fx(x0)) * (W - PAD_L - PAD_R)

    def Y(v):
        v = min(max(v, y0), y1)
        return H - PAD_B - (fy(v) - fy(y0)) / (fy(y1) - fy(y0)) * (H - PAD_T - PAD_B)

    out = [f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">',
           f'<text class="ctitle" x="{PAD_L}" y="15">{html.escape(title)}</text>']
    xt = _log_ticks(x0, x1) if xlog else []
    yt = yticks or (_log_ticks(y0, y1) if ylog else [])
    for t in xt:
        if x0 <= t <= x1:
            out.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{PAD_T}" y2="{H - PAD_B}"/>')
            out.append(f'<text class="tick" x="{X(t):.1f}" y="{H - PAD_B + 13}" text-anchor="middle">{_fmt_tick(t)}</text>')
    for t in yt:
        if y0 <= t <= y1:
            out.append(f'<line class="grid" x1="{PAD_L}" x2="{W - PAD_R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
            lab = f"{t:g}×" if hline else _fmt_tick(t)
            out.append(f'<text class="tick" x="{PAD_L - 5}" y="{Y(t) + 3.5:.1f}" text-anchor="end">{lab}</text>')
    if hline is not None:
        out.append(f'<line class="ref" x1="{PAD_L}" x2="{W - PAD_R}" y1="{Y(hline):.1f}" y2="{Y(hline):.1f}"/>')
    out.append(f'<line class="axis" x1="{PAD_L}" x2="{W - PAD_R}" y1="{H - PAD_B}" y2="{H - PAD_B}"/>')
    out.append(f'<text class="alabel" x="{(PAD_L + W - PAD_R) / 2:.0f}" y="{H - 6}" text-anchor="middle">{html.escape(xlabel)}</text>')
    out.append(f'<text class="alabel" transform="translate(12 {(PAD_T + H - PAD_B) / 2:.0f}) rotate(-90)" text-anchor="middle">{html.escape(ylabel)}</text>')
    for s in series:
        pts = sorted(s["points"], key=lambda p: p[0]) if s.get("line") else s["points"]
        if s.get("front"):
            d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in s["front"])
            out.append(f'<polyline class="front {s["cls"]}" points="{d}"/>')
        if s.get("line") and len(pts) > 1:
            d = " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in pts)
            out.append(f'<polyline class="line {s["cls"]}" points="{d}"/>')
        for x, y, tip in pts:
            shape = s.get("shape", "circle")
            cx, cy = X(x), Y(y)
            tip_attr = html.escape(tip, quote=True)
            if shape == "square":
                out.append(f'<rect class="mark {s["cls"]}" x="{cx - 4:.1f}" y="{cy - 4:.1f}" width="8" height="8" rx="1.5" data-tip="{tip_attr}"/>')
            elif shape == "diamond":
                out.append(f'<path class="mark {s["cls"]}" d="M{cx:.1f},{cy - 5:.1f} L{cx + 5:.1f},{cy:.1f} L{cx:.1f},{cy + 5:.1f} L{cx - 5:.1f},{cy:.1f} Z" data-tip="{tip_attr}"/>')
            else:
                out.append(f'<circle class="mark {s["cls"]}" cx="{cx:.1f}" cy="{cy:.1f}" r="{s.get("r", 4)}" data-tip="{tip_attr}"/>')
            if s.get("labels") and tip:
                pass
        for x, y, text in s.get("labels", []):
            if X(x) + 7 + 6.2 * len(text) > W - PAD_R:  # near the right edge: label on the left of the point
                out.append(f'<text class="dlabel" x="{X(x) - 7:.1f}" y="{Y(y) + 3.5:.1f}" text-anchor="end">{html.escape(text)}</text>')
            else:
                out.append(f'<text class="dlabel" x="{X(x) + 7:.1f}" y="{Y(y) + 3.5:.1f}">{html.escape(text)}</text>')
    out.append("</svg>")
    return "".join(out)


def legend(items: list[tuple[str, str, str]]) -> str:
    """[(label, cls, shape)]"""
    parts = []
    for label, cls, shape in items:
        if shape == "square":
            sw = f'<svg width="12" height="12"><rect class="mark {cls}" x="2" y="2" width="8" height="8" rx="1.5"/></svg>'
        elif shape == "diamond":
            sw = f'<svg width="12" height="12"><path class="mark {cls}" d="M6,1 L11,6 L6,11 L1,6 Z"/></svg>'
        elif shape == "front":
            sw = '<svg width="18" height="12"><polyline class="front" points="1,6 17,6"/></svg>'
        elif shape == "line":
            sw = f'<svg width="18" height="12"><line class="line {cls}" x1="1" x2="17" y1="6" y2="6"/></svg>'
        else:
            sw = f'<svg width="12" height="12"><circle class="mark {cls}" cx="6" cy="6" r="4"/></svg>'
        parts.append(f'<span class="lg">{sw}{html.escape(label)}</span>')
    return '<div class="legend">' + "".join(parts) + "</div>"
