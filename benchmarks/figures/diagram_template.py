#!/usr/bin/env python3
"""
diagram_template.py
-------------------
Anton Nekrutenko's Google Drawings SVG engine and deterministic diagram linter
for scientific manuscripts, grant proposals, and companion blog posts.

Derived directly from Anton's reference Google Drawings corpus
(BRC, flow, galactic_colors, gene_analysis_landscape, ai_setup, lexicmap,
logan, pulsar_network, InvocationReport, collectionSplit):

1. Pure #FFFFFF canvas; borderless (stroke="none") pastel rounded containers
   (rx=8) and nested step pills (rx=10) with soft drop shadows.
2. Canonical Google Drawings pastel pairs (outer container / inner pill / bar):
   - Sage green:  #D9EAD3 / #B6D7A8 / #6AA84F
   - Sky blue:    #CFE2F3 / #9FC5E8 / #3D85C6
   - Warm peach:  #FCE5CD / #F9CB9C / #E69138
   - Warm cream:  #FFF2CC / #FFE599 / #BF9000
   - Soft coral:  #F4CCCC / #EA9999 / #CC4125
3. Lexend geometric humanist sans-serif typography, pure #000000 ink inside
   pastel containers, whole-line <text> elements (never word-positioned x).
4. Standalone bold A / B / C panel letters (28-30px, #000000) positioned
   outside containers at top-left.
5. Crisp solid #000000 straight and orthogonal-tangent cubic-Bezier S-curve
   arrows routed in disjoint clearance bands (zero arrow-on-arrow crossings).
6. At most 1-2 concise centered lines per step pill (zero semicolons, zero
   database accession IDs, zero multi-bullet developer text walls).

Usage:
    # Generate example two-row architecture diagram (SVG + optional PNG)
    python3 diagram_template.py --output-dir figures/

    # Audit existing SVG or HTML-with-inline-SVG files for style & crossings
    python3 diagram_template.py --audit path/to/paper.html
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import Sequence

# =============================================================================
# Canonical Google Drawings Palette & Typography
# =============================================================================

WHITE = "#FFFFFF"
INK = "#000000"

GDRAW_PALETTE = {
    "sage": {"outer": "#D9EAD3", "inner": "#B6D7A8", "bar": "#6AA84F"},
    "sky": {"outer": "#CFE2F3", "inner": "#9FC5E8", "bar": "#3D85C6"},
    "peach": {"outer": "#FCE5CD", "inner": "#F9CB9C", "bar": "#E69138"},
    "cream": {"outer": "#FFF2CC", "inner": "#FFE599", "bar": "#BF9000"},
    "coral": {"outer": "#F4CCCC", "inner": "#EA9999", "bar": "#CC4125"},
}

LEXEND_STACK = (
    "'Lexend', 'Avenir Next', 'Nunito', -apple-system, BlinkMacSystemFont, "
    "'Segoe UI', Roboto, Arial, sans-serif"
)

LEXEND_GOOGLE_FONTS_LINK = (
    '<link href="https://fonts.googleapis.com/css2?family=Lexend:'
    'wght@300;400;500;600;700&display=swap" rel="stylesheet">'
)


# =============================================================================
# Reusable SVG Primitives
# =============================================================================

def esc(text: str) -> str:
    """Escape XML special characters for whole-line SVG <text> nodes."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def gdraw_defs(prefix: str = "gd") -> str:
    """Google Drawings soft container/pill drop shadows + solid black arrowheads."""
    return f"""
    <defs>
      <filter id="{prefix}Shadow" x="-6%" y="-6%" width="114%" height="118%">
        <feDropShadow dx="0" dy="2.2" stdDeviation="2.2" flood-color="#000000" flood-opacity="0.28"/>
      </filter>
      <filter id="{prefix}PillShadow" x="-6%" y="-8%" width="114%" height="124%">
        <feDropShadow dx="0" dy="1.8" stdDeviation="1.6" flood-color="#000000" flood-opacity="0.22"/>
      </filter>
      <marker id="{prefix}Arrow" markerUnits="userSpaceOnUse" viewBox="0 0 13 10"
              refX="11.2" refY="5.0" markerWidth="13" markerHeight="10" orient="auto">
        <path d="M 0.5,0.8 L 12.2,5.0 L 0.5,9.2 Z" fill="#000000"/>
      </marker>
      <marker id="{prefix}ArrowStart" markerUnits="userSpaceOnUse" viewBox="0 0 13 10"
              refX="1.8" refY="5.0" markerWidth="13" markerHeight="10" orient="auto">
        <path d="M 12.5,0.8 L 0.8,5.0 L 12.5,9.2 Z" fill="#000000"/>
      </marker>
    </defs>"""


class GDrawCanvas:
    """Builder for Anton Nekrutenko's Google Drawings architectural SVGs."""

    def __init__(
        self,
        width: int = 1360,
        height: int = 520,
        prefix: str = "gd",
        aria_label: str = "Scientific architecture diagram",
    ) -> None:
        self.width = width
        self.height = height
        self.prefix = prefix
        self.elements: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{esc(aria_label)}">',
            gdraw_defs(prefix),
            f'<rect width="{width}" height="{height}" fill="{WHITE}"/>',
        ]

    def panel_letter(self, x: float, y: float, letter: str, size: float = 30.0) -> None:
        """Standalone bold A/B/C label positioned OUTSIDE pastel containers."""
        self.label(x, y, letter, size=size, weight=700, anchor="middle")

    def label(
        self,
        x: float,
        y: float,
        text: str,
        size: float = 14.5,
        weight: int = 400,
        anchor: str = "middle",
        fill: str = INK,
    ) -> None:
        self.elements.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{LEXEND_STACK}" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{esc(text)}</text>'
        )

    def container(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        rx: float = 8.0,
        shadow: bool = True,
    ) -> None:
        """Borderless pastel outer container with soft Google Drawings drop shadow."""
        flt = f' filter="url(#{self.prefix}Shadow)"' if shadow else ""
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="{fill}" stroke="none"{flt}/>'
        )

    def pill(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        line1: str,
        line2: str = "",
        rx: float = 10.0,
        shadow: bool = True,
        size1: float = 13.8,
        weight1: int = 500,
        size2: float = 12.6,
        weight2: int = 400,
    ) -> None:
        """Nested pastel step pill with 1-2 centered #000000 whole-line labels."""
        flt = f' filter="url(#{self.prefix}PillShadow)"' if shadow else ""
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:.1f}" fill="{fill}" stroke="none"{flt}/>'
        )
        cx = x + w / 2.0
        if line2:
            self.label(cx, y + h * 0.41, line1, size=size1, weight=weight1)
            self.label(cx, y + h * 0.75, line2, size=size2, weight=weight2)
        else:
            self.label(cx, y + h * 0.60, line1, size=size1, weight=weight1)

    def arrow(self, x1: float, y1: float, x2: float, y2: float, sw: float = 2.4) -> None:
        """Straight solid #000000 arrow."""
        self.elements.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#000000" stroke-width="{sw}" marker-end="url(#{self.prefix}Arrow)"/>'
        )

    def s_curve_h(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        sw: float = 2.4,
        bidirectional: bool = False,
    ) -> None:
        """Horizontal-tangent cubic-Bezier S-curve between left/right pill edges."""
        xm = 0.5 * (x1 + x2)
        d = f"M {x1:.1f},{y1:.1f} C {xm:.1f},{y1:.1f} {xm:.1f},{y2:.1f} {x2:.1f},{y2:.1f}"
        ms = f' marker-start="url(#{self.prefix}ArrowStart)"' if bidirectional else ""
        self.elements.append(
            f'<path d="{d}" fill="none" stroke="#000000" stroke-width="{sw}"'
            f'{ms} marker-end="url(#{self.prefix}Arrow)"/>'
        )

    def s_curve_v(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        sw: float = 2.4,
        bidirectional: bool = False,
    ) -> None:
        """Vertical-tangent cubic-Bezier S-curve routed cleanly between rows."""
        ym = 0.5 * (y1 + y2)
        d = f"M {x1:.1f},{y1:.1f} C {x1:.1f},{ym:.1f} {x2:.1f},{ym:.1f} {x2:.1f},{y2:.1f}"
        ms = f' marker-start="url(#{self.prefix}ArrowStart)"' if bidirectional else ""
        self.elements.append(
            f'<path d="{d}" fill="none" stroke="#000000" stroke-width="{sw}"'
            f'{ms} marker-end="url(#{self.prefix}Arrow)"/>'
        )

    def l_curve_h_to_v(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        radius: float = 18.0,
        sw: float = 2.4,
    ) -> None:
        """Horizontal exit at (x1, y1) curving cleanly into vertical entry at (x2, y2)."""
        dx = 1.0 if x2 >= x1 else -1.0
        dy = 1.0 if y2 >= y1 else -1.0
        r = min(radius, abs(x2 - x1) * 0.45, abs(y2 - y1) * 0.45)
        d = (
            f"M {x1:.1f},{y1:.1f} "
            f"L {x2 - dx * r:.1f},{y1:.1f} "
            f"Q {x2:.1f},{y1:.1f} {x2:.1f},{y1 + dy * r:.1f} "
            f"L {x2:.1f},{y2:.1f}"
        )
        self.elements.append(
            f'<path d="{d}" fill="none" stroke="#000000" stroke-width="{sw}" '
            f'marker-end="url(#{self.prefix}Arrow)"/>'
        )

    def routed_band_channel(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        band_y: float,
        radius: float = 18.0,
        sw: float = 2.4,
    ) -> None:
        """
        Route a return/feedback arrow along a dedicated horizontal clearance band
        (y = band_y) with rounded corners so multiple feedback loops never cross.
        """
        dy1 = 1.0 if band_y >= y1 else -1.0
        dy2 = 1.0 if y2 >= band_y else -1.0
        dx = 1.0 if x2 >= x1 else -1.0
        r = min(radius, abs(band_y - y1) * 0.45, abs(y2 - band_y) * 0.45, abs(x2 - x1) * 0.25)
        d = (
            f"M {x1:.1f},{y1:.1f} "
            f"L {x1:.1f},{band_y - dy1 * r:.1f} "
            f"Q {x1:.1f},{band_y:.1f} {x1 + dx * r:.1f},{band_y:.1f} "
            f"L {x2 - dx * r:.1f},{band_y:.1f} "
            f"Q {x2:.1f},{band_y:.1f} {x2:.1f},{band_y + dy2 * r:.1f} "
            f"L {x2:.1f},{y2:.1f}"
        )
        self.elements.append(
            f'<path d="{d}" fill="none" stroke="#000000" stroke-width="{sw}" '
            f'marker-end="url(#{self.prefix}Arrow)"/>'
        )

    def metric_bar(
        self,
        x: float,
        y: float,
        track_w: float,
        frac: float,
        bar_fill: str,
        left_label: str,
        right_label: str,
        h: float = 18.0,
    ) -> None:
        """Clean rounded horizontal comparison bar inside a pastel summary card."""
        frac_clamped = max(0.015, min(1.0, frac))
        self.label(x, y - 5, left_label, size=12.8, weight=500, anchor="start")
        self.label(x + track_w, y - 5, right_label, size=12.8, weight=600, anchor="end")
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{track_w:.1f}" height="{h:.1f}" '
            f'rx="6.0" fill="{WHITE}" stroke="none"/>'
        )
        self.elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{track_w * frac_clamped:.1f}" '
            f'height="{h:.1f}" rx="6.0" fill="{bar_fill}" stroke="none"/>'
        )

    def render(self) -> str:
        return "\n".join(self.elements + ["</svg>"])


# =============================================================================
# Deterministic SVG Diagram Style & Crossing Auditor
# =============================================================================

ID_POLLUTION_PATTERNS = [
    r"\bPRJ[A-Z]{2}\d+\b",
    r"\bGSE\d+\b",
    r"\b[ES]RR\d+\b",
    r"\b[ES]RP\d+\b",
    r"\bSAM[ND]\d+\b",
    r"\bGCF_\d+",
    r"\bGCA_\d+",
    r"\bSRM\s*2374\b",
    r"\bHG00\d\b",
    r"\bGM\d{5}\b",
    r"\bNA12878\b",
    r"\bILM_AGR\b",
]

DARK_DASHBOARD_HEXES = {"#0f172a", "#1e293b", "#111827", "#090d16", "#18181b"}


Point = tuple[float, float]
Segment = tuple[Point, Point]


def _cubic_pt(p0: Point, p1: Point, p2: Point, p3: Point, t: float) -> Point:
    u = 1.0 - t
    return (
        u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0],
        u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1],
    )


def _quad_pt(p0: Point, p1: Point, p2: Point, t: float) -> Point:
    u = 1.0 - t
    return (
        u**2 * p0[0] + 2 * u * t * p1[0] + t**2 * p2[0],
        u**2 * p0[1] + 2 * u * t * p1[1] + t**2 * p2[1],
    )


def _sample_path_d(d: str, steps: int = 16) -> list[Segment]:
    """Sample M / L / C / Q SVG path commands into polyline segments for crossing checks."""
    tokens = re.findall(r"[MLCQZmlcqz]|[-+]?\d*\.?\d+", d)
    segs: list[Segment] = []
    idx = 0
    cur: Point = (0.0, 0.0)
    cmd = ""
    while idx < len(tokens):
        tok = tokens[idx]
        if re.match(r"^[MLCQZmlcqz]$", tok):
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                continue
        if cmd == "M":
            cur = (float(tokens[idx]), float(tokens[idx + 1]))
            idx += 2
            cmd = "L"
        elif cmd == "L":
            nxt = (float(tokens[idx]), float(tokens[idx + 1]))
            segs.append((cur, nxt))
            cur = nxt
            idx += 2
        elif cmd == "C":
            p1 = (float(tokens[idx]), float(tokens[idx + 1]))
            p2 = (float(tokens[idx + 2]), float(tokens[idx + 3]))
            p3 = (float(tokens[idx + 4]), float(tokens[idx + 5]))
            prev = cur
            for k in range(1, steps + 1):
                pt = _cubic_pt(cur, p1, p2, p3, k / steps)
                segs.append((prev, pt))
                prev = pt
            cur = p3
            idx += 6
        elif cmd == "Q":
            p1 = (float(tokens[idx]), float(tokens[idx + 1]))
            p2 = (float(tokens[idx + 2]), float(tokens[idx + 3]))
            prev = cur
            for k in range(1, steps + 1):
                pt = _quad_pt(cur, p1, p2, k / steps)
                segs.append((prev, pt))
                prev = pt
            cur = p2
            idx += 4
        else:
            break
    return segs


def _segments_properly_intersect(s1: Segment, s2: Segment, eps: float = 2.5) -> bool:
    """Return True if two connector segments cross in their interiors (beyond endpoint radius eps)."""
    (x1, y1), (x2, y2) = s1
    (x3, y3), (x4, y4) = s2

    # Ignore shared or near-shared endpoints (arrows meeting at a pill boundary)
    for ax, ay in ((x1, y1), (x2, y2)):
        for bx, by in ((x3, y3), (x4, y4)):
            if (ax - bx) ** 2 + (ay - by) ** 2 <= eps**2:
                return False

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return False

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    return 0.02 < t < 0.98 and 0.02 < u < 0.98


def _point_near_rect(pt: Point, rect: tuple[float, float, float, float], tol: float = 6.0) -> bool:
    rx, ry, rw, rh = rect
    return (rx - tol <= pt[0] <= rx + rw + tol) and (ry - tol <= pt[1] <= ry + rh + tol)


def _segment_pierces_rect(seg: Segment, rect: tuple[float, float, float, float], inset: float = 3.0) -> bool:
    """Return True if a sampled segment passes through the interior of a pill rectangle."""
    rx, ry, rw, rh = rect
    ix1, iy1, ix2, iy2 = rx + inset, ry + inset, rx + rw - inset, ry + rh - inset
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    (x1, y1), (x2, y2) = seg
    for k in range(1, 8):
        t = k / 8.0
        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)
        if ix1 < px < ix2 and iy1 < py < iy2:
            return True
    return False


def audit_svg_string(svg_xml: str, label: str = "svg") -> list[str]:
    """Audit one <svg> block against Anton's Google Drawings diagram rules."""
    issues: list[str] = []
    try:
        root = ET.fromstring(svg_xml)
    except ET.ParseError as exc:
        return [f"[{label}] XML parse error: {exc}"]

    connectors: list[tuple[str, list[Segment]]] = []
    pills: list[tuple[str, tuple[float, float, float, float]]] = []

    def walk(el: ET.Element, in_defs: bool = False) -> None:
        tag = el.tag.split("}")[-1]
        if tag == "defs":
            in_defs = True

        if not in_defs:
            if tag == "rect":
                fill = (el.attrib.get("fill") or "").strip().lower()
                stroke = (el.attrib.get("stroke") or "none").strip().lower()
                flt = el.attrib.get("filter", "")
                if fill in DARK_DASHBOARD_HEXES:
                    issues.append(f"[{label}] Dark dashboard fill '{fill}' banned; use pure #FFFFFF canvas and Google Drawings pastels.")
                if stroke not in ("none", ""):
                    issues.append(f"[{label}] Bordered <rect stroke='{stroke}'> detected; Google Drawings containers/pills must use stroke='none' + soft drop shadow.")
                if "PillShadow" in flt:
                    rx = float(el.attrib.get("x", "0"))
                    ry = float(el.attrib.get("y", "0"))
                    rw = float(el.attrib.get("width", "0"))
                    rh = float(el.attrib.get("height", "0"))
                    pills.append((f"pill@({rx:.0f},{ry:.0f},{rw:.0f}x{rh:.0f})", (rx, ry, rw, rh)))

            elif tag == "text":
                txt = "".join(el.itertext()).strip()
                ff = el.attrib.get("font-family", "")
                if ff and "Lexend" not in ff:
                    issues.append(f"[{label}] <text> '{txt[:28]}' missing 'Lexend' in font-family.")
                if ";" in txt:
                    issues.append(f"[{label}] Semicolon inside diagram <text>: '{txt}'.")
                for pat in ID_POLLUTION_PATTERNS:
                    if re.search(pat, txt):
                        issues.append(f"[{label}] Accession/ID pollution inside diagram <text>: '{txt}'.")

            elif tag == "line":
                if el.attrib.get("marker-end") or el.attrib.get("marker-start"):
                    p1 = (float(el.attrib["x1"]), float(el.attrib["y1"]))
                    p2 = (float(el.attrib["x2"]), float(el.attrib["y2"]))
                    connectors.append((f"line({p1}->{p2})", [(p1, p2)]))

            elif tag == "path":
                if el.attrib.get("marker-end") or el.attrib.get("marker-start"):
                    d = el.attrib.get("d", "")
                    segs = _sample_path_d(d)
                    if segs:
                        connectors.append((f"path({d[:34]}...)", segs))

        for child in el:
            walk(child, in_defs=in_defs)

    walk(root)

    # Pairwise connector crossing check
    for i in range(len(connectors)):
        name_i, segs_i = connectors[i]
        for j in range(i + 1, len(connectors)):
            name_j, segs_j = connectors[j]
            crossed = False
            for s1 in segs_i:
                for s2 in segs_j:
                    if _segments_properly_intersect(s1, s2):
                        issues.append(
                            f"[{label}] Crossing connector arrows detected between {name_i} and {name_j}; "
                            f"route feedback curves in disjoint clearance bands."
                        )
                        crossed = True
                        break
                if crossed:
                    break

    # Connector piercing non-endpoint step pills check
    for cname, segs in connectors:
        start_pt = segs[0][0]
        end_pt = segs[-1][1]
        for pname, rect in pills:
            if _point_near_rect(start_pt, rect) or _point_near_rect(end_pt, rect):
                continue
            if any(_segment_pierces_rect(seg, rect) for seg in segs):
                issues.append(
                    f"[{label}] Connector {cname} cuts across {pname}; route around pills in a dedicated clearance band."
                )

    return issues


def audit_file(path: pathlib.Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".svg":
        return audit_svg_string(text, label=path.name)
    all_issues: list[str] = []
    # Check HTML/CSS for banned vertical side-border accent stripes (border-left / border-right / border-inline-start)
    for m in re.finditer(
        r"\b(border-(?:left|right|inline-start|inline-end))\s*:\s*([^;}\n]+)",
        text,
        flags=re.I,
    ):
        prop, val = m.group(1), m.group(2).strip()
        if val.lower() not in ("none", "0", "0px"):
            all_issues.append(
                f"[{path.name}] Banned vertical side border '{prop}: {val}' detected; "
                f"never use vertical left/right accent stripes on abstract boxes, cards, or callouts."
            )
    svg_blocks = re.findall(r"<svg\b[^>]*>.*?</svg>", text, flags=re.S)
    if not svg_blocks:
        all_issues.append(f"[{path.name}] No <svg> blocks found to audit.")
        return all_issues
    for idx, block in enumerate(svg_blocks, start=1):
        all_issues.extend(audit_svg_string(block, label=f"{path.name}#fig{idx}"))
    return all_issues


# =============================================================================
# Demonstration Diagram Generator
# =============================================================================

def generate_example_diagram(output_dir: str = "figures", render_png: bool = True) -> None:
    """Generate a reference two-panel Google Drawings architecture SVG (+ PNG if rsvg-convert exists)."""
    os.makedirs(output_dir, exist_ok=True)
    c = GDrawCanvas(
        width=1320,
        height=430,
        prefix="ex",
        aria_label="Open-loop batch workflow versus closed-loop architecture",
    )

    # Row A: Open-loop batch workflow
    c.panel_letter(34, 52, "A")
    c.label(76, 30, "Open-loop batch workflow (processes 100% of every archive)", size=16.0, weight=700, anchor="start")
    c.container(72, 42, 1216, 112, GDRAW_PALETTE["cream"]["outer"])
    row_a = [
        ("Public read archive", "100% file transfer", GDRAW_PALETTE["cream"]["inner"]),
        ("Static mapper", "Background + target", GDRAW_PALETTE["cream"]["inner"]),
        ("Scratch alignment file", "Multi-GB sort & index", GDRAW_PALETTE["coral"]["inner"]),
        ("End-of-file inference", "Post-hoc QC only", GDRAW_PALETTE["cream"]["inner"]),
    ]
    px = 98
    for idx, (l1, l2, fill) in enumerate(row_a):
        c.pill(px, 64, 266, 68, fill, l1, l2)
        if idx < len(row_a) - 1:
            c.arrow(px + 268, 98, px + 300, 98)
        px += 304

    # Row B: Closed-loop architecture with non-crossing band feedback
    c.panel_letter(34, 214, "B")
    c.label(76, 192, "Closed-loop architecture (task-generic engine + declarative profile)", size=16.0, weight=700, anchor="start")
    c.container(72, 204, 240, 192, GDRAW_PALETTE["sky"]["outer"])
    c.label(192, 230, "Declarative profile", size=14.2, weight=700)
    c.pill(92, 246, 200, 56, GDRAW_PALETTE["sky"]["inner"], "Reference & loci", "Target coordinates")
    c.pill(92, 318, 200, 56, GDRAW_PALETTE["sky"]["inner"], "Background sketch", "Host / rRNA syncmers")

    c.container(348, 204, 940, 192, GDRAW_PALETTE["sage"]["outer"])
    c.label(818, 230, "Closed-loop CPU execution engine (zero intermediate alignment files)", size=14.2, weight=700)
    steps = [
        ("1. Sense & pilot", "Select mapper", GDRAW_PALETTE["sage"]["inner"]),
        ("2. In-RAM filter", "Drop background", GDRAW_PALETTE["sage"]["inner"]),
        ("3. Condition", "Live priors", GDRAW_PALETTE["peach"]["inner"]),
        ("4. Sufficiency", "Stop on convergence", GDRAW_PALETTE["peach"]["inner"]),
        ("5. Local zoom", "Parquet cohort store", GDRAW_PALETTE["sky"]["inner"]),
    ]
    sx = 368
    centers: list[float] = []
    for idx, (l1, l2, fill) in enumerate(steps):
        c.pill(sx, 248, 162, 66, fill, l1, l2)
        centers.append(sx + 81)
        if idx < len(steps) - 1:
            c.arrow(sx + 164, 281, sx + 182, 281)
        sx += 184

    # Profile -> Step 1 & Step 2 using non-crossing orthogonal routes
    c.s_curve_h(292, 274, 368, 281)
    c.l_curve_h_to_v(292, 346, centers[1] - 26, 314)

    # Non-crossing feedback channel in dedicated lower band (y = 366)
    c.routed_band_channel(centers[3], 314, centers[1] + 26, 314, band_y=366)
    c.label(0.5 * (centers[1] + 26 + centers[3]), 386, "Wave-by-wave sufficiency feedback", size=12.4, weight=500)

    svg_str = c.render()
    issues = audit_svg_string(svg_str, label="example_architecture.svg")
    if issues:
        for issue in issues:
            print(f"[ERROR] {issue}", file=sys.stderr)
        sys.exit(1)

    svg_path = pathlib.Path(output_dir) / "example_architecture.svg"
    svg_path.write_text(svg_str + "\n", encoding="utf-8")
    print(f"Exported verified Google Drawings SVG to: {svg_path}")

    if render_png and shutil.which("rsvg-convert"):
        png_path = pathlib.Path(output_dir) / "example_architecture.png"
        subprocess.run(
            ["rsvg-convert", "-w", "2400", str(svg_path), "-o", str(png_path)],
            check=True,
        )
        print(f"Rendered 2x visual-inspection PNG to: {png_path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or audit Anton Nekrutenko Google Drawings SVG diagrams"
    )
    parser.add_argument(
        "--output-dir",
        default="figures",
        help="Target output directory for demonstration diagram",
    )
    parser.add_argument(
        "--audit",
        nargs="+",
        metavar="FILE",
        help="Audit one or more .svg or .html files for Google Drawings rules and arrow crossings",
    )
    parser.add_argument(
        "--no-png",
        action="store_true",
        help="Skip optional rsvg-convert PNG rasterization when generating example diagram",
    )
    args = parser.parse_args(argv)

    if args.audit:
        total_issues = 0
        for raw_p in args.audit:
            p = pathlib.Path(raw_p)
            issues = audit_file(p)
            for issue in issues:
                print(f"[VIOLATION] {issue}")
            total_issues += len(issues)
        if total_issues == 0:
            print(f"[CLEAN] Audited {len(args.audit)} file(s): 0 Google Drawings style or crossing violations.")
            return 0
        print(f"[FAIL] {total_issues} violation(s) detected.", file=sys.stderr)
        return 1

    generate_example_diagram(args.output_dir, render_png=not args.no_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
