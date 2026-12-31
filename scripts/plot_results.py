"""Redraw Figures 2 and 3 as SVGs from rounded Table 1 means.

Run from an installed source checkout. The manuscript PNGs in paper/ are
archival originals. Layout and type in these generated figures may differ.
"""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from interventions.metrics import effects

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "paper" / "tables.json"
ORDER = ("000", "100", "001", "101", "010", "110", "011", "111")
TEAL, RUST, INK, GRID = "#047e79", "#c55434", "#203440", "#cedbd9"
GAMES = {"B": "Breakout", "X": "Boxing"}


def add(parent, tag, **attributes):
    return ET.SubElement(parent, tag, {
        k.replace("_", "-"): f"{v:.4f}" if isinstance(v, float) else str(v)
        for k, v in attributes.items()
    })


def sheet(width, height, title, description):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", role="img",
                     viewBox=f"0 0 {width} {height}", width=str(width), height=str(height))
    add(svg, "title").text = title
    add(svg, "desc").text = description
    add(svg, "rect", width=width, height=height, fill="white")
    return svg


def label(svg, x, y, text, size=16, anchor="middle", **attrs):
    add(svg, "text", x=x, y=y, fill=INK, font_size=size, font_family="Arial, sans-serif",
        text_anchor=anchor, **attrs).text = text


def line(svg, x1, y1, x2, y2, color=GRID, weight=1, **attrs):
    add(svg, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color,
        stroke_width=weight, **attrs)


def cube_figure(table):
    svg = sheet(1160, 706, "Pong returns across all eight component swaps",
                "Six transfers at two checkpoints. Each dot shows one run and one arm.")
    for col, (game, name) in enumerate(GAMES.items()):
        x0 = 126 + 516 * col
        label(svg, x0, 40, f"Pong → {name}", 23, "start", font_weight="bold")
        for row, phase in enumerate(("early", "late")):
            top = 62 + row * 250
            if col == 0:
                label(svg, 76, top + 101, "Early" if row == 0 else "Late", 17, "end",
                      font_weight="bold")
                label(svg, 76, top + 123, "t = 8" if row == 0 else "endpoint", 14, "end")
            for pair in range(4):
                add(svg, "rect", x=x0 + pair * 120, y=top, width=120, height=204,
                    fill="#f4f9f8" if pair % 2 == 0 else "#fcf7f5")
                line(svg, x0 + pair * 120, top, x0 + pair * 120, top + 204)
            for tick in (-21, -20, 0, 20):
                y = top + 102 - tick * 4.25
                line(svg, x0, y, x0 + 480, y, RUST if tick == -21 else GRID,
                     stroke_dasharray="5 4" if tick == -21 else "none")
                if tick != -21:
                    label(svg, x0 - 9, y + 5, str(tick), 15, "end")
            line(svg, x0, top, x0, top + 204, INK, 1.5)
            line(svg, x0, top + 204, x0 + 480, top + 204, INK, 1.5)
            for index, arm in enumerate(ORDER):
                x = x0 + 30 + 60 * index
                color = TEAL if arm[1] == "0" else RUST
                if row:
                    label(svg, x, top + 25 + 204, arm)
                for i in (1, 2, 3):
                    run = f"{game}{i}"
                    score = table[run][phase][arm]
                    point = add(svg, "circle", cx=x + 11 * (i - 2), cy=top + 102 - score * 4.25,
                                r=5, stroke=color, stroke_width=1.6,
                                fill=color if arm[2] == "0" else "white",
                                opacity=0.53 if run in ("X2", "X3") else 1,
                                data_run=run, data_phase=phase, data_arm=arm, data_score=score)
                    add(point, "title").text = f"{run} · {phase} · {arm} · {score:g}"
    label(svg, 23, 290, "Pong return", 18, transform="rotate(-90 23 290)")
    label(svg, 620, 584, "Component source in E/R/H order   (0 = old, 1 = adapted)", 19)
    for i, (title, color) in enumerate(zip(("Old R", "Adapted R", "Old H", "Adapted H"),
                                           (TEAL, RUST, INK, INK), strict=True)):
        x = 318 + 155 * i
        add(svg, "circle", cx=x, cy=628, r=6, stroke=color, stroke_width=2,
            fill=color if i != 3 else "white")
        label(svg, x + 16, 634, title, 17, "start")
    label(svg, 580, 679, "Dots from left to right show runs 1–3. Lighter dots indicate "
          "Boxing runs with means only. The dashed line marks −21.", 15)
    return svg


def marker(svg, game, x, y, hollow=False, **attrs):
    color = RUST if game == "B" else TEAL
    r = 7 if hollow else 9
    style = dict(fill="white" if hollow else color, stroke=color, stroke_width=2)
    if game == "X":
        return add(svg, "rect", x=x-r, y=y-r, width=2*r, height=2*r, **style, **attrs)
    coords = f"{x},{y-r} {x-r},{y+r} {x+r},{y+r}"
    return add(svg, "polygon", points=coords, **style, **attrs)


def template_figure(table):
    svg = sheet(770, 704, "Joint restoration and the dynamics–heads interaction",
                "Late results with the bounded-return template. Inset shows update eight.")
    label(svg, 108, 37, "Late endpoints", 24, "start", font_weight="bold")
    for i, game in enumerate(GAMES):
        marker(svg, game, 117 + 147*i, 73)
        label(svg, 134 + 147*i, 79, GAMES[game], 17, "start")
    line(svg, 393, 73, 439, 73, INK, 2, stroke_dasharray="8 5")
    label(svg, 452, 79, "Template   I_RH = 25 + Q_RH / 4", 16, "start")
    label(svg, 406, 664, "Joint restoration Q_RH (% of G)", 19)
    label(svg, 30, 356, "Pairwise interaction I_RH (% of G)", 19, transform="rotate(-90 30 356)")
    label(svg, 406, 692, "Lighter squares indicate Boxing runs with means only.", 15)

    def panel(phase, left, top, width, height, xrange, yrange, xticks, yticks):
        def x(q):
            return left + width * (q - xrange[0]) / (xrange[1] - xrange[0])

        def y(i):
            return top + height * (yrange[1] - i) / (yrange[1] - yrange[0])

        early = phase == "early"
        add(svg, "rect", x=left, y=top, width=width, height=height, fill="white", stroke=GRID)
        for tick in xticks:
            line(svg, x(tick), top, x(tick), top + height)
            label(svg, x(tick), top + height + 23, str(tick))
        for tick in yticks:
            line(svg, left, y(tick), left + width, y(tick))
            label(svg, left - 10, y(tick) + 5, str(tick), 16, "end")
        line(svg, left, top, left, top + height, INK, 1.5)
        line(svg, left, top + height, left + width, top + height, INK, 1.5)
        if early:
            label(svg, left+12, top+23, "Early (t = 8)", 16, "start", font_weight="bold")
            line(svg, left, y(0), left + width, y(0), INK, 1.5, stroke_dasharray="4 4")
        else:
            line(svg, left, y(25+xrange[0]/4), left+width, y(25+xrange[1]/4),
                 INK, 2.5, stroke_dasharray="8 5")
        for run, stages in table.items():
            values = effects(stages[phase])
            q, i = values["Q_RH"], values["I_RH"]
            point = marker(svg, run[0], x(q), y(i), early, data_run=run,
                           data_phase=phase, data_q=q, data_i=i,
                           opacity=0.53 if run in ("X2", "X3") else 1)
            add(point, "title").text = f"{run} · {phase} · Q_RH {q:.2f}, I_RH {i:.2f}"

    panel("late", 108, 104, 612, 502, (28, 103), (25, 53), (30, 50, 70, 90, 100), (30, 40, 50))
    add(svg, "rect", x=379, y=354, width=325, height=233, fill="white", stroke=GRID)
    panel("early", 435, 369, 251, 180, (95, 101.5), (-0.44, 0.44),
          (96, 98, 100), (-0.4, 0, 0.4))
    return svg


def render(directory):
    table = json.loads(TABLE.read_text(encoding="utf-8"))["table1"]
    directory.mkdir(parents=True, exist_ok=True)
    for name, draw in (("results", cube_figure), ("template", template_figure)):
        target = directory / f"{name}.svg"
        ET.ElementTree(draw(table)).write(target, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    render(parser.parse_args().output_dir)
