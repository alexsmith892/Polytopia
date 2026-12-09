"""Render a self-contained preview of a saved starting layout."""

from pathlib import Path

import numpy as np

from .ml.features import DEEP, FIELD, FOREST, MOUNTAIN, RUIN, SHALLOW, VILLAGE

_TERRAIN = {
    SHALLOW: ("#86bfd2", "shallow water"),
    DEEP: ("#538dae", "deep water"),
    FIELD: ("#e2ecd9", "field"),
    MOUNTAIN: ("#a3a8b1", "mountain"),
    FOREST: ("#719879", "forest"),
}


def write_preview(layout_path: Path, output: Path) -> None:
    with np.load(layout_path, allow_pickle=False) as layout:
        terrain = layout["terrain"].reshape(14, 14)
        structures = layout["structure"].reshape(14, 14)
        capitals = layout["capitals"].ravel()
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 488" role="img">',
        "<title>14 by 14 Bardur Lakes starting board</title>",
        '<rect width="460" height="488" rx="12" fill="#152531"/>',
        '<g stroke="#152531" stroke-width="1">',
    ]
    for row in range(14):
        for column in range(14):
            color, name = _TERRAIN.get(terrain[row, column], ("#c8dae3", "ice"))
            x, y = 20 + column * 30, 20 + row * 30
            svg.append(
                f'<rect x="{x}" y="{y}" width="30" height="30" fill="{color}">'
                f"<title>Row {row + 1}, column {column + 1}: {name}</title></rect>"
            )
            tile = row * 14 + column
            if tile in capitals:
                seat = 1 if tile == capitals[0] else 2
                seat_color = "#1755a0" if seat == 1 else "#a23c29"
                svg.append(f'<circle cx="{x + 15}" cy="{y + 15}" r="11" fill="{seat_color}"/>')
                svg.append(
                    f'<text x="{x + 15}" y="{y + 20}" fill="white" stroke="none" '
                    f'text-anchor="middle" font-size="14" font-weight="bold">{seat}</text>'
                )
            elif structures[row, column] in (VILLAGE, RUIN):
                text = "V" if structures[row, column] == VILLAGE else "R"
                svg.append(
                    f'<text x="{x + 15}" y="{y + 19}" fill="#152531" stroke="none" '
                    f'text-anchor="middle" font-size="11" font-weight="bold">{text}</text>'
                )
    svg.extend(
        [
            "</g>",
            '<text x="20" y="467" fill="#f4f7fa" font-family="sans-serif" font-size="13">'
            "1 Player 1    2 Player 2    V Village    R Ruin</text>",
            "</svg>",
        ]
    )
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(svg) + "\n")
