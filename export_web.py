#!/usr/bin/env python
"""Export a deck to the data files used by the website in site/.

Usage:
    ./export_web.py DECK QUESTIONS_CSV [--wind WIND_FILE] [--scale SCALE] [--land GEOJSON]

DECK is a .deck file (see README), it provides the position of each card
and the shapes. WIND_FILE and SCALE are the ones used to generate the shapes
of the deck with `cards.py shapes`. QUESTIONS_CSV provides the French text,
the ID and the mood of each card, matched to the deck through the English text.

Five files are written in site/data/world/ for a deck made by world_deck.py,
and in site/data/deck/ for a printed deck:

- deck.json: the questions (id, position, mood, fr, en), the palettes, the
  layout of the map (its cells, whether it wraps around, the size of the
  wind grid) and the mood of every cell of the map, with or without a card,
  row by row from the lowest y.
- shapes.bin: the shapes of each cell of the map.
- wind.bin: the wind over the map, as a grid of points covering the
  exported cells, row by row from the lowest y. Each point is two i8:
  the wind along x and y, mapped from [-WIND_MAX, WIND_MAX] m/s to
  [-127, 127].
- land.json: the land of the Earth on the map, from the land file of
  Natural Earth (GEOJSON, public domain, naturalearthdata.com): "land" has
  its outlines, to fill, and "coast" its coasts, to draw. Each is a list of
  lines, each a flat list x, y, x, y…
- land.png: the same land as a small grey picture of the map, white on
  land, LAND_RESOLUTION pixels per cell, with the top of the map on its
  first row.

The logo of each mood is written in site/img/.

Layout of shapes.bin (little endian):
    u32             number of cells
    per cell:       i8 x, i8 y, u16 number of shapes
    per shape:      6 bytes
        24 bits     x (low 12 bits) and y (high 12 bits), relative to the cell,
                    mapped from [-COORD_MARGIN, 1 + COORD_MARGIN] to [0, 4095]
        u8          r, mapped from [0, R_MAX] to [0, 255]. Radius of a dot,
                    or length of a dash.
        u8          direction of the wind along a dash, mapped from
                    [0, 2 pi[ to [0, 254]. 255 for a dot.
        u8          index of the color in a palette (0-2)

Cells are sorted by row (y), then by column (x). A shape is in the cell that
contains its center, with the index of the color it has on the card of that
cell. On the website a shape has the same color everywhere, so the part of
a shape that overlaps another card has another color than in print.
"""

import argparse
import json
import random as rd
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import world_deck
from board import get_board
from constants import COLOR_PALETTES, WIND_PATH, Category
from world_deck import MOODS

ROOT = Path(__file__).parent
SITE_DATA = ROOT / 'site' / 'data'
LAND_PATH = ROOT / 'data' / 'ne_50m_land.geojson'
SITE_IMG = ROOT / 'site' / 'img'

# Part of the 500x500 card that contains the logo, as an SVG viewBox.
LOGO_VIEWBOX = '175 -325 150 150'

COORD_MARGIN = 0.125
# Land: detail kept, in degrees, and how far outside the map it is still exported, in cards.
COAST_TOLERANCE = 0.04
COAST_MARGIN = 0.4
# Pixels per cell of land.png, and samples per pixel along x and y, to smooth its coasts.
LAND_RESOLUTION = 24
LAND_SAMPLES = 4
R_MAX = 0.064
WIND_MAX = 25.0


@dataclass
class Layout:
    """The cells of a map that are exported."""
    left: int
    bottom: int
    width: int
    height: int
    # Whether the left and the right sides of the map are the same place.
    wrap: bool
    # Points of the wind grid, along x and y.
    field: tuple[int, int]
    directory: Path

    def cells(self):
        return [(x, y)
                for y in range(self.bottom, self.bottom + self.height)
                for x in range(self.left, self.left + self.width)]

    def field_points(self):
        """Coordinates of the points of the wind grid, and the distance between them."""
        step = self.width / self.field[0]
        x = self.left + (np.arange(self.field[0]) + 0.5) * step
        y = self.bottom + (np.arange(self.field[1]) + 0.5) * step
        return *np.meshgrid(x, y), step


def layout_of(deck: dict) -> Layout:
    """The cells to export for a deck."""
    if deck.get('layout') == 'world':
        # The whole Earth, see world_deck.py.
        grid = world_deck.Grid(deck['width'], deck['height'])
        return Layout(grid.left, grid.bottom, grid.width, grid.height,
                      True, (grid.width * 8, grid.height * 8), SITE_DATA / 'world')
    # A printed deck, with the wind around it.
    return Layout(-8, -8, 16, 16, False, (128, 128), SITE_DATA / 'deck')


def load_questions(deck: dict, csv_path: Path) -> list[dict]:
    by_english = {record['Traduction'].strip(): record for record in world_deck.read_questions(csv_path)}

    mood_names = list(MOODS)
    questions = []
    for card in deck['cards']:
        record = by_english.get(card['statement'].strip())
        if record is None:
            raise SystemExit(f'No question of {csv_path} has this text in English: {card["statement"]!r}')
        mood = record['Mood']
        assert MOODS[mood].name == card['category'], card
        questions.append({
            'id': int(record['ID']),
            'x': card['position'][0],
            'y': card['position'][1],
            'mood': mood_names.index(mood),
            'title': record['Question'].startswith('<big>'),
            'fr': record['Question'].strip(),
            'en': record['Traduction'].strip(),
        })
    return questions


def export_shapes(shapes: list[dict], layout: Layout) -> bytes:
    kinds = np.array([s['t'] == 'c' for s in shapes])
    # Both ends of each shape. For dots, the two ends are the center.
    ends = np.array([
        (s['cx'], s['cy'], s['cx'], s['cy']) if s['t'] == 'c'
        else (s['x1'], s['y1'], s['x2'], s['y2'])
        for s in shapes
    ])
    radii = np.array([s['r'] if s['t'] == 'c' else 0.0 for s in shapes])

    centers = (ends[:, :2] + ends[:, 2:]) / 2
    deltas = ends[:, :2] - ends[:, 2:]
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    angles = np.arctan2(deltas[:, 1], deltas[:, 0]) % (2 * np.pi)
    sizes = np.where(kinds, radii, lengths)

    q_size = np.clip(np.round(sizes / R_MAX * 255), 0, 255).astype(np.uint8)
    q_angle = np.where(kinds, 255, np.round(angles / (2 * np.pi) * 255) % 255).astype(np.uint8)

    def strictly_inside(points, low, high):
        return ((points > low) & (points < high)).all(axis=1)

    header = []
    body = []
    for x, y in layout.cells():
        offset = np.array([x, y])
        first = ends[:, :2] - offset
        second = ends[:, 2:] - offset

        # Same iteration and same seed as card_draw.draw_card,
        # to get the same color for each shape.
        considered = strictly_inside(first, -1, 2) | strictly_inside(second, -1, 2)
        indices = np.flatnonzero(considered)
        rd.seed(str((x, y)))
        colors = np.array([rd.choice((0, 1, 2)) for _ in indices], dtype=np.uint8)

        local = centers[indices] - offset
        owned = ((local >= 0) & (local < 1)).all(axis=1)
        indices = indices[owned]
        colors = colors[owned]
        local = local[owned]
        q = np.clip(np.round((local + COORD_MARGIN) / (1 + 2 * COORD_MARGIN) * 4095),
                    0, 4095).astype(np.uint32)
        packed = q[:, 0] | (q[:, 1] << 12)

        records = np.zeros((len(indices), 6), dtype=np.uint8)
        records[:, 0] = packed & 0xff
        records[:, 1] = (packed >> 8) & 0xff
        records[:, 2] = (packed >> 16) & 0xff
        records[:, 3] = q_size[indices]
        records[:, 4] = q_angle[indices]
        records[:, 5] = colors

        header.append(struct.pack('<bbH', x, y, len(indices)))
        body.append(records.tobytes())

    return struct.pack('<I', len(header)) + b''.join(header) + b''.join(body)


def export_board(questions: list[dict], layout: Layout) -> list[int]:
    """Mood of each exported cell: the one a card there has or would have."""
    if not layout.wrap:
        radius = layout.width // 2
        board = get_board(radius)
        for q in questions:
            assert board[q['x'] + radius, q['y'] + radius] == q['mood'] + 1, q
        return [int(board[x + radius, y + radius]) - 1 for x, y in layout.cells()]

    moods = {(q['x'], q['y']): q['mood'] for q in questions}
    for x, y in layout.cells():
        if (x, y) not in moods:
            # A cell without a card gets the mood that the fewest cells around have.
            side = (x - layout.left + 1) % layout.width + layout.left, (x - layout.left - 1) % layout.width + layout.left
            around = [moods.get(cell) for cell in [(side[0], y), (side[1], y), (x, y + 1), (x, y - 1)]]
            moods[x, y] = min(range(len(MOODS)), key=around.count)
    return [moods[cell] for cell in layout.cells()]


def export_wind(wind: np.ndarray, layout: Layout, scale: float) -> bytes:
    """Sample the wind on the map."""
    x, y, step = layout.field_points()

    # Each point is the average of the wind around it.
    samples = np.linspace(-0.5, 0.5, 5) * step
    field = np.zeros((*x.shape, 2))
    for dx in samples:
        for dy in samples:
            if layout.wrap:
                # The direction it has on the map, and its real speed.
                along_x, along_y, speed = world_deck.wind_on_map(
                    wind, x + dx, y + dy, world_deck.Grid(layout.width, layout.height))
                length = np.maximum(np.hypot(along_x, along_y), 1e-9)
                field += np.stack([along_x, along_y], axis=-1) * (speed / length)[..., None]
            else:
                # Same mapping as cards.WindMap.
                height, width = wind.shape[:2]
                col = (180 + (y + dy) * scale) % 360 / 360 * width
                row = (90 + (x + dx) * scale) % 180 / 180 * height
                field += wind[row.astype(int) % height, col.astype(int) % width]
    field /= len(samples)**2

    return np.clip(np.round(field / WIND_MAX * 127), -127, 127).astype(np.int8).tobytes()


def simplified(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Drop the points of a line that are closer than the tolerance to the simplified line."""
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    spans = [(0, len(points) - 1)]
    while spans:
        start, end = spans.pop()
        if end - start < 2:
            continue
        a, b = points[start], points[end]
        inside = points[start + 1:end] - a
        along = b - a
        length = np.hypot(*along)
        if length == 0:
            distances = np.hypot(inside[:, 0], inside[:, 1])
        else:
            distances = np.abs(inside[:, 0] * along[1] - inside[:, 1] * along[0]) / length
        furthest = int(np.argmax(distances))
        if distances[furthest] > tolerance:
            middle = start + 1 + furthest
            keep[middle] = True
            spans += [(start, middle), (middle, end)]
    return points[keep]


def export_land(geojson: dict, layout: Layout) -> dict:
    """The land of the Earth on the map, as outlines to fill and as coasts to draw.

    The geojson is the land file of Natural Earth, in degrees of longitude and
    latitude. Returns 'land', the outline of each piece of land and of each
    lake in it, and 'coast', the same lines without the sides that Natural
    Earth adds along the 180th meridian and the south pole to close the
    outlines. Each is one flat x, y, x, y… list.
    """
    rings = []
    for feature in geojson['features']:
        geometry = feature['geometry']
        polygons = geometry['coordinates'] if geometry['type'] == 'MultiPolygon' else [geometry['coordinates']]
        rings += [simplified(np.array(ring, float), COAST_TOLERANCE) for polygon in polygons for ring in polygon]

    def on_map(lon, lat):
        if layout.wrap:
            return world_deck.Grid(layout.width, layout.height).to_map(lat, lon)
        return -lat / 10, (lon - 180) / 10

    def flat(x, y):
        return np.round(np.stack([x, y], axis=-1), 3).ravel().tolist()

    land, coast = [], []
    for ring in rings:
        lon, lat = ring.T
        # A map that does not wrap around is centered on the 180th meridian:
        # the land that is on both sides of it is there twice.
        for turn in ([0] if layout.wrap else [0, 360]):
            x, y = on_map(lon + turn, lat)
            visible = ((x > layout.left - COAST_MARGIN)
                       & (x < layout.left + layout.width + COAST_MARGIN)
                       & (y > layout.bottom - COAST_MARGIN)
                       & (y < layout.bottom + layout.height + COAST_MARGIN))
            if not visible.any():
                continue
            land.append(flat(x, y))

            closing = (np.abs(lon) > 179.999) | (lat < -89.999)
            current = []
            for i in range(len(ring)):
                if visible[i]:
                    current.append(i)
                added = i + 1 < len(ring) and closing[i] and closing[i + 1]
                if not visible[i] or added or i == len(ring) - 1:
                    if len(current) >= 2:
                        coast.append(flat(x[current], y[current]))
                    current = []
    return {'land': land, 'coast': coast}


def land_picture(outlines: list[list[float]], layout: Layout) -> np.ndarray:
    """The inside of the outlines of export_land, as a grey picture of the map.

    Outlines inside others are lakes: a point is on land when it is inside an
    odd number of outlines. Returns u8 values, 255 on land, row 0 at the top.
    """
    scale = LAND_RESOLUTION * LAND_SAMPLES
    width, height = layout.width * scale, layout.height * scale
    # Along each row of samples, where it goes in or out of an outline.
    crossings = np.zeros((height, width + 1), np.int32)
    for outline in outlines:
        points = np.array(outline).reshape(-1, 2)
        x0 = (points[:, 0] - layout.left) * scale
        y0 = (layout.bottom + layout.height - points[:, 1]) * scale
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        # Rows whose middle, at row + 0.5, is between the ends of a side.
        first = np.clip(np.ceil(np.minimum(y0, y1) - 0.5).astype(int), 0, height)
        last = np.clip(np.ceil(np.maximum(y0, y1) - 0.5).astype(int), 0, height)
        counts = last - first
        side = np.repeat(np.arange(len(points)), counts)
        rows = first[side] + np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        x = x0[side] + (rows + 0.5 - y0[side]) * (x1[side] - x0[side]) / (y1[side] - y0[side])
        np.add.at(crossings, (rows, np.clip(np.ceil(x - 0.5).astype(int), 0, width)), 1)
    inside = np.cumsum(crossings[:, :width], axis=1) % 2
    shape = (layout.height * LAND_RESOLUTION, LAND_SAMPLES, layout.width * LAND_RESOLUTION, LAND_SAMPLES)
    return np.round(inside.reshape(shape).mean(axis=(1, 3)) * 255).astype(np.uint8)


def png(grey: np.ndarray) -> bytes:
    """A grey picture as a PNG file."""
    height, width = grey.shape
    rows = b''.join(b'\0' + row.tobytes() for row in grey)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(rows, 9))
            + chunk(b'IEND', b''))


def palettes() -> list[dict]:
    return [
        {'name': name, **{k: v for k, v in COLOR_PALETTES[category].items() if k != 'background'}}
        for name, category in MOODS.items()
    ]


def export_logos():
    SITE_IMG.mkdir(parents=True, exist_ok=True)
    for name, category in MOODS.items():
        raw = (ROOT / category.logo_name).read_text()
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{LOGO_VIEWBOX}" '
               f'width="512" height="512">{raw}</svg>\n')
        (SITE_IMG / f'logo-{name.lower()}.svg').write_text(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('deck', type=Path)
    parser.add_argument('questions_csv', type=Path)
    parser.add_argument('--wind', type=Path, default=WIND_PATH)
    parser.add_argument('--scale', type=float, default=10.0)
    parser.add_argument('--land', type=Path, default=LAND_PATH)
    args = parser.parse_args()

    deck = json.loads(args.deck.read_text())
    questions = load_questions(deck, args.questions_csv)
    layout = layout_of(deck)
    layout.directory.mkdir(parents=True, exist_ok=True)

    background = COLOR_PALETTES[Category.PERSO_EASY]['background']
    (layout.directory / 'deck.json').write_text(
        json.dumps(
            {
                'background': background,
                'moods': palettes(),
                'layout': {
                    'left': layout.left,
                    'bottom': layout.bottom,
                    'width': layout.width,
                    'height': layout.height,
                    'wrap': layout.wrap,
                    'field': layout.field,
                },
                'cards': sorted(questions, key=lambda q: q['id']),
                'board': '@BOARD@',
            },
            ensure_ascii=False,
            indent=1,
        ).replace('"@BOARD@"', json.dumps(export_board(questions, layout))) + '\n')

    data = export_shapes(deck['shapes'], layout)
    (layout.directory / 'shapes.bin').write_bytes(data)

    (layout.directory / 'wind.bin').write_bytes(export_wind(np.load(args.wind), layout, args.scale))
    land = export_land(json.loads(args.land.read_text()), layout)
    (layout.directory / 'land.json').write_text(json.dumps(land, separators=(',', ':')))
    (layout.directory / 'land.png').write_bytes(png(land_picture(land['land'], layout)))
    export_logos()

    print(f'{len(questions)} cards, {len(data) / 1e6:.2f} MB of shapes')


if __name__ == '__main__':
    main()
