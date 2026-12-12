#!/usr/bin/env python
"""Make a deck that covers the whole Earth, with square cards of equal area.

Usage:
    ./world_deck.py QUESTIONS_CSV OUTPUT [--wind WIND_FILE]

Each question of QUESTIONS_CSV gets a card, and shapes are generated for the
whole Earth from WIND_FILE. OUTPUT is a .deck file (see README), with
"layout": "world" and the "width" and "height" of the map, in cards.

The map is a cylindrical equal-area projection, with the north up. It is as
small as possible for the number of questions, see grid_for: 18 x 6 cards
up to 108 questions, where x goes from -9 (180° W) to 9 (180° E), and y
from -3 (south pole) to 3 (north pole) with y = 3 sin(latitude). Each card
covers the same area of the Earth. The map wraps around: its left and
right sides are the same meridian. Cells without a card only have wind.

Adding questions moves every card, and a map of another size has other shapes.

QUESTIONS_CSV has a row of column names that starts with ID, then one row
per card. The columns used are Traduction, the text in English, which
identifies the card, and Mood, see MOODS.

Requires scipy.
"""

import argparse
import csv
import json
import math
import random as rd
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from constants import PROP_CIRCLE, WIND_BLUR, WIND_PATH, Category

# The moods of the CSV of the questions, and the category of the cards of each.
MOODS = {
    'Uplifting': Category.PERSO_EASY,
    'Vulnerable': Category.PERSO_HARD,
    'Debate': Category.ABOUT_THE_WORLD,
    'Future': Category.REGARD_SUR_LE_MONDE,
}

SHAPES_PER_CARD = 800
MIN_DENSITY = 5
# Same relaxation as card_draw.get_relaxed_points.
ITERATIONS = 5
MAX_MOVE = 0.002
RHO = 0.5
# Cards are squares on the Earth, at the equator, when the map is pi times
# wider than high. It can be that much wider or narrower.
STRETCH = 0.1


@dataclass(frozen=True)
class Grid:
    """The cells of a map of the whole Earth, each one unit wide."""
    width: int
    height: int

    @property
    def left(self) -> int:
        return -(self.width // 2)

    @property
    def bottom(self) -> int:
        return -(self.height // 2)

    def cells(self) -> list[tuple[int, int]]:
        return [(x, y)
                for y in range(self.bottom, self.bottom + self.height)
                for x in range(self.left, self.left + self.width)]

    def wrapped(self, x):
        """The same place, inside the map."""
        return (x - self.left) % self.width + self.left

    def to_gps(self, x, y):
        """Latitude and longitude, in degrees, of a point of the map."""
        lat = np.degrees(np.arcsin(np.clip((y - self.bottom) / self.height * 2 - 1, -1, 1)))
        lon = (x - self.left) / self.width * 360 - 180
        return lat, lon

    def to_map(self, lat, lon):
        """Point of the map at a latitude and a longitude in degrees."""
        return (self.left + (lon + 180) / 360 * self.width,
                self.bottom + (np.sin(np.radians(lat)) + 1) / 2 * self.height)


def grid_for(count: int) -> Grid:
    """The smallest map with a cell for each card, whose cards are about squares on the Earth."""
    maps = []
    for height in range(1, count + 2):
        square = math.pi * height
        for width in range(math.ceil(square * (1 - STRETCH)), math.floor(square * (1 + STRETCH)) + 1):
            if width * height >= count:
                maps.append((width * height, abs(width / square - 1), width, height))
    _, _, width, height = min(maps)
    return Grid(width, height)


def read_questions(path: Path) -> list[dict]:
    """The rows of the CSV of the questions, by column name."""
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    header = next(i for i, row in enumerate(rows) if row and row[0] == 'ID')
    return [dict(zip(rows[header], row)) for row in rows[header + 1:] if any(row)]


def wind_on_map(wind: np.ndarray, x, y, grid: Grid):
    """Wind at points of the map, as seen on the map.

    wind is an array of shape (lat, lon, 2) with the eastward and northward
    wind, from 90° N to 90° S and from 0° to 360° E.

    Returns the direction of the wind on the map (dx, dy, not normalised)
    and its speed.
    """
    lat, lon = grid.to_gps(x, y)
    rows, cols = wind.shape[:2]
    row = np.clip((90 - lat) / 180 * (rows - 1), 0, rows - 1.001)
    col = (lon % 360) / 360 * cols
    r0 = row.astype(int)
    c0 = col.astype(int) % cols
    c1 = (c0 + 1) % cols
    tr = (row - r0)[..., None]
    tc = (col - np.floor(col))[..., None]
    uv = ((wind[r0, c0] * (1 - tc) + wind[r0, c1] * tc) * (1 - tr)
          + (wind[r0 + 1, c0] * (1 - tc) + wind[r0 + 1, c1] * tc) * tr)

    # The projection stretches the east-west direction and squeezes the
    # north-south one, more and more towards the poles.
    cos_lat = np.maximum(np.cos(np.radians(lat)), 0.05)
    dx = uv[..., 0] * (grid.width / 2 / np.pi) / cos_lat
    dy = uv[..., 1] * (grid.height / 2) * cos_lat
    return dx, dy, np.hypot(uv[..., 0], uv[..., 1])


def with_neighbours(points: np.ndarray, grid: Grid, margin: float = 1.0) -> np.ndarray:
    """Add what is around the map: the other side of the meridian where the
    map wraps, and a mirror image beyond the poles."""
    right, top = grid.left + grid.width, grid.bottom + grid.height
    wide = np.concatenate([points,
                           points[points[:, 0] < grid.left + margin] + [grid.width, 0],
                           points[points[:, 0] > right - margin] - [grid.width, 0]])
    return np.concatenate([wide,
                           wide[wide[:, 1] > top - margin] * [1, -1] + [0, 2 * top],
                           wide[wide[:, 1] < grid.bottom + margin] * [1, -1] + [0, 2 * grid.bottom]])


def cells(points: np.ndarray, grid: Grid):
    """Centroid and radius of the inner circle of the Voronoi cell of each point."""
    from scipy.spatial import Voronoi

    vor = Voronoi(with_neighbours(points, grid), qhull_options='Qbb Qz Qc')
    centroids = points.copy()
    radii = np.zeros(len(points))
    for k in range(len(points)):
        region = vor.regions[vor.point_region[k]]
        if -1 in region or len(region) < 3:
            continue
        a = vor.vertices[region]
        b = np.roll(a, -1, axis=0)
        cross = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
        area = cross.sum() / 2
        centroids[k] = ((a + b) * cross[:, None]).sum(axis=0) / (6 * area)
        edge = b - a
        to_center = a - centroids[k]
        distance = np.abs(edge[:, 0] * to_center[:, 1] - edge[:, 1] * to_center[:, 0])
        radii[k] = (distance / np.hypot(edge[:, 0], edge[:, 1])).min()
    return centroids, radii


def generate_shapes(wind: np.ndarray, grid: Grid, seed: int = 42) -> list[dict]:
    """Dots and dashes for the whole map, denser where the wind is stronger."""
    from scipy.ndimage import gaussian_filter

    wind = np.stack([gaussian_filter(wind[..., i], WIND_BLUR, mode=('nearest', 'wrap'))
                     for i in (0, 1)], axis=-1)
    rng = np.random.default_rng(seed)

    count = SHAPES_PER_CARD * grid.width * grid.height
    low = [grid.left, grid.bottom]
    high = [grid.left + grid.width, grid.bottom + grid.height]
    points = np.empty((0, 2))
    top_density = MIN_DENSITY + np.hypot(wind[..., 0], wind[..., 1]).max()
    while len(points) < count:
        candidates = rng.uniform(low, high, (count, 2))
        density = MIN_DENSITY + wind_on_map(wind, candidates[:, 0], candidates[:, 1], grid)[2]
        points = np.concatenate([points, candidates[rng.random(count) < density / top_density]])
    points = points[:count]

    for i in range(ITERATIONS):
        print(f'Relaxing points {i + 1}/{ITERATIONS}')
        centroids, _ = cells(points, grid)
        move = centroids - points
        length = np.hypot(move[:, 0], move[:, 1])
        far = length > MAX_MOVE
        points = np.where(far[:, None],
                          points + MAX_MOVE * move / np.maximum(length, 1e-12)[:, None],
                          (1 - RHO) * points + RHO * centroids)
        points[:, 0] = grid.wrapped(points[:, 0])

    centroids, radii = cells(points, grid)
    centroids[:, 0] = grid.wrapped(centroids[:, 0])
    dx, dy, _ = wind_on_map(wind, centroids[:, 0], centroids[:, 1], grid)
    angles = np.arctan2(dy, dx)

    rd.seed(seed)
    shapes = []
    for (x, y), r, angle in zip(centroids.tolist(), radii.tolist(), angles.tolist()):
        if rd.random() < PROP_CIRCLE:
            shapes.append({'cx': x, 'cy': y, 'r': r, 't': 'c'})
        else:
            hx = np.cos(angle) * r / 2
            hy = np.sin(angle) * r / 2
            shapes.append({'x1': x + hx, 'y1': y + hy, 'x2': x - hx, 'y2': y - hy, 't': 'l'})
    return shapes


def place_cards(cards: list[dict], grid: Grid, seed: int = 42) -> list[dict]:
    """Give a cell to each card, with as few neighbours of the same category as possible."""
    rng = rd.Random(seed)
    positions = grid.cells()
    assert len(cards) <= len(positions)
    categories = [card['category'] for card in cards] + [None] * (len(positions) - len(cards))
    rng.shuffle(categories)
    where = {position: i for i, position in enumerate(positions)}

    def neighbours(i):
        x, y = positions[i]
        around = [(grid.wrapped(x + 1), y), (grid.wrapped(x - 1), y), (x, y + 1), (x, y - 1)]
        return [where[p] for p in around if p in where]

    def clashes(i):
        return sum(categories[i] is not None and categories[j] == categories[i] for j in neighbours(i))

    for _ in range(200_000):
        i, j = rng.randrange(len(positions)), rng.randrange(len(positions))
        if categories[i] == categories[j]:
            continue
        before = clashes(i) + clashes(j)
        categories[i], categories[j] = categories[j], categories[i]
        if clashes(i) + clashes(j) > before:
            categories[i], categories[j] = categories[j], categories[i]
    print('Neighbours of the same category:', sum(clashes(i) for i in range(len(positions))) // 2)

    waiting = {}
    for card in cards:
        waiting.setdefault(card['category'], []).append(card)
    for group in waiting.values():
        rng.shuffle(group)
    return [
        {**waiting[category].pop(), 'position': list(position)}
        for position, category in zip(positions, categories) if category is not None
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('questions_csv', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wind', type=Path, default=WIND_PATH)
    args = parser.parse_args()

    cards = [{'statement': question['Traduction'].strip(), 'category': MOODS[question['Mood']].name}
             for question in read_questions(args.questions_csv)]
    grid = grid_for(len(cards))
    print(f'{len(cards)} cards on a map of {grid.width} x {grid.height}')
    world = {
        'layout': 'world',
        'width': grid.width,
        'height': grid.height,
        'cards': place_cards(cards, grid),
        'shapes': generate_shapes(np.load(args.wind), grid),
    }
    args.output.write_text(json.dumps(world))
    print(f'{len(world["shapes"])} shapes')


if __name__ == '__main__':
    main()
