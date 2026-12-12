#!/usr/bin/env python
"""Make a deck that covers the whole Earth: 18 x 6 square cards of equal area.

Usage:
    ./world_deck.py DECK OUTPUT [--wind WIND_FILE]

The cards of DECK are spread over the map, and new shapes are generated for
the whole Earth from WIND_FILE. OUTPUT is a .deck file (see README), with
"layout": "world".

The map is a cylindrical equal-area projection, with the north up:
x goes from -9 (180° W) to 9 (180° E), and y from -3 (south pole) to 3
(north pole) with y = 3 sin(latitude). Each card covers 20° of longitude and
the same area of the Earth. The map wraps around: x = -9 and x = 9 are the
same meridian.

Requires scipy.
"""

import argparse
import json
import random as rd
from pathlib import Path

import numpy as np

from constants import PROP_CIRCLE, WIND_BLUR, WIND_PATH

WIDTH = 18
HEIGHT = 6
SHAPES_PER_CARD = 800
MIN_DENSITY = 5
# Same relaxation as card_draw.get_relaxed_points.
ITERATIONS = 5
MAX_MOVE = 0.002
RHO = 0.5


def to_gps(x, y):
    """Latitude and longitude, in degrees, of a point of the map."""
    lat = np.degrees(np.arcsin(np.clip(y / (HEIGHT / 2), -1, 1)))
    lon = x / (WIDTH / 2) * 180
    return lat, lon


def wind_on_map(wind: np.ndarray, x, y):
    """Wind at points of the map, as seen on the map.

    wind is an array of shape (lat, lon, 2) with the eastward and northward
    wind, from 90° N to 90° S and from 0° to 360° E.

    Returns the direction of the wind on the map (dx, dy, not normalised)
    and its speed.
    """
    lat, lon = to_gps(x, y)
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
    dx = uv[..., 0] * (WIDTH / 2 / np.pi) / cos_lat
    dy = uv[..., 1] * (HEIGHT / 2) * cos_lat
    return dx, dy, np.hypot(uv[..., 0], uv[..., 1])


def with_neighbours(points: np.ndarray, margin: float = 1.0) -> np.ndarray:
    """Add what is around the map: the other side of the meridian where the
    map wraps, and a mirror image beyond the poles."""
    left = points[points[:, 0] < -WIDTH / 2 + margin] + [WIDTH, 0]
    right = points[points[:, 0] > WIDTH / 2 - margin] - [WIDTH, 0]
    wide = np.concatenate([points, left, right])
    top = wide[wide[:, 1] > HEIGHT / 2 - margin] * [1, -1] + [0, HEIGHT]
    bottom = wide[wide[:, 1] < -HEIGHT / 2 + margin] * [1, -1] - [0, HEIGHT]
    return np.concatenate([wide, top, bottom])


def cells(points: np.ndarray):
    """Centroid and radius of the inner circle of the Voronoi cell of each point."""
    from scipy.spatial import Voronoi

    vor = Voronoi(with_neighbours(points), qhull_options='Qbb Qz Qc')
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


def generate_shapes(wind: np.ndarray, seed: int = 42) -> list[dict]:
    """Dots and dashes for the whole map, denser where the wind is stronger."""
    from scipy.ndimage import gaussian_filter

    wind = np.stack([gaussian_filter(wind[..., i], WIND_BLUR, mode=('nearest', 'wrap'))
                     for i in (0, 1)], axis=-1)
    rng = np.random.default_rng(seed)

    count = SHAPES_PER_CARD * WIDTH * HEIGHT
    points = np.empty((0, 2))
    top_density = MIN_DENSITY + np.hypot(wind[..., 0], wind[..., 1]).max()
    while len(points) < count:
        candidates = rng.uniform([-WIDTH / 2, -HEIGHT / 2], [WIDTH / 2, HEIGHT / 2], (count, 2))
        density = MIN_DENSITY + wind_on_map(wind, candidates[:, 0], candidates[:, 1])[2]
        points = np.concatenate([points, candidates[rng.random(count) < density / top_density]])
    points = points[:count]

    for i in range(ITERATIONS):
        print(f'Relaxing points {i + 1}/{ITERATIONS}')
        centroids, _ = cells(points)
        move = centroids - points
        length = np.hypot(move[:, 0], move[:, 1])
        far = length > MAX_MOVE
        points = np.where(far[:, None],
                          points + MAX_MOVE * move / np.maximum(length, 1e-12)[:, None],
                          (1 - RHO) * points + RHO * centroids)
        points[:, 0] = (points[:, 0] + WIDTH / 2) % WIDTH - WIDTH / 2

    centroids, radii = cells(points)
    dx, dy, _ = wind_on_map(wind, centroids[:, 0], centroids[:, 1])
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


def place_cards(cards: list[dict], seed: int = 42) -> list[dict]:
    """Give a cell to each card, with as few neighbours of the same category as possible."""
    rng = rd.Random(seed)
    positions = [(x, y) for y in range(-HEIGHT // 2, HEIGHT // 2) for x in range(-WIDTH // 2, WIDTH // 2)]
    assert len(cards) <= len(positions)
    categories = [card['category'] for card in cards] + [None] * (len(positions) - len(cards))
    rng.shuffle(categories)
    where = {position: i for i, position in enumerate(positions)}

    def neighbours(i):
        x, y = positions[i]
        around = [((x + 1 + WIDTH // 2) % WIDTH - WIDTH // 2, y), ((x - 1 + WIDTH // 2) % WIDTH - WIDTH // 2, y),
                  (x, y + 1), (x, y - 1)]
        return [where[p] for p in around if p in where]

    def clashes(i):
        return sum(categories[j] == categories[i] for j in neighbours(i))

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
    parser.add_argument('deck', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wind', type=Path, default=WIND_PATH)
    args = parser.parse_args()

    deck = json.loads(args.deck.read_text())
    world = {
        'layout': 'world',
        'cards': place_cards(deck['cards']),
        'shapes': generate_shapes(np.load(args.wind)),
    }
    args.output.write_text(json.dumps(world))
    print(f'{len(world["cards"])} cards, {len(world["shapes"])} shapes')


if __name__ == '__main__':
    main()
