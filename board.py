"""Which category of card goes where on the map."""

from typing import Iterator

import numpy as np


def thue_gen() -> Iterator[int]:
    n = 0
    while True:
        n += 1
        yield n.bit_count() % 2


def thue_morse_random(bound):
    """Generate deterministic random-like numbers in [0, bound[ using the Thue-Morse sequence.

    The new bound must be sent every time to the generator in order to optain a new random number.

    Yields:
        int: A random number in [0, bound[
    Send:
        int: The new bound
    Usage:
        t = thue_morse_random(4)
        next(t)  # Skip the first yield
        for i in range(5, 10):
            print(t.send(i))
    """
    t = thue_gen()

    yield
    while True:
        n = sum(2**i * next(t) for i in range(bound.bit_count() * 2)) % bound
        bound = yield n


def iterate_in_squares(bound=-1):
    """Yield all the points in Z², ordered by distance to the origin (in |·|_{sup})"""
    r = 0
    while r != bound:
        for d in range(-r, r + 1):
            yield r, d
            yield -r, d
            if abs(d) != r:
                yield d, r
                yield d, -r
        r += 1


def get_board(radius: int):
    """
    Return a (2r+1)×(2r+1) board of the types of the tiles.
    The center is in (r, r).
    Larger boards are identical with smaller boards on their intersection.
    """

    # Deterministic random generator
    t = thue_morse_random(4)
    next(t)

    board = -np.ones((2 * radius + 1, 2 * radius + 1))
    for dx, dy in iterate_in_squares(radius + 1):
        x = radius + dx
        y = radius + dy

        # N/S/E/W neighbours if they exist
        taken = {
            board[x - 1, y] if x - 1 >= 0 else None,
            board[x + 1, y] if x + 1 < board.shape[0] else None,
            board[x, y - 1] if y - 1 >= 0 else None,
            board[x, y + 1] if y + 1 < board.shape[1] else None,
        }
        options = {1, 2, 3, 4} - set(taken)
        # tile = random.choice(list(options))
        tile = sorted(list(options))[t.send(len(options))]
        board[x, y] = tile

    return board
