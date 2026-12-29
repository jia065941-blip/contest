"""Rank existing coverage work by the portion each task can claim."""

from functools import lru_cache


def scope_counter(tiles):
    @lru_cache(maxsize=None)
    def count(tile, first_column):
        return sum(cell[0] >= first_column for cell in tiles[tile])

    return count


def rank(options, count):
    def priority(option):
        _, tile, key, entry, exit_cell, native_cost = option
        return native_cost / max(1, count(tile, entry[0])), tile, key, entry, exit_cell, native_cost

    return sorted(options, key=priority)


def select(ranked, limit):
    actors = set()
    tiles = set()
    chosen = []
    for option in ranked:
        _, tile, key, _, _, _ = option
        if key in actors or tile in tiles:
            continue
        chosen.append(option)
        actors.add(key)
        tiles.add(tile)
        if len(chosen) >= limit:
            break
    return chosen
