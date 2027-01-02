"""Resolve shared vertices of the camera's derived, south-first terrain grids."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from dynamic_functions.Terrain.tile_address import TileAddress


@dataclass
class Surface:
    heights: np.ndarray
    priority: np.ndarray


def _coarse_edge(grid, depth_delta, column, row, dx, dy):
    """Trace the rendered coarse polyline in exact quadtree coordinates."""
    scale = 1 << depth_delta
    cells = grid.shape[0] - 1
    along = row if dx else column
    start = (along % scale) * cells / scale
    # The neighbor address is across this edge. The fixed coordinate is
    # measured from its origin, including when a parent covers several leaves.
    across, step = (column, dx) if dx else (row, dy)
    fixed = ((across + step) % scale + (step < 0)) * cells / scale
    line = grid[:, round(fixed)] if dx else grid[round(fixed), :]
    return np.interp(start + np.arange(cells + 1) / scale, np.arange(cells + 1), line)


def reconcile_surfaces(surfaces: dict[TileAddress, Surface]) -> None:
    """Copy one owner's sample at a shared vertex. Never blend land and seabed.

    Process coarse surfaces first so a fine boundary sees the final coarse
    mesh. Resolve all copies of a corner together, including T junctions.
    Only the per-response arrays are mutable. A new measurement, mask, or
    seafloor therefore supersedes provisional geometry on the next request.
    """
    levels = defaultdict(list)
    for address in sorted(surfaces):
        levels[address[0]].append(address)

    for depth, addresses in levels.items():
        corners = defaultdict(list)
        pins = {}
        for address in addresses:
            _, col, row = address
            own = surfaces[address]
            for i, j in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
                corners[col - j, row - i].append((own, i, j))
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                x, y = col + dx, row + dy
                other = surfaces.get((depth, x, y))
                if other is not None:
                    if dx < 0 or dy < 0:
                        continue
                    # Interior only. Ties belong to the west or south tile.
                    end = (slice(1, -1), -1) if dx else (-1, slice(1, -1))
                    start = (slice(1, -1), 0) if dx else (0, slice(1, -1))
                    take = other.priority[start] > own.priority[end]
                    own.heights[end][take] = other.heights[start][take]
                    other.heights[start] = own.heights[end]
                    continue

                for level in reversed(levels):
                    if level >= depth:
                        continue
                    shift = depth - level
                    coarse = surfaces.get((level, x >> shift, y >> shift))
                    if coarse is None:
                        continue
                    edge = _coarse_edge(coarse.heights, shift, col, row, dx, dy)
                    index = -1 if dx + dy > 0 else 0
                    target = own.heights[:, index] if dx else own.heights[index, :]
                    np.copyto(target[1:-1], edge[1:-1], where=np.isfinite(edge[1:-1]))
                    first = (col + int(dx > 0), row + int(dy > 0))
                    last = (first[0] + abs(dy), first[1] + abs(dx))
                    for key, value in ((first, edge[0]), (last, edge[-1])):
                        if np.isfinite(value) and (key not in pins or level < pins[key][0]):
                            pins[key] = (level, value)
                    break

        for key, copies in corners.items():
            if key in pins:
                value = pins[key][1]
            elif len(copies) > 1:
                owner, i, j = max(copies, key=lambda item: item[0].priority[item[1], item[2]])
                value = owner.heights[i, j]
            else:
                continue
            for surface, i, j in copies:
                surface.heights[i, j] = value
