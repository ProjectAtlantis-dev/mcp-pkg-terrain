"""Resolve shared vertices of the camera's derived, south-first terrain grids."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

from dynamic_functions.Terrain.tile_address import TileAddress


@dataclass
class Surface:
    heights: np.ndarray
    priority: np.ndarray


_SYNTHETIC_WATER_KIND = 8
_BATHYMETRY_KIND = 9
_MAX_WATER_FILL_PASSES = 6


def _fill_tile_synthetic_water(
    heights: np.ndarray,
    priority: np.ndarray,
    known: np.ndarray,
    synthetic: np.ndarray,
) -> bool:
    """Smoothly interpolate missing bathymetry over synthetic water vertices."""
    target = synthetic & ~known
    if not np.any(target) or not np.any(known):
        return False
    water = (priority % 10) >= _SYNTHETIC_WATER_KIND
    land = ~water & np.isfinite(heights)
    seeded = known.copy()
    if np.any(land):
        # Keep shore-adjacent synthetic water shallow so deep neighbor seams
        # taper smoothly toward land rather than carving a coastal cliff.
        shore_water = target & binary_dilation(land, structure=np.ones((3, 3), dtype=bool))
        seeded |= shore_water
        target = target & ~shore_water
        if not np.any(target):
            return False

    # Never bridge across land into an unconnected water body.
    if np.any(land):
        labels, _ = label(water, structure=np.ones((3, 3), dtype=np.uint8))
        supported_ids = np.unique(labels[known & water])
        supported = np.isin(labels, supported_ids[supported_ids > 0])
        target = target & supported
        if not np.any(target):
            return False

    _, nearest = distance_transform_edt(~seeded, return_distances=True, return_indices=True)
    filled = heights.copy()
    filled[target] = heights[nearest[0][target], nearest[1][target]]
    for _ in range(24):
        padded = np.pad(filled, 1, mode="edge")
        avg = 0.25 * (
            padded[:-2, 1:-1] + padded[2:, 1:-1]
            + padded[1:-1, :-2] + padded[1:-1, 2:]
        )
        filled[target] = avg[target]
    heights[target] = filled[target]
    known[target] = True
    return True


def _propagate_bathymetry_to_synthetic_water(surfaces: dict[TileAddress, Surface]) -> None:
    """Eliminate synthetic -5 m plateaus next to real bathymetry."""
    if not surfaces:
        return
    known = {
        address: ((surface.priority % 10) == _BATHYMETRY_KIND) & np.isfinite(surface.heights)
        for address, surface in surfaces.items()
    }
    synthetic = {
        address: ((surface.priority % 10) == _SYNTHETIC_WATER_KIND) & np.isfinite(surface.heights)
        for address, surface in surfaces.items()
    }
    if not any(np.any(mask) for mask in known.values()):
        return
    if not any(np.any(mask) for mask in synthetic.values()):
        return

    levels = defaultdict(list)
    for address in sorted(surfaces):
        levels[address[0]].append(address)

    # First fill partial-bathymetry tiles (e.g. coverage holes inside a tile).
    for address, surface in surfaces.items():
        _fill_tile_synthetic_water(surface.heights, surface.priority, known[address], synthetic[address])

    for _ in range(_MAX_WATER_FILL_PASSES):
        changed = False
        for depth, addresses in levels.items():
            for address in addresses:
                _, col, row = address
                own = surfaces[address]
                own_syn = synthetic[address]
                own_known = known[address]
                if not np.any(own_syn & ~own_known):
                    continue
                for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                    x, y = col + dx, row + dy
                    other_addr = (depth, x, y)
                    other = surfaces.get(other_addr)
                    end = (
                        (slice(None), -1) if dx == 1
                        else (slice(None), 0) if dx == -1
                        else (-1, slice(None)) if dy == 1
                        else (0, slice(None))
                    )
                    if other is not None:
                        start = (
                            (slice(None), 0) if dx == 1
                            else (slice(None), -1) if dx == -1
                            else (0, slice(None)) if dy == 1
                            else (-1, slice(None))
                        )
                        take = known[other_addr][start] & own_syn[end] & ~own_known[end]
                        if np.any(take):
                            own.heights[end][take] = other.heights[start][take]
                            own_known[end][take] = True
                            changed = True
                        continue

                    for level in reversed(levels):
                        if level >= depth:
                            continue
                        shift = depth - level
                        coarse_addr = (level, x >> shift, y >> shift)
                        coarse = surfaces.get(coarse_addr)
                        if coarse is None:
                            continue
                        coarse_known = _coarse_edge(
                            known[coarse_addr].astype(np.float32), shift, col, row, dx, dy
                        ) >= 0.5
                        coarse_heights = _coarse_edge(coarse.heights, shift, col, row, dx, dy)
                        take = coarse_known & np.isfinite(coarse_heights) & own_syn[end] & ~own_known[end]
                        if np.any(take):
                            own.heights[end][take] = coarse_heights[take]
                            own_known[end][take] = True
                            changed = True
                        break

        for address, surface in surfaces.items():
            if _fill_tile_synthetic_water(surface.heights, surface.priority, known[address], synthetic[address]):
                changed = True
        if not changed:
            break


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
    _propagate_bathymetry_to_synthetic_water(surfaces)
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
