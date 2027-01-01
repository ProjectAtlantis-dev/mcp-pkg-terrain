"""View-dependent quadtree selection for the interactive terrain viewer."""

from __future__ import annotations

import heapq
import math
import sqlite3
import zlib

import numpy as np

from dynamic_functions.Terrain.camera_lod import (
    LOD_COARSE_FLOOR_DEPTH, MAX_LOD_TILES, _balance_lod_tiles,
    _distance_to_bbox, _finite_number, _validated_depth, _walk_lod,
)
from dynamic_functions.Terrain.Database.tiles import GRID_N, read_lod_surface
from dynamic_functions.Terrain.terrain_config import GREENLAND_BBOX
from dynamic_functions.Terrain.tile_address import (
    ancestor_tile_ids, format_tile_id, require_tile_id, tile_bounds,
)

# Project one grid cell as well as terrain relief so flat ground still
# receives imagery. The coarser threshold only applies to existing splits.
SPLIT_PIXELS = 10.0
MERGE_PIXELS = 8.0
# Leave space under the server's hard limit for 2:1 seam balancing.
REFINEMENT_BUDGET = 384


def parse_screen_lod(value: object) -> dict:
    if not isinstance(value, dict):
        raise ValueError("screenLod must be an object")
    height = _finite_number(value.get("cameraHeightM"), "cameraHeightM")
    focal = _finite_number(value.get("focalLengthPx"), "focalLengthPx")
    if focal <= 0:
        raise ValueError("focalLengthPx must be positive")
    previous = value.get("splits", [])
    if not isinstance(previous, list) or len(previous) > MAX_LOD_TILES:
        raise ValueError("invalid screenLod splits")
    for tile_id in previous:
        depth, _, _ = require_tile_id(tile_id)
        _validated_depth(depth)
        ancestor_tile_ids(tile_id)  # Reject noncanonical or out-of-range IDs.
    return {"height": height, "focal": focal, "previous": set(previous)}


def select_screen_tiles(
    connection: sqlite3.Connection, x: float, y: float, radius: float,
    max_depth: int, *, height: float, focal: float, previous: set[str],
) -> dict:
    """Split highest projected errors first, independently of camera AGL."""
    floor = min(LOD_COARSE_FLOOR_DEPTH, max_depth)
    # Keep a complete guard band during travel between viewer requests.
    # Only the requested disc can trigger refinement, in all directions.
    outer = radius + min(1000.0, radius * 0.1)
    roots = _walk_lod(x, y, outer, floor)
    leaves = {}
    queue = []
    splits = []

    def consider(tile, inherited=None):
        tile_id = tile["tileId"]
        leaves[tile_id] = tile
        depth = tile["depth"]
        if depth >= max_depth or tile["distance"] > radius:
            return

        # A missing child inherits the corresponding patch of the nearest
        # measured ancestor. Never substitute the height under the camera.
        try:
            survey = read_lod_surface(connection, tile_id)
        except (ValueError, zlib.error):
            # Composition reports damaged samples per tile. Preserve
            # coverage elsewhere instead of failing the entire request.
            survey = None
        residual, grid = survey if survey is not None else (0.0, inherited)
        # Stored residual measures the error at double the grid spacing.
        relief = residual * 0.5
        width = tile["bbox"][2] - tile["bbox"][0]
        cell = width / (GRID_N - 1)
        if grid is None or not np.isfinite(grid).any():
            # With no survey yet, horizontal distance is the lower bound.
            dz = 0.0
        else:
            low, high = float(np.nanmin(grid)), float(np.nanmax(grid))
            # The water surface is visible above submerged elevations.
            dz = max(low - height, height - max(0.0, high), 0.0)
        distance = math.hypot(tile["distance"], dz)
        pixels = max(cell, relief) * focal / max(distance, 0.01)
        threshold = MERGE_PIXELS if tile_id in previous else SPLIT_PIXELS
        if pixels > threshold:
            heapq.heappush(queue, (-pixels, tile_id, grid))

    for root in roots:
        consider(root)
    while queue and len(leaves) + 3 <= REFINEMENT_BUDGET:
        _, tile_id, grid = heapq.heappop(queue)
        del leaves[tile_id]
        splits.append(tile_id)
        depth, col, row = require_tile_id(tile_id)
        for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
            child = format_tile_id(depth + 1, col * 2 + i, row * 2 + j)
            bounds = tile_bounds(child, GREENLAND_BBOX)
            distance = _distance_to_bbox(x, y, bounds)
            if distance > outer:
                continue
            patch = None
            if grid is not None:
                # South-first grids share the midpoint on both axes.
                half = (grid.shape[0] - 1) // 2
                patch = grid[
                    j * half:(j + 1) * half + 1,
                    i * half:(i + 1) * half + 1,
                ] if half else grid
            consider({
                "tileId": child, "depth": depth + 1,
                "bbox": list(bounds), "distance": distance,
            }, patch)

    tiles, balanced = _balance_lod_tiles(list(leaves.values()), x, y, max_depth)
    return {
        "camera": {"x": x, "y": y, "maxRange": radius},
        "depthCap": max((tile["depth"] for tile in tiles), default=floor),
        "tiles": tiles, "tileIds": [tile["tileId"] for tile in tiles],
        "tileCount": len(tiles), "balancedCoarseTiles": balanced,
        "lodSplits": splits,
    }
