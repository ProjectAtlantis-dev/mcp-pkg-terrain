"""Offline camera checks for placeholder lifetime and shared shoreline heights."""

import base64
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dynamic_functions.Terrain import camera_lod, demand
from dynamic_functions.Terrain.Database import schema
from dynamic_functions.Terrain.Database.terrain_seams import Surface, reconcile_surfaces
from dynamic_functions.Terrain.Database.tiles import GRID_N, read_dem_payload, write_dem
from dynamic_functions.Terrain.binary_batch import encode_composed_tiles_binary
from dynamic_functions.Terrain.coastline import write_coastline_mask
from dynamic_functions.Terrain.terrain_config import GREENLAND_BBOX
from dynamic_functions.Terrain.tile_address import tile_bounds


def _grid(tile):
    data = base64.b64decode(tile["dem"]["heightmap"]["contentBase64"])
    return np.frombuffer(data, np.float32).reshape(GRID_N, GRID_N)


def _junction_checks():
    def surface(value):
        return Surface(np.full((5, 5), value, np.float32), np.full((5, 5), 1, np.uint8))

    coarse, south, north = surface(0), surface(100), surface(200)
    coarse.heights[:, -1] = [0, -6, -8, -20, -32]
    reconcile_surfaces({(2, 2, 1): north, (2, 2, 0): south, (1, 0, 0): coarse})
    four = {(2, x, y): surface(70) for x in (0, 1) for y in (0, 1)}
    four[2, 1, 1].heights[0, 0] = -5
    four[2, 1, 1].priority[0, 0] = 9
    reconcile_surfaces(four)
    return {
        "coarseEdgePreserved": np.array_equal(coarse.heights[:, -1], [0, -6, -8, -20, -32]),
        "fineEdgesFollowCoarse": np.array_equal(south.heights[:, 0], [0, -3, -6, -7, -8])
        and np.array_equal(north.heights[:, 0], [-8, -14, -20, -26, -32]),
        "tJunctionPinned": np.array_equal(north.heights[0], south.heights[-1]),
        "fourWayCornerHasOneOwner": all(
            grid.heights[y - 1, x - 1] == -5 for (_, x, y), grid in four.items()
        ),
    }


@visible
def terrain_seams_offline() -> dict:
    """Render two adjacent leaves through a reload and the arrival of measured data."""
    parent, west, east = "11-704-388", "12-1408-776", "12-1409-776"
    _, y0, x, y1 = tile_bounds(west, GREENLAND_BBOX)
    shape = (GRID_N, GRID_N)
    coast = np.zeros(shape, bool)
    coast[:, -1] = True
    slope = np.add.outer(np.arange(GRID_N), np.arange(GRID_N)).astype(np.float32) + 10

    def render(db, persist=True):
        # Put the two neighbors in distinct composition batches.
        with patch.object(camera_lod, "MAX_COMPOSE_TILES", 1):
            return camera_lod.compose_camera_from_ready_data(
                db, x, (y0 + y1) / 2, 50, 16, 1267.6, 11, persist_synthetic_tiles=persist,
            )

    checks = _junction_checks()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "terrain.db"
        with closing(sqlite3.connect(path)) as db:
            schema.create(db)
            write_dem(db, parent, slope, "arcticdem_10m", "EGM2008")
            write_dem(db, west, np.full(shape, 38, np.float32), "arcticdem_10m", "EGM2008")
            for tile_id in (west, parent):
                write_coastline_mask(db, tile_id, coast, "fixture", 1)
            before = db.total_changes
            coarse = camera_lod.compose_camera_from_ready_data(db, x, (y0 + y1) / 2, 50, 16, 1537.6)
            preview = render(db, persist=False)
            checks["automaticRefinement"] = (
                [tile["tileId"] for tile in coarse["tiles"]] == [parent]
                and [tile["tileId"] for tile in preview["tiles"]] == [west, east]
            )
            checks["previewReadOnly"] = db.total_changes == before
            first = render(db)
            left, right = first["tiles"]
            checks["samePreview"] = first["tiles"] == preview["tiles"]
            checks["syntheticLeaf"] = bool(
                right["tileId"] == east and right["source"] == "parent_resampled"
                and right["dem"]["resolvedTileId"] == parent and not right["dem"]["exact"]
                and right["dem"]["water"]["coastline"] == "placeholder"
                and _grid(right)[32, 32] == slope[16, 48] and _grid(right)[32, -1] == -5
            )
            checks["exactShorelineWins"] = (
                np.array_equal(_grid(left)[:, -1], _grid(right)[:, 0])
                and bool(np.all(_grid(right)[:, 0] == -5))
            )
            checks["stillDemanded"] = (
                read_dem_payload(db, east) is None
                and demand.demand_candidates(db, [west, east])["dem"] == [east]
            )
            _, header = encode_composed_tiles_binary(first)
            known = {tile["tileId"]: tile["heightmap"] for tile in header["tiles"]}

        with closing(sqlite3.connect(path)) as db:
            schema.create(db)
            checks["persisted"] = db.execute(
                "SELECT tile_id, source, ancestor_id FROM synthetic_tiles"
            ).fetchall() == [(east, "parent_resampled", parent)]
            before = db.total_changes
            _, refreshed = encode_composed_tiles_binary(render(db), known)
            checks["reloadReusesBoth"] = refreshed["tilesReused"] == 2 and db.total_changes == before
            write_dem(db, east, np.full(shape, 81, np.float32), "arcticdem", "EGM2008")
            checks["retiredOnMeasurement"] = not db.execute("SELECT 1 FROM synthetic_tiles").fetchone()
            checks["coastStillDemanded"] = demand.demand_candidates(db, [east])["coastline"] == [east]
            write_coastline_mask(db, east, np.zeros(shape, bool), "fixture", 1)
            final = render(db)
            _, header = encode_composed_tiles_binary(final, known)
            left, right = final["tiles"]
            checks["measuredReplacesSynthetic"] = (
                right["dem"]["exact"] and right["source"] == "arcticdem"
                and _grid(right)[32, -1] == 81 and header["tilesReused"] == 1
            )
            checks["measuredSeamClosed"] = (
                np.array_equal(_grid(left)[:, -1], _grid(right)[:, 0])
                and bool(np.all(_grid(right)[:, 0] == -5))
            )
            checks["rawDemPreserved"] = bool(np.all(read_dem_payload(db, east)["heightmap"] == 81))
    return checks
