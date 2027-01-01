"""Core quadtree tile storage primitives for the Terrain service port.

Connection lifecycle belongs exclusively to ``Database/database.py``. Every
function here accepts that shared connection explicitly and never opens or
closes SQLite itself.
"""

from __future__ import annotations

import datetime
from functools import lru_cache
import sqlite3
import zlib

import numpy as np

from dynamic_functions.Terrain.acquisition_dates import encode_dates, decode_dates
from dynamic_functions.Terrain.terrain_config import (
    GREENLAND_BBOX,
    MAX_TILE_DEPTH,
)
from dynamic_functions.Terrain.tile_address import (
    ancestor_tile_ids,
    format_tile_id,
    require_tile_id,
)


# 64 cells represented by 65 shared-edge vertices per axis.
GRID_N = 65

CONFIDENCE = {
    "empty": 0,
    "copernicus": 4,
    "arcticdem": 5,
    "arcticdem_10m": 6,
}


class TileClobberError(RuntimeError):
    """Raised when a DEM write would replace a different stored payload."""

    def __init__(
        self,
        tile_id: str,
        existing_source: str,
        incoming_source: str,
        existing_updated_at: str,
    ) -> None:
        self.tile_id = tile_id
        self.existing_source = existing_source
        self.incoming_source = incoming_source
        self.existing_updated_at = existing_updated_at
        super().__init__(
            f"Refusing to clobber tile {tile_id}: "
            f"existing source={existing_source} "
            f"updated_at={existing_updated_at}, "
            f"incoming source={incoming_source}"
        )


def _parent_id(depth: int, column: int, row: int) -> str | None:
    if depth == 0:
        return None
    return format_tile_id(depth - 1, column // 2, row // 2)


def _compress_array(array: np.ndarray) -> bytes:
    return zlib.compress(array.tobytes(), level=6)


def _decompress_float32(blob: bytes) -> np.ndarray:
    return np.frombuffer(zlib.decompress(blob), dtype=np.float32).reshape(
        (GRID_N, GRID_N)
    ).copy()


def _decompress_uint8(blob: bytes) -> np.ndarray:
    return np.frombuffer(zlib.decompress(blob), dtype=np.uint8).reshape(
        (GRID_N, GRID_N)
    ).copy()


def tile_bbox(
    depth: int,
    column: int,
    row: int,
    root_bbox: tuple[float, float, float, float] | None = None,
) -> tuple[float, float, float, float]:
    """Compute one tile's bounds in the canonical quadtree square."""

    if root_bbox is None:
        root_bbox = GREENLAND_BBOX
    root_x0, root_y0, root_x1, root_y1 = root_bbox
    tiles_per_axis = 1 << depth
    tile_width = (root_x1 - root_x0) / tiles_per_axis
    tile_height = (root_y1 - root_y0) / tiles_per_axis
    x0 = root_x0 + column * tile_width
    y0 = root_y0 + row * tile_height
    return x0, y0, x0 + tile_width, y0 + tile_height


def ensure_tile_row(db: sqlite3.Connection, tile_id: str) -> bool:
    """Create the empty skeleton row for one explicitly requested tile."""

    depth, column, row = require_tile_id(tile_id)
    tiles_per_axis = 1 << depth
    if column >= tiles_per_axis or row >= tiles_per_axis:
        raise ValueError(f"terrain tile address is outside depth {depth}: {tile_id!r}")
    bbox = tile_bbox(depth, column, row)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    cursor = db.execute(
        "INSERT OR IGNORE INTO tiles "
        "(tile_id, depth, col, row, x_min, y_min, x_max, y_max, "
        "parent_id, geometric_error, source, updated_at, heightmap, "
        "confidence_map) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            tile_id,
            depth,
            column,
            row,
            *bbox,
            _parent_id(depth, column, row),
            0.0,
            "empty",
            now,
            None,
            None,
        ),
    )
    return cursor.rowcount == 1


def compute_geometric_error(heightmap: np.ndarray | None) -> float:
    """Measure detail lost by halving and bilinearly restoring a heightmap."""

    if heightmap is None:
        return 0.0

    height, width = heightmap.shape
    downsampled = heightmap[::2, ::2]
    down_height, down_width = downsampled.shape
    row_index = np.linspace(0, down_height - 1, height)
    column_index = np.linspace(0, down_width - 1, width)
    row0 = np.floor(row_index).astype(int)
    column0 = np.floor(column_index).astype(int)
    row1 = np.minimum(row0 + 1, down_height - 1)
    column1 = np.minimum(column0 + 1, down_width - 1)
    row_fraction = (row_index - row0).astype(np.float32)
    column_fraction = (column_index - column0).astype(np.float32)
    restored = (
        downsampled[np.ix_(row0, column0)]
        * (1 - row_fraction[:, None])
        * (1 - column_fraction[None, :])
        + downsampled[np.ix_(row0, column1)]
        * (1 - row_fraction[:, None])
        * column_fraction[None, :]
        + downsampled[np.ix_(row1, column0)]
        * row_fraction[:, None]
        * (1 - column_fraction[None, :])
        + downsampled[np.ix_(row1, column1)]
        * row_fraction[:, None]
        * column_fraction[None, :]
    )
    return float(np.max(np.abs(heightmap - restored)))


def write_dem(
    db: sqlite3.Connection,
    tile_id: str,
    heightmap: np.ndarray,
    source: str,
    vertical_datum: str,
    *,
    acquisition_dates: dict | None = None,
    commit: bool = True,
) -> bool:
    """Store one decoded DEM without silently replacing existing data.

    Returns ``True`` for a new payload and ``False`` when the exact payload is
    already present. NaNs are stored as zero-height samples with zero
    confidence, matching the Flask write path.
    """

    if not isinstance(heightmap, np.ndarray):
        raise TypeError("heightmap must be a numpy array")
    if heightmap.shape != (GRID_N, GRID_N):
        raise ValueError(
            f"heightmap shape {heightmap.shape} != ({GRID_N}, {GRID_N})"
        )
    if heightmap.dtype != np.float32:
        raise TypeError(f"heightmap dtype {heightmap.dtype} != float32")
    if source not in CONFIDENCE or CONFIDENCE[source] == 0:
        raise ValueError(f"Unknown measured DEM source: {source}")
    if not isinstance(vertical_datum, str) or not vertical_datum.strip():
        raise ValueError("vertical_datum must be a non-empty string")

    dates_json = encode_dates(acquisition_dates)
    ensure_tile_row(db, tile_id)
    confidence = np.where(
        np.isfinite(heightmap),
        np.uint8(CONFIDENCE[source]),
        np.uint8(0),
    )
    stored_heightmap = np.where(np.isfinite(heightmap), heightmap, 0.0).astype(
        np.float32
    )
    heightmap_blob = _compress_array(stored_heightmap)
    confidence_blob = _compress_array(confidence)
    geometric_error = compute_geometric_error(stored_heightmap)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()

    cursor = db.execute(
        "UPDATE tiles SET heightmap = ?, confidence_map = ?, "
        "geometric_error = ?, source = ?, vertical_datum = ?, updated_at = ?, acquisition_dates = ? "
        "WHERE tile_id = ? AND heightmap IS NULL AND confidence_map IS NULL",
        (
            heightmap_blob,
            confidence_blob,
            geometric_error,
            source,
            vertical_datum,
            now,
            dates_json,
            tile_id,
        ),
    )
    if cursor.rowcount == 1:
        if commit:
            db.commit()
        return True

    row = db.execute(
        "SELECT source, vertical_datum, updated_at, heightmap, confidence_map, acquisition_dates "
        "FROM tiles WHERE tile_id = ?",
        (tile_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Unknown tile_id: {tile_id}")

    (
        existing_source,
        existing_vertical_datum,
        existing_updated_at,
        existing_heightmap,
        existing_confidence,
        existing_dates,
    ) = row
    if (
        existing_source == source
        and existing_vertical_datum == vertical_datum
        and existing_heightmap == heightmap_blob
        and existing_confidence == confidence_blob
        and existing_dates == dates_json
    ):
        return False
    raise TileClobberError(
        tile_id,
        existing_source,
        source,
        existing_updated_at,
    )


@lru_cache(maxsize=512)
def _decoded_grid(heights: bytes, confidence: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Reuse decoding between traversal and composition, keyed by exact bytes."""
    grid = _decompress_float32(heights)
    mask = _decompress_uint8(confidence)
    grid[mask == 0] = np.nan
    grid.flags.writeable = False
    mask.flags.writeable = False
    return grid, mask


def read_lod_surface(db: sqlite3.Connection, tile_id: str) -> tuple[float, np.ndarray] | None:
    """Read immutable survey data only. Synthetic rows never drive selection."""
    row = db.execute(
        "SELECT geometric_error, heightmap, confidence_map FROM tiles "
        "WHERE tile_id=? AND heightmap IS NOT NULL AND confidence_map IS NOT NULL",
        (tile_id,),
    ).fetchone()
    if row is None:
        return None
    grid, _ = _decoded_grid(row[1], row[2])
    return row[0], grid


def read_dem_payload(db: sqlite3.Connection, tile_id: str) -> dict | None:
    """Read and decode one stored DEM, restoring no-confidence samples to NaN."""

    row = db.execute(
        "SELECT source, vertical_datum, updated_at, geometric_error, "
        "heightmap, confidence_map, acquisition_dates "
        "FROM tiles WHERE tile_id = ?",
        (tile_id,),
    ).fetchone()
    if row is None or row[4] is None or row[5] is None:
        return None

    grid, mask = _decoded_grid(row[4], row[5])
    # Composition and seam repair own mutable copies.
    heightmap = grid.copy()
    confidence_map = mask.copy()
    return {
        "tile_id": tile_id,
        "source": row[0],
        "vertical_datum": row[1],
        "updated_at": row[2],
        "geometric_error": row[3],
        "heightmap": heightmap,
        "confidence_map": confidence_map,
        "acquisition_dates": decode_dates(row[6]),
    }


def resample_ancestor(
    values: np.ndarray,
    source_address: tuple[int, int, int],
    target_address: tuple[int, int, int],
    output_shape: tuple[int, int],
) -> np.ndarray:
    """Sample a descendant's south-first grid, preserving holes in the source."""
    source_depth, source_col, source_row = source_address
    target_depth, target_col, target_row = target_address
    levels = target_depth - source_depth
    if levels < 0:
        raise ValueError("target must be a descendant of the source")
    scale = 1 << levels
    offset_col = target_col - source_col * scale
    offset_row = target_row - source_row * scale
    if not (0 <= offset_col < scale and 0 <= offset_row < scale):
        raise ValueError("target is outside the source tile")

    rows = np.linspace(
        offset_row * (values.shape[0] - 1) / scale,
        (offset_row + 1) * (values.shape[0] - 1) / scale,
        output_shape[0],
    )
    columns = np.linspace(
        offset_col * (values.shape[1] - 1) / scale,
        (offset_col + 1) * (values.shape[1] - 1) / scale,
        output_shape[1],
    )
    r0 = np.floor(rows).astype(np.intp)
    c0 = np.floor(columns).astype(np.intp)
    r1 = np.minimum(r0 + 1, values.shape[0] - 1)
    c1 = np.minimum(c0 + 1, values.shape[1] - 1)
    rf = (rows - r0)[:, None]
    cf = (columns - c0)[None, :]
    samples = (
        values[np.ix_(r0, c0)],
        values[np.ix_(r0, c1)],
        values[np.ix_(r1, c0)],
        values[np.ix_(r1, c1)],
    )
    weights = (
        (1.0 - rf) * (1.0 - cf),
        (1.0 - rf) * cf,
        rf * (1.0 - cf),
        rf * cf,
    )
    output = np.zeros(output_shape, dtype=np.float64)
    invalid = np.zeros(output_shape, dtype=bool)
    for sample, weight in zip(samples, weights):
        finite = np.isfinite(sample)
        contributing = weight > 1e-12
        invalid |= contributing & ~finite
        output += np.where(finite, sample, 0.0) * weight
    output[invalid] = np.nan
    return output.astype(np.float32)


def read_dem_with_ancestor(
    db: sqlite3.Connection,
    tile_id: str,
) -> dict | None:
    """Read exact DEM data or the nearest stored ancestor without writing."""

    requested_depth, _, _ = require_tile_id(tile_id)
    for candidate_id in ancestor_tile_ids(tile_id, include_self=True):
        payload = read_dem_payload(db, candidate_id)
        if payload is None:
            continue
        resolved_depth, _, _ = require_tile_id(candidate_id)
        return {
            **payload,
            "requested_tile_id": tile_id,
            "resolved_tile_id": candidate_id,
            "depth_delta": requested_depth - resolved_depth,
            "exact": candidate_id == tile_id,
        }
    return None


def seed_tiles(
    db: sqlite3.Connection,
    max_depth: int = MAX_TILE_DEPTH,
    root_bbox: tuple[float, float, float, float] | None = None,
) -> None:
    """Populate empty quadtree skeletons through ``max_depth``."""

    if root_bbox is None:
        root_bbox = GREENLAND_BBOX
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    db.execute(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        ("grid_resolution", str(GRID_N)),
    )
    db.execute(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        ("max_depth", str(max_depth)),
    )
    db.execute(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        ("bbox", ",".join(str(value) for value in root_bbox)),
    )

    for depth in range(max_depth + 1):
        rows = []
        for column in range(1 << depth):
            for row in range(1 << depth):
                tile_id = format_tile_id(depth, column, row)
                bbox = tile_bbox(depth, column, row, root_bbox)
                rows.append(
                    (
                        tile_id,
                        depth,
                        column,
                        row,
                        *bbox,
                        _parent_id(depth, column, row),
                        0.0,
                        "empty",
                        now,
                        None,
                        None,
                    )
                )
        db.executemany(
            "INSERT OR IGNORE INTO tiles "
            "(tile_id, depth, col, row, x_min, y_min, x_max, y_max, "
            "parent_id, geometric_error, source, updated_at, heightmap, "
            "confidence_map) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
    db.commit()


def read_tile_metadata(
    db: sqlite3.Connection,
    tile_id: str,
) -> dict | None:
    """Read traversal metadata without decompressing terrain payloads."""

    row = db.execute(
        "SELECT tile_id, depth, col, row, x_min, y_min, x_max, y_max, "
        "geometric_error, source FROM tiles WHERE tile_id = ?",
        (tile_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "tile_id": row[0],
        "depth": row[1],
        "col": row[2],
        "row": row[3],
        "bbox": (row[4], row[5], row[6], row[7]),
        "geometric_error": row[8],
        "source": row[9],
    }


def get_metadata(db: sqlite3.Connection, key: str) -> str | None:
    """Read one database-level terrain setting."""

    row = db.execute(
        "SELECT value FROM metadata WHERE key = ?",
        (key,),
    ).fetchone()
    return row[0] if row else None


def synthetic_children(
    connection: sqlite3.Connection, missing: list[dict], *, persist: bool,
) -> dict[str, dict]:
    """Build requested child DEMs from measured ancestors, never from other placeholders."""
    from dynamic_functions.Terrain.Database.schema import ensure_synthetic_tiles

    parents = {}
    children = {}
    writes = []
    for item in missing:
        parent_id = item.get("fallbackTileId")
        if not parent_id:
            continue
        if parent_id not in parents:
            try:
                parents[parent_id] = read_dem_payload(connection, parent_id)
            except (ValueError, zlib.error):
                # Leave damaged parents to the per-tile error reporting in
                # composition so the rest of the camera remains renderable.
                parents[parent_id] = None
        parent = parents[parent_id]
        if parent is None:
            continue
        tile_id = item["tileId"]
        source = require_tile_id(parent_id)
        target = require_tile_id(tile_id)
        key = (tile_id, parent_id, parent["updated_at"])
        cached = None
        if persist:
            if not children:
                ensure_synthetic_tiles(connection)
            cached = connection.execute(
                "SELECT heightmap FROM synthetic_tiles WHERE tile_id=? "
                "AND ancestor_id=? AND ancestor_updated_at=?", key,
            ).fetchone()
        grid = None
        if cached is not None:
            try:
                grid = _decompress_float32(cached[0])
            except (ValueError, zlib.error):
                pass  # Recreate a damaged derived row from its measured parent.
        if grid is None:
            grid = resample_ancestor(parent["heightmap"], source, target, (GRID_N, GRID_N))
            if persist:
                writes.append((*key, _compress_array(grid)))
        children[tile_id] = {
            "heightmap": grid, "source": "parent_resampled",
            "vertical_datum": parent["vertical_datum"],
            "acquisition_dates": parent["acquisition_dates"],
            "geometric_error": parent["geometric_error"],
            "resolved_tile_id": parent_id, "depth_delta": target[0] - source[0],
            "exact": False,
        }
    if writes:
        connection.execute("SAVEPOINT synthetic_children")
        try:
            connection.executemany(
                "INSERT INTO synthetic_tiles "
                "(tile_id,ancestor_id,ancestor_updated_at,heightmap,source) "
                "VALUES (?,?,?,?,'parent_resampled') ON CONFLICT(tile_id) DO UPDATE SET "
                "ancestor_id=excluded.ancestor_id,ancestor_updated_at=excluded.ancestor_updated_at,"
                "heightmap=excluded.heightmap", writes,
            )
        except Exception:
            connection.execute("ROLLBACK TO synthetic_children")
            raise
        finally:
            connection.execute("RELEASE synthetic_children")
    return children
