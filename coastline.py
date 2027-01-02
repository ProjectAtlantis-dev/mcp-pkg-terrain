"""Acquire coastline masks from local GTK50 blocks or Danish sea polygons."""

from __future__ import annotations

import datetime
import hashlib
import io
import sqlite3
import urllib.parse
import zlib
from functools import lru_cache
from pathlib import Path

import atlantis
import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely import wkb as shapely_wkb
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

from dynamic_functions.Terrain.acquisition_dates import date_range, encode_dates, decode_dates
from dynamic_functions.Terrain.dataforsyningen import _http_get, _probe_provider, _require_token
from dynamic_functions.Terrain.Database.database import db
from dynamic_functions.Terrain.Database.tiles import ensure_tile_row
from dynamic_functions.Terrain.terrain_config import COASTLINE_BLOCKS_DIR, GREENLAND_BBOX
from dynamic_functions.Terrain.tile_address import require_tile_id, tile_bounds


SOURCE = "gtk50_vector"
VERSION = 2
WMS_SOURCE = "dataforsyningen_gl_forvaltning_hav"
WMS_VERSION = 1
WMS_ENDPOINT = "https://api.dataforsyningen.dk/wms/gl_forvaltning"
WMS_LAYERS = "hav,isfjord"
WMS_CRS = "EPSG:3184"
GRID_N = 65
BLOCK_SIZE_M = 100_000
OVERSAMPLE = 8
EDGE_PAD_M = 100.0
BLOCK_DIR = COASTLINE_BLOCKS_DIR

_TO_UTM = Transformer.from_crs(3413, 3184, always_xy=True)
_TO_STEREO = Transformer.from_crs(3184, 3413, always_xy=True)


class CoastlineClobberError(RuntimeError):
    """Raised when a coastline write would replace different source data."""


def _encoded_mask(mask: np.ndarray) -> tuple[np.ndarray, bytes]:
    values = np.asarray(mask)
    if values.ndim != 2:
        raise ValueError("coastline mask must be a 2D array")
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("coastline mask dimensions must be positive")
    canonical = values.astype(np.uint8)
    if not np.all((canonical == 0) | (canonical == 1)):
        raise ValueError("coastline mask must contain only boolean values")
    return canonical, zlib.compress(canonical.tobytes(), level=6)


def write_coastline_mask(
    connection: sqlite3.Connection,
    tile_id: str,
    mask: np.ndarray,
    source: str,
    version: int,
    *,
    acquisition_dates: dict | None = None,
    commit: bool = True,
) -> bool:
    """Store one exact authoritative mask without replacing valid payloads."""

    require_tile_id(tile_id)
    if not isinstance(source, str) or not source.strip():
        raise ValueError("coastline source must be a non-empty string")
    if not isinstance(version, int) or version < 1:
        raise ValueError("coastline version must be a positive integer")
    dates_json = encode_dates(acquisition_dates)
    canonical, encoded = _encoded_mask(mask)
    ensure_tile_row(connection, tile_id)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    cursor = connection.execute(
        "INSERT OR IGNORE INTO coastline_masks "
        "(tile_id, width, height, mask, source, version, updated_at, acquisition_dates) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            tile_id,
            int(canonical.shape[1]),
            int(canonical.shape[0]),
            encoded,
            source,
            version,
            now,
            dates_json,
        ),
    )
    if cursor.rowcount == 1:
        if commit:
            connection.commit()
        return True

    row = connection.execute(
        "SELECT width, height, mask, source, version, acquisition_dates FROM coastline_masks "
        "WHERE tile_id = ?",
        (tile_id,),
    ).fetchone()
    incoming = (
        int(canonical.shape[1]),
        int(canonical.shape[0]),
        encoded,
        source,
        version,
        dates_json,
    )
    if row == incoming:
        return False
    raise CoastlineClobberError(
        f"Refusing to clobber coastline mask {tile_id}: "
        f"existing source={row[3] if row else None}, "
        f"version={row[4] if row else None}; incoming source={source}, "
        f"version={version}"
    )


def read_coastline_mask(
    connection: sqlite3.Connection,
    tile_id: str,
) -> dict | None:
    """Read one authoritative coastline mask without transforming it."""

    require_tile_id(tile_id)
    row = connection.execute(
        "SELECT width, height, mask, source, version, updated_at, acquisition_dates "
        "FROM coastline_masks WHERE tile_id = ?",
        (tile_id,),
    ).fetchone()
    if row is None:
        return None
    width, height = int(row[0]), int(row[1])
    values = np.frombuffer(zlib.decompress(row[2]), dtype=np.uint8)
    if values.size != width * height:
        raise ValueError(
            f"coastline mask for {tile_id} has {values.size} values; "
            f"expected {width * height}"
        )
    mask = values.reshape((height, width)).astype(bool)
    return {
        "tile_id": tile_id,
        "width": width,
        "height": height,
        "mask": mask,
        "source": row[3],
        "version": int(row[4]),
        "updated_at": row[5],
        "acquisition_dates": decode_dates(row[6]),
        "digest": hashlib.sha256(values.tobytes()).hexdigest(),
    }


def _block_name(north: int, east: int) -> str:
    return f"{north}_{east:02d}"


def _block_filename(block: str) -> str:
    return f"GL50_Vektordata_100km_{block}.gpkg"


def _block_path(block: str) -> Path:
    return BLOCK_DIR / _block_filename(block)


def _blocks_for_bbox(
    bbox: tuple[float, float, float, float],
) -> list[str]:
    """Return every 100 km GTK50 block intersecting an EPSG:3413 bbox."""

    x0, y0, x1, y1 = map(float, bbox)
    grid_x, grid_y = np.meshgrid(
        np.linspace(x0, x1, 5),
        np.linspace(y0, y1, 5),
    )
    utm_x, utm_y = _TO_UTM.transform(grid_x.ravel(), grid_y.ravel())
    east_min = int((utm_x.min() - EDGE_PAD_M) // BLOCK_SIZE_M)
    east_max = int((utm_x.max() + EDGE_PAD_M) // BLOCK_SIZE_M)
    north_min = int((utm_y.min() - EDGE_PAD_M) // BLOCK_SIZE_M)
    north_max = int((utm_y.max() + EDGE_PAD_M) // BLOCK_SIZE_M)
    return [
        _block_name(north, east)
        for north in range(north_min, north_max + 1)
        for east in range(east_min, east_max + 1)
    ]


def _request_spec(tile_id: str) -> dict:
    bbox = tile_bounds(tile_id, GREENLAND_BBOX)
    blocks = _blocks_for_bbox(bbox)
    return {
        "provider": "dataforsyningen",
        "dataset": "Vektor_50000",
        "artifact": "authoritative_tidal_sea_mask",
        "tileId": tile_id,
        "crs": "EPSG:3413",
        "bbox": list(bbox),
        "resolution": GRID_N,
        "source": SOURCE,
        "version": VERSION,
        "credentialEnvironmentVariables": [
            "DATAFORSYNINGEN_TOKEN",
        ],
        "blocks": [
            {
                "blockId": block,
                "filename": _block_filename(block),
            }
            for block in blocks
        ],
    }


def _gpkg_wkb(blob: bytes) -> bytes:
    if len(blob) < 8 or blob[:2] != b"GP":
        raise ValueError("invalid GeoPackage geometry header")
    envelope = (blob[3] >> 1) & 0x07
    envelope_length = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}.get(envelope)
    if envelope_length is None or len(blob) < 8 + envelope_length:
        raise ValueError("invalid GeoPackage geometry envelope")
    return bytes(blob[8 + envelope_length :])


@lru_cache(maxsize=4)
def _block_shapes(
    path: Path, _modified_ns: int, _size: int, with_dates: bool,
) -> tuple[tuple[str, BaseGeometry, str | None], ...]:
    """Decode and project one 100 km block once for all tiles inside it.

    The modification time and size belong to the key: a replaced file is
    decoded again. Shapes are immutable and shared between tiles.
    """

    shapes = []
    source = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        for table in ("tidalwater_s", "island_s"):
            try:
                columns = "geom, spatialsourcedatetime" if with_dates else "geom"
                rows = source.execute(f'SELECT {columns} FROM "{table}"').fetchall()
            except sqlite3.OperationalError as exc:
                raise ValueError(f"GTK50 block cannot read {table} ({columns}): {exc}") from exc
            for row in rows:
                if row[0] is None:
                    continue
                geometry = shapely_wkb.loads(_gpkg_wkb(row[0]))
                geometry = shapely_transform(_TO_STEREO.transform, geometry)
                shapes.append((table, geometry, row[1] if with_dates else None))
    finally:
        source.close()
    if not shapes:
        raise ValueError(f"GTK50 block contains no coastline geometry: {path}")
    return tuple(shapes)


def _read_block(
    path: Path, *, bbox: tuple | None = None, dates: list | None = None,
) -> tuple[list[Polygon], list[Polygon]]:
    """Read provider GeoPackage polygons without touching the terrain DB."""

    if not path.is_file():
        raise FileNotFoundError(path)
    status = path.stat()
    targets: dict[str, list[Polygon]] = {"tidalwater_s": [], "island_s": []}
    footprint = Polygon.from_bounds(*bbox) if bbox is not None else None
    for table, geometry, date in _block_shapes(
        path, status.st_mtime_ns, status.st_size, dates is not None,
    ):
        if footprint is not None and not geometry.intersects(footprint):
            continue
        if dates is not None:
            dates.append(date)
        parts = geometry.geoms if isinstance(geometry, MultiPolygon) else [geometry]
        targets[table].extend(part for part in parts if isinstance(part, Polygon))
    return targets["tidalwater_s"], targets["island_s"]


def _rasterize(
    bbox: tuple[float, float, float, float],
    resolution: int,
    blocks: list[tuple[list[Polygon], list[Polygon]]],
) -> np.ndarray:
    """Rasterize GTK50 sea-minus-island polygons to a south-first mask."""

    x0, y0, x1, y1 = map(float, bbox)
    size = int(resolution) * OVERSAMPLE
    scale_x = size / (x1 - x0)
    scale_y = size / (y1 - y0)

    def pixels(ring) -> list[tuple[float, float]]:
        coordinates = np.asarray(ring.coords)
        return list(
            zip(
                (coordinates[:, 0] - x0) * scale_x,
                (y1 - coordinates[:, 1]) * scale_y,
            )
        )

    image = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(image)
    for water, _ in blocks:
        for polygon in water:
            if not polygon.intersects(Polygon.from_bounds(x0, y0, x1, y1)):
                continue
            draw.polygon(pixels(polygon.exterior), fill=1)
            for interior in polygon.interiors:
                draw.polygon(pixels(interior), fill=0)
    for _, islands in blocks:
        for polygon in islands:
            if not polygon.intersects(Polygon.from_bounds(x0, y0, x1, y1)):
                continue
            draw.polygon(pixels(polygon.exterior), fill=0)
    high_resolution = np.asarray(image, dtype=np.uint8)
    fractions = high_resolution.reshape(
        resolution,
        OVERSAMPLE,
        resolution,
        OVERSAMPLE,
    ).mean(axis=(1, 3))
    return np.flipud(fractions >= 0.5)


def _decode_blocks(
    tile_id: str, paths: dict[str, Path], *, dates: list | None = None,
) -> np.ndarray:
    request = _request_spec(tile_id)
    required = [item["blockId"] for item in request["blocks"]]
    missing = [block for block in required if block not in paths]
    if missing:
        raise ValueError("missing required GTK50 blocks: " + ", ".join(missing))
    parsed = [_read_block(paths[block], bbox=tuple(request["bbox"]), dates=dates)
              for block in required]
    return _rasterize(tuple(request["bbox"]), request["resolution"], parsed)


def _wms_bbox(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Transform EPSG:3413 tile bounds to padded EPSG:3184 WMS bounds."""

    transformed = transform_bounds(
        CRS.from_epsg(3413),
        CRS.from_epsg(3184),
        *bbox,
        densify_pts=21,
    )
    width_padding = (transformed[2] - transformed[0]) * 0.05
    height_padding = (transformed[3] - transformed[1]) * 0.05
    return (
        float(transformed[0] - width_padding),
        float(transformed[1] - height_padding),
        float(transformed[2] + width_padding),
        float(transformed[3] + height_padding),
    )


def _verify_coastline_provider(tile_id: str = "10-348-191") -> None:
    """Check for an explicit rejection of the coastline credentials."""

    token = _require_token()
    wms_bbox = _wms_bbox(tile_bounds(tile_id, GREENLAND_BBOX))
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0",
        "REQUEST": "GetMap",
        "LAYERS": WMS_LAYERS,
        "STYLES": "",
        "CRS": WMS_CRS,
        "BBOX": ",".join(str(v) for v in wms_bbox),
        "WIDTH": 16,
        "HEIGHT": 16,
        "FORMAT": "image/png",
        "TRANSPARENT": "TRUE",
        "token": token,
    }
    _probe_provider("coastline", f"{WMS_ENDPOINT}?{urllib.parse.urlencode(params)}")


def _acquire_wms_sea_mask(tile_id: str, request: dict) -> tuple[np.ndarray, dict]:
    """Fetch pure tidal sea mask from Dataforsyningen gl_forvaltning (hav,isfjord).

    Unlike the composite cartographic map, requesting only the ``hav,isfjord``
    layers with ``TRANSPARENT=TRUE`` returns pure sea polygons with no text
    labels, contours, inland lakes, rivers, or glaciers.
    """

    token = _require_token()
    x0, y0, x1, y1 = (float(v) for v in request["bbox"])
    terrain_bbox = (x0, y0, x1, y1)
    wms_bbox = _wms_bbox(terrain_bbox)
    resolution = int(request["resolution"])
    sample_resolution = resolution * OVERSAMPLE
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0",
        "REQUEST": "GetMap",
        "LAYERS": WMS_LAYERS,
        "STYLES": "",
        "CRS": WMS_CRS,
        "BBOX": ",".join(str(v) for v in wms_bbox),
        "WIDTH": sample_resolution,
        "HEIGHT": sample_resolution,
        "FORMAT": "image/png",
        "TRANSPARENT": "TRUE",
        "token": token,
    }
    payload, response = _http_get(f"{WMS_ENDPOINT}?{urllib.parse.urlencode(params)}")
    if payload is None:
        status = response.get("status", "provider_error")
        http_status = response.get("httpStatus")
        message = f"Dataforsyningen coastline {tile_id}: {status} (HTTP {http_status})"
        if status in {"network_error", "transient_error", "rate_limited"}:
            raise ConnectionError(message)
        raise RuntimeError(message)
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "PNG" or image.size != (sample_resolution, sample_resolution):
                raise ValueError(f"unexpected gl_forvaltning image format or size for {tile_id}")
            # Converting an ordinary RGB map to RGBA invents an all-wet mask.
            if "A" not in image.getbands() and "transparency" not in image.info:
                raise ValueError(f"gl_forvaltning coastline missing transparency for {tile_id}")
            alpha = np.asarray(image.convert("RGBA").getchannel("A"), dtype=np.uint8)
    except (OSError, TypeError) as exc:
        raise ValueError(f"corrupt gl_forvaltning coastline image for {tile_id}") from exc

    dx = (terrain_bbox[2] - terrain_bbox[0]) / (resolution - 1)
    dy = (terrain_bbox[3] - terrain_bbox[1]) / (resolution - 1)
    source_transform = transform_from_bounds(
        wms_bbox[0], wms_bbox[1], wms_bbox[2], wms_bbox[3],
        sample_resolution, sample_resolution,
    )
    destination_transform = transform_from_bounds(
        terrain_bbox[0] - dx / 2.0,
        terrain_bbox[1] - dy / 2.0,
        terrain_bbox[2] + dx / 2.0,
        terrain_bbox[3] + dy / 2.0,
        sample_resolution,
        sample_resolution,
    )
    destination = np.zeros((sample_resolution, sample_resolution), dtype=np.uint8)
    reproject(
        source=alpha,
        destination=destination,
        src_transform=source_transform,
        src_crs=CRS.from_epsg(3184),
        dst_transform=destination_transform,
        dst_crs=CRS.from_epsg(3413),
        resampling=Resampling.nearest,
    )
    fractions = (destination > 127).reshape(
        resolution, OVERSAMPLE, resolution, OVERSAMPLE,
    ).mean(axis=(1, 3))
    mask = np.flipud(fractions >= 0.5)
    digest = hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
    return mask, {
        **request,
        "dataset": "gl_forvaltning",
        "layers": WMS_LAYERS,
        "source": WMS_SOURCE,
        "version": WMS_VERSION,
        "status": "success",
        "httpStatus": response.get("httpStatus"),
        "blockCount": 0,
        "acquisitionDates": date_range([], source="gl_forvaltning:hav,isfjord", scope="tile"),
        "waterCount": int(mask.sum()),
        "landCount": int(mask.size - mask.sum()),
        "digest": digest,
    }


def _acquire_mask(tile_id: str) -> tuple[np.ndarray, dict]:
    request = _request_spec(tile_id)
    blocks = [item["blockId"] for item in request["blocks"]]
    paths = {block: _block_path(block) for block in blocks if _block_path(block).is_file()}
    missing = [block for block in blocks if block not in paths]
    if not missing:
        dates = []
        mask = _decode_blocks(tile_id, paths, dates=dates)
        digest = hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
        return mask, {
            **request,
            "status": "success",
            "blockCount": len(paths),
            "acquisitionDates": date_range(
                dates, source="gtk50:spatialsourcedatetime", scope="intersecting_features",
            ),
            "waterCount": int(mask.sum()),
            "landCount": int(mask.size - mask.sum()),
            "digest": digest,
        }
    return _acquire_wms_sea_mask(tile_id, request)


def _read_response(connection, tile_id: str) -> dict:
    payload = read_coastline_mask(connection, tile_id)
    if payload is None:
        return {"tileId": tile_id, "found": False}
    return {
        "tileId": tile_id,
        "found": True,
        "source": payload["source"],
        "version": payload["version"],
        "updatedAt": payload["updated_at"],
        **payload["acquisition_dates"],
        "shape": [payload["height"], payload["width"]],
        "waterCount": int(payload["mask"].sum()),
        "landCount": int(payload["mask"].size - payload["mask"].sum()),
        "digest": payload["digest"],
    }


@visible
async def list_coastlines() -> list[tuple]:
    """Return storage metadata for every persisted coastline mask."""

    return await atlantis.client_command(
        "@Database/query 'SELECT tile_id,width,height,source,version,updated_at FROM coastline_masks'"
    )


@visible
def coastline_request(tile_id: str) -> dict:
    """Describe required GTK50 source blocks without network or DB access."""

    return _request_spec(tile_id)


@visible
def read_coastline(tile_id: str) -> dict:
    """Return metadata and digest for one stored authoritative sea mask."""

    return _read_response(db(), tile_id)


@visible
def fetch_coastline(tile_id: str) -> dict:
    """Acquire, rasterize, and persist one authoritative sea mask."""

    # Provider acquisition and rasterization complete before the shared
    # terrain connection is requested. Failures cannot create or alter rows.
    mask, acquisition = _acquire_mask(tile_id)
    connection = db()
    written = write_coastline_mask(
        connection,
        tile_id,
        mask,
        acquisition.get("source", SOURCE),
        int(acquisition.get("version", VERSION)),
        acquisition_dates=acquisition["acquisitionDates"],
    )
    return {**acquisition, "written": written, **_read_response(connection, tile_id)}
