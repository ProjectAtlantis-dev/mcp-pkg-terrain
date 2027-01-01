"""Explicit Dataforsyningen gl_aabent_land WMS hydrography acquisition."""

from __future__ import annotations

import datetime
import hashlib
import io
import sqlite3
import urllib.parse
import urllib.request
import zlib

import atlantis
import numpy as np
from PIL import Image, UnidentifiedImageError
from rasterio.crs import CRS
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from scipy.ndimage import binary_closing, binary_fill_holes

from dynamic_functions.Terrain.Database.database import db
from dynamic_functions.Terrain.Database.tiles import ensure_tile_row
from dynamic_functions.Terrain.dataforsyningen import _require_token
from dynamic_functions.Terrain.terrain_config import GREENLAND_BBOX
from dynamic_functions.Terrain.tile_address import require_tile_id, tile_bounds


SOURCE = "dataforsyningen_gl_aabent_land"
VERSION = 4
GRID_N = 65
OVERSAMPLE = 8
WMS_ENDPOINT = "https://api.dataforsyningen.dk/wms/gl_aabent_land"
WMS_LAYER = "gl_aabent_land"
WMS_CRS = "EPSG:3184"


class HydrographyClobberError(RuntimeError):
    """Raised when a hydrography write would replace different source data."""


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


def _request_spec(tile_id: str) -> dict:
    """Describe one rendered hydrography request without network or DB I/O."""

    require_tile_id(tile_id)
    bbox = tile_bounds(tile_id, GREENLAND_BBOX)
    wms_bbox = _wms_bbox(bbox)
    sample_resolution = GRID_N * OVERSAMPLE
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0",
        "REQUEST": "GetMap",
        "LAYERS": WMS_LAYER,
        "STYLES": "",
        "CRS": WMS_CRS,
        "BBOX": ",".join(str(float(value)) for value in wms_bbox),
        "WIDTH": str(sample_resolution),
        "HEIGHT": str(sample_resolution),
        "FORMAT": "image/png",
    }
    return {
        "provider": "dataforsyningen",
        "dataset": "gl_aabent_land",
        "artifact": "rendered_hydrography_mask",
        "tileId": tile_id,
        "endpoint": WMS_ENDPOINT,
        "crs": "EPSG:3413",
        "bbox": list(bbox),
        "wmsCrs": WMS_CRS,
        "wmsBbox": list(wms_bbox),
        "resolution": GRID_N,
        "oversample": OVERSAMPLE,
        "width": sample_resolution,
        "height": sample_resolution,
        "layer": WMS_LAYER,
        "format": "image/png",
        "source": SOURCE,
        "version": VERSION,
        "params": params,
    }


def _water_pixels(rgb: np.ndarray) -> np.ndarray:
    """Identify blue water cartography while excluding white/ice and removing map labels."""

    values = np.asarray(rgb, dtype=np.int16)
    if values.ndim != 3 or values.shape[2] != 3:
        raise ValueError("hydrography image must contain RGB pixels")
    red, green, blue = values[..., 0], values[..., 1], values[..., 2]
    water = (
        (blue >= 180)
        & (red <= 170)
        & ((green - red) >= 40)
        & ((blue - red) >= 65)
    )
    if not water.any() or water.all():
        return water
    # gl_aabent_land prints dark-grey text labels and contour strokes over blue
    # ocean (RGB ~ 120, 124, 127). Close thin cool-toned ink strokes surrounded
    # by water so they never create false land spikes in the ocean, while
    # leaving warm beige land and white holes untouched.
    overlay_ink = (blue >= red) & (red <= 175) & (blue <= 230)
    if not overlay_ink.any():
        return water
    closed = binary_closing(water, structure=np.ones((13, 13), dtype=bool))
    closed = binary_fill_holes(closed)
    return water | (closed & overlay_ink)


def _decode_mask(payload: bytes, resolution: int = GRID_N) -> np.ndarray:
    """Decode an oversampled WMS PNG into a south-first boolean mask."""

    sample_resolution = int(resolution) * OVERSAMPLE
    try:
        image = Image.open(io.BytesIO(payload)).convert("RGB")
        image.load()
    except (OSError, TypeError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError("corrupt hydrography WMS image") from exc
    if image.size != (sample_resolution, sample_resolution):
        raise ValueError(
            f"expected {sample_resolution}x{sample_resolution} hydrography "
            f"image, got {image.width}x{image.height}"
        )
    high_resolution = _water_pixels(np.asarray(image, dtype=np.uint8))
    fractions = high_resolution.reshape(
        resolution,
        OVERSAMPLE,
        resolution,
        OVERSAMPLE,
    ).mean(axis=(1, 3))
    # WMS image rows are north-first; terrain heightmaps are south-first.
    return np.flipud(fractions >= 0.45)


def _fetch_url(url: str, timeout: int = 30) -> tuple[bytes, dict]:
    """Fetch one WMS response without retries or database access."""

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "greenland-terrain/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(), {
            "httpStatus": response.status,
            "contentType": response.headers.get_content_type(),
        }


def _reproject_wms_to_3413(
    payload: bytes,
    wms_bbox: list[float] | tuple[float, float, float, float],
    terrain_bbox: list[float] | tuple[float, float, float, float],
    sample_resolution: int,
    resolution: int = GRID_N,
) -> bytes:
    """Reproject a north-first EPSG:3184 WMS PNG onto vertex-centered EPSG:3413 bounds.

    Terrain masks use a shared-edge ``resolution x resolution`` vertex grid
    spanning ``terrain_bbox``. Expanding the destination raster by half a vertex
    step on each side centers boundary cells on the shared tile edges so
    neighboring tiles sample the same shoreline along their shared seam.
    """

    try:
        source_image = Image.open(io.BytesIO(payload)).convert("RGB")
        source_image.load()
    except (OSError, TypeError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError("corrupt hydrography WMS image") from exc
    source_pixels = np.asarray(source_image, dtype=np.uint8)
    source_transform = transform_from_bounds(
        wms_bbox[0], wms_bbox[1], wms_bbox[2], wms_bbox[3],
        source_image.width, source_image.height,
    )
    dx = (terrain_bbox[2] - terrain_bbox[0]) / (resolution - 1)
    dy = (terrain_bbox[3] - terrain_bbox[1]) / (resolution - 1)
    destination_transform = transform_from_bounds(
        terrain_bbox[0] - dx / 2.0,
        terrain_bbox[1] - dy / 2.0,
        terrain_bbox[2] + dx / 2.0,
        terrain_bbox[3] + dy / 2.0,
        sample_resolution,
        sample_resolution,
    )
    destination = np.zeros((sample_resolution, sample_resolution, 3), dtype=np.uint8)
    for band in range(3):
        reproject(
            source=source_pixels[:, :, band],
            destination=destination[:, :, band],
            src_transform=source_transform,
            src_crs=CRS.from_epsg(3184),
            dst_transform=destination_transform,
            dst_crs=CRS.from_epsg(3413),
            resampling=Resampling.nearest,
        )
    output = io.BytesIO()
    Image.fromarray(destination).save(output, format="PNG")
    return output.getvalue()


def _acquire_mask(tile_id: str, fetcher=None) -> tuple[np.ndarray, dict]:
    """Fetch and decode one WMS mask without opening the terrain database."""

    request = _request_spec(tile_id)
    if fetcher is None:
        token = _require_token()
        query = urllib.parse.urlencode({"token": token, **request["params"]})
        raw_payload, response = _fetch_url(f"{request['endpoint']}?{query}")
        payload = _reproject_wms_to_3413(
            raw_payload,
            request["wmsBbox"],
            request["bbox"],
            request["width"],
            request["resolution"],
        )
    else:
        url = f"{request['endpoint']}?{urllib.parse.urlencode(request['params'])}"
        payload, response = fetcher(url)
    mask = _decode_mask(payload, request["resolution"])
    values = mask.astype(np.uint8)
    return mask, {
        **{key: value for key, value in request.items() if key != "params"},
        "status": "success",
        "httpStatus": response.get("httpStatus"),
        "responseContentType": response.get("contentType"),
        "responseContentLength": len(payload),
        "responseDigest": hashlib.sha256(payload).hexdigest(),
        "waterCount": int(values.sum()),
        "landCount": int(values.size - values.sum()),
        "digest": hashlib.sha256(values.tobytes()).hexdigest(),
    }


def _encoded_mask(mask: np.ndarray) -> tuple[np.ndarray, bytes]:
    values = np.asarray(mask)
    if values.ndim != 2:
        raise ValueError("hydrography mask must be a 2D array")
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("hydrography mask dimensions must be positive")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("hydrography mask must contain only boolean values")
    canonical = values.astype(np.uint8)
    return canonical, zlib.compress(canonical.tobytes(), level=6)


def write_hydrography_mask(
    connection: sqlite3.Connection,
    tile_id: str,
    mask: np.ndarray,
    source: str,
    version: int,
    *,
    commit: bool = True,
) -> bool:
    """Store one exact WMS hydrography mask without replacing source data."""

    require_tile_id(tile_id)
    if not isinstance(source, str) or not source.strip():
        raise ValueError("hydrography source must be a non-empty string")
    if not isinstance(version, int) or version < 1:
        raise ValueError("hydrography version must be a positive integer")
    canonical, encoded = _encoded_mask(mask)
    ensure_tile_row(connection, tile_id)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    cursor = connection.execute(
        "INSERT OR IGNORE INTO hydrography_masks "
        "(tile_id, width, height, mask, source, version, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            tile_id,
            int(canonical.shape[1]),
            int(canonical.shape[0]),
            encoded,
            source,
            version,
            now,
        ),
    )
    if cursor.rowcount == 1:
        if commit:
            connection.commit()
        return True

    row = connection.execute(
        "SELECT width, height, mask, source, version FROM hydrography_masks "
        "WHERE tile_id = ?",
        (tile_id,),
    ).fetchone()
    incoming = (
        int(canonical.shape[1]),
        int(canonical.shape[0]),
        encoded,
        source,
        version,
    )
    if row == incoming:
        return False
    raise HydrographyClobberError(
        f"Refusing to clobber hydrography mask {tile_id}: "
        f"existing source={row[3] if row else None}, "
        f"version={row[4] if row else None}; incoming source={source}, "
        f"version={version}"
    )


def read_hydrography_mask(
    connection: sqlite3.Connection,
    tile_id: str,
) -> dict | None:
    """Read one exact stored hydrography mask without deriving connectivity."""

    require_tile_id(tile_id)
    row = connection.execute(
        "SELECT width, height, mask, source, version, updated_at "
        "FROM hydrography_masks WHERE tile_id = ?",
        (tile_id,),
    ).fetchone()
    if row is None:
        return None
    width, height = int(row[0]), int(row[1])
    values = np.frombuffer(zlib.decompress(row[2]), dtype=np.uint8)
    if values.size != width * height:
        raise ValueError(
            f"hydrography mask for {tile_id} has {values.size} values; "
            f"expected {width * height}"
        )
    if not np.all((values == 0) | (values == 1)):
        raise ValueError(f"hydrography mask for {tile_id} is not boolean")
    return {
        "tile_id": tile_id,
        "width": width,
        "height": height,
        "mask": values.reshape((height, width)).astype(bool),
        "source": row[3],
        "version": int(row[4]),
        "updated_at": row[5],
        "digest": hashlib.sha256(values.tobytes()).hexdigest(),
    }


def _read_response(connection: sqlite3.Connection, tile_id: str) -> dict:
    payload = read_hydrography_mask(connection, tile_id)
    if payload is None:
        return {"tileId": tile_id, "found": False}
    mask = payload["mask"]
    return {
        "tileId": tile_id,
        "found": True,
        "source": payload["source"],
        "version": payload["version"],
        "updatedAt": payload["updated_at"],
        "shape": [payload["height"], payload["width"]],
        "waterCount": int(mask.sum()),
        "landCount": int(mask.size - mask.sum()),
        "digest": payload["digest"],
    }


@visible
async def list_hydrography() -> list[tuple]:
    """Return storage metadata for every persisted WMS hydrography mask."""

    return await atlantis.client_command(
        "@Database/query 'SELECT tile_id,width,height,source,version,updated_at FROM hydrography_masks'"
    )


@visible
def hydrography_request(tile_id: str) -> dict:
    """Describe one WMS hydrography request without network or DB access."""

    return _request_spec(tile_id)


@visible
def read_hydrography(tile_id: str) -> dict:
    """Return metadata for one stored raw hydrography mask."""

    return _read_response(db(), tile_id)


@visible
def fetch_hydrography(tile_id: str) -> dict:
    """Acquire, decode, and persist one raw WMS hydrography mask."""

    # Acquisition and decoding complete before requesting the shared DB.
    # A provider failure therefore cannot create or alter a source row.
    mask, acquisition = _acquire_mask(tile_id)
    connection = db()
    written = write_hydrography_mask(
        connection,
        tile_id,
        mask,
        SOURCE,
        VERSION,
    )
    return {**acquisition, "written": written, **_read_response(connection, tile_id)}
