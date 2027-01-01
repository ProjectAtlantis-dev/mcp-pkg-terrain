"""Coordinate-driven Greenland 1:50,000 building coverage outside settlements."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
from contextlib import closing

from shapely import wkb
from shapely.geometry import Polygon

from dynamic_functions.Terrain import coastline
from dynamic_functions.Terrain.Asset import database, rebuild
from dynamic_functions.Terrain.coords import to_wgs84
from dynamic_functions.Terrain.terrain_config import GREENLAND_BBOX, GRUNDKORT_DIR
from dynamic_functions.Terrain.tile_address import tile_bounds

BLOCK = 'GL50:'
GROUND = 'ground:'
LAYER = 'GL50_BUILDING'
_CACHE = GRUNDKORT_DIR
_URL = 'ftps://ftp.dataforsyningen.dk/DATABOKS_GROENLAND/Vektor_50000'


def _building_layers(source: sqlite3.Connection) -> list[str]:
    layers = {row[0] for row in source.execute('SELECT table_name FROM gpkg_geometry_columns')}
    buildings = [name for name in ('building_p', 'building_s') if name in layers]
    # Empty cells omit both optional building layers.
    if not buildings and 'celllevelmetadata_s' not in layers:
        raise ValueError('Unrecognized GL50 GeoPackage')
    return buildings


def _source(block: str) -> Path:
    local = coastline._block_path(block)
    if local.is_file():
        return local
    # Keep vector downloads separate from coastline source selection.
    _CACHE.mkdir(exist_ok=True)
    target = _CACHE / coastline._block_filename(block)
    if target.is_file():
        return target
    user = os.environ.get('DATAFORSYNINGEN_FTP_USER', '').strip()
    password = os.environ.get('DATAFORSYNINGEN_FTP_PASS', '').strip()
    if not user or not password:
        raise RuntimeError(f'Missing local GL50 block {block} and Dataforsyningen FTP credentials')
    # Never place the password in the process list or provider error messages.
    credentials = json.dumps(f'{user}:{password}', ensure_ascii=False)
    with tempfile.NamedTemporaryFile(dir=_CACHE, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        subprocess.run(
            ['curl', '--disable', '--silent', '--fail', '--connect-timeout', '10',
             '--max-time', '180', '--config', '-', '--output', str(staging),
             f'{_URL}/{target.name}'],
            input=f'user = {credentials}\n', text=True, check=True,
        )
        with closing(sqlite3.connect(staging.as_uri() + '?mode=ro', uri=True)) as source:
            _building_layers(source)
            if source.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError(f'Corrupt GL50 block {block}')
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
    return target


def _features(path: Path, block: str, depth: int):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as source:
        for layer in _building_layers(source):
            for key, blob, function, height in source.execute(
                f'SELECT id_lokalid,geom,featurefunction,heightabovesurfacelevel FROM {layer} '
                "WHERE geom IS NOT NULL AND COALESCE(physicalcondition,'') != 'destroyed'"
            ):
                shape = wkb.loads(coastline._gpkg_wkb(blob))
                if shape.is_empty:
                    continue
                x, y = coastline._TO_STEREO.transform(shape.centroid.x, shape.centroid.y)
                point = layer == 'building_p'
                if point:
                    # GL50 points carry a location, not surveyed walls.
                    outline = [(x - 5, y - 4), (x + 5, y - 4), (x + 5, y + 4), (x - 5, y + 4)]
                else:
                    if not isinstance(shape, Polygon):
                        continue
                    xs, ys = coastline._TO_STEREO.transform(*shape.exterior.xy)
                    outline = list(zip(xs, ys))[:-1]
                    if len(outline) < 3:
                        continue
                unknown = height is None or not 0 < height < 1000
                x0, y0, x1, y1 = GREENLAND_BBOX
                col = math.floor((x - x0) / (x1 - x0) * (1 << depth))
                row = math.floor((y - y0) / (y1 - y0) * (1 << depth))
                info = {'sourceLayer': layer, 'sourceId': key, 'function': function,
                        'synthetic': point or unknown, 'syntheticFootprint': point,
                        'syntheticHeight': unknown, 'height': 5.0 if unknown else height,
                        'outline': outline, 'groundTile': f'{depth}-{col}-{row}'}
                lat, lon = to_wgs84(x, y)
                yield (f'{BLOCK}{block}_{layer}_{key}', LAYER, lat, lon, x, y, json.dumps(info))


def import_block(block: str, path: Path, depth: int) -> dict:
    rows = list(_features(path, block, depth))
    with database.connection_lock():
        db = database.db()
        with db:
            db.executemany(
                'INSERT INTO assets(id,type,lat,lon,cx,cy,properties) VALUES (?,?,?,?,?,?,?) '
                'ON CONFLICT(id) DO NOTHING', rows,
            )
            rebuild.record_import(db, BLOCK + block, {LAYER: len(rows)},
                                  db.execute('SELECT CURRENT_TIMESTAMP').fetchone()[0])
    return {'block': block, 'features': len(rows)}


def acquire(item, depth, ground_tile):
    if item.startswith(BLOCK):
        block = item[len(BLOCK):]
        return import_block(block, _source(block), depth)

    tile_id = item[len(GROUND):]
    x0, y0, x1, y1 = tile_bounds(tile_id, GREENLAND_BBOX)
    heights, confidence = ground_tile(tile_id)
    with database.connection_lock():
        db = database.db()
        rows = db.execute(
            'SELECT id,cx,cy,properties FROM assets WHERE type=? AND z IS NULL '
            'AND cx>=? AND cx<? AND cy>=? AND cy<?', (LAYER, x0, x1, y0, y1),
        ).fetchall()
        updates = []
        for key, x, y, raw in rows:
            i = int((y - y0) / (y1 - y0) * (heights.shape[0] - 1))
            j = int((x - x0) / (x1 - x0) * (heights.shape[1] - 1))
            z = float(heights[i, j])
            if not confidence[i, j] or not math.isfinite(z):
                raise ValueError(f'{key}: no measured ground at {tile_id}')
            props = json.loads(raw)
            props['groundZ'] = z
            props['ring'] = [[a, b, z + props['height']] for a, b in props.pop('outline')]
            updates.append((z, json.dumps(props), key))
        with db:
            db.executemany('UPDATE assets SET z=?,properties=? WHERE id=?', updates)
    return {'tileId': tile_id, 'buildings': len(updates)}


def pending(db, x, y, radius, loaded):
    radius = min(radius, 30000)
    bounds = (x - radius, y - radius, x + radius, y + radius)
    blocks = coastline._blocks_for_bbox(bounds)
    tasks = [BLOCK + block for block in blocks if not loaded(db, BLOCK + block)]
    rows = db.execute(
        'SELECT properties FROM assets WHERE type=? AND enabled=1 AND z IS NULL '
        'AND cx BETWEEN ? AND ? AND cy BETWEEN ? AND ? ORDER BY (cx-?)*(cx-?)+(cy-?)*(cy-?)',
        (LAYER, bounds[0], bounds[2], bounds[1], bounds[3], x, x, y, y),
    )
    grades = dict.fromkeys(GROUND + json.loads(row[0])['groundTile'] for row in rows)
    return [*grades, *tasks]
