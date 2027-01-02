"""Coastal viewer demand for Terrain-owned contract-depth bathymetry jobs."""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Iterable

import numpy as np

from dynamic_functions.Terrain.Database.database import DATABASE_PATH, connection_lock, db
from dynamic_functions.Terrain.Bathymetry.inputs import job_regions, missing_inputs
from dynamic_functions.Terrain.Bathymetry.worker import VERSION as BATHYMETRY_VERSION
from dynamic_functions.Terrain.terrain_config import (
    GREENLAND_BBOX,
    WMS_CONTRACT_DEPTH,
)
from dynamic_functions.Terrain.tile_address import format_tile_id, parse_tile_id
from ColoredFormatter import RESET


BATHYMETRY_JOB_DEPTH = 8
OFFSHORE_LIMIT_M = 2_000.0
_BLUE = "\x1b[94m"
log = logging.getLogger("terrain.bathymetry")


def log_bathymetry(message: str) -> None:
    """Report one step of a seafloor block in blue, apart from other lanes."""

    log.info(f"{_BLUE}[bathymetry] {message}{RESET}")


class BathymetryDeferredError(OSError):
    """A bathymetry job whose independently demanded terrain is still settling."""


class BathymetryWorkerError(RuntimeError):
    """A failed local solver, including its captured diagnostic output."""


def _decode_mask(width: int, height: int, blob) -> np.ndarray | None:
    values = np.frombuffer(zlib.decompress(blob), dtype=np.uint8)
    if values.size != int(width) * int(height):
        return None
    return values.reshape((int(height), int(width))).astype(bool)


def _tile_gap_m(
    left: tuple[int, int],
    right: tuple[int, int],
    tile_size_m: float,
) -> float:
    column_gap = max(abs(left[0] - right[0]) - 1, 0)
    row_gap = max(abs(left[1] - right[1]) - 1, 0)
    return math.hypot(column_gap, row_gap) * tile_size_m


def _coast_masks(
    connection: sqlite3.Connection,
    depth: int,
    addresses: Iterable[tuple[int, int]],
    margin: int,
) -> dict[tuple[int, int], tuple[bool, bool]]:
    """Return ``(has water, all water)`` around one depth's addresses."""

    columns, rows = zip(*addresses)
    masks = {}
    for column, row, width, height, blob in connection.execute(
        "SELECT t.col,t.row,m.width,m.height,m.mask "
        "FROM coastline_masks m JOIN tiles t ON t.tile_id=m.tile_id "
        "WHERE t.depth=? AND t.col BETWEEN ? AND ? "
        "AND t.row BETWEEN ? AND ?",
        (
            depth,
            min(columns) - margin,
            max(columns) + margin,
            min(rows) - margin,
            max(rows) + margin,
        ),
    ):
        mask = _decode_mask(width, height, blob)
        if mask is not None:
            masks[(int(column), int(row))] = (
                bool(np.any(mask)),
                bool(np.all(mask)),
            )
    return masks


def eligible_fjord_jobs(
    connection: sqlite3.Connection,
    camera_tile_ids: Iterable[str],
    *,
    offshore_limit_m: float = OFFSHORE_LIMIT_M,
) -> list[str]:
    """Return missing depth-8 jobs beneath the camera's coastal water.

    Each camera tile is judged by the coastline mask at its own depth, so
    distant water drawn with coarse tiles asks for its seafloor like any other.
    Jobs keep the camera order of the tiles that first need them.
    """

    addresses: dict[tuple[int, int, int], None] = {}
    for tile_id in camera_tile_ids:
        parsed = parse_tile_id(tile_id)
        if parsed is None:
            continue
        tile_depth, column, row = parsed
        if tile_depth < BATHYMETRY_JOB_DEPTH:
            continue
        # Coastline masks stop at the contract depth.
        depth = min(tile_depth, WMS_CONTRACT_DEPTH)
        shift = tile_depth - depth
        addresses[(depth, column >> shift, row >> shift)] = None

    by_depth: dict[int, list[tuple[int, int]]] = {}
    for depth, column, row in addresses:
        by_depth.setdefault(depth, []).append((column, row))

    root_width = float(GREENLAND_BBOX[2] - GREENLAND_BBOX[0])
    eligible: set[tuple[int, int, int]] = set()
    for depth, candidates in by_depth.items():
        tile_size_m = root_width / (1 << depth)
        margin = int(math.ceil(offshore_limit_m / tile_size_m)) + 1
        masks = _coast_masks(connection, depth, candidates, margin)
        mixed = [
            address
            for address, (has_water, all_water) in masks.items()
            if has_water and not all_water
        ]
        for address in candidates:
            has_water, all_water = masks.get(address, (False, False))
            if has_water and (not all_water or any(
                _tile_gap_m(address, coast, tile_size_m) <= offshore_limit_m
                for coast in mixed
            )):
                eligible.add((depth, *address))

    jobs = list(dict.fromkeys(
        format_tile_id(
            BATHYMETRY_JOB_DEPTH,
            column >> (depth - BATHYMETRY_JOB_DEPTH),
            row >> (depth - BATHYMETRY_JOB_DEPTH),
        )
        for depth, column, row in addresses
        if (depth, column, row) in eligible
    ))
    if not jobs:
        return []
    marks = ",".join("?" for _ in jobs)
    covered = {
        row[0]
        for row in connection.execute(
            f"SELECT tile_id FROM bathymetry WHERE tile_id IN ({marks}) AND version>=?",
            (*jobs, BATHYMETRY_VERSION),
        )
    }
    return [job for job in jobs if job not in covered]


def run_bathymetry_job(job_id: str) -> dict:
    """Stage exact inputs, then run the bundled solver in an isolated process."""
    job_regions(job_id)
    with connection_lock():
        connection = db()
        if connection.execute(
            "SELECT 1 FROM bathymetry WHERE tile_id=? AND version>=?",
            (job_id, BATHYMETRY_VERSION),
        ).fetchone():
            return {"tileId": job_id, "written": False, "rows": 0}
        missing = missing_inputs(connection, job_id)
    if any(missing.values()):
        # Imported only at execution time: demand owns this lane's callback.
        from dynamic_functions.Terrain.demand import _coordinator

        needed = ", ".join(
            f"{len(ids)} {name}" for name, ids in missing.items() if ids
        )
        state = _coordinator().submit_bathymetry_inputs(job_id, missing)
        if state == "released":
            return {"tileId": job_id, "deferred": True}
        if state == "waiting":
            log_bathymetry(f"{job_id} waiting for {needed} tiles")
            return {"tileId": job_id, "waiting": True}
        raise BathymetryDeferredError(
            f"bathymetry coverage incomplete: {needed} tiles did not arrive"
        )
    log_bathymetry(f"{job_id} solving")
    started_at = time.perf_counter()
    server_dir = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(server_dir)
    module = "dynamic_functions.Terrain.Bathymetry.worker"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            "--tile",
            job_id,
            "--db",
            str(DATABASE_PATH),
        ],
        cwd=str(server_dir),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        output = "\n".join(part.strip() for part in
                           (completed.stdout, completed.stderr) if part.strip())
        if "coverage incomplete" in output.lower():
            raise BathymetryDeferredError(
                output.splitlines()[-1] if output else "coverage incomplete"
            )
        raise BathymetryWorkerError(
            f"Bathymetry worker failed for {job_id} (exit {completed.returncode}):\n{output}"
        )
    result = json.loads(completed.stdout)
    log_bathymetry(
        f"{job_id} built: {result['rows']} tiles in "
        f"{time.perf_counter() - started_at:.1f}s"
    )
    return result
