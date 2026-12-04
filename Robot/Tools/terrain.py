"""Terrain itself: its Dataforsyningen login, the geoid grid, elevation data, and starting it.

Terrain setup tools: Setup's installer loads Robot/Tools into Astrid's rounds.
The checks they act on live in Terrain/Robot/main.py, whose status runs every
round.
"""

import asyncio
import logging
import sys

import atlantis

from dynamic_functions.Terrain.Robot.main import (
    CHECKS_PATH,
    DATAFORSYNINGEN_URL,
    EGM2008_GRID,
    ELEVATION_CHECK_TILE,
    TERRAIN_ENV_PATH,
    TOKEN_CHECK_TILE,
    egm2008_available,
    env_problem,
    missing_terrain_env_keys,
    now,
    open_tab,
    read_json,
    tail,
    terrain_status,
    token_digest,
    write_json,
)

logger = logging.getLogger("dynamic_function")


@visible
async def open_dataforsyningen():
    """
    Open the Dataforsyningen website in a new browser tab, where the user
    registers or logs in to get the API token Terrain needs.
    """
    logger.info(f"Executing open_dataforsyningen...")

    await open_tab(DATAFORSYNINGEN_URL)
    return f"Opened {DATAFORSYNINGEN_URL} in a new tab of the user's default browser."


@visible
async def check_dataforsyningen_token():
    """
    Prove the Dataforsyningen token in Terrain/.env works by fetching one live
    satellite imagery tile.
    """
    logger.info(f"Executing check_dataforsyningen_token...")

    missing = missing_terrain_env_keys()
    if missing is None or missing:
        raise RuntimeError(f"Cannot check the token: {env_problem(missing)}")

    from dynamic_functions.Terrain.dataforsyningen import dataforsyningen_fetch
    from dynamic_functions.Terrain.terrain_config import _load_environment

    # The same reload terrain_start does, so this proves what the server will use
    _load_environment()
    try:
        result = await asyncio.to_thread(dataforsyningen_fetch, TOKEN_CHECK_TILE)
    except Exception as exc:
        # The message can carry the request URL, and the URL carries the token
        raise RuntimeError(
            f"Dataforsyningen check failed: {type(exc).__name__} (message withheld; it can "
            f"contain the token)") from None

    status, http_status = result.get("status"), result.get("httpStatus")
    if status == "authentication_error":
        raise RuntimeError(
            f"Dataforsyningen rejected the token (HTTP {http_status}). Have the user check "
            f"or replace DATAFORSYNINGEN_TOKEN in {TERRAIN_ENV_PATH}.")
    if status != "success" or not isinstance(http_status, int) or not 200 <= http_status < 300:
        raise RuntimeError(
            f"Dataforsyningen check returned {status!r} HTTP {http_status}. This is not proof "
            f"the token is bad; resolve this failure before continuing.")

    checks = read_json(CHECKS_PATH)
    checks["dataforsyningenToken"] = {"digest": token_digest(), "checkedAt": now()}
    write_json(CHECKS_PATH, checks)
    return f"The Dataforsyningen token works: imagery tile {TOKEN_CHECK_TILE} returned HTTP {http_status}."


@visible
async def install_egm2008_grid():
    """
    Install the EGM2008 geoid grid PROJ needs to convert ArcticDEM elevations
    to sea-level heights.
    """
    logger.info(f"Executing install_egm2008_grid...")

    if egm2008_available():
        return f"The EGM2008 geoid grid ({EGM2008_GRID}) is already installed."

    await atlantis.client_log(f"Downloading the EGM2008 geoid grid ({EGM2008_GRID})...")
    # This server's own Python, so the grid lands where this server's PROJ looks
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "pyproj", "sync", "--file", EGM2008_GRID,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    output = out.decode().strip()
    logger.info(f"pyproj sync --file {EGM2008_GRID} exited {proc.returncode}:\n{output}")
    if proc.returncode != 0:
        raise RuntimeError(f"pyproj sync failed (exit {proc.returncode}):\n{tail(output)}")
    if not egm2008_available():
        raise RuntimeError(f"pyproj sync finished but PROJ still has no EGM2008 transform:\n{tail(output)}")
    return f"Installed the EGM2008 geoid grid ({EGM2008_GRID})."


@visible
async def check_elevation_data():
    """
    Prove Terrain can read real elevation data by fetching one live ArcticDEM
    tile, corrected to sea level with the EGM2008 grid. Nothing is stored.
   
    """
    logger.info(f"Executing check_elevation_data...")

    if not egm2008_available():
        raise RuntimeError("Cannot check elevation data: the EGM2008 geoid grid is not installed")

    from dynamic_functions.Terrain.arctic_dem import arcticdem_fetch

    await atlantis.client_log(f"Fetching ArcticDEM tile {ELEVATION_CHECK_TILE}...")
    result = await asyncio.to_thread(arcticdem_fetch, ELEVATION_CHECK_TILE)
    cells = result["shape"][0] * result["shape"][1]
    if result["minimum"] is None or result["nanCount"] >= cells:
        raise RuntimeError(f"ArcticDEM tile {ELEVATION_CHECK_TILE} came back with no elevation values")

    sample = {"tileId": ELEVATION_CHECK_TILE, "sampleCount": cells - result["nanCount"],
              "minimum": result["minimum"], "maximum": result["maximum"], "checkedAt": now()}
    checks = read_json(CHECKS_PATH)
    checks["elevation"] = sample
    write_json(CHECKS_PATH, checks)
    return (f"Elevation data works: tile {ELEVATION_CHECK_TILE} has {sample['sampleCount']} values "
            f"from {sample['minimum']:.1f} m to {sample['maximum']:.1f} m.")


@visible
async def start_terrain():
    """
    Start Terrain: opens the terrain database and asset catalog and starts the
    viewer server, then checks the server answers.
    """
    logger.info(f"Executing start_terrain...")

    from dynamic_functions.Terrain.lifecycle import terrain_start

    await atlantis.client_log("Starting Terrain...")
    await terrain_start()

    terrain = await terrain_status()
    if not terrain["ok"]:
        raise RuntimeError(f"terrain_start returned but {terrain['state']}")
    return f"Terrain is running; {terrain['state']}"
