"""The 3D viewer: installing, launching, opening and stopping it.

Terrain setup tools: Setup's installer loads Robot/Tools into Astrid's rounds.
The checks they act on live in Terrain/Robot/main.py, whose status runs every
round.
"""

import asyncio
import logging
import os
import signal
import subprocess
import time
from pathlib import Path

import atlantis

from dynamic_functions.Terrain.Robot.main import (
    HTTP_TIMEOUT_SECONDS,
    PROGRESS_PATH,
    VIEWER_LOG_PATH,
    VIEWER_PATH,
    VIEWER_PORT,
    VIEWER_REPO,
    VIEWER_START_TIMEOUT_SECONDS,
    VIEWER_URL,
    caller,
    checkout_problem,
    checkout_status,
    git,
    now,
    open_tab,
    port_listener,
    read_json,
    tail,
    terrain_status,
    user_progress,
    viewer_dependencies_problem,
    viewer_status,
    write_json,
)

logger = logging.getLogger("dynamic_function")


@visible
async def install_3d_viewer():
    """
    Install the 3D viewer: clones the atlantis-3d-viewer repo into place if it
    is missing, otherwise reports what is already there.
    """
    logger.info(f"Executing install_3d_viewer...")

    status = await checkout_status(VIEWER_PATH, VIEWER_REPO, "package.json")
    if Path(status["path"]).exists():
        problem = checkout_problem("The 3D viewer", status)
        if problem:
            # Something else is in the way; leave it for a human
            raise RuntimeError(f"{problem} Not touching it.")
        return f"The 3D viewer ({status['revision'][:7]}) is already installed at {VIEWER_PATH}."

    await atlantis.client_log(f"Cloning {VIEWER_REPO} into {VIEWER_PATH}...")
    await git(VIEWER_PATH.parent, "clone", VIEWER_REPO, str(VIEWER_PATH))

    status = await checkout_status(VIEWER_PATH, VIEWER_REPO, "package.json")
    problem = checkout_problem("The 3D viewer", status)
    if problem:
        raise RuntimeError(f"Clone finished but {problem}")
    return (f"Installed the 3D viewer ({status['revision'][:7]}) at {VIEWER_PATH}. "
            f"Next: call install_3d_viewer_dependencies.")


@visible
async def install_3d_viewer_dependencies():
    """
    Install the 3D viewer's dependencies by running the viewer's own setup
    script: the pinned Takram three-geospatial checkout, npm ci, and its
    compatibility test. Takes a few minutes.
    """
    logger.info(f"Executing install_3d_viewer_dependencies...")

    status = await checkout_status(VIEWER_PATH, VIEWER_REPO, "package.json")
    problem = checkout_problem("The 3D viewer", status)
    if problem:
        raise RuntimeError(f"Cannot install the 3D viewer dependencies: {problem}")

    await atlantis.client_log(f"Running the 3D viewer setup in {VIEWER_PATH}; this takes a few minutes...")
    proc = await asyncio.create_subprocess_exec(
        str(VIEWER_PATH / "setup"), cwd=str(VIEWER_PATH),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    output = out.decode().strip()
    logger.info(f"{VIEWER_PATH / 'setup'} exited {proc.returncode}:\n{output}")
    if proc.returncode != 0:
        raise RuntimeError(f"The 3D viewer setup failed (exit {proc.returncode}):\n{tail(output)}")

    problem = await viewer_dependencies_problem()
    if problem:
        raise RuntimeError(f"The 3D viewer setup succeeded but {problem}")
    return "Installed the 3D viewer dependencies; its setup and compatibility test passed."


@visible
async def launch_3d_viewer():
    """
    Start the 3D viewer's dev server on port 5173, pointed at the running
    Terrain server, and leave it running.
    """
    logger.info(f"Executing launch_3d_viewer...")

    viewer = await viewer_status()
    if viewer["ok"]:
        return f"The 3D viewer is already running: {viewer['state']}"
    if viewer["pid"] is not None:
        raise RuntimeError(f"Cannot launch the 3D viewer: {viewer['state']}")
    problem = await viewer_dependencies_problem()
    if problem:
        raise RuntimeError(f"Cannot launch the 3D viewer: {problem}")
    terrain = await terrain_status()
    if not terrain["ok"]:
        raise RuntimeError(f"Cannot launch the 3D viewer: {terrain['state']}")

    await atlantis.client_log(f"Starting the 3D viewer on port {VIEWER_PORT}...")
    log_file = VIEWER_LOG_PATH.open("w", encoding="utf-8")
    try:
        # Its own session, so it outlives this call and a Ctrl-C in the server's terminal
        proc = subprocess.Popen(
            ["npm", "run", "dev", "--", "--port", str(VIEWER_PORT), "--strictPort"],
            cwd=str(VIEWER_PATH), env={**os.environ, "FLASK_PROXY_TARGET": terrain["url"]},
            stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True)
    finally:
        log_file.close()

    deadline = time.monotonic() + VIEWER_START_TIMEOUT_SECONDS
    while True:
        await asyncio.sleep(1)
        if proc.poll() is not None:
            raise RuntimeError(
                f"The 3D viewer exited with code {proc.returncode}:\n"
                f"{tail(VIEWER_LOG_PATH.read_text(encoding='utf-8'))}")
        viewer = await viewer_status()
        if viewer["ok"]:
            return f"The 3D viewer is running (pid {proc.pid}, log {VIEWER_LOG_PATH}): {viewer['state']}"
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"The 3D viewer (pid {proc.pid}) is not serving after {VIEWER_START_TIMEOUT_SECONDS}s: "
                f"{viewer['state']}\n{tail(VIEWER_LOG_PATH.read_text(encoding='utf-8'))}")


@visible
async def open_3d_viewer():
    """
    Open the running 3D viewer in a new browser tab for the user.
    """
    logger.info(f"Executing open_3d_viewer...")

    viewer = await viewer_status()
    if not viewer["ok"]:
        raise RuntimeError(f"Cannot open the 3D viewer: {viewer['state']}")
    await open_tab(VIEWER_URL)
    return f"Opened {VIEWER_URL} in a new tab of the user's default browser."


@visible
async def stop_3d_viewer():
    """
    Stop this installation's 3D viewer dev server so the user can practice
    restarting it. Terrain itself keeps running.
    """
    logger.info(f"Executing stop_3d_viewer...")

    viewer = await viewer_status()
    pid = viewer["pid"]
    if pid is None:
        raise RuntimeError(f"Nothing is listening on port {VIEWER_PORT}; the 3D viewer is already stopped")
    if not viewer["ours"]:
        raise RuntimeError(f"Not stopping it: {viewer['state']}")

    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + HTTP_TIMEOUT_SECONDS
    while await port_listener(VIEWER_PORT) is not None:
        if time.monotonic() > deadline:
            raise RuntimeError(f"The 3D viewer (pid {pid}) is still listening {HTTP_TIMEOUT_SECONDS}s after SIGTERM")
        await asyncio.sleep(0.5)

    username = caller()
    progress = read_json(PROGRESS_PATH)
    user = user_progress(progress, username)
    user["restartPractice"] = {"stoppedAt": now()}
    write_json(PROGRESS_PATH, progress)
    return f"Stopped the 3D viewer (pid {pid}). Terrain is still running."
