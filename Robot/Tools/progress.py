"""What only the user can answer: steps they confirm, and whether they want restart practice.

Terrain setup tools: Setup's installer loads Robot/Tools into Astrid's rounds.
The checks they act on live in Terrain/Robot/main.py, whose status runs every
round.
"""

import logging

from dynamic_functions.Terrain.Robot.main import (
    CONFIRMABLE_STEPS,
    PROGRESS_PATH,
    caller,
    now,
    read_json,
    user_progress,
    viewer_status,
    write_json,
)

logger = logging.getLogger("dynamic_function")


@visible
async def confirm_step(step: str):
    """
    Record that the user confirmed a step only they can see: "terminal tour",
    "viewer visible" or "viewer restart". Call it only after the user has
    actually said so.
    """
    logger.info(f"Executing confirm_step({step!r})...")

    if step not in CONFIRMABLE_STEPS:
        raise ValueError(f"step must be one of {', '.join(CONFIRMABLE_STEPS)}, not {step!r}")
    username = caller()
    if step in ("viewer visible", "viewer restart"):
        viewer = await viewer_status()
        if not viewer["ok"]:
            raise RuntimeError(f"Cannot confirm {step!r}: {viewer['state']}")
    progress = read_json(PROGRESS_PATH)
    user = user_progress(progress, username)
    if step == "viewer restart" and not isinstance(user["restartPractice"], dict):
        raise RuntimeError("Cannot confirm 'viewer restart': the viewer was not stopped for practice")
    user["confirmed"][step] = now()
    write_json(PROGRESS_PATH, progress)
    return f"Recorded that {username} confirmed {step!r}."


@visible
async def choose_restart_practice(practice: bool):
    """
    Record the user's answer to whether they want the 3D viewer stopped so
    they can practice restarting it.
    """
    logger.info(f"Executing choose_restart_practice({practice!r})...")

    username = caller()
    progress = read_json(PROGRESS_PATH)
    user = user_progress(progress, username)
    user["restartPractice"] = "chosen" if practice else "declined"
    write_json(PROGRESS_PATH, progress)
    return f"Recorded that {username} {'wants' if practice else 'does not want'} restart practice."
