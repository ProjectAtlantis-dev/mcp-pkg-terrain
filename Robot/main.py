import asyncio
import hashlib
import json
import logging
import re
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime, timezone
from pathlib import Path

import atlantis
from dotenv import dotenv_values

logger = logging.getLogger("dynamic_function")

# Terrain's Robot sets Terrain and its 3D viewer up on this machine, once
# Setup has installed Terrain itself (a Robot cannot install itself). It has
# no @enter/@exit: Terrain is not a chat of its own. Setup's installer Robot
# asks for this status and loads Robot/Tools into Astrid's rounds.

TERRAIN_PATH = Path(__file__).absolute().parents[1]
VIEWER_REPO = "https://github.com/ProjectAtlantis-dev/atlantis-3d-viewer"
# Terrain/Robot -> Terrain -> dynamic_functions -> python-server -> checkout root, beside it
VIEWER_PATH = Path(__file__).absolute().parents[4].parent / "atlantis-3d-viewer"
# Terrain reloads this on every start; the viewer server refuses to start without the token
TERRAIN_ENV_PATH = TERRAIN_PATH / ".env"
# Only the token: the FTP login is used just by coastline downloads, not to run Terrain
TERRAIN_ENV_KEYS = ("DATAFORSYNINGEN_TOKEN",)
DATAFORSYNINGEN_URL = "https://dataforsyningen.dk/"
DATAFORSYNINGEN_TOKEN_URL = "https://dataforsyningen.dk/user#token"
# Tile ids the old onboarding used for its live provider checks
TOKEN_CHECK_TILE = "10-328-212"
ELEVATION_CHECK_TILE = "10-334-192"
EGM2008_GRID = "us_nga_egm08_25.tif"
# The viewer's proxy, the old onboarding and the user's restart command all assume this port
VIEWER_PORT = 5173
VIEWER_URL = f"http://localhost:{VIEWER_PORT}/"
VIEWER_LOG_PATH = VIEWER_PATH / "runViteServer.log"
TAKRAM_PACKAGES = ("atmosphere", "clouds", "core", "effects")
HTTP_TIMEOUT_SECONDS = 10
VIEWER_START_TIMEOUT_SECONDS = 60

# Setup describes this machine, so progress and checks are global, not per game.
# {username: {confirmed: {step: when}, restartPractice: null | "chosen" | "declined" | {stoppedAt}}}
PROGRESS_PATH = Path(__file__).absolute().parent / "progress.json"
# Machine facts too slow or costly to re-prove every round
CHECKS_PATH = Path(__file__).absolute().parent / "checks.json"
CONFIRMABLE_STEPS = ("terminal tour", "viewer visible", "viewer restart")


@visible
@index
async def index():
    """Robot info for Terrain setup"""
    return "Terrain robot"


async def check_steps(command_prefix: str = "") -> list[dict]:
    """One {name, done, state, fix, waitsOn} per TERRAIN_STEPS entry, in order."""
    progress = user_progress(read_json(PROGRESS_PATH), caller())
    steps: list[dict] = []
    for name, needs, check in TERRAIN_STEPS:
        waits_on = next((number for number in needs if not steps[number - 1]["done"]), None)
        if waits_on is not None:
            steps.append({"name": name, "done": False, "waitsOn": waits_on, "fix": None,
                          "state": f"needs step {waits_on} ({TERRAIN_STEPS[waits_on - 1][0]}) first."})
            continue
        result = await check(progress, command_prefix)
        steps.append({"name": name, "done": result["fix"] is None, "waitsOn": None, **result})
    return steps


@visible
async def is_done() -> bool:
    """Whether every Terrain setup step is complete."""
    return all(step["done"] for step in await check_steps())


@visible
async def get_status(command_prefix: str, current_folder: str):
    """
    Terrain setup status for the current user: every step with whether it is
    done, and exactly what to do next. Setup's installer runs this every bot
    round, so it only reads.
    """
    logger.info("Executing Terrain get_status...")
    if command_prefix not in ("", "/"):
        raise ValueError(f"command_prefix must be '' or '/', got {command_prefix!r}")

    steps = await check_steps(command_prefix)

    current = next((number for number, step in enumerate(steps, 1) if not step["done"]), None)
    lines = [f"Terrain has {len(steps)} steps:"]
    for number, step in enumerate(steps, 1):
        if step["done"]:
            label = "done"
        elif number == current:
            label = "NEXT"
        elif step["waitsOn"]:
            label = f"waiting on step {step['waitsOn']}"
        else:
            label = "to do"
        lines.append(f"{number}. [{label}] {step['name']}: {step['state']}")
    if current is None:
        lines.append("Terrain is set up.")
        lines.append(
            "Call finish_subjob with a short summary of what was set up to return to the parent job."
        )
    else:
        lines.append(f"Next (Terrain step {current}): {steps[current - 1]['fix']}")
    return "\n".join(lines)


async def _check_terrain_config(progress: dict, prefix: str) -> dict:
    missing = missing_terrain_env_keys()
    if missing is None or missing:
        return {"state": env_problem(missing), "fix": (
            f"the user needs a Dataforsyningen account. Call open_dataforsyningen to open the "
            f"site in a browser tab; they choose \"Opret bruger\" to register, or log in. They "
            f"may find or create their API token at {DATAFORSYNINGEN_TOKEN_URL}; otherwise the "
            f"user icon, then \"Administrer token til webservices og API'er\", then \"Opret ny "
            f"token\". Then have them put DATAFORSYNINGEN_TOKEN=<their token> into "
            f"{TERRAIN_ENV_PATH} themselves. Tell them never to paste it into the chat. End "
            f"your turn and wait until they say it is done.")}
    checked = read_json(CHECKS_PATH).get("dataforsyningenToken")
    if checked is None or checked["digest"] != token_digest():
        return {"state": f"{TERRAIN_ENV_PATH} has the token, but it has not been checked.",
                "fix": "call check_dataforsyningen_token; it fetches one live imagery tile."}
    return {"state": f"{TERRAIN_ENV_PATH} has the token; it worked on {checked['checkedAt']}.",
            "fix": None}


async def _check_egm2008(progress: dict, prefix: str) -> dict:
    if egm2008_available():
        return {"state": f"PROJ has the EGM2008 grid ({EGM2008_GRID}).", "fix": None}
    return {"state": f"PROJ has no EGM2008 grid ({EGM2008_GRID}); ArcticDEM elevations would fail.",
            "fix": "call install_egm2008_grid; it downloads the grid for you."}


async def _check_elevation(progress: dict, prefix: str) -> dict:
    checked = read_json(CHECKS_PATH).get("elevation")
    if checked is None:
        return {"state": "elevation data has not been checked.",
                "fix": "call check_elevation_data; it fetches one live ArcticDEM tile and stores nothing."}
    return {"state": (f"tile {checked['tileId']} returned {checked['sampleCount']} values on "
                      f"{checked['checkedAt']}."), "fix": None}


async def _check_viewer_checkout(progress: dict, prefix: str) -> dict:
    status = await checkout_status(VIEWER_PATH, VIEWER_REPO, "package.json")
    if not Path(status["path"]).exists():
        return {"state": f"the 3D viewer is not installed; {VIEWER_PATH} does not exist.",
                "fix": "call install_3d_viewer; it clones the viewer for you."}
    problem = checkout_problem("The 3D viewer", status)
    if problem:
        return {"state": problem, "fix": "do not change that folder; tell the user what you found and escalate."}
    return {"state": f"the 3D viewer ({status['revision'][:7]}) is installed at {VIEWER_PATH}.", "fix": None}


async def _check_viewer_dependencies(progress: dict, prefix: str) -> dict:
    problem = await viewer_dependencies_problem()
    if problem:
        return {"state": problem, "fix": (
            "call install_3d_viewer_dependencies; it runs the viewer's own setup for you and "
            "takes a few minutes, so tell the user before you call it.")}
    return {"state": "the pinned Takram checkout and node_modules are installed.", "fix": None}


async def _check_terrain_running(progress: dict, prefix: str) -> dict:
    terrain = await terrain_status()
    if terrain["ok"]:
        return {"state": terrain["state"], "fix": None}
    return {"state": terrain["state"], "fix": "call start_terrain; it starts everything for you."}


async def _check_terminal_tour(progress: dict, prefix: str) -> dict:
    if "terminal tour" in progress["confirmed"]:
        return {"state": f"the user confirmed it on {progress['confirmed']['terminal tour']}.", "fix": None}
    return {"state": "the user has not looked at Terrain from this terminal yet.", "fix": (
        f"have them type {prefix}cd $Terrain and then {prefix}ls, and ask whether they see the "
        f"list of functions in the Terrain folder. Changing folders does not leave this chat. End "
        f"your turn and wait. Only after they confirm they see the list, have them type "
        f"{prefix}cd $Setup to come back, then call confirm_step with step \"terminal tour\".")}


async def _check_viewer_running(progress: dict, prefix: str) -> dict:
    viewer = await viewer_status()
    if viewer["ok"]:
        return {"state": viewer["state"], "fix": None}
    if viewer["pid"] is not None:
        return {"state": viewer["state"], "fix": (
            "do not stop that process; tell the user what is holding the port and escalate.")}
    return {"state": viewer["state"], "fix": "call launch_3d_viewer; it starts the viewer for you."}


async def _check_viewer_visible(progress: dict, prefix: str) -> dict:
    if "viewer visible" in progress["confirmed"]:
        return {"state": f"the user confirmed it on {progress['confirmed']['viewer visible']}.", "fix": None}
    return {"state": "the user has not confirmed they can see the terrain.", "fix": (
        f"call open_3d_viewer to open {VIEWER_URL} in a browser tab. Have the user pick a "
        f"Greenland town in the viewer's town control and let the terrain load. Ask whether "
        f"they see the landscape with satellite imagery; an empty canvas, a loading screen, an "
        f"error overlay or only sky does not count. End your turn and wait. Only after they "
        f"confirm, call confirm_step with step \"viewer visible\".")}


async def _check_restart_practice(progress: dict, prefix: str) -> dict:
    choice = progress["restartPractice"]
    if choice is None:
        return {"state": "the user has not been asked.", "fix": (
            "ask the user: would you like me to shut down the 3D viewer so you can practice "
            "restarting it yourself? End your turn and wait, then call choose_restart_practice "
            "with their answer.")}
    if choice == "declined":
        return {"state": "the user declined.", "fix": None}
    if choice == "chosen":
        return {"state": "the user wants to practice; the viewer is still running.",
                "fix": "call stop_3d_viewer."}
    confirmed = progress["confirmed"].get("viewer restart")
    if confirmed is not None and confirmed >= choice["stoppedAt"]:
        return {"state": f"the user restarted the viewer and confirmed it on {confirmed}.", "fix": None}
    viewer = await viewer_status()
    if not viewer["ok"]:
        terrain = await terrain_status()
        return {"state": f"stopped for practice on {choice['stoppedAt']}; {viewer['state']}", "fix": (
            f"show the user this command to run in their own terminal, then end your turn and "
            f"wait: cd {VIEWER_PATH} && FLASK_PROXY_TARGET={terrain['url']} npm run dev -- "
            f"--port {VIEWER_PORT} --strictPort. Explain Terrain keeps running because the viewer "
            f"loads its data from it. It must come back on port {VIEWER_PORT}; any other port "
            f"is a failed restart.")}
    return {"state": f"the user restarted the viewer: {viewer['state']}", "fix": (
        "call open_3d_viewer and ask the user whether the terrain loads again; end your turn "
        "and wait. Only after they confirm, call confirm_step with step \"viewer restart\".")}


TERRAIN_STEPS = [
    # (name, steps that must be done first, check)
    ("configure Terrain", (), _check_terrain_config),
    ("install the EGM2008 geoid grid", (), _check_egm2008),
    ("check elevation data", (2,), _check_elevation),
    ("install the 3D viewer", (), _check_viewer_checkout),
    ("install the 3D viewer dependencies", (4,), _check_viewer_dependencies),
    ("start Terrain", (1,), _check_terrain_running),
    ("look around Terrain from the terminal", (6,), _check_terminal_tour),
    ("launch the 3D viewer", (5, 6), _check_viewer_running),
    ("see the terrain", (8,), _check_viewer_visible),
    ("practice restarting the viewer", (9,), _check_restart_practice),
]


# ---------------------------------------------------------------------------
# Shared with Robot/Tools
# ---------------------------------------------------------------------------

def caller() -> str:
    username = atlantis.get_caller()
    if not username:
        raise RuntimeError("Terrain setup has no caller identity")
    return username


def user_progress(progress: dict, username: str) -> dict:
    """The user's entry in progress.json, created empty in `progress` when absent"""
    return progress.setdefault(username, {"confirmed": {}, "restartPractice": None})


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tail(text: str, lines: int = 30) -> str:
    return "\n".join(text.splitlines()[-lines:])


async def open_tab(url: str) -> None:
    """Open url in the default browser through the OS opener.

    Not window.open from the page: that targets the tool's exec shell and runs
    without a user click, so browsers block it.
    """
    if not await asyncio.to_thread(webbrowser.open, url, 2):
        raise RuntimeError(f"No browser could be opened for {url}; give the user the link to click")


def missing_terrain_env_keys() -> list[str] | None:
    """Required keys Terrain/.env leaves blank, or None when the file does not exist"""
    if not TERRAIN_ENV_PATH.is_file():
        return None
    values = dotenv_values(TERRAIN_ENV_PATH)
    return [key for key in TERRAIN_ENV_KEYS if not (values.get(key) or "").strip()]


def env_problem(missing: list[str] | None) -> str:
    if missing is None:
        return f"{TERRAIN_ENV_PATH} does not exist."
    return f"{TERRAIN_ENV_PATH} has no value for {', '.join(missing)}."


def token_digest() -> str:
    """Fingerprint of the configured token, so a replaced token gets checked again"""
    token = (dotenv_values(TERRAIN_ENV_PATH).get("DATAFORSYNINGEN_TOKEN") or "").strip()
    return hashlib.sha256(token.encode()).hexdigest()


def egm2008_available() -> bool:
    from pyproj.transformer import TransformerGroup

    # Built fresh each time so a grid installed since the last check is seen
    return TransformerGroup(4979, 9518, always_xy=True).best_available


async def viewer_dependencies_problem() -> str | None:
    match = re.search(r"^TAKRAM_REVISION=(\w+)$", (VIEWER_PATH / "setup").read_text(encoding="utf-8"),
                      re.MULTILINE)
    if not match:
        raise RuntimeError(f"{VIEWER_PATH / 'setup'} does not pin TAKRAM_REVISION")
    takram = VIEWER_PATH / "three-geospatial"
    if not (takram / ".git").exists():
        return f"{takram} is not a git checkout."
    revision = await git(takram, "rev-parse", "HEAD")
    if revision != match.group(1):
        return f"{takram} is at {revision[:7]}, not the pinned {match.group(1)[:7]}."
    for package in TAKRAM_PACKAGES:
        if not (takram / "packages" / package / "src" / "index.ts").is_file():
            return f"{takram} is incomplete: packages/{package}/src/index.ts is missing."
    if not (VIEWER_PATH / "node_modules").is_dir():
        return f"{VIEWER_PATH / 'node_modules'} does not exist."
    return None


async def terrain_status() -> dict:
    """{ok, state, url}: every part terrain_start brings up is running and /health answers"""
    from dynamic_functions.Terrain.Asset import database as asset
    from dynamic_functions.Terrain.Database import database
    from dynamic_functions.Terrain.Server import server

    parts = {"terrain database": database.status(),
             "asset catalog": asset.status(),
             "viewer server": server.status()}
    stopped = [name for name, part in parts.items() if not part["running"]]
    if stopped:
        return {"ok": False, "state": f"not running: {', '.join(stopped)}.", "url": None}
    url = parts["viewer server"]["url"]
    try:
        http_status, body = await http_get(f"{url}/health")
    except urllib.error.URLError as exc:
        return {"ok": False, "state": f"{url}/health is not answering: {exc.reason}", "url": url}
    if not 200 <= http_status < 300 or json.loads(body).get("status") != "healthy":
        return {"ok": False, "state": f"{url}/health returned HTTP {http_status}: {body[:200]!r}", "url": url}
    return {"ok": True, "state": f"the database, asset catalog and server are running; {url}/health is healthy.",
            "url": url}


async def viewer_status() -> dict:
    """{ok, state, pid, ours}: the viewer serves its page on VIEWER_PORT and proxies to Terrain"""
    pid = await port_listener(VIEWER_PORT)
    if pid is None:
        return {"ok": False, "state": f"nothing is listening on port {VIEWER_PORT}.", "pid": None, "ours": False}
    cwd = await _process_cwd(pid)
    ours = cwd == VIEWER_PATH.resolve()
    if not ours:
        return {"ok": False, "pid": pid, "ours": False,
                "state": f"port {VIEWER_PORT} is held by pid {pid} running in {cwd}, not {VIEWER_PATH}."}

    title = re.search(r"<title>.*?</title>", (VIEWER_PATH / "index.html").read_text(encoding="utf-8"))
    if not title:
        raise RuntimeError(f"{VIEWER_PATH / 'index.html'} has no <title> to check the viewer page by")
    try:
        http_status, body = await http_get(VIEWER_URL)
        if not 200 <= http_status < 300 or title.group(0).encode() not in body:
            return {"ok": False, "pid": pid, "ours": True,
                    "state": f"{VIEWER_URL} returned HTTP {http_status} without the viewer page."}
        # Through Vite's /api proxy, so this proves the proxy reaches Terrain
        http_status, body = await http_get(f"{VIEWER_URL}api/demand-status")
    except urllib.error.URLError as exc:
        return {"ok": False, "pid": pid, "ours": True, "state": f"{VIEWER_URL} is not answering: {exc.reason}"}
    if not 200 <= http_status < 300:
        return {"ok": False, "pid": pid, "ours": True,
                "state": f"the viewer's /api proxy returned HTTP {http_status}; it is not reaching Terrain."}
    return {"ok": True, "pid": pid, "ours": True,
            "state": f"{VIEWER_URL} serves the viewer (pid {pid}) and its /api proxy reaches Terrain."}


async def http_get(url: str) -> tuple[int, bytes]:
    """(status, body) for any HTTP answer; URLError when nothing answers"""
    def get() -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_SECONDS) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            # An HTTP error status is still an answer
            return exc.code, exc.read()

    return await asyncio.to_thread(get)


async def port_listener(port: int) -> int | None:
    proc = await asyncio.create_subprocess_exec(
        "lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate()
    # lsof exits 1 with no output when nothing matches
    if proc.returncode == 1 and not out.strip() and not err.strip():
        return None
    if proc.returncode != 0:
        raise RuntimeError(f"lsof for port {port} failed (exit {proc.returncode}): {err.decode().strip()}")
    pids = sorted({int(line) for line in out.decode().split()})
    if len(pids) != 1:
        raise RuntimeError(f"port {port} has {len(pids)} listening processes: {pids}")
    return pids[0]


async def _process_cwd(pid: int) -> Path:
    proc = await asyncio.create_subprocess_exec(
        "lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"lsof for pid {pid}'s cwd failed (exit {proc.returncode}): {err.decode().strip()}")
    names = [line[1:] for line in out.decode().splitlines() if line.startswith("n")]
    if len(names) != 1:
        raise RuntimeError(f"lsof reported {len(names)} working directories for pid {pid}")
    return Path(names[0]).resolve()


def checkout_problem(name: str, status: dict) -> str | None:
    path = status["path"]
    if not Path(path).exists():
        return f"{name} is not installed; {path} does not exist."
    if not status["gitCheckout"]:
        return f"{path} exists but is not a git checkout."
    if not status["fromRepository"]:
        return f"{path} is a git checkout of {', '.join(status['remotes']) or 'no remote'}, not {status['repository']}."
    if not status["installed"]:
        return f"{path} is a checkout of {status['repository']} but is incomplete."
    return None


async def checkout_status(path: Path, repo: str, marker: str) -> dict:
    status = {"path": str(path), "repository": repo,
              "installed": (path / marker).is_file()}
    # .git is a directory in a normal clone and a file in a worktree or submodule
    status["gitCheckout"] = (path / ".git").exists()
    if not status["gitCheckout"]:
        return status
    remotes = await git(path, "remote", "-v")
    urls = sorted({line.split()[1] for line in remotes.splitlines() if len(line.split()) > 1})
    status["remotes"] = urls
    status["fromRepository"] = any(_repo_slug(url) == _repo_slug(repo) for url in urls)
    status["revision"] = await git(path, "rev-parse", "HEAD")
    return status


def _repo_slug(url: str) -> str:
    # https://github.com/Owner/repo(.git) and git@github.com:Owner/repo(.git) -> owner/repo
    slug = url.strip().removesuffix("/").removesuffix(".git")
    slug = slug.split("github.com", 1)[-1].lstrip(":/")
    return slug.lower()


async def git(path: Path, *args: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        "git", "-C", str(path), *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed in {path} (exit {proc.returncode}): {err.decode().strip()}")
    return out.decode().strip()


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return data


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
