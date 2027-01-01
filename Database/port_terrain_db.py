"""Port an older Terrain SQLite database (and cached GTK50 blocks) into Terrain.

Usage (stop runServerTerrain first):
    PYTHONPATH=python-server python-server/venv/bin/python \\
      -m dynamic_functions.Terrain.Database.port_terrain_db --dry-run

Modes:
  - replace (default): SQLite online-backup of the source DB (cleanly merging
    any -wal/-shm) into a staging file, applies current schema.create() so new
    tables like synthetic_tiles exist, and atomically replaces the target DB.
  - merge: column-name-aware INSERT OR IGNORE of every shared table from source
    into target, preserving existing rows in target.
"""

from __future__ import annotations

import argparse
import shutil
import socket
import sqlite3
from pathlib import Path

from dynamic_functions.Terrain.Database import schema
from dynamic_functions.Terrain.terrain_config import COASTLINE_BLOCKS_DIR, TERRAIN_DB_PATH


TERRAIN_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DB = TERRAIN_DIR.parent / "Terrain_OLD" / "Database" / "terrain.db"
DEFAULT_TARGET_DB = TERRAIN_DB_PATH

# Ordered parent-first to satisfy foreign keys during merge mode.
_PORTABLE_TABLES = (
    "tiles",
    "textures",
    "coastline_masks",
    "hydrography_masks",
    "tidal_connectivity_masks",
    "bathymetry",
    "ocean_texture_repairs",
    "metadata",
)


def _sidecar_listening(host: str = "127.0.0.1", port: int = 5180) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        return probe.connect_ex((host, port)) == 0


def _table_columns(connection: sqlite3.Connection, table: str) -> list[str]:
    rows = connection.execute(f'PRAGMA table_info("{table}")').fetchall()
    return [row[1] for row in rows]


def _table_counts(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_schema "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        return {
            table: int(connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table in tables
        }
    finally:
        connection.close()


def _port_replace(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(target.name + ".porting.tmp")
    staging.unlink(missing_ok=True)
    try:
        src_conn = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
        dst_conn = sqlite3.connect(staging)
        try:
            src_conn.backup(dst_conn)
            dst_conn.execute("PRAGMA journal_mode=WAL")
            dst_conn.execute("PRAGMA foreign_keys=ON")
            schema.create(dst_conn)
            dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            dst_conn.commit()
        finally:
            dst_conn.close()
            src_conn.close()

        for suffix in ("-wal", "-shm"):
            Path(str(staging) + suffix).unlink(missing_ok=True)
            Path(str(target) + suffix).unlink(missing_ok=True)
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
        for suffix in ("-wal", "-shm"):
            Path(str(staging) + suffix).unlink(missing_ok=True)


def _port_merge(source: Path, target: Path) -> dict[str, int]:
    target.parent.mkdir(parents=True, exist_ok=True)
    inserted: dict[str, int] = {}
    conn = sqlite3.connect(target, timeout=5.0)
    try:
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        schema.create(conn)
        conn.execute("ATTACH DATABASE ? AS src", (f"file:{source}?mode=ro",))
        try:
            with conn:
                for table in _PORTABLE_TABLES:
                    src_cols = [
                        row[1]
                        for row in conn.execute(f'PRAGMA src.table_info("{table}")').fetchall()
                    ]
                    if not src_cols:
                        continue
                    dst_cols = _table_columns(conn, table)
                    shared = [col for col in dst_cols if col in src_cols]
                    if not shared:
                        continue
                    col_list = ", ".join(f'"{col}"' for col in shared)
                    before = conn.total_changes
                    conn.execute(
                        f'INSERT OR IGNORE INTO main."{table}" ({col_list}) '
                        f'SELECT {col_list} FROM src."{table}"'
                    )
                    inserted[table] = conn.total_changes - before
        finally:
            conn.execute("DETACH DATABASE src")
    finally:
        conn.close()
    return inserted


def _copy_coastline_blocks(source_db: Path, target_db: Path, *, dry_run: bool) -> list[str]:
    source_blocks = source_db.resolve().parents[1] / "Coastline" / "blocks"
    target_blocks = COASTLINE_BLOCKS_DIR
    if not source_blocks.is_dir():
        return []
    copied: list[str] = []
    for gpkg in sorted(source_blocks.glob("*.gpkg")):
        destination = target_blocks / gpkg.name
        if destination.is_file():
            continue
        copied.append(gpkg.name)
        if not dry_run:
            target_blocks.mkdir(parents=True, exist_ok=True)
            tmp = destination.with_suffix(".gpkg.part")
            shutil.copy2(gpkg, tmp)
            tmp.replace(destination)
    return copied


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_DB)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET_DB)
    parser.add_argument("--mode", choices=("replace", "merge"), default="replace")
    parser.add_argument("--no-blocks", action="store_true", help="Skip copying Coastline/blocks/*.gpkg")
    parser.add_argument("--dry-run", action="store_true", help="Show planned actions without writing")
    parser.add_argument("--force", action="store_true", help="Allow running even if port 5180 is listening")
    args = parser.parse_args()

    source = args.source.resolve()
    target = args.target.resolve()
    if not source.is_file():
        raise SystemExit(f"Source database not found: {source}")
    if source == target:
        raise SystemExit("Source and target databases must be different paths")
    if not args.dry_run and not args.force and _sidecar_listening():
        raise SystemExit(
            "Terrain server is listening on 127.0.0.1:5180. "
            "Stop runServerTerrain first (or pass --force)."
        )

    print(f"Source: {source}")
    print(f"Target: {target}")
    print(f"Mode:   {args.mode}" + (" (dry-run)" if args.dry_run else ""))
    print("\nSource counts:")
    for table, count in _table_counts(source).items():
        print(f"  {table:26s} {count:>8}")
    print("\nTarget counts (before):")
    for table, count in _table_counts(target).items():
        print(f"  {table:26s} {count:>8}")

    if not args.dry_run:
        if args.mode == "replace":
            _port_replace(source, target)
        else:
            inserted = _port_merge(source, target)
            print("\nInserted rows (merge):")
            for table, count in inserted.items():
                print(f"  {table:26s} +{count}")
        print("\nTarget counts (after):")
        for table, count in _table_counts(target).items():
            print(f"  {table:26s} {count:>8}")

    if not args.no_blocks:
        blocks = _copy_coastline_blocks(source, target, dry_run=args.dry_run)
        verb = "Would copy" if args.dry_run else "Copied"
        print(f"\n{verb} {len(blocks)} GTK50 .gpkg block(s) into {COASTLINE_BLOCKS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
