#!/usr/bin/env python3
"""Optimize the SEIA LanceDB table (compaction, version cleanup, IVF_PQ index).

Why these three steps matter:
1. ``tbl.compact_files()`` merges many small write fragments into larger files,
   reducing file-handle overhead and speeding up full/filtered scans.
2. ``tbl.cleanup_old_versions(older_than=timedelta(days=0))`` removes old
   transaction snapshots and unreferenced fragments left behind after writes or
   compaction, typically shrinking the SEIA table from ~2.2 GB to ~1.1 GB.
3. ``tbl.create_index(metric="cosine", index_type="IVF_PQ", ...)`` builds an
   approximate nearest-neighbor index on the 1536-dim ``vector`` column so
   semantic queries do not scan all ~149k vectors linearly.

Safe by default: runs in ``--dry-run`` mode unless ``--apply`` is explicitly
passed.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import os
from pathlib import Path

import lancedb

DEFAULT_DB_DIR = Path(__file__).resolve().parent.parent / "data" / "lancedb_data"
DEFAULT_TABLE_NAME = "seia_chunks"


def get_dir_size_bytes(path: Path) -> int:
    """Calculate total disk size in bytes, resolving symlinks safely."""
    resolved = path.resolve()
    if not resolved.exists():
        return 0
    total = 0
    for root, _, files in os.walk(resolved):
        for name in files:
            file_path = Path(root) / name
            if file_path.is_file():
                total += file_path.stat().st_size
    return total


def format_bytes(num_bytes: int) -> str:
    """Format byte counts in human-readable binary units."""
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compact, clean up old versions, and build IVF_PQ index on LanceDB."
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DEFAULT_DB_DIR,
        help=f"Path to LanceDB directory (default: {DEFAULT_DB_DIR})",
    )
    parser.add_argument(
        "--table-name",
        default=DEFAULT_TABLE_NAME,
        help=f"LanceDB table name (default: {DEFAULT_TABLE_NAME})",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect table and print planned operations without modifying data (default).",
    )
    mode_group.add_argument(
        "--apply",
        action="store_true",
        help="Execute compaction, old-version cleanup, and IVF_PQ index creation.",
    )
    parser.add_argument(
        "--num-partitions",
        type=int,
        default=256,
        help="Number of IVF partitions for IVF_PQ index (default: 256).",
    )
    parser.add_argument(
        "--num-sub-vectors",
        type=int,
        default=96,
        help="Number of PQ sub-vectors for 1536-dim embeddings (default: 96).",
    )
    parser.add_argument(
        "--older-than-days",
        type=int,
        default=0,
        help="Remove versions older than N days during cleanup (default: 0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    apply_changes = bool(args.apply)
    db_dir = args.db_dir
    resolved_db_dir = db_dir.resolve()

    if not resolved_db_dir.exists():
        raise FileNotFoundError(f"LanceDB directory not found: {db_dir}")

    db = lancedb.connect(str(resolved_db_dir))
    tbl = db.open_table(args.table_name)

    before_bytes = get_dir_size_bytes(resolved_db_dir)
    before_rows = tbl.count_rows()
    before_indices = tbl.list_indices()

    print(f"Target DB:       {db_dir} (resolved: {resolved_db_dir})")
    print(f"Table:           {args.table_name}")
    print(f"Mode:            {'APPLY' if apply_changes else 'DRY-RUN (no changes will be written)'}")
    print(f"Before size:     {format_bytes(before_bytes)} ({before_bytes:,} bytes)")
    print(f"Before rows:     {before_rows:,}")
    print(f"Before indices:  {before_indices}")

    if not apply_changes:
        print("\nPlanned operations:")
        print("  1. tbl.compact_files()")
        print(
            f"  2. tbl.cleanup_old_versions(older_than=timedelta(days={args.older_than_days}))"
        )
        print(
            "  3. tbl.create_index("
            f'metric="cosine", index_type="IVF_PQ", '
            f"num_partitions={args.num_partitions}, "
            f"num_sub_vectors={args.num_sub_vectors}, "
            'vector_column_name="vector", replace=True)'
        )
        print("\nDry-run complete. Pass --apply to execute these operations.")
        return 0

    print("\n[1/3] Compacting LanceDB fragments...")
    compaction_stats = tbl.compact_files()
    print(f"  Compaction stats: {compaction_stats}")

    print(f"[2/3] Cleaning up old versions (older_than={args.older_than_days}d)...")
    cleanup_stats = tbl.cleanup_old_versions(
        older_than=timedelta(days=args.older_than_days)
    )
    print(f"  Cleanup stats: {cleanup_stats}")

    print("[3/3] Creating IVF_PQ cosine index on 'vector'...")
    tbl.create_index(
        metric="cosine",
        index_type="IVF_PQ",
        num_partitions=args.num_partitions,
        num_sub_vectors=args.num_sub_vectors,
        vector_column_name="vector",
        replace=True,
    )

    after_bytes = get_dir_size_bytes(resolved_db_dir)
    after_rows = tbl.count_rows()
    after_indices = tbl.list_indices()
    saved_bytes = before_bytes - after_bytes

    print("\nOptimization complete:")
    print(f"After size:      {format_bytes(after_bytes)} ({after_bytes:,} bytes)")
    print(f"Space saved:     {format_bytes(saved_bytes)}")
    print(f"After rows:      {after_rows:,}")
    print(f"After indices:   {after_indices}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
