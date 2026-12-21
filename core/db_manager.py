"""Thread-safe LanceDB initialization and table access for SEIA RAG V2."""

from __future__ import annotations

import logging
import shutil
import threading
import zipfile
from pathlib import Path
from typing import Callable, Optional, Union

import lancedb

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "barrerafdo/seia-lancedb-dataset"
DEFAULT_ZIP_FILENAME = "lancedb_data.zip"
DEFAULT_TABLE_NAME = "seia_chunks"

_DOWNLOAD_LOCK = threading.Lock()


def _notify(callback: Optional[Callable[[str], None]], message: str) -> None:
    """Log progress and forward status messages to an optional callback."""
    logger.info(message)
    if callback is not None:
        callback(message)


def _find_extracted_db_dir(extract_dir: Path, table_name: str) -> Optional[Path]:
    """Locate the extracted LanceDB directory containing ``<table_name>.lance``."""
    marker = f"{table_name}.lance"
    candidates = [
        extract_dir / "seia_rag_deploy" / "scraper" / "lancedb_data",
        extract_dir / "scraper" / "lancedb_data",
        extract_dir / "data" / "lancedb_data",
        extract_dir / "lancedb_data",
        extract_dir,
    ]
    return next((path for path in candidates if (path / marker).exists()), None)


def ensure_lancedb_ready(
    db_dir: Union[str, Path],
    table_name: str = DEFAULT_TABLE_NAME,
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_ZIP_FILENAME,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Path:
    """Ensure the LanceDB directory and target table exist locally.

    If ``<db_dir>/<table_name>.lance`` is missing, downloads ``lancedb_data.zip``
    from Hugging Face Hub onto the same disk as ``db_dir`` (never ``/tmp``),
    extracts it, deletes the zip archive immediately to reclaim disk space,
    moves the dataset into ``db_dir``, and cleans up the temporary directory.

    Thread-safe via a module-level lock with double-checked existence.
    """
    db_path = Path(db_dir)
    table_dir = db_path / f"{table_name}.lance"
    if table_dir.exists():
        return db_path

    with _DOWNLOAD_LOCK:
        # Re-check inside lock in case another thread completed the download.
        if table_dir.exists():
            return db_path

        db_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep temporary download/extract files on app disk rather than /tmp.
        tmp_dir = db_path.parent / f"_tmp_db_download_{table_name}"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        try:
            from huggingface_hub import hf_hub_download

            _notify(
                progress_callback,
                f"Downloading {filename} from Hugging Face ({repo_id})...",
            )
            downloaded_zip = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                    local_dir=str(tmp_dir),
                )
            )

            _notify(progress_callback, "Extracting LanceDB dataset...")
            extract_dir = tmp_dir / "extracted"
            with zipfile.ZipFile(downloaded_zip, "r") as zip_ref:
                zip_ref.extractall(extract_dir)

            # Delete zip immediately after extraction to free disk space.
            downloaded_zip.unlink(missing_ok=True)

            extracted_path = _find_extracted_db_dir(extract_dir, table_name)
            if extracted_path is None:
                raise FileNotFoundError(
                    f"Archive {filename} does not contain '{table_name}.lance'."
                )

            if db_path.exists():
                shutil.rmtree(db_path)

            if extracted_path == extract_dir:
                db_path.mkdir(parents=True, exist_ok=True)
                for item in extract_dir.iterdir():
                    shutil.move(str(item), str(db_path / item.name))
            else:
                shutil.move(str(extracted_path), str(db_path))

            _notify(progress_callback, f"LanceDB ready at {db_path}")
            return db_path
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def open_seia_table(
    db_dir: Union[str, Path],
    table_name: str = DEFAULT_TABLE_NAME,
    progress_callback: Optional[Callable[[str], None]] = None,
):
    """Ensure LanceDB is present locally and open the requested table."""
    ready_dir = ensure_lancedb_ready(
        db_dir=db_dir,
        table_name=table_name,
        progress_callback=progress_callback,
    )
    db = lancedb.connect(str(ready_dir))
    return db.open_table(table_name)
