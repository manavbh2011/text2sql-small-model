"""Download and install the pinned Spider SQLite database archive."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

DATASET_REVISION = "4a01bbac6520cd35b216db9e1724e5e1ada60aa4"
ARCHIVE_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
ARCHIVE_URL = (
    "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/"
    f"{DATASET_REVISION}/spider_data.zip?download=true"
)


def download_archive(path: Path) -> None:
    request = urllib.request.Request(
        ARCHIVE_URL, headers={"User-Agent": "text2sql-small-model"}
    )
    digest = hashlib.sha256()
    last_reported_mb = -1
    with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as target:
        while chunk := response.read(1024 * 1024):
            target.write(chunk)
            digest.update(chunk)
            downloaded_mb = target.tell() // (10 * 1024 * 1024)
            if downloaded_mb > last_reported_mb:
                print(f"Downloaded {target.tell() / (1024 * 1024):.0f} MiB", flush=True)
                last_reported_mb = downloaded_mb
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError(
            f"Spider archive checksum mismatch: expected {ARCHIVE_SHA256}, "
            f"got {digest.hexdigest()}"
        )


def extract_databases(archive: Path, target: Path) -> int:
    prefix = PurePosixPath("spider_data/database")
    target_root = target.resolve()
    count = 0
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            member = PurePosixPath(info.filename)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Unsafe path in Spider archive: {info.filename!r}")
            if member.parts[:2] != prefix.parts or not member.name.endswith(".sqlite"):
                continue
            relative_path = Path(*member.parts[1:])
            output_path = target_root / relative_path
            if not output_path.resolve().is_relative_to(target_root):
                raise ValueError(f"Unsafe path in Spider archive: {info.filename!r}")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(info) as source, output_path.open("wb") as destination:
                while chunk := source.read(1024 * 1024):
                    destination.write(chunk)
            count += 1
    if count == 0:
        raise ValueError("The verified archive did not contain any Spider SQLite files")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/raw/spider")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    database_dir = output_dir / "database"
    if database_dir.exists() and (
        not database_dir.is_dir() or any(database_dir.iterdir())
    ):
        parser.error(f"Database directory is not empty: {database_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(dir=output_dir) as temporary_dir:
            archive = Path(temporary_dir) / "spider_data.zip"
            staged_root = Path(temporary_dir) / "installed"
            staged_root.mkdir()
            print(
                f"Downloading Spider database archive from dataset revision "
                f"{DATASET_REVISION} (about 206 MB).",
                flush=True,
            )
            download_archive(archive)
            count = extract_databases(archive, staged_root)
            staged_databases = list((staged_root / "database").iterdir())
            conflicts = [
                database_dir / database.name
                for database in staged_databases
                if (database_dir / database.name).exists()
            ]
            if conflicts:
                raise FileExistsError(
                    "Database directories already exist: "
                    + ", ".join(str(path) for path in conflicts)
                )
            database_dir.mkdir(parents=True, exist_ok=True)
            for database in staged_databases:
                destination = database_dir / database.name
                os.replace(database, destination)
    except (OSError, urllib.error.URLError, zipfile.BadZipFile, ValueError) as exc:
        print(f"Could not install Spider databases: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Installed {count} Spider databases in {database_dir}")


if __name__ == "__main__":
    main()
