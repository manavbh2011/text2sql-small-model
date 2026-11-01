"""Download BIRD train/dev questions, schemas, and dev SQLite databases."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

BASE_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com"
DEV_ARCHIVE_SHA256 = "cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630"
TRAIN_FILES_SHA256 = {
    "train/train.json": "abf17d3def22f56f41b3e139b94bba3fa4a986280abcbf6df2d7f30150695520",
    "train/train_tables.json": "85300c745b263db88a5e0cdf083e8b2427d90272e954bc8c5f92aa1dc66c836b",
}
DEV_PREFIX = "dev_20240627"


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file using HTTP range requests."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = {0: offset, 1: self.position + offset, 2: self.size + offset}[whence]
        return self.position

    def read(self, size: int = -1) -> bytes:
        end = self.size if size < 0 else min(self.size, self.position + size)
        if self.position >= end:
            return b""
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.position}-{end - 1}"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        self.position += len(data)
        return data


def verified(data: bytes, expected: str, name: str) -> bytes:
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name} checksum mismatch: expected {expected}, got {actual}")
    return data


def download_train_files() -> dict[str, bytes]:
    """Read only the train JSON files from the 9 GB train archive."""
    with zipfile.ZipFile(RangeFile(f"{BASE_URL}/train.zip")) as archive:
        return {
            name: verified(archive.read(name), checksum, name)
            for name, checksum in TRAIN_FILES_SHA256.items()
        }


def download_dev_archive(path: Path) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(f"{BASE_URL}/dev.zip", timeout=60) as response, \
            path.open("wb") as target:
        while chunk := response.read(1024 * 1024):
            target.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != DEV_ARCHIVE_SHA256:
        raise ValueError(
            f"BIRD dev archive checksum mismatch: expected {DEV_ARCHIVE_SHA256}, "
            f"got {digest.hexdigest()}"
        )


def extract_sqlite_files(archive: zipfile.ZipFile, target: Path) -> int:
    """Install <db_id>/<db_id>.sqlite files, rejecting unsafe archive paths."""
    count = 0
    for info in archive.infolist():
        member = PurePosixPath(info.filename)
        if member.is_absolute() or ".." in member.parts:
            raise ValueError(f"Unsafe path in BIRD archive: {info.filename!r}")
        if member.suffix != ".sqlite" or "__MACOSX" in member.parts:
            continue
        db_id = member.stem
        output = target / db_id / f"{db_id}.sqlite"
        output.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as source, output.open("wb") as destination:
            while chunk := source.read(1024 * 1024):
                destination.write(chunk)
        count += 1
    if count == 0:
        raise ValueError("The BIRD dev archive did not contain any SQLite files")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/bird"))
    args = parser.parse_args()
    output_dir = args.output_dir
    database_dir = output_dir / "dev_databases"
    if database_dir.exists() and any(database_dir.iterdir()):
        parser.error(f"Database directory is not empty: {database_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        print("Reading train.json and train_tables.json from the BIRD train archive.", flush=True)
        train_files = download_train_files()
        with tempfile.TemporaryDirectory(dir=output_dir) as temporary_dir:
            dev_zip = Path(temporary_dir) / "dev.zip"
            print("Downloading the BIRD dev archive (about 346 MB).", flush=True)
            download_dev_archive(dev_zip)
            with zipfile.ZipFile(dev_zip) as archive:
                dev_json = archive.read(f"{DEV_PREFIX}/dev.json")
                dev_tables = archive.read(f"{DEV_PREFIX}/dev_tables.json")
                nested = Path(temporary_dir) / "dev_databases.zip"
                with archive.open(f"{DEV_PREFIX}/dev_databases.zip") as source, \
                        nested.open("wb") as destination:
                    shutil.copyfileobj(source, destination, 1024 * 1024)
            with zipfile.ZipFile(nested) as databases:
                count = extract_sqlite_files(databases, database_dir)
    except (OSError, urllib.error.URLError, zipfile.BadZipFile, ValueError) as exc:
        print(f"Could not install BIRD: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    (output_dir / "train.json").write_bytes(train_files["train/train.json"])
    (output_dir / "dev.json").write_bytes(dev_json)
    tables = json.loads(train_files["train/train_tables.json"]) + json.loads(dev_tables)
    (output_dir / "tables.json").write_text(json.dumps(tables), encoding="utf-8")
    print(f"Installed BIRD questions, {len(tables)} schemas, and {count} dev databases in {output_dir}")


if __name__ == "__main__":
    main()
