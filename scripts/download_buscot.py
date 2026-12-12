"""Download the pinned public release with resumable ranged requests and MD5 verification."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

API = "https://api.figshare.com/v2/articles/30838715/versions/1"
FILE_ID = 60240116
EXPECTED_SIZE = 6_942_371_401
EXPECTED_MD5 = "832db89dd4095f49a1a4182a72c75be8"


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data/downloads"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(API, timeout=40) as response:
        metadata = json.load(response)
    file = next(item for item in metadata["files"] if item["id"] == FILE_ID)
    assert file["size"] == EXPECTED_SIZE and file["computed_md5"] == EXPECTED_MD5
    atomic_json(args.directory / "figshare_release.json", metadata)
    final = args.directory / "BUSCoT.zip"
    if final.exists():
        if final.stat().st_size != EXPECTED_SIZE or digest(final) != EXPECTED_MD5:
            raise RuntimeError("Existing archive does not match the pinned release")
        print("Archive already verified", flush=True)
        return
    partial = args.directory / "BUSCoT.zip.partial"
    state_path = args.directory / "download_state.json"
    chunk_size = 64 * 1024 * 1024
    count = (EXPECTED_SIZE + chunk_size - 1) // chunk_size
    if state_path.exists():
        state = json.loads(state_path.read_text())
        assert state["md5"] == EXPECTED_MD5 and state["chunk_size"] == chunk_size
        if not partial.exists():
            raise RuntimeError("Download state exists but the partial archive is missing")
        complete = set(state["complete"])
    else:
        # A sequential curl download, when present, supplies a reusable contiguous prefix.
        prefix = partial.stat().st_size if partial.exists() else 0
        if prefix > EXPECTED_SIZE:
            raise RuntimeError("Unexpected partial-file length")
        complete = set(range(prefix // chunk_size))
    state = {"md5": EXPECTED_MD5, "chunk_size": chunk_size, "complete": sorted(complete)}
    atomic_json(state_path, state)
    descriptor = os.open(partial, os.O_RDWR | os.O_CREAT, 0o600)
    os.ftruncate(descriptor, EXPECTED_SIZE)

    def fetch(index):
        start = index * chunk_size
        stop = min(start + chunk_size, EXPECTED_SIZE) - 1
        for attempt in range(5):
            try:
                request = urllib.request.Request(
                    file["download_url"] + "?download=1",
                    headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
                )
                with urllib.request.urlopen(request, timeout=90) as response:
                    expected = f"bytes {start}-{stop}/{EXPECTED_SIZE}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise RuntimeError("Server did not honor the requested byte range")
                    position = start
                    while block := response.read(1024 * 1024):
                        if position + len(block) > stop + 1:
                            raise RuntimeError("Oversized range response")
                        written = 0
                        while written < len(block):
                            written += os.pwrite(descriptor, block[written:], position + written)
                        position += len(block)
                    if position != stop + 1:
                        raise RuntimeError("Truncated range response")
                return index
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(fetch, i) for i in range(count) if i not in complete]
            for future in concurrent.futures.as_completed(futures):
                complete.add(future.result())
                os.fsync(descriptor)
                state["complete"] = sorted(complete)
                atomic_json(state_path, state)
                print(f"Downloaded {len(complete)}/{count} chunks", flush=True)
    finally:
        os.close(descriptor)
    actual = digest(partial)
    if actual != EXPECTED_MD5:
        raise RuntimeError(f"Archive checksum mismatch: {actual}")
    partial.replace(final)
    atomic_json(
        args.directory / "verified.json",
        {
            "file": final.name,
            "size": EXPECTED_SIZE,
            "md5": actual,
            "doi": "10.6084/m9.figshare.30838715.v1",
            "verified": True,
        },
    )
    print(f"Verified {EXPECTED_SIZE:,} bytes; MD5 {actual}", flush=True)


if __name__ == "__main__":
    main()
