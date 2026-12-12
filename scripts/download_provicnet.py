"""Download only the three pinned sequence-specific ProViCNet checkpoints."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/encoder_candidates.json"
DEFAULT_DIRECTORY = ROOT / "data/models/provicnet"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_one(item, registry, directory):
    path = directory / item["filename"]
    if path.exists():
        if path.stat().st_size != item["bytes"] or file_sha256(path) != item["sha256"]:
            raise RuntimeError(f"Existing checkpoint does not match pinned SHA256: {path}")
        return dict(
            **item,
            verified=True,
            path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        )
    partial = path.with_suffix(".pth.partial")
    url = f"https://huggingface.co/{registry['hf_repository']}/resolve/{registry['hf_revision']}/{item['filename']}"
    for attempt in range(6):
        start = partial.stat().st_size if partial.exists() else 0
        if start == item["bytes"]:
            break
        if start > item["bytes"]:
            raise RuntimeError("Oversized partial checkpoint; investigate before resuming")
        try:
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers["Range"] = f"bytes={start}-"
            # Avoid an expired cached CDN redirect without storing a second copy.
            with requests.get(
                url,
                params={"download": "true", "request": time.time_ns()},
                headers=headers,
                stream=True,
                timeout=(30, 120),
            ) as response:
                response.raise_for_status()
                if start:
                    expected = f"bytes {start}-{item['bytes'] - 1}/{item['bytes']}"
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range") != expected
                    ):
                        raise RuntimeError("Server did not honor checkpoint resume range")
                elif response.status_code != 200:
                    raise RuntimeError("Unexpected checkpoint response")
                with partial.open("ab" if start else "wb") as stream:
                    received = start
                    for block in response.iter_content(1024 * 1024):
                        received += len(block)
                        if received > item["bytes"]:
                            raise RuntimeError("Oversized checkpoint response")
                        stream.write(block)
                if received != item["bytes"]:
                    raise RuntimeError("Truncated checkpoint download")
            break
        except (requests.RequestException, RuntimeError):
            if attempt == 5:
                raise
            time.sleep(min(2**attempt, 20))
    if partial.stat().st_size != item["bytes"] or file_sha256(partial) != item["sha256"]:
        raise RuntimeError(f"Checkpoint SHA256 mismatch: {partial}")
    partial.replace(path)
    print(f"Verified {item['filename']} ({item['bytes']:,} bytes)", flush=True)
    return dict(
        **item,
        verified=True,
        path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY.read_text())
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(
            executor.map(
                lambda item: download_one(item, registry, args.directory), registry["checkpoints"]
            )
        )
    report = dict(
        repository=registry["hf_repository"],
        revision=registry["hf_revision"],
        files=results,
        total_bytes=sum(r["bytes"] for r in results),
        verified=True,
    )
    (args.directory / "download_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
