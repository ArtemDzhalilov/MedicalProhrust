"""Read selected members from pinned PI-CAI ZIPs without storing whole archives."""

import hashlib
import io
import struct
import threading
import time
import zipfile
import zlib

import requests

RECORD = "6624726"
FOLDS = {
    0: (5368893021, "b0cdd8f5fb7733ca585dca3541586a34"),
    1: (5164062415, "d7c8cd0efc0e7f264df8d5acf860662f"),
    2: (5270275720, "5ac0caf27cfe94dfc04bb408a971b351"),
    3: (5502916242, "6602bce3d0882d7b9c2153d880c97e96"),
    4: (5562839222, "8941720d8a8ee66571691cfb10dbee66"),
}
LOCAL = threading.local()


def fetch_range(url, size, start, stop):
    """Inclusive bounds; reject ignored ranges before receiving an entire ZIP."""
    if not 0 <= start <= stop < size:
        raise ValueError("Invalid byte range")
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    last = None
    for attempt in range(7):
        try:
            # Vary URL as well as Range to avoid stale intermediary range caches.
            target = f"{url}&part={start}-{stop}"
            with LOCAL.session.get(
                target,
                headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
                timeout=(30, 150),
                stream=True,
            ) as response:
                response.raise_for_status()
                expected = f"bytes {start}-{stop}/{size}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise RuntimeError("Server did not honor requested byte range")
                content = response.content
                if len(content) != stop - start + 1:
                    raise RuntimeError("Truncated byte range")
                return content
        except (requests.RequestException, RuntimeError) as error:
            last = error
            if attempt < 6:
                time.sleep(min(2**attempt, 30))
    raise RuntimeError(f"Range download failed ({start}:{stop}): {last}")


class RemoteDirectory(io.RawIOBase):
    """Seekable range source for zipfile's central-directory parser only."""

    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0
        self.cache_start, self.cache = 0, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        return self.position

    def read(self, length=-1):
        length = self.size - self.position if length < 0 else length
        stop = min(self.size, self.position + length)
        if stop <= self.position:
            return b""
        if not (self.cache_start <= self.position and stop <= self.cache_start + len(self.cache)):
            self.cache_start = self.position
            self.cache = fetch_range(
                self.url,
                self.size,
                self.position,
                min(self.size, max(stop, self.position + 65536)) - 1,
            )
        offset = self.position - self.cache_start
        result = self.cache[offset : offset + stop - self.position]
        self.position = stop
        return result


def archive_index(fold):
    size, md5 = FOLDS[fold]
    url = f"https://zenodo.org/records/{RECORD}/files/picai_public_images_fold{fold}.zip?download=1"
    source = RemoteDirectory(url, size)
    with zipfile.ZipFile(source) as archive:
        entries = [
            dict(
                name=i.filename,
                offset=i.header_offset,
                compressed_size=i.compress_size,
                size=i.file_size,
                crc32=i.CRC,
                method=i.compress_type,
            )
            for i in archive.infolist()
            if not i.is_dir()
        ]
    ordered = sorted(entries, key=lambda e: e["offset"])
    for index, entry in enumerate(ordered):
        entry["next_offset"] = ordered[index + 1]["offset"] if index + 1 < len(ordered) else size
    return dict(
        fold=fold,
        url=url,
        archive_size=size,
        published_md5=md5,
        integrity_scope="Selected member CRC32 and SHA256; whole ZIP MD5 not checked.",
        entries=ordered,
    )


def decode_member(block, entry):
    if block[:4] != b"PK\x03\x04":
        raise ValueError("Invalid local ZIP header")
    header = struct.unpack("<4s5H3I2H", block[:30])
    if header[2] & 1:
        raise ValueError("Encrypted ZIP member")
    start = 30 + header[-2] + header[-1]
    payload = block[start : start + entry["compressed_size"]]
    if len(payload) != entry["compressed_size"]:
        raise ValueError("Incomplete ZIP member")
    if entry["method"] == zipfile.ZIP_DEFLATED:
        content = zlib.decompress(payload, -15)
    elif entry["method"] == zipfile.ZIP_STORED:
        content = payload
    else:
        raise ValueError("Unsupported compression method")
    if len(content) != entry["size"] or zlib.crc32(content) != entry["crc32"]:
        raise ValueError("ZIP member CRC32/size mismatch")
    return content


def extract_member(index, entry, destination):
    stop = min(entry["next_offset"], entry["offset"] + entry["compressed_size"] + 65536) - 1
    block = fetch_range(index["url"], index["archive_size"], entry["offset"], stop)
    content = decode_member(block, entry)
    destination.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def extract_members(index, entries, directory):
    """Coalesce adjacent requested members (usually ADC/HBV) into one request."""
    groups = []
    for modality, entry in sorted(entries.items(), key=lambda pair: pair[1]["offset"]):
        stop = min(entry["next_offset"], entry["offset"] + entry["compressed_size"] + 65536)
        if groups and entry["offset"] - groups[-1]["stop"] <= 65536:
            groups[-1]["members"].append((modality, entry))
            groups[-1]["stop"] = stop
        else:
            groups.append(dict(start=entry["offset"], stop=stop, members=[(modality, entry)]))
    hashes = {}
    for group in groups:
        block = fetch_range(index["url"], index["archive_size"], group["start"], group["stop"] - 1)
        for modality, entry in group["members"]:
            content = decode_member(block[entry["offset"] - group["start"] :], entry)
            (directory / f"{modality}.mha").write_bytes(content)
            hashes[modality] = hashlib.sha256(content).hexdigest()
    return hashes
