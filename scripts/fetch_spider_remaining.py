#!/usr/bin/env python3
"""Ultra-reliable curl-based parallel HTTP Range extractor for Spider from ModelScope OmniSQL data.zip."""

from __future__ import annotations

import concurrent.futures
import struct
import subprocess
import threading
import zlib
from pathlib import Path
from typing import List, Tuple

ORIGIN_URL = "https://www.modelscope.cn/datasets/seeklhy/OmniSQL-datasets/resolve/master/data.zip"
OUT_ROOT = Path("data/raw/spider")


def get_signed_url_and_size() -> Tuple[str, int]:
    out = subprocess.check_output(
        ["curl", "-sIL", "--max-time", "20", "-w", "\nFINAL_URL:%{url_effective}\n", ORIGIN_URL],
        text=True,
    )
    final_url = ""
    size = 0
    for line in out.splitlines():
        if line.startswith("FINAL_URL:"):
            final_url = line[len("FINAL_URL:") :].strip()
        elif line.lower().startswith("content-length:"):
            try:
                size = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
    if not final_url or size <= 0:
        raise RuntimeError(f"Failed to resolve signed URL/size: url={final_url}, size={size}")
    return final_url, size


def curl_range(url: str, start: int, end: int, max_time: int = 90) -> bytes:
    cmd = [
        "curl",
        "-fsS",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "--connect-timeout",
        "15",
        "--max-time",
        str(max_time),
        "-r",
        f"{start}-{end}",
        url,
    ]
    return subprocess.check_output(cmd)


def parse_central_directory(cd: bytes) -> List[Tuple[str, int, int, int, int]]:
    """Return list of (filename, local_header_offset, compress_size, file_size, compress_type)."""
    entries = []
    pos = 0
    n = len(cd)
    while pos + 46 <= n:
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _ver_made,
            _ver_need,
            _flags,
            ctype,
            _mtime,
            _mdate,
            _crc,
            csize,
            usize,
            fn_len,
            ex_len,
            cm_len,
            _disk,
            _iattr,
            _eattr,
            offset,
        ) = struct.unpack("<HHHHHHIIIHHHHHII", cd[pos + 4 : pos + 46])
        fn_start = pos + 46
        fname = cd[fn_start : fn_start + fn_len].decode("utf-8", errors="replace")
        extra = cd[fn_start + fn_len : fn_start + fn_len + ex_len]
        # Parse ZIP64 extra field (header id 0x0001) if any field is 0xFFFFFFFF
        if usize == 0xFFFFFFFF or csize == 0xFFFFFFFF or offset == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                hid, hsz = struct.unpack("<HH", extra[ep : ep + 4])
                ep += 4
                if hid == 0x0001:
                    qpos = ep
                    if usize == 0xFFFFFFFF and qpos + 8 <= ep + hsz:
                        usize = struct.unpack("<Q", extra[qpos : qpos + 8])[0]
                        qpos += 8
                    if csize == 0xFFFFFFFF and qpos + 8 <= ep + hsz:
                        csize = struct.unpack("<Q", extra[qpos : qpos + 8])[0]
                        qpos += 8
                    if offset == 0xFFFFFFFF and qpos + 8 <= ep + hsz:
                        offset = struct.unpack("<Q", extra[qpos : qpos + 8])[0]
                        qpos += 8
                    break
                ep += hsz
        entries.append((fname, offset, csize, usize, ctype))
        pos = fn_start + fn_len + ex_len + cm_len
    return entries


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    url, total_size = get_signed_url_and_size()
    print(f"[1/3] Resolved CDN URL (size={total_size / 1e9:.2f} GB). Fetching EOCD...", flush=True)

    tail = curl_range(url, max(0, total_size - 65536), total_size - 1, max_time=30)
    # Find ZIP64 EOCD locator (PK\x06\x07) or standard EOCD (PK\x05\x06)
    z64_loc = tail.rfind(b"PK\x06\x07")
    if z64_loc != -1:
        z64_eocd_offset = struct.unpack("<Q", tail[z64_loc + 8 : z64_loc + 16])[0]
        z64_eocd = curl_range(url, z64_eocd_offset, z64_eocd_offset + 55, max_time=30)
        cd_size, cd_offset = struct.unpack("<QQ", z64_eocd[40:56])
    else:
        eocd_pos = tail.rfind(b"PK\x05\x06")
        if eocd_pos == -1:
            raise RuntimeError("Could not find ZIP EOCD record")
        cd_size, cd_offset = struct.unpack("<II", tail[eocd_pos + 12 : eocd_pos + 20])

    print(f"[2/3] Fetching Central Directory ({cd_size / 1e6:.2f} MB at offset {cd_offset})...", flush=True)
    cd_bytes = curl_range(url, cd_offset, cd_offset + cd_size - 1, max_time=180)
    entries = parse_central_directory(cd_bytes)
    print(f"      Parsed {len(entries)} total ZIP entries.", flush=True)

    todo = []
    for fname, offset, csize, usize, ctype in entries:
        if not (fname.startswith("data/spider/") or fname.startswith("data/Spider/")):
            continue
        if fname.endswith("/") or "test_database" in fname:
            continue
        if not (fname.endswith(".json") or fname.endswith(".sqlite")):
            continue
        rel = fname.split("/", 2)[2]
        dest = OUT_ROOT / rel
        if dest.exists() and dest.stat().st_size == usize:
            continue
        todo.append((fname, rel, offset, csize, usize, ctype))

    print(f"[3/3] Remaining Spider files: {len(todo)} ({sum(x[3] for x in todo)/1e6:.1f} MB compressed)", flush=True)
    if not todo:
        print("ALL Spider files already present!", flush=True)
        return

    lock = threading.Lock()
    state = {"url": url, "done": 0, "failed": 0}

    def fetch_one(item):
        fname, rel, offset, csize, usize, ctype = item
        dest = OUT_ROOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        start = offset
        end = offset + 30 + len(fname.encode("utf-8")) + 2048 + csize
        for attempt in range(3):
            try:
                buf = curl_range(state["url"], start, end, max_time=120)
                if buf[:4] != b"PK\x03\x04":
                    raise RuntimeError("Bad local header")
                fn_len, ex_len = struct.unpack("<HH", buf[26:30])
                dstart = 30 + fn_len + ex_len
                comp = buf[dstart : dstart + csize]
                if len(comp) < csize:
                    comp = curl_range(state["url"], offset + dstart, offset + dstart + csize - 1, max_time=120)
                raw = comp if ctype == 0 else zlib.decompress(comp, -zlib.MAX_WBITS)
                dest.write_bytes(raw)
                with lock:
                    state["done"] += 1
                    d = state["done"]
                if d % 15 == 0 or d == len(todo):
                    print(f"  [{d}/{len(todo)}] {rel} ({len(raw)/1e6:.2f} MB)", flush=True)
                return True
            except Exception as exc:
                if attempt == 2:
                    print(f"  [FAIL] {rel}: {exc}", flush=True)
                    with lock:
                        state["failed"] += 1
                    return False
                with lock:
                    state["url"], _ = get_signed_url_and_size()
        return False

    todo.sort(key=lambda x: x[3])
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(fetch_one, todo))

    print(
        f"[DONE] fetched={state['done']} failed={state['failed']} "
        f"total_sqlite={len(list(OUT_ROOT.rglob('*.sqlite')))} "
        f"total_json={len(list(OUT_ROOT.rglob('*.json')))}",
        flush=True,
    )


if __name__ == "__main__":
    main()
