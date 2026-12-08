#!/usr/bin/env python3
"""Fetch only the NIGHTS files the audit needs from the public 59 GB zip.

Uses HTTP range requests (the CSAIL server advertises Accept-Ranges) so we can
read the zip's central directory and extract `data.csv` plus the images of the
requested split without downloading the whole archive.

Usage:
  python3 -I fetch_nights_subset.py OUT_DIR [--split test_no_imagenet]
                                            [--train-triplets N]
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

URL = "https://data.csail.mit.edu/nights/nights.zip"


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        n = len(b)
        end = min(self.pos + n, self.size) - 1
        data = fetch_range(self.url, self.pos, end)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_range(url: str, start: int, end: int, retries: int = 5) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
            print(f"retry range {start}-{end}: {exc}", file=sys.stderr)
    raise RuntimeError("unreachable")


def extract_member(url: str, info: zipfile.ZipInfo, out_root: str) -> int:
    dest = os.path.join(out_root, info.filename)
    if os.path.exists(dest) and os.path.getsize(dest) == info.file_size:
        return 0
    # Local header is 30 bytes + name + extra; read header first to get lengths.
    hdr = fetch_range(url, info.header_offset, info.header_offset + 29)
    name_len = int.from_bytes(hdr[26:28], "little")
    extra_len = int.from_bytes(hdr[28:30], "little")
    data_start = info.header_offset + 30 + name_len + extra_len
    raw = fetch_range(url, data_start, data_start + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        import zlib

        data = zlib.decompress(raw, -15)
    else:
        raise ValueError(f"unsupported compression {info.compress_type}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)
    return len(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--split", default="test_no_imagenet")
    ap.add_argument("--train-triplets", type=int, default=0,
                    help="also fetch the first N train triplets (votes>=6)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    raw = HTTPRangeFile(URL)
    buf = io.BufferedReader(raw, buffer_size=8 * 1024 * 1024)
    zf = zipfile.ZipFile(buf)
    infos = {i.filename: i for i in zf.infolist()}
    print(f"zip entries: {len(infos)}")
    csv_name = [n for n in infos if n.endswith("data.csv")]
    print("csv candidates:", csv_name)
    csv_name = sorted(csv_name, key=len)[0]
    prefix = csv_name[: -len("data.csv")]  # e.g. 'nights/'
    extract_member(URL, infos[csv_name], args.out_dir)
    csv_path = os.path.join(args.out_dir, csv_name)

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if int(r["votes"]) >= 6]
    if args.split == "test_no_imagenet":
        sel = [r for r in rows if r["split"] == "test" and r["is_imagenet"].upper() == "FALSE"]
    elif args.split == "test_imagenet":
        sel = [r for r in rows if r["split"] == "test" and r["is_imagenet"].upper() == "TRUE"]
    else:
        sel = [r for r in rows if r["split"] == args.split]
    if args.train_triplets:
        sel += [r for r in rows if r["split"] == "train"][: args.train_triplets]
    names = []
    for r in sel:
        for k in ("ref_path", "left_path", "right_path"):
            names.append(prefix + r[k])
    names = sorted(set(names))
    missing = [n for n in names if n not in infos]
    if missing:
        raise SystemExit(f"{len(missing)} members missing, e.g. {missing[:3]}")
    print(f"{len(sel)} triplets -> {len(names)} files, "
          f"{sum(infos[n].compress_size for n in names) / 1e9:.2f} GB")
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for nbytes in ex.map(lambda n: extract_member(URL, infos[n], args.out_dir), names):
            done += 1
            if done % 500 == 0:
                print(f"{done}/{len(names)} files, {time.time() - t0:.0f}s", flush=True)
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
