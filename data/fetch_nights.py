#!/usr/bin/env python3
"""Fetch the NIGHTS 2AFC dataset (public, https://data.csail.mit.edu/nights/).

Only the images of the requested splits are fetched, with HTTP range reads of
the public 59 GB zip (the CSAIL server supports byte ranges), so a full local
copy of the archive is never needed. If range reads fail, the whole zip is
downloaded to OUT_DIR/nights.zip once and read locally instead.

Layout written (relative to OUT_DIR):
  nights/data.csv      NIGHTS metadata WITHOUT the rows of the `test` split
  nights/ref/...       reference images of every fetched triplet
  nights/distort/...   candidate images of every fetched triplet

The `test` split is the gym's hidden test. Its images are fetched (the hidden
test reads them at test time) but its labels and votes are not written to the
agent-visible metadata; the hidden test keeps its own copy under eval/test/.

Usage:
  python3 data/fetch_nights.py data/downloads [--splits train,val,test]
                                              [--max-train N] [--workers 16]
Idempotent: files already present with the right size are skipped.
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
import zlib
from concurrent.futures import ThreadPoolExecutor

URL = "https://data.csail.mit.edu/nights/nights.zip"


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP byte ranges."""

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
        end = min(self.pos + len(b), self.size) - 1
        data = fetch_range(self.url, self.pos, end)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"server ignored range request (HTTP {r.status})")
                return r.read()
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
            print(f"retry range {start}-{end}: {exc}", file=sys.stderr)
    raise RuntimeError("unreachable")


def read_member_remote(info: zipfile.ZipInfo) -> bytes:
    hdr = fetch_range(URL, info.header_offset, info.header_offset + 29)
    name_len = int.from_bytes(hdr[26:28], "little")
    extra_len = int.from_bytes(hdr[28:30], "little")
    start = info.header_offset + 30 + name_len + extra_len
    raw = fetch_range(URL, start, start + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_STORED:
        return raw
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw, -15)
    raise ValueError(f"unsupported compression {info.compress_type}")


def write_atomic(dest: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--max-train", type=int, default=0,
                    help="fetch only the first N train triplets (0 = all)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    splits = {s.strip() for s in args.splits.split(",") if s.strip()}
    bad = splits - {"train", "val", "test"}
    if bad:
        raise SystemExit(f"unknown splits: {sorted(bad)}")

    local_zip = os.path.join(args.out_dir, "nights.zip")
    remote = True
    try:
        zf = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(URL), buffer_size=8 << 20))
    except Exception as exc:  # noqa: BLE001
        print(f"range reads unavailable ({exc}); downloading the full zip", file=sys.stderr)
        remote = False
        if not os.path.exists(local_zip):
            os.makedirs(args.out_dir, exist_ok=True)
            urllib.request.urlretrieve(URL, local_zip + ".part")
            os.replace(local_zip + ".part", local_zip)
        zf = zipfile.ZipFile(local_zip)

    infos = {i.filename: i for i in zf.infolist()}
    csv_name = sorted((n for n in infos if n.endswith("data.csv")), key=len)[0]
    prefix = csv_name[: -len("data.csv")]  # 'nights/'
    csv_bytes = read_member_remote(infos[csv_name]) if remote else zf.read(csv_name)
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8")))
    fieldnames = reader.fieldnames
    rows = list(reader)

    # Agent-visible metadata: every row except the hidden test split.
    visible = [r for r in rows if r["split"] != "test"]
    out_csv = os.path.join(args.out_dir, prefix, "data.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv + ".part", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(visible)
    os.replace(out_csv + ".part", out_csv)
    print(f"wrote {out_csv}: {len(visible)} rows (test split removed)")

    kept = [r for r in rows if int(r["votes"]) >= 6]
    sel = []
    for split in ("val", "test", "train"):
        if split not in splits:
            continue
        part = [r for r in kept if r["split"] == split]
        if split == "train" and args.max_train:
            part = part[: args.max_train]
        sel += part
    names = sorted({prefix + r[k] for r in sel for k in ("ref_path", "left_path", "right_path")})
    missing = [n for n in names if n not in infos]
    if missing:
        raise SystemExit(f"{len(missing)} members missing from the zip, e.g. {missing[:3]}")
    todo = [n for n in names
            if not (os.path.exists(os.path.join(args.out_dir, n))
                    and os.path.getsize(os.path.join(args.out_dir, n)) == infos[n].file_size)]
    print(f"{len(sel)} triplets -> {len(names)} files, {len(todo)} to fetch "
          f"({sum(infos[n].compress_size for n in todo) / 1e9:.2f} GB)", flush=True)

    def fetch(name: str) -> None:
        data = read_member_remote(infos[name]) if remote else zf.read(name)
        write_atomic(os.path.join(args.out_dir, name), data)

    t0 = time.time()
    if remote:
        with ThreadPoolExecutor(args.workers) as ex:
            for i, _ in enumerate(ex.map(fetch, todo), 1):
                if i % 500 == 0:
                    print(f"{i}/{len(todo)} files, {time.time() - t0:.0f}s", flush=True)
    else:
        for i, name in enumerate(todo, 1):
            fetch(name)
            if i % 500 == 0:
                print(f"{i}/{len(todo)} files, {time.time() - t0:.0f}s", flush=True)
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
