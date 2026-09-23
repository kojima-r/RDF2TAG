#!/usr/bin/env python3
"""Download all *.nt.gz files listed at the ChEMBL RDF Portal directory into data00/.

Streams each file directly to disk (no full-file buffering in memory) and skips
files that are already fully downloaded (same size as the remote Content-Length).
"""
import os
import re
import sys
import urllib.request
from urllib.parse import urljoin

BASE_URL = "https://rdfportal.org/pub/ntriples/chembl/latest/"
OUT_DIR = "data00"
CHUNK_SIZE = 1024 * 1024  # 1MB streaming chunks

HREF_RE = re.compile(r'href="([^"]+\.nt\.gz)"')


def list_remote_files(base_url):
    req = urllib.request.Request(base_url, headers={"User-Agent": "RDF2TAG/1.0"})
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    names = HREF_RE.findall(html)
    # de-duplicate while preserving order
    seen = set()
    result = []
    for name in names:
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "RDF2TAG/1.0"})
    with urllib.request.urlopen(req) as resp:
        length = resp.headers.get("Content-Length")
        return int(length) if length is not None else None


def download_file(url, dest_path):
    tmp_path = dest_path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "RDF2TAG/1.0"})
    with urllib.request.urlopen(req) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(CHUNK_SIZE)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp_path, dest_path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Listing files at {BASE_URL} ...", file=sys.stderr)
    filenames = list_remote_files(BASE_URL)
    if not filenames:
        print("No .nt.gz files found in listing.", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(filenames)} files.", file=sys.stderr)

    for i, name in enumerate(filenames, 1):
        url = urljoin(BASE_URL, name)
        dest_path = os.path.join(OUT_DIR, name)

        expected_size = None
        try:
            expected_size = remote_size(url)
        except Exception as e:
            print(f"[{i}/{len(filenames)}] WARN: could not HEAD {name}: {e}", file=sys.stderr)

        if os.path.exists(dest_path) and expected_size is not None:
            if os.path.getsize(dest_path) == expected_size:
                print(f"[{i}/{len(filenames)}] SKIP (already downloaded): {name}", file=sys.stderr)
                continue

        print(f"[{i}/{len(filenames)}] Downloading {name} ...", file=sys.stderr)
        try:
            download_file(url, dest_path)
        except Exception as e:
            print(f"[{i}/{len(filenames)}] ERROR downloading {name}: {e}", file=sys.stderr)
            continue

    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
