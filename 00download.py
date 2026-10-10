#!/usr/bin/env python3
"""Download *.nt.gz files from RDF Portal (https://rdfportal.org/pub/ntriples/<dataset>/latest/)
into data00/<dataset>/, mirroring any subdirectory structure found under latest/ -- some datasets
(e.g. pubchem) nest their shards several directories deep instead of listing flat files, and this
crawls recursively to find them all.

Usage:
    python3 00download.py --dataset chembl
    python3 00download.py --dataset rhea --base-url https://rdfportal.org/pub/ntriples/rhea/latest/
    python3 00download.py --list                # print every dataset name discovered at the portal root
    python3 00download.py --all                 # download every discovered dataset in turn

Streams each file directly to disk (no full-file buffering in memory) and skips files that are
already fully downloaded (same size as the remote Content-Length) -- safe to re-run / interrupt.
A dataset whose latest/ 404s (listed at the portal root but not actually published there, which
does happen -- see rdfportal_registry.py's docstring) is skipped with a warning rather than
aborting the whole --all run.
"""
import argparse
import os
import re
import sys
import urllib.request
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin

from rdfportal_registry import PORTAL_ROOT, discover_datasets

OUT_ROOT = "data00"
CHUNK_SIZE = 1024 * 1024  # 1MB streaming chunks
REQUEST_TIMEOUT = 60

HREF_RE = re.compile(r'href="([^"?][^"]*)"')


def _list_dir(url):
    req = urllib.request.Request(url, headers={"User-Agent": "RDF2TAG/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    names = []
    seen = set()
    for href in HREF_RE.findall(body):
        if href in ("../", "/", "./") or href.startswith('?') or href.startswith('http'):
            continue
        if href not in seen:
            seen.add(href)
            names.append(href)
    return names


def list_remote_files(base_url):
    """Recursively crawl an autoindex-style directory listing under base_url (DFS), returning a
    list of (relative_path, absolute_url) for every *.nt.gz file found at any depth."""
    files = []
    stack = [(base_url, "")]
    first = True
    while stack:
        url, rel = stack.pop()
        try:
            names = _list_dir(url)
        except HTTPError:
            if first:
                raise  # top-level base_url 404ing means this dataset isn't published -- caller handles it
            print(f"  WARN: could not list {url}", file=sys.stderr)
            continue
        first = False
        for name in names:
            child_url = urljoin(url, name)
            child_rel = rel + name
            if name.endswith('/'):
                stack.append((child_url, child_rel))
            elif name.endswith('.nt.gz'):
                files.append((child_rel, child_url))
            # anything else (README, checksums, other RDF serializations) is silently skipped --
            # this pipeline only ever consumes N-Triples.
    return files


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "RDF2TAG/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        length = resp.headers.get("Content-Length")
        return int(length) if length is not None else None


def download_file(url, dest_path):
    tmp_path = dest_path + ".part"
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "RDF2TAG/1.0"})
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(CHUNK_SIZE)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp_path, dest_path)


def download_dataset(name, base_url=None):
    """Download every *.nt.gz under a dataset's latest/ directory into data00/<name>/, preserving
    any subdirectory structure. Returns (n_ok, n_fail); (0, 0) if the dataset has no data
    published (missing latest/, or an empty listing) -- not treated as an error since several
    portal-root-listed directories are like this."""
    base_url = base_url or f"{PORTAL_ROOT}{name}/latest/"
    out_dir = os.path.join(OUT_ROOT, name)

    print(f"[{name}] listing {base_url} ...", file=sys.stderr)
    try:
        files = list_remote_files(base_url)
    except (HTTPError, URLError) as e:
        print(f"[{name}] SKIP dataset: {base_url} -> {e}", file=sys.stderr)
        return 0, 0
    if not files:
        print(f"[{name}] no .nt.gz files found under {base_url}", file=sys.stderr)
        return 0, 0
    print(f"[{name}] found {len(files)} file(s).", file=sys.stderr)
    os.makedirs(out_dir, exist_ok=True)

    n_ok = 0
    n_fail = 0
    for i, (rel, url) in enumerate(sorted(files), 1):
        dest_path = os.path.join(out_dir, rel)
        expected_size = None
        try:
            expected_size = remote_size(url)
        except Exception as e:
            print(f"[{name}] [{i}/{len(files)}] WARN: could not HEAD {rel}: {e}", file=sys.stderr)

        if os.path.exists(dest_path) and expected_size is not None:
            if os.path.getsize(dest_path) == expected_size:
                n_ok += 1
                continue

        print(f"[{name}] [{i}/{len(files)}] downloading {rel} ...", file=sys.stderr)
        try:
            download_file(url, dest_path)
            n_ok += 1
        except Exception as e:
            print(f"[{name}] [{i}/{len(files)}] ERROR downloading {rel}: {e}", file=sys.stderr)
            n_fail += 1

    print(f"[{name}] done: {n_ok} ok, {n_fail} failed, {len(files)} total.", file=sys.stderr)
    return n_ok, n_fail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', help="RDF Portal dataset directory name, e.g. 'chembl'")
    parser.add_argument('--base-url', default=None,
                         help="override the auto-derived https://rdfportal.org/pub/ntriples/<dataset>/latest/ URL")
    parser.add_argument('--all', action='store_true',
                         help="download every dataset discovered at the portal root, in turn")
    parser.add_argument('--list', action='store_true', help="print discovered dataset names and exit")
    parser.add_argument('--refresh-list', action='store_true',
                         help="re-fetch the dataset name list from the portal instead of using the cache")
    args = parser.parse_args()

    if args.list:
        for name in discover_datasets(refresh=args.refresh_list):
            print(name)
        return

    if args.all:
        names = discover_datasets(refresh=args.refresh_list)
        print(f"Discovered {len(names)} datasets at {PORTAL_ROOT}", file=sys.stderr)
        total_ok = total_fail = 0
        for i, name in enumerate(names, 1):
            print(f"\n=== [{i}/{len(names)}] {name} ===", file=sys.stderr)
            n_ok, n_fail = download_dataset(name)
            total_ok += n_ok
            total_fail += n_fail
        print(f"\nAll datasets done: {total_ok} files ok, {total_fail} failed.", file=sys.stderr)
        return

    if not args.dataset:
        parser.error("--dataset NAME is required (or use --all / --list)")
    download_dataset(args.dataset, args.base_url)


if __name__ == "__main__":
    main()
