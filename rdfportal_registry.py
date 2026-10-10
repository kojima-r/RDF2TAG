#!/usr/bin/env python3
"""Discovers the dataset directories published at RDF Portal's N-Triples index
(https://rdfportal.org/pub/ntriples/) and caches the list to rdfportal_datasets.json so the rest
of the pipeline doesn't need a network round-trip on every invocation.

Not every listed directory actually has data: some 404 on <name>/latest/ (the dataset is listed
at the portal root but not currently published there), and some publish their *.nt.gz shards
several subdirectories deep instead of flat under latest/ (see 00download.py's recursive
crawler). This module only discovers the top-level NAMES; whether a given name actually yields
files is determined at download time, per dataset, so a portal-side change here never requires
code changes.
"""
import argparse
import json
import os
import re
import sys
import urllib.request

PORTAL_ROOT = "https://rdfportal.org/pub/ntriples/"
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rdfportal_datasets.json")

_DIR_RE = re.compile(r'href="([^"/?][^"]*)/"')


def fetch_datasets():
    req = urllib.request.Request(PORTAL_ROOT, headers={"User-Agent": "RDF2TAG/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    names = []
    seen = set()
    for name in _DIR_RE.findall(body):
        if name == '..' or name in seen:
            continue
        seen.add(name)
        names.append(name)
    return sorted(names)


def discover_datasets(refresh=False):
    """Return the cached dataset name list, fetching (and caching) it on first use or when
    refresh=True."""
    if not refresh and os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    names = fetch_datasets()
    with open(CACHE_PATH, 'w', encoding='utf-8') as f:
        json.dump(names, f, indent=2)
        f.write("\n")
    return names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh', action='store_true',
                         help="re-fetch the listing from the portal instead of using the cache")
    args = parser.parse_args()

    names = discover_datasets(refresh=args.refresh)
    print(f"{len(names)} datasets (cached at {CACHE_PATH}):", file=sys.stderr)
    for n in names:
        print(n)


if __name__ == "__main__":
    main()
