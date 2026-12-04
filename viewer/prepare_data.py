#!/usr/bin/env python3
"""Sample data03/*.tag.tsv into a small graph JSON for viewer/index.html
(a cosmos.gl-based viewer).

data03 is huge (hundreds of millions of rows, hundreds of GB), far more than a
browser (or cosmos.gl, which targets "hundreds of thousands" of points) can
render interactively. This script instead draws a bounded random sample of
edges and exports just that sample as viewer/data/graph.json.

Sampling strategy (kept streaming / memory-bounded for large-scale input):
    - Each data03/*.tag.tsv file is scanned in a single pass, in parallel
      worker processes, using reservoir sampling (Algorithm R) to pick up to
      `--per-file` rows from that file without ever holding the full file in
      memory -- memory use is O(per-file), not O(file size).
    - Every file contributes up to the same `--per-file` count regardless of
      its size, so small shards aren't drowned out by huge ones (e.g.
      chembl_36.0_activity.*). This trades strict global-uniform sampling for
      broader coverage across the dataset, which suits an exploratory viewer.
    - The combined per-file reservoirs are then downsampled (uniform random,
      no replacement) to exactly `--max-edges` total.

Each sampled row has 8 tab-separated columns (node1 type, relation type,
node2 type, node1 text, relation text, node2 text, node1 doc, node2 doc) --
see 04to_tag3.py. node1/node2 are always URIs here, since data03 is built
only from *.graph.tsv (URI-URI rows).

Output: viewer/data/graph.json
    {
      "generated_at": "...", "source_dir": "data03",
      "total_rows_scanned": N, "sample_size": M,
      "nodes": [{"uri": "...", "doc": "..."(truncated), "degree": n}, ...],
      "links": [{"source": i, "target": j, "relation": "..."}, ...]
    }
"""
import argparse
import glob
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

STAGE_DIR = "data03"
DEFAULT_DATASET = "chembl"
OUT_JSON = "viewer/data/graph.json"
DEFAULT_MAX_EDGES = 15000
DEFAULT_DOC_PREVIEW_LEN = 240


def reservoir_sample_file(path, per_file_k, seed):
    rng = random.Random(seed)
    reservoir = []
    n_seen = 0
    with open(path, 'r', encoding='utf-8', newline='') as fin:
        for line in fin:
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 8:
                continue
            n_seen += 1
            if len(reservoir) < per_file_k:
                reservoir.append(fields)
            else:
                j = rng.randint(0, n_seen - 1)
                if j < per_file_k:
                    reservoir[j] = fields
    return path, reservoir, n_seen


def truncate(s, max_len):
    if len(s) <= max_len:
        return s
    return s[:max_len].rstrip() + '…'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default=DEFAULT_DATASET,
                         help=f"dataset name under data03/ (default: {DEFAULT_DATASET!r})")
    parser.add_argument('--max-edges', type=int, default=DEFAULT_MAX_EDGES,
                         help=f"total number of edges in the final sample (default: {DEFAULT_MAX_EDGES})")
    parser.add_argument('--per-file-slack', type=float, default=1.5,
                         help="each file's reservoir is sized max_edges/n_files * this factor, "
                              "before the final downsample to --max-edges (default: 1.5)")
    parser.add_argument('--doc-preview-len', type=int, default=DEFAULT_DOC_PREVIEW_LEN,
                         help=f"max characters kept per node doc in the exported JSON "
                              f"(default: {DEFAULT_DOC_PREVIEW_LEN})")
    parser.add_argument('--seed', type=int, default=42, help="random seed (default: 42)")
    parser.add_argument('--out', default=OUT_JSON, help=f"output JSON path (default: {OUT_JSON})")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_DIR, args.dataset)
    in_paths = sorted(glob.glob(os.path.join(in_dir, "*.tag.tsv")))
    if not in_paths:
        print(f"No .tag.tsv files found in {in_dir}/", file=sys.stderr)
        sys.exit(1)

    per_file_k = max(1, int(args.max_edges / len(in_paths) * args.per_file_slack) + 1)
    max_workers = min(len(in_paths), os.cpu_count() or 1)
    print(f"Sampling up to {per_file_k} rows/file from {len(in_paths)} files "
          f"({max_workers} workers) -> downsampling to {args.max_edges} edges...", file=sys.stderr)

    pool_rows = []
    total_rows_scanned = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(reservoir_sample_file, path, per_file_k, args.seed + i): path
            for i, path in enumerate(in_paths)
        }
        for fut in as_completed(futures):
            path = futures[fut]
            try:
                _, reservoir, n_seen = fut.result()
                pool_rows.extend(reservoir)
                total_rows_scanned += n_seen
                print(f"OK   {path}: sampled {len(reservoir)}/{n_seen} rows", file=sys.stderr)
            except Exception as e:
                print(f"FAIL {path}: {e}", file=sys.stderr)

    rng = random.Random(args.seed)
    if len(pool_rows) > args.max_edges:
        sample_rows = rng.sample(pool_rows, args.max_edges)
    else:
        sample_rows = pool_rows

    print(f"Building graph from {len(sample_rows)} sampled edges "
          f"(scanned {total_rows_scanned} rows total)...", file=sys.stderr)

    node_index = {}
    nodes = []
    links = []
    for fields in sample_rows:
        _t1, _t2, _t3, v1, v2, v3, doc1, doc2 = fields

        i1 = node_index.get(v1)
        if i1 is None:
            i1 = len(nodes)
            node_index[v1] = i1
            nodes.append({'uri': v1, 'doc': truncate(doc1, args.doc_preview_len), 'degree': 0})
        nodes[i1]['degree'] += 1

        i3 = node_index.get(v3)
        if i3 is None:
            i3 = len(nodes)
            node_index[v3] = i3
            nodes.append({'uri': v3, 'doc': truncate(doc2, args.doc_preview_len), 'degree': 0})
        nodes[i3]['degree'] += 1

        links.append({'source': i1, 'target': i3, 'relation': v2})

    out = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'source_dir': in_dir,
        'total_rows_scanned': total_rows_scanned,
        'sample_size': len(sample_rows),
        'nodes': nodes,
        'links': links,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))

    size_bytes = os.path.getsize(args.out)
    print(f"Wrote {args.out}: {len(nodes)} nodes, {len(links)} links ({size_bytes} bytes)", file=sys.stderr)
    print("Done. Serve viewer/ with a local HTTP server and open index.html, e.g.:", file=sys.stderr)
    print("  cd viewer && python3 -m http.server 8000", file=sys.stderr)
    print("  then open http://localhost:8000/ in a browser", file=sys.stderr)


if __name__ == "__main__":
    main()
