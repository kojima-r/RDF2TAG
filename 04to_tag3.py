#!/usr/bin/env python3
"""Join data02/*.graph.tsv with data02/*.doc.tsv into data03/*.tag.tsv.

Output columns (8, tab-separated):
    1. node1 type
    2. relation type
    3. node2 type
    4. node1 text
    5. relation text
    6. node2 text
    7. node1's combined doc (data02/*.doc.tsv column 2, joined on node1 text)
    8. node2's combined doc (data02/*.doc.tsv column 2, joined on node2 text)

The doc table is built once from ALL data02/*.doc.tsv files combined (a node's
literal properties may have been written from a different source shard than
the edge that references it), grouped by key so any duplicate keys across
shards are merged into a single doc string. Each data02/*.graph.tsv is then
inner-joined against this doc table (on both node1 and node2) and written to
its own data03/*.tag.tsv -- an edge whose node1 or node2 has no entry in the
doc table (i.e. that node has no literal properties anywhere in the dataset,
so no text is available for it) is dropped rather than emitted with an empty
doc column.

Uses DuckDB so neither the graph edges nor the doc table need to fit in
memory -- DuckDB streams the CSV scan/join and spills to disk as needed.
"""
import argparse
import glob
import os
import sys

import duckdb

IN_DIR = "data02"
OUT_DIR = "data03"
DEFAULT_SEP2 = "###"

GRAPH_COLUMNS = "{'t1':'VARCHAR','t2':'VARCHAR','t3':'VARCHAR','v1':'VARCHAR','v2':'VARCHAR','v3':'VARCHAR'}"
DOC_COLUMNS = "{'key':'VARCHAR','doc':'VARCHAR'}"


def sql_quote_literal(path):
    return path.replace("'", "''")


def graph_out_name_for(in_name):
    base = in_name
    if base.endswith('.graph.tsv'):
        base = base[:-len('.graph.tsv')]
    return base + '.tag.tsv'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sep2', default=DEFAULT_SEP2,
                         help=f"separator used when merging doc strings from multiple shards "
                              f"for the same key (should match 03to_tag2.py's --sep2; "
                              f"default: {DEFAULT_SEP2!r})")
    parser.add_argument('--memory-limit', default=None,
                         help="DuckDB memory_limit (e.g. '8GB'); defaults to DuckDB's own auto-detection")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    tmp_dir = os.path.join(OUT_DIR, ".duckdb_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    doc_files = sorted(glob.glob(os.path.join(IN_DIR, "*.doc.tsv")))
    graph_files = sorted(glob.glob(os.path.join(IN_DIR, "*.graph.tsv")))
    if not doc_files:
        print(f"No .doc.tsv files found in {IN_DIR}/", file=sys.stderr)
        sys.exit(1)
    if not graph_files:
        print(f"No .graph.tsv files found in {IN_DIR}/", file=sys.stderr)
        sys.exit(1)

    con = duckdb.connect(database=':memory:')
    con.execute(f"PRAGMA temp_directory='{sql_quote_literal(tmp_dir)}'")
    if args.memory_limit:
        con.execute(f"PRAGMA memory_limit='{sql_quote_literal(args.memory_limit)}'")

    doc_glob = sql_quote_literal(os.path.join(IN_DIR, "*.doc.tsv"))
    print(f"Building combined doc table from {len(doc_files)} file(s)...", file=sys.stderr)
    con.execute(f"""
        CREATE TABLE doc AS
        SELECT key, string_agg(doc, ?) AS doc
        FROM read_csv('{doc_glob}', delim='\t', header=false, quote='', escape='',
                       columns={DOC_COLUMNS})
        GROUP BY key
    """, [args.sep2])

    for path in graph_files:
        name = os.path.basename(path)
        out_path = os.path.join(OUT_DIR, graph_out_name_for(name))
        q_path = sql_quote_literal(path)
        q_out_path = sql_quote_literal(out_path)
        print(f"Joining {path} -> {out_path} ...", file=sys.stderr)
        con.execute(f"""
            COPY (
                SELECT g.t1, g.t2, g.t3, g.v1, g.v2, g.v3,
                       d1.doc AS doc1, d2.doc AS doc2
                FROM read_csv('{q_path}', delim='\t', header=false, quote='', escape='',
                               columns={GRAPH_COLUMNS}) AS g
                JOIN doc AS d1 ON g.v1 = d1.key
                JOIN doc AS d2 ON g.v3 = d2.key
            ) TO '{q_out_path}' (DELIMITER '\t', HEADER false, QUOTE '', ESCAPE '')
        """)

    con.close()
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
