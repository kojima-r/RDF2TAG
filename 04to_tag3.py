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

Uses DuckDB, connected to a disk-backed database file under a per-dataset temp directory (NOT
`:memory:`) so its buffer manager can page intermediate results to disk instead of requiring
everything to fit in RAM at once.

The doc table itself, however, is NOT built with a DuckDB `GROUP BY key` / `string_agg` query --
that was tried first and OOM'd repeatedly on high-cardinality datasets (ddbj: ~330GB+ RSS with an
in-memory connection; kero: still OOM'd on a disk-backed connection at memory_limit 150GB, then
400GB [failed at 372.5GB used], then 700GB [failed at 651.9GB used] -- each failure at ~93% of
whatever limit was given, never converging, because kero has on the order of 600+ million DISTINCT
KEYS (extrapolated from a file sample: 13M distinct keys / 14.7M rows in a 60-file sample, scaled
to 2920 files). The failure scales with the number of distinct groups in the hash aggregate's
working set, not with total data volume or memory_limit, so no amount of memory_limit escalation
was going to converge -- DuckDB's GROUP BY/string_agg does not spill a huge hash table to disk
gracefully for this shape of workload.

Instead, the doc table is built by merge_doc_files() below: a streaming k-way merge in Python that
exploits an invariant already guaranteed by 03to_tag2.py -- each data02/*.doc.tsv file is sorted by
key and has no duplicate keys within itself (03to_tag2.py's own flush-on-key-change streaming pass
guarantees this). Merging several sorted, internally-deduplicated files needs only one buffered
line per open file (a small `heapq` of file iterators), regardless of how many total rows or
distinct keys exist across the whole dataset -- so its memory use does not scale with cardinality
the way a hash aggregate's does. The result is loaded into DuckDB as a plain table (no aggregation)
for the join step below.
"""
import argparse
import glob
import heapq
import os
import resource
import shutil
import sys

import duckdb

STAGE_IN = "data02"
STAGE_OUT = "data03"
DEFAULT_SEP2 = "###"
DEFAULT_MEMORY_LIMIT = "429GB"  # ~80% of this box's 536GB total RAM -- raised from the original
                               # 64GB default after that conservative cap turned out to be the
                               # actual cause of per-batch join-step OOMs on large datasets (pdb
                               # batch 2/20, pubchem batch 37/44: '_duckdb.OutOfMemoryException...
                               # 59.6 GiB/59.6 GiB used', i.e. hitting the 64GB ceiling itself, not
                               # real memory exhaustion) despite ~430-480GB of RAM sitting unused at
                               # the time; override with --memory-limit if needed.

GRAPH_COLUMNS = "{'t1':'VARCHAR','t2':'VARCHAR','t3':'VARCHAR','v1':'VARCHAR','v2':'VARCHAR','v3':'VARCHAR'}"
DOC_COLUMNS = "{'key':'VARCHAR','doc':'VARCHAR'}"


def sql_quote_literal(path):
    return path.replace("'", "''")


def graph_out_name_for(in_name):
    base = in_name
    if base.endswith('.graph.tsv'):
        base = base[:-len('.graph.tsv')]
    return base + '.tag.tsv'


def iter_doc_rows(path):
    """Yield (key, doc) pairs from a doc.tsv file, verifying as it goes that the file is sorted by
    key -- merge_doc_files()'s k-way merge depends on that invariant (guaranteed by 03to_tag2.py)
    for correctness, so a violation raises loudly instead of silently mis-merging."""
    prev_key = None
    with open(path, 'r', encoding='utf-8', newline='') as f:
        for lineno, line in enumerate(f, 1):
            key, _, doc = line.rstrip('\n').partition('\t')
            if prev_key is not None and key < prev_key:
                raise RuntimeError(
                    f"{path}:{lineno}: doc.tsv is not sorted by key ({key!r} < {prev_key!r}) -- "
                    f"merge_doc_files() requires the per-shard sortedness guaranteed by "
                    f"03to_tag2.py; this file may be stale or from an incompatible version")
            prev_key = key
            yield key, doc


def _merge_pass(doc_files, sep2, out_path):
    """Single-pass streaming k-way merge of already-sorted, per-file doc files into one globally
    sorted doc file. A per-file doc value is itself a sep2-joined list of "relation|||value"
    segments (03to_tag2.py appends one segment per literal triple seen for that key within that
    file, WITHOUT deduplicating -- so a key whose literal is restated verbatim many times in the
    source data, or that is merely common across many shards, accumulates the identical segment
    once per occurrence). Blindly concatenating raw doc values across files compounds this: a
    segment duplicated 50 times within one file and present in 100 files would appear 5000 times
    in the merged output for no informational gain (observed on uniprot: a single key's merged doc
    line reached 454MB of the same "rdfs:comment|||<text>" segment repeated over and over, which
    exceeds even the already-generous max_line_size the join step passes to read_csv). So each doc
    value is re-split on sep2 here and only the first occurrence of each distinct segment is kept,
    in first-seen order -- this caps a key's doc size at its number of DISTINCT segments rather
    than its number of occurrences, with no change to the sep2-joined-segments output format. One
    open file handle + one buffered line per input, regardless of total row count."""
    iters = [iter_doc_rows(p) for p in doc_files]
    with open(out_path, 'w', encoding='utf-8', newline='') as fout:
        current_key = None
        seen = set()
        segments = []
        for key, doc in heapq.merge(*iters, key=lambda kv: kv[0]):
            if key != current_key:
                if current_key is not None:
                    fout.write(current_key)
                    fout.write('\t')
                    fout.write(sep2.join(segments))
                    fout.write('\n')
                current_key = key
                seen = set()
                segments = []
            for seg in doc.split(sep2):
                if seg not in seen:
                    seen.add(seg)
                    segments.append(seg)
        if current_key is not None:
            fout.write(current_key)
            fout.write('\t')
            fout.write(sep2.join(segments))
            fout.write('\n')


def merge_doc_files(doc_files, sep2, out_path, tmp_dir):
    """merge_doc_files() itself, falling back to a multi-pass merge (merge batches of at most
    max_open files into intermediates, then merge the intermediates) when the number of input
    files would exceed the process's open-file limit -- a single pass opens all of them at once."""
    soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    max_open = max(2, soft_limit - 64)  # headroom for stdio/stdout and other fds already in use
    if len(doc_files) <= max_open:
        _merge_pass(doc_files, sep2, out_path)
        return
    print(f"{len(doc_files)} doc files exceeds the open-file headroom ({max_open}); "
          f"merging in batches first...", file=sys.stderr)
    intermediates = []
    for bi in range(0, len(doc_files), max_open):
        batch = doc_files[bi:bi + max_open]
        inter_path = os.path.join(tmp_dir, f"merged_doc_pass1_{bi // max_open:05d}.tsv")
        _merge_pass(batch, sep2, inter_path)
        intermediates.append(inter_path)
    merge_doc_files(intermediates, sep2, out_path, tmp_dir)
    for p in intermediates:
        os.remove(p)


def chunk_by_size(files, target_bytes):
    """Group files into batches capped by cumulative file SIZE, not count. A batch of many small
    files (bmrb, biosampleplus: tens of thousands of tiny per-entry shards) can safely hold
    hundreds of files without threatening memory; a batch of few huge files (ddbj: some shards
    have millions of rows of substantial literal text, e.g. patent claims) needs far fewer -- even
    just one -- to keep a single batch's DuckDB aggregation working set bounded. A single file
    already at or over target_bytes still gets its own one-file batch (can't split within a file
    without much more complexity; this is an accepted edge case)."""
    batches = []
    current = []
    current_bytes = 0
    for p in files:
        size = os.path.getsize(p)
        if current and current_bytes + size > target_bytes:
            batches.append(current)
            current = []
            current_bytes = 0
        current.append(p)
        current_bytes += size
    if current:
        batches.append(current)
    return batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True,
                         help="dataset name, e.g. 'chembl' -- reads data02/<dataset>/, writes data03/<dataset>/")
    parser.add_argument('--sep2', default=DEFAULT_SEP2,
                         help=f"separator used when merging doc strings from multiple shards "
                              f"for the same key (should match 03to_tag2.py's --sep2; "
                              f"default: {DEFAULT_SEP2!r})")
    parser.add_argument('--memory-limit', default=DEFAULT_MEMORY_LIMIT,
                         help=f"DuckDB memory_limit (e.g. '8GB'); default: {DEFAULT_MEMORY_LIMIT!r} "
                              f"(conservative on purpose -- see the module docstring). Pass "
                              f"--memory-limit '' to fall back to DuckDB's own auto-detection.")
    parser.add_argument('--batch-bytes', type=int, default=64 * 1024 ** 3,
                         help="target cumulative *.graph.tsv bytes per DuckDB join query batch "
                              "(default: 64GiB) -- see chunk_by_size() and the comment above the "
                              "join loop for why this needs to be large: each batch query rebuilds "
                              "the join hash table over the WHOLE doc table from scratch (measured "
                              "at 8-13 minutes per batch on kero regardless of batch content size, "
                              "since kero's doc table has ~600M+ rows -- confirmed via output file "
                              "timestamps: even a 1-2-file batch took as long as a full 2GiB one), "
                              "so minimizing the NUMBER of batches matters far more than before")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_IN, args.dataset)
    out_dir = os.path.join(STAGE_OUT, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = os.path.join(out_dir, ".duckdb_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    all_doc_files = sorted(glob.glob(os.path.join(in_dir, "*.doc.tsv")))
    all_graph_files = sorted(glob.glob(os.path.join(in_dir, "*.graph.tsv")))
    # A dataset with mostly-literal-free or mostly-empty shards (seen on some smaller RDF Portal
    # datasets, e.g. a lone all-blank-node .doc.tsv, or a .graph.tsv shard with zero URI-URI rows)
    # can produce a genuinely empty (0-byte) intermediate file. DuckDB's CSV sniffer errors out on
    # those ("could not detect the CSV parsing dialect") even with explicit columns/delim given, so
    # they're filtered out here -- a 0-byte file contributes zero rows either way, so dropping it
    # from the glob loses nothing.
    doc_files = [p for p in all_doc_files if os.path.getsize(p) > 0]
    graph_files = [p for p in all_graph_files if os.path.getsize(p) > 0]
    if len(doc_files) < len(all_doc_files):
        print(f"Skipping {len(all_doc_files) - len(doc_files)} empty .doc.tsv file(s)", file=sys.stderr)
    if len(graph_files) < len(all_graph_files):
        print(f"Skipping {len(all_graph_files) - len(graph_files)} empty .graph.tsv file(s)", file=sys.stderr)
    if not doc_files:
        # A dataset can legitimately have URI-URI graph edges but zero LITERAL-typed values
        # anywhere (e.g. cellosaurus: a pure ontology/hierarchy graph, no textual properties on
        # any node -- confirmed by an all-empty *.literal.tsv here, not a parsing bug). Since this
        # script's whole job is attaching literal-derived "doc" text to edges, an inner join
        # against zero docs would correctly produce zero output rows either way -- exit 0 (success,
        # no output files) rather than treating "no literals in this dataset" as an error. See
        # run_pipeline.py, which marks a dataset EMPTY (skipping the summary stages, which would
        # have nothing to summarize) when this stage produces no *.tag.tsv output.
        print(f"No non-empty .doc.tsv files found in {in_dir}/ -- this dataset has no literal "
              f"properties anywhere, so no edge can get a doc; producing zero output files.",
              file=sys.stderr)
        return
    if not graph_files:
        # Symmetric case: literal properties exist but zero URI-URI graph edges -- equally
        # legitimate (e.g. a dataset that is pure metadata/literal annotations), zero output either way.
        print(f"No non-empty .graph.tsv files found in {in_dir}/ -- this dataset has no URI-URI "
              f"edges, so there is nothing to tag; producing zero output files.", file=sys.stderr)
        return

    def _connect():
        con = duckdb.connect(database=db_path)
        con.execute(f"PRAGMA temp_directory='{sql_quote_literal(tmp_dir)}'")
        if args.memory_limit:
            con.execute(f"PRAGMA memory_limit='{sql_quote_literal(args.memory_limit)}'")
        return con

    db_path = os.path.join(tmp_dir, "work.duckdb")
    if os.path.exists(db_path):
        os.remove(db_path)  # stale file from a previous crashed/killed run -- start clean
    con = _connect()

    # See the module docstring for why this is a Python-side streaming merge rather than a DuckDB
    # `GROUP BY key` / `string_agg` query: the latter OOM'd repeatedly on high-cardinality datasets
    # regardless of memory_limit, because it scales with the number of distinct keys, not data
    # volume. merge_doc_files() exploits the per-file sortedness/uniqueness guaranteed by
    # 03to_tag2.py instead, needing only O(number of files) memory.
    merged_doc_path = os.path.join(tmp_dir, "merged_doc.tsv")
    print(f"Merging {len(doc_files)} sorted doc file(s) by key...", file=sys.stderr)
    merge_doc_files(doc_files, args.sep2, merged_doc_path, tmp_dir)
    print("Loading merged doc table...", file=sys.stderr)
    # max_line_size overrides DuckDB's 2MB default -- a key that shows up as a subject in many
    # different source shards (e.g. a patent abstract literal duplicated across pubchem's shards)
    # can merge into a single doc value well past 2MB once concatenated with sep2 (observed: 4.2MB
    # on pubchem); 256MB gives generous headroom above that without meaningfully changing memory use
    # (it only raises the ceiling DuckDB's CSV reader will accept, not a preallocation).
    con.execute(f"""
        CREATE TABLE doc AS
        SELECT * FROM read_csv('{sql_quote_literal(merged_doc_path)}', delim='\t', header=false,
                                quote='', escape='', columns={DOC_COLUMNS},
                                max_line_size={256 * 1024 * 1024})
    """)
    os.remove(merged_doc_path)
    print("Doc table built.", file=sys.stderr)

    # Batching here serves two purposes now: (1) the original one -- one DuckDB query per graph
    # file has ~1-1.5s of fixed parse/plan/open/close overhead regardless of file size, negligible
    # for chembl's 95 shards but measured at 2.3h of pure overhead (8300s / 5331 files) for
    # biosampleplus -- and (2) a much bigger one discovered on kero/pubmed: each batch query joins
    # against the FULL doc table, and DuckDB rebuilds its join hash table from scratch every query,
    # which costs minutes on a high-cardinality doc table (~10-15 min/batch measured on kero and
    # pubmed, regardless of how few files were in that particular batch) -- so on a dataset with a
    # huge doc table, minimizing the NUMBER of batches (see --batch-bytes' much larger default)
    # matters far more than balancing batch content size. Downstream code only ever globs
    # *.tag.tsv (data_prep_data03.py, summary scripts, viewer/prepare_data.py), so it doesn't care
    # whether outputs are 1-per-source-shard or 1-per-batch. Each batch also skips cleanly if its
    # output already exists (non-empty), so an interrupted run resumes mid-dataset instead of
    # redoing every batch already written.
    batches = chunk_by_size(graph_files, args.batch_bytes)
    print(f"Joining {len(graph_files)} graph file(s) in {len(batches)} batch(es) targeting "
          f"{args.batch_bytes / 1024**3:.1f}GiB each...", file=sys.stderr)
    for bi, batch in enumerate(batches, 1):
        if len(batch) == 1:
            out_name = graph_out_name_for(os.path.basename(batch[0]))
        else:
            out_name = f"batch{bi:05d}.tag.tsv"
        out_path = os.path.join(out_dir, out_name)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"[{bi}/{len(batches)}] SKIP (already exists): {out_path}", file=sys.stderr)
            continue
        file_list = "[" + ", ".join(f"'{sql_quote_literal(p)}'" for p in batch) + "]"
        q_out_path = sql_quote_literal(out_path)
        print(f"[{bi}/{len(batches)}] joining {len(batch)} file(s) -> {out_path} ...", file=sys.stderr)
        con.execute(f"""
            COPY (
                SELECT g.t1, g.t2, g.t3, g.v1, g.v2, g.v3,
                       d1.doc AS doc1, d2.doc AS doc2
                FROM read_csv({file_list}, delim='\t', header=false, quote='', escape='',
                               columns={GRAPH_COLUMNS}) AS g
                JOIN doc AS d1 ON g.v1 = d1.key
                JOIN doc AS d2 ON g.v3 = d2.key
            ) TO '{q_out_path}' (DELIMITER '\t', HEADER false, QUOTE '', ESCAPE '')
        """)
        # Reopen the connection after every batch (cheap: work.duckdb's `doc` table is already
        # persisted on disk, so this just re-reads existing file structures, not rebuilding
        # anything). Observed on pdb: keeping one connection alive across the whole batch loop
        # OOM'd at the SAME batch (3/79, then 3/79 again, then 6/634 with --batch-bytes shrunk to
        # 2GiB) across 4 separate reruns at different --memory-limit values (119.2GB, 178.8GB,
        # 178.8GB) -- failing after a small, roughly-constant number of batches regardless of the
        # ceiling or how large each individual batch's input was, which points at DuckDB's buffer
        # manager not fully releasing a prior COPY query's working set before the next one starts
        # on the same connection, rather than any single query genuinely needing the whole
        # memory_limit. A fresh connection per batch gives each batch's join a clean buffer-manager
        # state instead of accumulating across the life of the whole loop.
        con.close()
        con = _connect()

    con.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)  # drop the (potentially huge) disk-backed DB + temp spill files
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
