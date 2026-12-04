#!/usr/bin/env python3
"""Full-scale (every *.tag.tsv shard produced by ../04to_tag3.py for a given --dataset, no
subsampling) vocabulary/triple extraction and train/valid/test split, generalized to run for any
dataset that has been carried through the 00-04 RDF Portal pipeline (data03/<dataset>/*.tag.tsv --
see ../00download.py / ../rdfportal_registry.py). This project only ever runs at full dataset
scale (see ../benchmark/ for the earlier hub-sampled pilot pool and its exploratory production run
this one is cleanly redoing), so splits.py's plain in-memory random_split is not used here --
loading a dataset's full triple set as Python objects doesn't fit comfortably alongside everything
else running on this box once a dataset gets into the hundreds-of-millions-of-edges range (e.g.
chembl, this pipeline's first full run, at 261M edges).

Measured on this box (see ../benchmark/'s data_prep_full.py, this script's
direct predecessor) before committing to the full run: projecting one full
shard (chembl_36.0_activity.0.tag.tsv,
4GB / 2.94M lines) to its v1/v2/v3 columns + collecting its distinct
entities/relations took ~14s single-threaded (parallelizes across shards,
stage 1 below); converting projected (text) triples to int-id triples with a
full in-memory vocab dict, single-threaded, ran at ~600k lines/s -- so the
full 261M-row conversion (stage 3) is ~7 minutes single-threaded and does NOT
need parallelizing (also sidesteps CPython's copy-on-write blowup from
forking workers that each touch a many-million-entry dict).

Pipeline (each stage resumable/skippable if its output already exists), for a given --dataset:

  stage1  parallel, per shard: project *.tag.tsv columns 4-6 (v1=head text,
          v2=relation text, v3=tail text) to data/<dataset>/proj/<shard>.tsv,
          and write that shard's OWN distinct entities/relations (already
          deduped locally) to data/<dataset>/vocab_parts/<shard>.{ent,rel}.txt.
  stage2  single pass: external `sort -u` merges+dedupes all per-shard vocab
          parts into data/<dataset>/{entities,relations}_sorted.txt, then
          assigns ids by line order -> data/<dataset>/{entity,relation}2id.tsv
          (same "id\\tlabel" format as splits.py, 0-indexed by sorted order).
  stage3  single-threaded, sequential over shards in a fixed (sorted) order:
          loads the full entity2id/relation2id dicts once, streams every
          projected triple, assigns it to train/valid/test via ONE
          random.Random(seed) advanced once per triple (80/10/10) -- not
          content-hashed, so reproducible only for a fixed shard-processing
          order (fixed by sorted() below) -- and writes
          data/<dataset>/random/{train,valid,test}.tsv (int-id triples).
  stage4  "inductive-safe" cleanup: a single greedy streaming pass over
          valid.tsv+test.tsv that moves any triple referencing an
          entity/relation NOT seen in train into train instead (mirrors
          splits.py's random_split() fixup, but one pass, not iterated to a
          fixed point -- adequate here since these graphs are extremely
          sparse, so a moved (mostly degree-1) entity essentially never needs
          a second pass to fully resolve; see build_train_membership()).
  stage5  random_clean variant: node-pair-leakage removal (same definition
          as splits.py's remove_node_pair_leakage), applied to the stage3/4
          "random" split's materialized id-triples -> data/<dataset>/random_clean/.

Run `python3 data_prep_data03.py --dataset chembl --stage all` for the whole pipeline, or
`--stage N` to (re)run just one (e.g. after interrupting a long stage1 run,
`--stage 1` again skips shards whose output already exists).
"""
import argparse
import glob
import mmap
import os
import random
import subprocess
import sys
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed

RAW_DIR = None  # set from --dataset in main(): ../data03/<dataset>
OUT_DIR = None  # set from --dataset in main(): data/<dataset>
DATASET_DIR = None  # same as OUT_DIR; entity2id.tsv / relation2id.tsv / random/{train,valid,test}.tsv live here
DEFAULT_SEED = 42
DEFAULT_RATIOS = (0.8, 0.1, 0.1)


def shard_paths():
    paths = sorted(glob.glob(os.path.join(RAW_DIR, "*.tag.tsv")))
    if not paths:
        print(f"No .tag.tsv files found in {RAW_DIR}/", file=sys.stderr)
        sys.exit(1)
    return paths


def shard_name(path):
    return os.path.basename(path)[:-len(".tag.tsv")]


# ---------------------------------------------------------------------------
# stage 1: parallel per-shard projection + local vocab
# ---------------------------------------------------------------------------

def _project_one_shard(path, proj_dir, vocab_dir):
    name = shard_name(path)
    proj_path = os.path.join(proj_dir, f"{name}.tsv")
    ent_path = os.path.join(vocab_dir, f"{name}.ent.txt")
    rel_path = os.path.join(vocab_dir, f"{name}.rel.txt")
    done_marker = os.path.join(vocab_dir, f"{name}.done")
    if os.path.exists(done_marker):
        return name, 0, 0, 0.0  # already done, nothing to report

    t0 = time.time()
    entities = set()
    relations = set()
    n = 0
    proj_tmp = proj_path + ".tmp"
    with open(path, 'r', encoding='utf-8', newline='') as fin, \
         open(proj_tmp, 'w', encoding='utf-8', newline='') as fout:
        for line in fin:
            fields = line.rstrip('\n').split('\t', 6)
            if len(fields) < 6:
                continue
            v1, v2, v3 = fields[3], fields[4], fields[5]
            fout.write(f"{v1}\t{v2}\t{v3}\n")
            entities.add(v1)
            entities.add(v3)
            relations.add(v2)
            n += 1
    os.replace(proj_tmp, proj_path)

    ent_tmp = ent_path + ".tmp"
    with open(ent_tmp, 'w', encoding='utf-8') as f:
        f.write("\n".join(sorted(entities)) + ("\n" if entities else ""))
    os.replace(ent_tmp, ent_path)

    rel_tmp = rel_path + ".tmp"
    with open(rel_tmp, 'w', encoding='utf-8') as f:
        f.write("\n".join(sorted(relations)) + ("\n" if relations else ""))
    os.replace(rel_tmp, rel_path)

    with open(done_marker, 'w') as f:
        f.write("ok\n")

    return name, n, len(entities), time.time() - t0


def stage1_project(max_workers):
    proj_dir = os.path.join(OUT_DIR, "proj")
    vocab_dir = os.path.join(OUT_DIR, "vocab_parts")
    os.makedirs(proj_dir, exist_ok=True)
    os.makedirs(vocab_dir, exist_ok=True)

    paths = shard_paths()
    print(f"[stage1] {len(paths)} shards, {max_workers} workers", file=sys.stderr)
    t_start = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_project_one_shard, p, proj_dir, vocab_dir): p for p in paths}
        for fut in as_completed(futs):
            p = futs[fut]
            try:
                name, n, n_ent, secs = fut.result()
            except Exception as e:
                print(f"[stage1] FAILED {p}: {e}", file=sys.stderr)
                raise
            done += 1
            print(f"[stage1] ({done}/{len(paths)}) {name}: {n} lines, {n_ent} distinct entities, "
                  f"{secs:.1f}s", file=sys.stderr)
    print(f"[stage1] all shards projected in {(time.time()-t_start)/60:.1f} min", file=sys.stderr)


# ---------------------------------------------------------------------------
# stage 2: merge per-shard vocab -> global entity2id / relation2id
# ---------------------------------------------------------------------------

def _external_sort_unique(in_glob, out_path, parallel):
    tmp_path = out_path + ".tmp"
    cmd = (f"LC_ALL=C sort -u --parallel={parallel} -S 8G -T {OUT_DIR} "
           f"{in_glob} > {tmp_path}")
    print(f"[stage2] running: {cmd}", file=sys.stderr)
    subprocess.run(cmd, shell=True, check=True)
    os.replace(tmp_path, out_path)


def _assign_ids(sorted_path, out_path):
    tmp_path = out_path + ".tmp"
    n = 0
    with open(sorted_path, 'r', encoding='utf-8') as fin, \
         open(tmp_path, 'w', encoding='utf-8') as fout:
        for i, line in enumerate(fin):
            label = line.rstrip('\n')
            fout.write(f"{i}\t{label}\n")
            n = i + 1
    os.replace(tmp_path, out_path)
    return n


def stage2_merge_vocab(parallel):
    vocab_dir = os.path.join(OUT_DIR, "vocab_parts")
    entities_sorted = os.path.join(OUT_DIR, "entities_sorted.txt")
    relations_sorted = os.path.join(OUT_DIR, "relations_sorted.txt")
    entity2id_path = os.path.join(DATASET_DIR, "entity2id.tsv")
    relation2id_path = os.path.join(DATASET_DIR, "relation2id.tsv")

    if not os.path.exists(entities_sorted):
        _external_sort_unique(os.path.join(vocab_dir, "*.ent.txt"), entities_sorted, parallel)
    else:
        print(f"[stage2] {entities_sorted} already exists, skipping sort", file=sys.stderr)
    if not os.path.exists(relations_sorted):
        _external_sort_unique(os.path.join(vocab_dir, "*.rel.txt"), relations_sorted, parallel)
    else:
        print(f"[stage2] {relations_sorted} already exists, skipping sort", file=sys.stderr)

    os.makedirs(DATASET_DIR, exist_ok=True)
    n_ent = _assign_ids(entities_sorted, entity2id_path)
    n_rel = _assign_ids(relations_sorted, relation2id_path)
    print(f"[stage2] {n_ent} entities, {n_rel} relations -> {entity2id_path}, {relation2id_path}",
          file=sys.stderr)


# ---------------------------------------------------------------------------
# stage 3: single-threaded id-conversion + train/valid/test bucketing
# ---------------------------------------------------------------------------

def load_id_map(path):
    mapping = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            idx_str, label = line.rstrip('\n').split('\t', 1)
            mapping[label] = int(idx_str)
    return mapping


def _mmap_rfind_newline_before(mm, pos):
    """Return the index of the last b'\\n' in mm[0:pos), or -1 if none.

    mmap.rfind()'s `end` argument silently returns a wrong (wrapped) result
    once `end` exceeds 2**32-1 on this platform/Python build (verified
    directly against a 96GB file: mm.rfind(b'\\n', 0, 50409267227) returned a
    position ~47GB too early, matching `end % 2**32` landing near an
    unrelated newline). mm.find() with a large `start` is unaffected. Avoid
    mm.rfind() entirely by slicing bounded windows -- slicing produces a
    plain `bytes` object, immune to the bug -- and growing the window until
    a newline is found.
    """
    window = 1 << 16
    end = pos
    while True:
        start = end - window if end - window > 0 else 0
        idx = mm[start:end].rfind(b'\n')
        if idx != -1:
            return start + idx
        if start == 0:
            return -1
        end = start
        window *= 2


class DiskIdIndex:
    """Label -> id lookup backed by a sorted "id\\tlabel" file (entity2id.tsv /
    relation2id.tsv) via mmap + binary search, instead of loading the whole
    file into a Python dict. entity2id.tsv's lines are sorted BY LABEL
    (bytewise, matching stage2's `LC_ALL=C sort -u`) because its id is just
    that sorted file's line number -- so bisecting directly on the raw file
    is valid and needs no separate index structure.

    At uniprot's scale (4.3B entities, 330GB entity2id.tsv) the plain dict
    this replaced put the equivalent of the whole file's bytes into Python
    object/hash-table overhead, which is what drove this process's RSS up to
    ~90% of system RAM for a 20+ hour single-threaded stage. mmap'd pages are
    OS page cache (reclaimable without swapping), and the small LRU below
    bounds this process's own heap regardless of vocab size.
    """

    def __init__(self, path, cache_budget_bytes=2 * 1024 ** 3):
        self._f = open(path, 'rb')
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self._size = self._mm.size()
        self._cache = OrderedDict()
        self._cache_budget = cache_budget_bytes
        self._cache_bytes = 0

    def close(self):
        self._mm.close()
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _line_at(self, pos):
        mm = self._mm
        start = _mmap_rfind_newline_before(mm, pos) + 1
        end = mm.find(b'\n', pos)
        if end == -1:
            end = self._size
        idb, labelb = mm[start:end].split(b'\t', 1)
        return start, end, idb, labelb

    def _lookup_disk(self, label_bytes):
        lo, hi = 0, self._size
        while lo < hi:
            mid = (lo + hi) // 2
            start, end, idb, cur_label = self._line_at(mid)
            if cur_label == label_bytes:
                return int(idb)
            if cur_label < label_bytes:
                lo = end + 1
            else:
                hi = start
        raise KeyError(label_bytes)

    def lookup(self, label):
        label_bytes = label.encode('utf-8')
        cached = self._cache.get(label_bytes)
        if cached is not None:
            self._cache.move_to_end(label_bytes)
            return cached
        idx = self._lookup_disk(label_bytes)
        self._cache[label_bytes] = idx
        self._cache_bytes += len(label_bytes) + 56  # rough dict-entry overhead
        while self._cache_bytes > self._cache_budget and self._cache:
            old_label, _ = self._cache.popitem(last=False)
            self._cache_bytes -= len(old_label) + 56
        return idx

    def __getitem__(self, label):
        return self.lookup(label)


def stage3_convert_and_split(seed, ratios):
    entity2id_path = os.path.join(DATASET_DIR, "entity2id.tsv")
    relation2id_path = os.path.join(DATASET_DIR, "relation2id.tsv")
    split_dir = os.path.join(DATASET_DIR, "random")
    os.makedirs(split_dir, exist_ok=True)
    done_marker = os.path.join(split_dir, "stage3.done")
    if os.path.exists(done_marker):
        print(f"[stage3] {done_marker} exists, skipping", file=sys.stderr)
        return

    print("[stage3] opening entity2id (disk-backed, mmap+bisect) / loading relation2id...",
          file=sys.stderr)
    t0 = time.time()
    rel2id = load_id_map(relation2id_path)  # tiny (handful of relations): fine as a dict
    print(f"[stage3] {rel2id and len(rel2id)} relations loaded in {time.time()-t0:.1f}s",
          file=sys.stderr)

    proj_dir = os.path.join(OUT_DIR, "proj")
    proj_paths = sorted(glob.glob(os.path.join(proj_dir, "*.tsv")))
    print(f"[stage3] converting {len(proj_paths)} projected shard files...", file=sys.stderr)

    rng = random.Random(seed)
    train_path = os.path.join(split_dir, "train.tsv.tmp")
    valid_path = os.path.join(split_dir, "valid.tsv.tmp")
    test_path = os.path.join(split_dir, "test.tsv.tmp")
    n_train = n_valid = n_test = 0
    t0 = time.time()
    with DiskIdIndex(entity2id_path) as ent_index, \
         open(train_path, 'w', encoding='utf-8') as ftrain, \
         open(valid_path, 'w', encoding='utf-8') as fvalid, \
         open(test_path, 'w', encoding='utf-8') as ftest:
        for pi, pp in enumerate(proj_paths, 1):
            with open(pp, 'r', encoding='utf-8') as fin:
                for line in fin:
                    v1, v2, v3 = line.rstrip('\n').split('\t')
                    h, r, t = ent_index.lookup(v1), rel2id[v2], ent_index.lookup(v3)
                    x = rng.random()
                    if x < ratios[0]:
                        ftrain.write(f"{h}\t{r}\t{t}\n")
                        n_train += 1
                    elif x < ratios[0] + ratios[1]:
                        fvalid.write(f"{h}\t{r}\t{t}\n")
                        n_valid += 1
                    else:
                        ftest.write(f"{h}\t{r}\t{t}\n")
                        n_test += 1
            if pi % 10 == 0 or pi == len(proj_paths):
                print(f"[stage3] ({pi}/{len(proj_paths)}) shards converted, "
                      f"train={n_train} valid={n_valid} test={n_test}, "
                      f"{time.time()-t0:.1f}s elapsed", file=sys.stderr)

    os.replace(train_path, os.path.join(split_dir, "train.tsv"))
    os.replace(valid_path, os.path.join(split_dir, "valid.tsv"))
    os.replace(test_path, os.path.join(split_dir, "test.tsv"))
    with open(done_marker, 'w') as f:
        f.write("ok\n")
    print(f"[stage3] done: train={n_train} valid={n_valid} test={n_test} "
          f"in {(time.time()-t0)/60:.1f} min", file=sys.stderr)


# ---------------------------------------------------------------------------
# stage 4: inductive-safe cleanup (move valid/test triples referencing
# unseen-in-train entities/relations into train), single greedy pass
# ---------------------------------------------------------------------------

def _count_lines(path):
    n = 0
    with open(path, 'r', encoding='utf-8') as f:
        for _ in f:
            n += 1
    return n


def build_train_membership(train_path, num_entities, num_relations):
    in_train_ent = bytearray(num_entities)
    in_train_rel = bytearray(num_relations)
    with open(train_path, 'r', encoding='utf-8') as f:
        for line in f:
            h, r, t = line.rstrip('\n').split('\t')
            in_train_ent[int(h)] = 1
            in_train_ent[int(t)] = 1
            in_train_rel[int(r)] = 1
    return in_train_ent, in_train_rel


def _write_stats_json(split_dir, dataset_name, split_name, num_entities, num_relations,
                       num_train, num_valid, num_test, seed, extra=None):
    """Same schema as splits.py's per-split stats.json, so make_report.py's
    existing stats_table_html() renders data03's stats without any
    special-casing."""
    import json
    stats = {
        'dataset': dataset_name, 'split': split_name,
        'num_entities': num_entities, 'num_relations': num_relations,
        'num_train': num_train, 'num_valid': num_valid, 'num_test': num_test,
        'ratios': list(DEFAULT_RATIOS), 'seed': seed,
    }
    if extra:
        stats.update(extra)
    with open(os.path.join(split_dir, "stats.json"), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)


def stage4_cleanup(dataset_name, split_dir_name="random", seed=DEFAULT_SEED):
    entity2id_path = os.path.join(DATASET_DIR, "entity2id.tsv")
    relation2id_path = os.path.join(DATASET_DIR, "relation2id.tsv")
    num_entities = _count_lines(entity2id_path)
    num_relations = _count_lines(relation2id_path)

    split_dir = os.path.join(DATASET_DIR, split_dir_name)
    done_marker = os.path.join(split_dir, "stage4.done")
    if os.path.exists(done_marker):
        print(f"[stage4] {done_marker} exists, skipping", file=sys.stderr)
        return

    train_path = os.path.join(split_dir, "train.tsv")
    print("[stage4] building train membership bitsets...", file=sys.stderr)
    t0 = time.time()
    in_train_ent, in_train_rel = build_train_membership(train_path, num_entities, num_relations)
    print(f"[stage4] built in {time.time()-t0:.1f}s", file=sys.stderr)

    n_moved = 0
    n_kept = {}
    train_f = open(train_path, 'a', encoding='utf-8')
    for name in ("valid", "test"):
        in_path = os.path.join(split_dir, f"{name}.tsv")
        out_path = os.path.join(split_dir, f"{name}.tsv.cleaned")
        kept = 0
        with open(in_path, 'r', encoding='utf-8') as fin, \
             open(out_path, 'w', encoding='utf-8') as fout:
            for line in fin:
                h, r, t = line.rstrip('\n').split('\t')
                hi, ri, ti = int(h), int(r), int(t)
                if in_train_ent[hi] and in_train_ent[ti] and in_train_rel[ri]:
                    fout.write(line)
                    kept += 1
                else:
                    train_f.write(line)
                    in_train_ent[hi] = 1
                    in_train_ent[ti] = 1
                    in_train_rel[ri] = 1
                    n_moved += 1
        n_kept[name] = kept
        print(f"[stage4] {name}: kept {kept}, moved to train so far (cumulative) {n_moved}",
              file=sys.stderr)
    train_f.close()

    for name in ("valid", "test"):
        os.replace(os.path.join(split_dir, f"{name}.tsv.cleaned"), os.path.join(split_dir, f"{name}.tsv"))

    n_train_final = _count_lines(train_path)
    _write_stats_json(split_dir, dataset_name, split_dir_name, num_entities, num_relations,
                       n_train_final, n_kept['valid'], n_kept['test'], seed,
                       extra={'num_moved_to_train_for_inductive_safety': n_moved})

    with open(done_marker, 'w') as f:
        f.write("ok\n")
    print(f"[stage4] done: moved {n_moved} triples into train; final valid={n_kept['valid']} "
          f"test={n_kept['test']}", file=sys.stderr)


# ---------------------------------------------------------------------------
# stage 5: random_clean variant (node-pair leakage removal), derived from
# the (stage3+4-finalized) "random" split's materialized id-triples
# ---------------------------------------------------------------------------

class SortedKeySet:
    """Disk-backed membership test over a sorted, newline-delimited key file,
    via mmap + binary search -- same approach as DiskIdIndex, but for pure
    set membership (no payload) instead of label->id lookup.

    Replaces stage5's old `blocked = set()` of "(h,t) node pair" tuples: at
    uniprot's scale that plain Python set reached ~4.6 BILLION entries (an
    anonymous allocation whose size scales with valid+test triple counts, not
    bounded by anything), which is exactly the kind of unbounded,
    dataset-scale-dependent memory growth this pass is meant to avoid. A
    small bounded LRU absorbs repeat lookups of hot node pairs.
    """

    def __init__(self, path, cache_budget_bytes=512 * 1024 ** 2):
        self._f = open(path, 'rb')
        size = os.fstat(self._f.fileno()).st_size
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ) if size > 0 else None
        self._size = size
        self._cache = OrderedDict()
        self._cache_budget = cache_budget_bytes
        self._cache_bytes = 0

    def close(self):
        if self._mm is not None:
            self._mm.close()
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _line_at(self, pos):
        mm = self._mm
        start = _mmap_rfind_newline_before(mm, pos) + 1
        end = mm.find(b'\n', pos)
        if end == -1:
            end = self._size
        return start, end, mm[start:end]

    def _contains_disk(self, key_bytes):
        if self._mm is None:
            return False
        lo, hi = 0, self._size
        while lo < hi:
            mid = (lo + hi) // 2
            start, end, cur = self._line_at(mid)
            if cur == key_bytes:
                return True
            if cur < key_bytes:
                lo = end + 1
            else:
                hi = start
        return False

    def contains(self, key):
        key_bytes = key.encode('utf-8')
        cached = self._cache.get(key_bytes)
        if cached is not None:
            self._cache.move_to_end(key_bytes)
            return cached
        found = self._contains_disk(key_bytes)
        self._cache[key_bytes] = found
        self._cache_bytes += len(key_bytes) + 56  # rough dict-entry overhead
        while self._cache_bytes > self._cache_budget and self._cache:
            old_key, _ = self._cache.popitem(last=False)
            self._cache_bytes -= len(old_key) + 56
        return found


def stage5_random_clean(dataset_name, seed=DEFAULT_SEED, parallel=1):
    src_dir = os.path.join(DATASET_DIR, "random")
    dst_dir = os.path.join(DATASET_DIR, "random_clean")
    os.makedirs(dst_dir, exist_ok=True)
    done_marker = os.path.join(dst_dir, "stage5.done")
    if os.path.exists(done_marker):
        print(f"[stage5] {done_marker} exists, skipping", file=sys.stderr)
        return

    entity2id_path = os.path.join(DATASET_DIR, "entity2id.tsv")
    relation2id_path = os.path.join(DATASET_DIR, "relation2id.tsv")
    num_entities = _count_lines(entity2id_path)
    num_relations = _count_lines(relation2id_path)

    print("[stage5] collecting blocked (h,t) node pairs from valid+test "
          "(disk-backed, sorted file instead of an in-memory set -- that set hit ~4.6B "
          "entries on uniprot)...", file=sys.stderr)
    t0 = time.time()
    blocked_raw_path = os.path.join(dst_dir, "blocked_pairs.tmp")
    n_pairs_written = 0
    with open(blocked_raw_path, 'w', encoding='utf-8') as fout:
        for name in ("valid", "test"):
            with open(os.path.join(src_dir, f"{name}.tsv"), 'r', encoding='utf-8') as f:
                for line in f:
                    h, r, t = line.rstrip('\n').split('\t')
                    fout.write(f"{h},{t}\n{t},{h}\n")
                    n_pairs_written += 2
    blocked_sorted_path = os.path.join(dst_dir, "blocked_pairs_sorted.txt")
    _external_sort_unique(blocked_raw_path, blocked_sorted_path, parallel)
    os.remove(blocked_raw_path)
    print(f"[stage5] {n_pairs_written} raw pair entries written, deduped+sorted on disk, "
          f"{time.time()-t0:.1f}s", file=sys.stderr)

    print("[stage5] filtering train...", file=sys.stderr)
    t0 = time.time()
    n_removed = 0
    n_kept_train = 0
    train_out = os.path.join(dst_dir, "train.tsv.tmp")
    with SortedKeySet(blocked_sorted_path) as blocked, \
         open(os.path.join(src_dir, "train.tsv"), 'r', encoding='utf-8') as fin, \
         open(train_out, 'w', encoding='utf-8') as fout:
        for line in fin:
            h, r, t = line.rstrip('\n').split('\t')
            if blocked.contains(f"{h},{t}"):
                n_removed += 1
            else:
                fout.write(line)
                n_kept_train += 1
    os.replace(train_out, os.path.join(dst_dir, "train.tsv"))
    os.remove(blocked_sorted_path)
    print(f"[stage5] train: kept {n_kept_train}, removed {n_removed} for node-pair leakage, "
          f"{time.time()-t0:.1f}s", file=sys.stderr)

    print("[stage5] building cleaned-train membership and re-filtering valid/test...", file=sys.stderr)
    in_train_ent, in_train_rel = build_train_membership(os.path.join(dst_dir, "train.tsv"),
                                                          num_entities, num_relations)
    n_dropped = {}
    for name in ("valid", "test"):
        in_path = os.path.join(src_dir, f"{name}.tsv")
        out_path = os.path.join(dst_dir, f"{name}.tsv")
        kept = 0
        dropped = 0
        with open(in_path, 'r', encoding='utf-8') as fin, \
             open(out_path, 'w', encoding='utf-8') as fout:
            for line in fin:
                h, r, t = line.rstrip('\n').split('\t')
                hi, ri, ti = int(h), int(r), int(t)
                if in_train_ent[hi] and in_train_ent[ti] and in_train_rel[ri]:
                    fout.write(line)
                    kept += 1
                else:
                    dropped += 1
        n_dropped[name] = dropped
        print(f"[stage5] {name}: kept {kept}, dropped {dropped} (entity/relation absent from "
              f"cleaned train)", file=sys.stderr)

    n_train_final = _count_lines(os.path.join(dst_dir, "train.tsv"))
    n_valid_final = _count_lines(os.path.join(dst_dir, "valid.tsv"))
    n_test_final = _count_lines(os.path.join(dst_dir, "test.tsv"))
    _write_stats_json(dst_dir, dataset_name, "random_clean", num_entities, num_relations,
                       n_train_final, n_valid_final, n_test_final, seed,
                       extra={
                           'num_train_triples_removed_for_leakage': n_removed,
                           'num_valid_dropped_after_cleanup': n_dropped['valid'],
                           'num_test_dropped_after_cleanup': n_dropped['test'],
                       })

    with open(done_marker, 'w') as f:
        f.write("ok\n")
    print(f"[stage5] done: removed_from_train={n_removed} dropped_valid={n_dropped['valid']} "
          f"dropped_test={n_dropped['test']}", file=sys.stderr)


def main():
    global RAW_DIR, OUT_DIR, DATASET_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True,
                         help="dataset name, e.g. 'chembl' -- reads ../data03/<dataset>/*.tag.tsv, "
                              "writes data/<dataset>/")
    parser.add_argument('--stage', default='all',
                         choices=['all', '1', '2', '3', '4', '5'])
    parser.add_argument('--workers', type=int, default=max(1, min(24, (os.cpu_count() or 4) - 4)))
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    RAW_DIR = os.path.join("..", "data03", args.dataset)
    OUT_DIR = os.path.join("data", args.dataset)
    DATASET_DIR = OUT_DIR

    stages = ['1', '2', '3', '4', '5'] if args.stage == 'all' else [args.stage]
    for s in stages:
        if s == '1':
            stage1_project(args.workers)
        elif s == '2':
            stage2_merge_vocab(args.workers)
        elif s == '3':
            stage3_convert_and_split(args.seed, DEFAULT_RATIOS)
        elif s == '4':
            stage4_cleanup(args.dataset, "random", args.seed)
        elif s == '5':
            stage5_random_clean(args.dataset, args.seed, args.workers)
    print(f"[data_prep_data03] Done ({args.dataset}).", file=sys.stderr)


if __name__ == "__main__":
    main()
