#!/usr/bin/env python3
"""Build the two triple pools used by the KGE benchmark:

  - data03  : head/relation/tail text (columns 4-6 of data03/*.tag.tsv, i.e.
              v1/v2/v3 -- node1 text, relation text, node2 text) sampled the
              same streaming/reservoir way as viewer/prepare_data.py, since
              data03 is far too large (261M rows, ~400GB) to load in full.
  - openbiolink : the OpenBioLink "HQ" biomedical link-prediction benchmark
              (180,992 entities / 28 relations / ~4.56M triples), fetched via
              pykeen's dataset loader (pykeen is used ONLY as a downloader/
              parser here -- no pykeen model or training code is used
              anywhere in this benchmark).

Both pools are then reduced to a common, tractable scale with the same
snowball/BFS subgraph sampler (`subgraph_sample`), so the two datasets are
comparable in size for this benchmark. This keeps the 8-model x 2-dataset x
2-split (32-run) grid trainable in a reasonable time; see report.html for the
exact resulting sizes.

Output: benchmark/data/<dataset>/triples.tsv, one "head\\trelation\\ttail"
row per line (plain text labels, not yet integer-indexed -- see splits.py).
"""
import argparse
import collections
import heapq
import itertools
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

DATA03_DIR = "../data03"
OUT_DIR = "data"

DEFAULT_TARGET_ENTITIES = 12_000  # snowball-sampled subgraph size (both datasets)
DEFAULT_TARGET_TRIPLES = 60_000
DEFAULT_SEED = 42

# data03-specific: a plain uniform reservoir sample over 261M edges dilutes
# hub degree proportionally to the sampling rate (a hub with degree 10,000 in
# the full graph keeps only ~10,000 * (pool_size/261M) edges, i.e. often <1),
# so the induced subgraph of a uniform sample ends up almost entirely
# degree-1 entities -- unusable for link prediction (no structure to hold
# out into valid/test while a degree-1 entity's single triple must, by
# definition, stay in train). Instead we do two full streaming passes:
#   1) count each entity's LOCAL degree per shard file (in parallel) and keep
#      every entity whose GLOBAL degree falls in [MIN_HUB_DEGREE,
#      MAX_HUB_DEGREE] -- deliberately mid-degree, not the very top (the top
#      entities are mega-hubs like a single ontology class or a handful of
#      giant documents/assays with degree in the millions; a leaf entity
#      such as one activity record shares only a handful of THOSE with any
#      other leaf, so sampling around them stays star-shaped/sparse -- see
#      the first attempt at this in the commit history of this file. Entities
#      with a few hundred to a few thousand edges -- individual assays,
#      documents, targets, molecules -- are where multiple leaf records
#      (e.g. one "activity" resource with hasAssay/hasDocument/hasMolecule/
#      hasTarget edges to several such mid-degree hubs at once) actually
#      overlap, which is what creates a non-trivial induced subgraph);
#   2) re-scan every file and keep, for each selected hub, up to
#      MAX_HUB_DEGREE of its incident triples (i.e. effectively ALL of them,
#      since MAX_HUB_DEGREE upper-bounds the degree of anything selected) --
#      a full, not sampled, 1-hop neighborhood around every selected hub, so
#      an overlap between two hubs (a shared leaf entity) is never lost to
#      independent random sampling on each side.
# The (still large, but now genuinely dense) resulting pool is then reduced
# to the final target size by the same hub-first subgraph_sample() used for
# OpenBioLink.
DEFAULT_MIN_HUB_DEGREE = 100
DEFAULT_MAX_HUB_DEGREE = 3_000
DEFAULT_NUM_HUBS = 8_000
DEFAULT_LOCAL_DEGREE_THRESHOLD = 3


def count_local_degree_file(path, local_threshold):
    counts = collections.Counter()
    with open(path, 'r', encoding='utf-8', newline='') as fin:
        for line in fin:
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 8:
                continue
            counts[fields[3]] += 1
            counts[fields[5]] += 1
    return {e: n for e, n in counts.items() if n >= local_threshold}


def collect_hub_neighborhood_file(path, hub_set, per_hub_cap, seed):
    rng = random.Random(seed)
    reservoirs = collections.defaultdict(list)
    seen_counts = collections.defaultdict(int)
    with open(path, 'r', encoding='utf-8', newline='') as fin:
        for line in fin:
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 8:
                continue
            v1, v2, v3 = fields[3], fields[4], fields[5]
            hub = v1 if v1 in hub_set else (v3 if v3 in hub_set else None)
            if hub is None:
                continue
            seen_counts[hub] += 1
            n = seen_counts[hub]
            res = reservoirs[hub]
            if len(res) < per_hub_cap:
                res.append((v1, v2, v3))
            else:
                j = rng.randint(0, n - 1)
                if j < per_hub_cap:
                    res[j] = (v1, v2, v3)
    out = []
    for res in reservoirs.values():
        out.extend(res)
    return out


def extract_data03(num_hubs, min_hub_degree, max_hub_degree, local_degree_threshold, seed):
    import glob
    in_paths = sorted(glob.glob(os.path.join(DATA03_DIR, "*.tag.tsv")))
    if not in_paths:
        print(f"No .tag.tsv files found in {DATA03_DIR}/", file=sys.stderr)
        sys.exit(1)
    max_workers = min(len(in_paths), os.cpu_count() or 1)

    print(f"[data03] pass 1/2: counting entity degree across {len(in_paths)} files "
          f"({max_workers} workers)...", file=sys.stderr)
    global_degree = collections.Counter()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(count_local_degree_file, p, local_degree_threshold) for p in in_paths]
        for fut in as_completed(futs):
            global_degree.update(fut.result())

    rng = random.Random(seed)
    candidates = [e for e, d in global_degree.items() if min_hub_degree <= d <= max_hub_degree]
    rng.shuffle(candidates)
    hubs = candidates[:num_hubs]
    hub_set = set(hubs)
    print(f"[data03] {len(global_degree)} candidates above local-degree threshold; "
          f"{len(candidates)} fall in degree band [{min_hub_degree},{max_hub_degree}]; "
          f"using {len(hub_set)} of them as hubs", file=sys.stderr)

    print(f"[data03] pass 2/2: collecting up to {max_hub_degree} triples/hub (i.e. effectively "
          f"all of them) across {len(in_paths)} files ({max_workers} workers)...", file=sys.stderr)
    pool = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(collect_hub_neighborhood_file, p, hub_set, max_hub_degree, seed + i)
                for i, p in enumerate(in_paths)]
        for fut in as_completed(futs):
            pool.extend(fut.result())
    pool = list(set(pool))
    print(f"[data03] hub-neighborhood pool: {len(pool)} triples", file=sys.stderr)
    return pool


def extract_openbiolink(seed):
    from pykeen.datasets import get_dataset
    print("[openbiolink] loading via pykeen (downloads + caches on first use)...", file=sys.stderr)
    ds = get_dataset(dataset='openbiolink')
    id_to_entity = {v: k for k, v in ds.entity_to_id.items()}
    id_to_relation = {v: k for k, v in ds.relation_to_id.items()}
    pool = []
    for tf in (ds.training, ds.validation, ds.testing):
        for h, r, t in tf.mapped_triples.tolist():
            pool.append((id_to_entity[h], id_to_relation[r], id_to_entity[t]))
    print(f"[openbiolink] pool: {len(pool)} triples, {len(id_to_entity)} entities, "
          f"{len(id_to_relation)} relations", file=sys.stderr)
    return pool


def subgraph_sample(triples, target_entities, target_triples, seed, name=""):
    """Hub-first best-first search: grow a connected entity set by always
    expanding from the highest-(pool-)degree unvisited frontier node next
    (a max-heap on degree, reseeding from the next-highest-degree unvisited
    node whenever the frontier empties before reaching the target size),
    then keep all triples whose head AND tail both fall in that entity set.

    A plain (degree-blind) BFS/snowball walk was tried first, but data03's
    RDF graph is extremely sparse in the small-to-mid degree range (most
    nodes appear in only 1-2 triples -- see summary01.txt/summary04_hist.py),
    so a random or FIFO walk mostly wanders through low-degree singletons and
    the induced subgraph ends up far smaller than the triple budget. Biasing
    expansion toward high-degree ("hub") nodes -- e.g. shared assay/target/
    document resources -- pulls in a much denser, more usable induced
    subgraph for the same entity budget.
    """
    rng = random.Random(seed)
    adjacency = collections.defaultdict(list)
    for h, r, t in triples:
        adjacency[h].append(t)
        adjacency[t].append(h)

    degree = {e: len(nbrs) for e, nbrs in adjacency.items()}
    entities_by_degree = sorted(adjacency.keys(), key=lambda e: -degree[e])

    visited = set()
    heap = []
    counter = itertools.count()

    def push(e):
        heapq.heappush(heap, (-degree[e], next(counter), e))

    def seed_new_component():
        for e in entities_by_degree:
            if e not in visited:
                visited.add(e)
                push(e)
                return True
        return False

    seed_new_component()
    while len(visited) < target_entities:
        if not heap:
            if not seed_new_component():
                break
            continue
        _, _, node = heapq.heappop(heap)
        neighbors = adjacency[node][:]
        rng.shuffle(neighbors)
        for nb in neighbors:
            if nb not in visited:
                visited.add(nb)
                push(nb)
                if len(visited) >= target_entities:
                    break

    induced = [(h, r, t) for (h, r, t) in triples if h in visited and t in visited]
    if len(induced) > target_triples:
        induced = rng.sample(induced, target_triples)

    kept_entities = {h for h, _, _ in induced} | {t for _, _, t in induced}
    print(f"[{name}] subgraph sample: {len(induced)} triples, {len(kept_entities)} entities "
          f"(from pool of {len(triples)} triples / {len(adjacency)} entities)", file=sys.stderr)
    return induced


def write_triples(triples, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-hubs', type=int, default=DEFAULT_NUM_HUBS)
    parser.add_argument('--min-hub-degree', type=int, default=DEFAULT_MIN_HUB_DEGREE)
    parser.add_argument('--max-hub-degree', type=int, default=DEFAULT_MAX_HUB_DEGREE)
    parser.add_argument('--local-degree-threshold', type=int, default=DEFAULT_LOCAL_DEGREE_THRESHOLD)
    parser.add_argument('--target-entities', type=int, default=DEFAULT_TARGET_ENTITIES)
    parser.add_argument('--target-triples', type=int, default=DEFAULT_TARGET_TRIPLES)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--datasets', nargs='+', default=['data03', 'openbiolink'],
                         choices=['data03', 'openbiolink'])
    parser.add_argument('--full', action='store_true',
                         help="skip subgraph_sample entirely and write out the whole pool "
                              "(production-scale run; no entity/triple cap)")
    args = parser.parse_args()

    if 'data03' in args.datasets:
        pool = extract_data03(args.num_hubs, args.min_hub_degree, args.max_hub_degree,
                               args.local_degree_threshold, args.seed)
        if args.full:
            write_triples(pool, os.path.join(OUT_DIR, "data03", "triples.tsv"))
        else:
            sub = subgraph_sample(pool, args.target_entities, args.target_triples, args.seed, name="data03")
            write_triples(sub, os.path.join(OUT_DIR, "data03", "triples.tsv"))

    if 'openbiolink' in args.datasets:
        pool = extract_openbiolink(args.seed)
        if args.full:
            write_triples(pool, os.path.join(OUT_DIR, "openbiolink", "triples.tsv"))
        else:
            sub = subgraph_sample(pool, args.target_entities, args.target_triples, args.seed, name="openbiolink")
            write_triples(sub, os.path.join(OUT_DIR, "openbiolink", "triples.tsv"))

    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
