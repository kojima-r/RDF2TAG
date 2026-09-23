#!/usr/bin/env python3
"""Turn benchmark/data/<dataset>/triples.tsv into two train/valid/test splits:

  random
      Plain random 80/10/10 split. After the initial random assignment, any
      valid/test triple that references an entity or relation absent from
      train is moved INTO train instead (repeated to a fixed point), since a
      KGE model has no embedding for an entity/relation it never saw in
      training -- this is the standard "inductive-safe" random split used by
      pykeen/OpenKE/etc., not a novel filtering step.

  random_clean
      Starts from the exact same random 80/10/10 assignment above, then
      removes from train every triple (h, r, t) whose *node pair* (h, t),
      in EITHER direction, also appears in valid or test -- i.e. it strips
      both same-direction relations between that pair and the reverse-
      direction relation. This targets the well-known trivial-leakage
      failure mode in KGE benchmarks (e.g. WN18/FB15k's near-duplicate and
      inverse-relation leakage documented by Toutanova & Chen 2015 and the
      RotatE paper): without it, a model can "solve" many test triples just
      by pattern-matching an (almost) identical or inverse edge it already
      saw in training, rather than by learning relational structure.
      After the removal, any valid/test triple whose h/r/t no longer appears
      anywhere in the shrunken train set is dropped (it could not be fairly
      evaluated by a model that never saw that entity/relation).

Output per (dataset, split): benchmark/data/<dataset>/<split>/{train,valid,test}.tsv
as integer-indexed triples ("h_id\\tr_id\\tt_id"), plus a shared
benchmark/data/<dataset>/{entity2id,relation2id}.tsv vocabulary and a
benchmark/data/<dataset>/<split>/stats.json summary.
"""
import argparse
import json
import os
import random
import sys

DATA_DIR = "data"
DEFAULT_RATIOS = (0.8, 0.1, 0.1)
DEFAULT_SEED = 42


def load_triples(path):
    triples = []
    with open(path, 'r', encoding='utf-8', newline='') as f:
        for line in f:
            h, r, t = line.rstrip('\n').split('\t')
            triples.append((h, r, t))
    return triples


def build_vocab(triples):
    entities = sorted({h for h, _, _ in triples} | {t for _, _, t in triples})
    relations = sorted({r for _, r, _ in triples})
    entity2id = {e: i for i, e in enumerate(entities)}
    relation2id = {r: i for i, r in enumerate(relations)}
    return entity2id, relation2id


def random_split(triples, ratios, seed):
    rng = random.Random(seed)
    shuffled = triples[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * ratios[0])
    n_valid = int(n * ratios[1])
    train = shuffled[:n_train]
    valid = shuffled[n_train:n_train + n_valid]
    test = shuffled[n_train + n_valid:]

    train_entities = {h for h, _, _ in train} | {t for _, _, t in train}
    train_relations = {r for _, r, _ in train}

    for _ in range(5):
        moved_any = False
        for bucket in (valid, test):
            keep = []
            for h, r, t in bucket:
                if h in train_entities and t in train_entities and r in train_relations:
                    keep.append((h, r, t))
                else:
                    train.append((h, r, t))
                    train_entities.add(h)
                    train_entities.add(t)
                    train_relations.add(r)
                    moved_any = True
            bucket[:] = keep
        if not moved_any:
            break

    return train, valid, test


def remove_node_pair_leakage(train, valid, test):
    blocked_pairs = set()
    for h, _r, t in valid + test:
        blocked_pairs.add((h, t))
        blocked_pairs.add((t, h))

    cleaned_train = [(h, r, t) for (h, r, t) in train if (h, t) not in blocked_pairs]

    train_entities = {h for h, _, _ in cleaned_train} | {t for _, _, t in cleaned_train}
    train_relations = {r for _, r, _ in cleaned_train}

    def filter_bucket(bucket):
        return [(h, r, t) for h, r, t in bucket
                if h in train_entities and t in train_entities and r in train_relations]

    cleaned_valid = filter_bucket(valid)
    cleaned_test = filter_bucket(test)
    return cleaned_train, cleaned_valid, cleaned_test, len(train) - len(cleaned_train)


def write_id_triples(triples, entity2id, relation2id, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for h, r, t in triples:
            f.write(f"{entity2id[h]}\t{relation2id[r]}\t{entity2id[t]}\n")


def write_vocab(mapping, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for label, idx in sorted(mapping.items(), key=lambda kv: kv[1]):
            f.write(f"{idx}\t{label}\n")


def process_dataset(dataset, ratios, seed):
    triples_path = os.path.join(DATA_DIR, dataset, "triples.tsv")
    triples = load_triples(triples_path)
    entity2id, relation2id = build_vocab(triples)
    write_vocab(entity2id, os.path.join(DATA_DIR, dataset, "entity2id.tsv"))
    write_vocab(relation2id, os.path.join(DATA_DIR, dataset, "relation2id.tsv"))

    print(f"[{dataset}] {len(triples)} triples, {len(entity2id)} entities, "
          f"{len(relation2id)} relations", file=sys.stderr)

    train, valid, test = random_split(triples, ratios, seed)
    write_id_triples(train, entity2id, relation2id, os.path.join(DATA_DIR, dataset, "random", "train.tsv"))
    write_id_triples(valid, entity2id, relation2id, os.path.join(DATA_DIR, dataset, "random", "valid.tsv"))
    write_id_triples(test, entity2id, relation2id, os.path.join(DATA_DIR, dataset, "random", "test.tsv"))
    stats_random = {
        'dataset': dataset, 'split': 'random',
        'num_entities': len(entity2id), 'num_relations': len(relation2id),
        'num_train': len(train), 'num_valid': len(valid), 'num_test': len(test),
        'ratios': list(ratios), 'seed': seed,
    }
    with open(os.path.join(DATA_DIR, dataset, "random", "stats.json"), 'w', encoding='utf-8') as f:
        json.dump(stats_random, f, indent=2)
    print(f"[{dataset}/random] train={len(train)} valid={len(valid)} test={len(test)}", file=sys.stderr)

    c_train, c_valid, c_test, n_removed = remove_node_pair_leakage(train, valid, test)
    write_id_triples(c_train, entity2id, relation2id, os.path.join(DATA_DIR, dataset, "random_clean", "train.tsv"))
    write_id_triples(c_valid, entity2id, relation2id, os.path.join(DATA_DIR, dataset, "random_clean", "valid.tsv"))
    write_id_triples(c_test, entity2id, relation2id, os.path.join(DATA_DIR, dataset, "random_clean", "test.tsv"))
    stats_clean = {
        'dataset': dataset, 'split': 'random_clean',
        'num_entities': len(entity2id), 'num_relations': len(relation2id),
        'num_train': len(c_train), 'num_valid': len(c_valid), 'num_test': len(c_test),
        'num_train_triples_removed_for_leakage': n_removed,
        'num_valid_dropped_after_cleanup': len(valid) - len(c_valid),
        'num_test_dropped_after_cleanup': len(test) - len(c_test),
        'ratios': list(ratios), 'seed': seed,
    }
    with open(os.path.join(DATA_DIR, dataset, "random_clean", "stats.json"), 'w', encoding='utf-8') as f:
        json.dump(stats_clean, f, indent=2)
    print(f"[{dataset}/random_clean] train={len(c_train)} (removed {n_removed}) "
          f"valid={len(c_valid)} test={len(c_test)}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['data03', 'openbiolink'])
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    for dataset in args.datasets:
        process_dataset(dataset, DEFAULT_RATIOS, args.seed)
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
