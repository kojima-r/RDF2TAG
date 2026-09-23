#!/usr/bin/env python3
"""Extract the FULL OpenBioLink "HQ" pool (180,992 entities / 28 relations /
~4.56M triples) via pykeen's dataset loader (used only as a downloader/parser
here -- no pykeen model or training code is used anywhere in this benchmark)
and write it to data/openbiolink/triples.tsv, un-subsampled.

Unlike benchmark/'s pilot data_prep.py, there is no hub-neighborhood
subsampling step here -- this project only ever runs at full dataset scale.
splits.py then builds the random/random_clean splits from this file the same
way it does for any other dataset.
"""
import os
import sys

OUT_DIR = "data"


def extract_openbiolink():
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


def write_triples(triples, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")


def main():
    pool = extract_openbiolink()
    out_path = os.path.join(OUT_DIR, "openbiolink", "triples.tsv")
    write_triples(pool, out_path)
    print(f"Wrote {out_path}: {len(pool)} triples", file=sys.stderr)
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
