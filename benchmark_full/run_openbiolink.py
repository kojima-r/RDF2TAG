#!/usr/bin/env python3
"""Full-scale grid runner for OpenBioLink (1-vs-all training path), dim=200
(matching common KGE-literature settings, e.g. the LibKGE OpenBioLink-HQ
table this benchmark's report_en.html cites), with periodic early-stopping
checks on a validation subsample (see train_eval.run's val_subsample_size)
since full-scale filtered-ranking evaluation is the dominant per-epoch cost
otherwise (measured: ~30s/20k triples). The final reported test metrics are
always computed on the FULL, unsampled test set.

Only appropriate for datasets whose entity count keeps a (batch, num_entities)
score matrix and a full 1-vs-all softmax tractable -- i.e. openbiolink (full:
180,992 entities) here. data03 at its full ~261M-edge scale has an entity
count far too large for this approach; see train_eval_ns.py / run_data03.py
for that dataset's (negative-sampling) path instead.

The MOS_BATCH_SIZE override and the empty_cache()/CPU-staged-checkpoint fixes
inside train_eval.py are carried over, already applied, from ../benchmark/'s
first full-scale run of this same grid, which hit two rounds of CUDA OOM
before landing on them (see that project's train_eval.py/run_production.py
history) -- they're baked in here as defaults from the start rather than
something this run needs to rediscover.

Results are appended to --results-path (default: results/results_openbiolink.jsonl),
one line per finished (dataset, split, model), safe to interrupt/resume.
"""
import argparse
import json
import os
import sys
import time

from models import MODEL_REGISTRY
import train_eval

DEFAULT_RESULTS_PATH = "results/results_openbiolink.jsonl"

SPLITS = ["random", "random_clean"]
MODELS = list(MODEL_REGISTRY.keys())

HPARAMS = dict(dim=200, epochs=300, batch_size=4096, lr=1e-2, weight_decay=1e-6,
               patience=10, eval_every=5, eval_batch_size=512, seed=42,
               val_subsample_size=15000)

# DistMult-MoS/RESCAL-MoS score every candidate K=4 times (one (batch, K,
# num_entities) tensor per direction instead of (batch, num_entities)) --
# roughly 4x the peak activation memory of every other model at the same
# batch size. Observed OOM at batch_size=4096/dim=200/180,992 entities
# (~11GB over budget); this trades some gradient-noise/throughput for
# headroom rather than the other models' batch size.
MOS_BATCH_SIZE = 1024


def load_done(results_path):
    done = set()
    if os.path.exists(results_path):
        with open(results_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done.add((rec['dataset'], rec['split'], rec['model']))
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['openbiolink'])
    parser.add_argument('--splits', nargs='+', default=SPLITS)
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--results-path', default=DEFAULT_RESULTS_PATH)
    for key, default in HPARAMS.items():
        parser.add_argument(f"--{key.replace('_', '-')}", type=type(default) if default is not None else str,
                             default=default)
    args = parser.parse_args()

    hparams = {k: getattr(args, k) for k in HPARAMS}

    os.makedirs(os.path.dirname(args.results_path), exist_ok=True)
    done = load_done(args.results_path)
    combos = [(d, s, m) for d in args.datasets for s in args.splits for m in args.models]
    todo = [c for c in combos if c not in done]
    print(f"[openbiolink] {len(done)}/{len(combos)} combos already done, {len(todo)} to run "
          f"(hparams={hparams})", file=sys.stderr)

    t_grid_start = time.time()
    for i, (dataset, split, model_name) in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {dataset} / {split} / {model_name} ===", file=sys.stderr)
        run_hparams = dict(hparams)
        if model_name.endswith('-MoS') and run_hparams['batch_size'] > MOS_BATCH_SIZE:
            run_hparams['batch_size'] = MOS_BATCH_SIZE
            print(f"    (using batch_size={MOS_BATCH_SIZE} for {model_name}, see MOS_BATCH_SIZE)",
                  file=sys.stderr)
        t0 = time.time()
        try:
            result = train_eval.run(dataset, split, model_name, **run_hparams, verbose=True)
        except Exception as e:
            print(f"FAILED {dataset}/{split}/{model_name}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            continue
        result['wall_seconds'] = time.time() - t0
        result['regime'] = '1vs-all-softmax'
        with open(args.results_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result) + "\n")
        print(f"--- done in {result['wall_seconds']:.1f}s ({result['wall_seconds']/3600:.2f}h) | "
              f"test tail MRR={result['test']['tail']['mrr']:.4f} "
              f"head MRR={result['test']['head']['mrr']:.4f}", file=sys.stderr)

    print(f"\n[openbiolink] grid finished: {len(todo)} runs in "
          f"{(time.time() - t_grid_start)/3600:.2f}h total", file=sys.stderr)


if __name__ == "__main__":
    main()
