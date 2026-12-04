#!/usr/bin/env python3
"""Full-scale ("data03-style") grid runner for any RDF Portal dataset that has been carried
through data_prep_data03.py, using the negative-sampling trainer + sampled-ranking evaluator
(train_eval_ns.py) instead of run_openbiolink.py's 1-vs-all softmax path -- entity counts in the
tens of millions (e.g. chembl, this pipeline's first full run, at ~84M) make a
(batch, num_entities) score matrix intractable the way it is for openbiolink's 180,992 entities.
The script name is historical (chembl's original directory was data03/); it now runs for any
--dataset.

Prerequisite: data/<dataset>/{entity2id,relation2id}.tsv and
data/<dataset>/<split>/{train,valid,test}.tsv must already exist -- run
`python3 data_prep_data03.py --dataset <dataset> --stage all` first (safe to re-run; every stage
skips work it already finished). This script does NOT invoke data_prep_data03
itself, so a data-prep failure/interruption never silently corrupts an
in-progress training grid's results file.

Same resumable-append pattern as run_openbiolink.py: results are appended to
--results-path (default: results/results_<dataset>.jsonl), one line
per finished (dataset, split, model), safe to interrupt/resume -- a combo
already present there is skipped.

Regime caveat (also stamped into every result via train_eval_ns.run's
'regime' field): metrics here are NOT numerically comparable to
run_openbiolink.py's exhaustive filtered-ranking metrics -- see
train_eval_ns.py's module docstring. make_report.py renders these in a
clearly separate section for that reason.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

from models import MODEL_REGISTRY
import mem_guard
import train_eval_ns

SPLITS = ["random", "random_clean"]
MODELS = list(MODEL_REGISTRY.keys())

# dim=60 (not run_openbiolink.py's dim=200): data03 has ~84M entities
# (see data_prep_data03.py stage2 output, entity2id.tsv). Even with the
# sparse-gradient entity tables train_eval_ns.py sets up (see its module
# docstring), essentially every entity ends up touched within one epoch here
# (the graph is dense enough, and stage4's cleanup guarantees every
# valid/test entity has at least one train triple), so SparseAdam's state
# converges to covering close to the full table -- i.e. peak GPU memory is
# still ~ (param + 2 optimizer moments) * num_entities * dim, not shrunk by
# sparsity in the limit. Measured directly on this box (H100 NVL, 95.8GB) for
# all 8 models at num_entities=83,960,622, batch_size=8192, num_neg=50: peak
# usage was ~62GB at dim=60 (leaves headroom for activations/other GPU
# tenants) vs. an estimated ~270GB at dim=200 with a DENSE entity table and
# plain Adam (infeasible on one GPU) -- see the mem_pilot check run before
# committing to this grid's hparams.
#
# num_eval_candidates=200 and test_subsample_size=100_000 are the wall-time
# knobs that make evaluation tractable at this scale: test.tsv itself can be
# tens of millions of rows (see data_prep_data03.py stage3/4 stats), and even
# sampled-candidate scoring on all of them, per model, would dominate the
# grid's wall time otherwise. val_subsample_size=20_000 is the same idea for
# the periodic early-stopping check (see train_eval.py's precedent for this
# knob at the openbiolink scale).
HPARAMS = dict(dim=60, epochs=30, batch_size=8192, lr=1e-2, weight_decay=1e-6,
               patience=5, eval_every=2, num_neg=50, num_eval_candidates=200,
               eval_batch_size=2048, seed=42,
               val_subsample_size=20000, test_subsample_size=100000)

# Oversized-dataset guard: without this, a dataset whose entity table can
# never fit in GPU memory at this dim (e.g. wikidata's 1.44B entities) gets
# relaunched by run_all_benchmarks_loop.sh on every sweep forever, each time
# paying a multi-hour bundle-load just to OOM on every combo -- a permanent,
# unbounded waste of GPU time for a result that can never succeed. We check
# entity count up front (before the costly bundle load) and skip the whole
# dataset if the heaviest model's peak usage is estimated to exceed this
# GPU's capacity.
#
# The per-(entity,dim) byte cost below is calibrated from the real measurement
# documented above: chembl's 83,960,622 entities peaked at ~62GB across all 8
# models at dim=60 (param + 2 SparseAdam moments, converged to ~full-table
# coverage -- see the comment above HPARAMS). This is linear in
# num_entities * dim, so it scales to any dataset/dim combination.
_CALIBRATION_ENTITIES = 83_960_622
_CALIBRATION_DIM = 60
_CALIBRATION_PEAK_BYTES = 62e9
_BYTES_PER_ENTITY_DIM = _CALIBRATION_PEAK_BYTES / (_CALIBRATION_ENTITIES * _CALIBRATION_DIM)
_GPU_MEM_SAFETY_FRACTION = 0.8  # leave headroom for activations/fragmentation/other tenants
_FALLBACK_GPU_CAPACITY_BYTES = 93.10 * 1024 ** 3  # this box's H100 NVL, used if CUDA isn't visible


def count_lines(path):
    """Fast line count via `wc -l` (falls back to a plain Python loop); used to get
    a dataset's entity count without loading the full bundle, which for an
    oversized dataset would itself cost a multi-hour read for nothing."""
    try:
        out = subprocess.run(['wc', '-l', path], capture_output=True, text=True, check=True).stdout
        return int(out.split()[0])
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError, IndexError):
        with open(path, 'r', encoding='utf-8') as f:
            return sum(1 for _ in f)


def gpu_capacity_bytes():
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).total_memory
    return _FALLBACK_GPU_CAPACITY_BYTES


def estimate_peak_gpu_bytes(num_entities, dim):
    return num_entities * dim * _BYTES_PER_ENTITY_DIM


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
    parser.add_argument('--dataset', required=True,
                         help="dataset name, e.g. 'chembl' -- reads data/<dataset>/, see data_prep_data03.py")
    parser.add_argument('--splits', nargs='+', default=SPLITS)
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--results-path', default=None,
                         help="default: results/results_<dataset>.jsonl")
    parser.add_argument('--device', default=train_eval_ns.DEVICE)
    parser.add_argument('--mem-fraction', type=float, default=0.8,
                         help="hard-exit this process if its own RSS+swap usage exceeds this "
                              "fraction of total system RAM+swap (see mem_guard.py); set to a "
                              "value >=1 (e.g. 999) to disable")
    for key, default in HPARAMS.items():
        parser.add_argument(f"--{key.replace('_', '-')}", type=type(default) if default is not None else str,
                             default=default)
    args = parser.parse_args()

    if args.mem_fraction < 1:
        mem_guard.start(fraction=args.mem_fraction, label=args.dataset)

    if args.results_path is None:
        args.results_path = os.path.join("results", f"results_{args.dataset}.jsonl")

    hparams = {k: getattr(args, k) for k in HPARAMS}

    entity2id_path = os.path.join("data", args.dataset, "entity2id.tsv")
    if not os.path.exists(entity2id_path):
        print(f"[{args.dataset}] {entity2id_path} not found -- run "
              f"`python3 data_prep_data03.py --dataset {args.dataset} --stage all` first.", file=sys.stderr)
        sys.exit(1)

    num_entities = count_lines(entity2id_path)
    estimated_peak_bytes = estimate_peak_gpu_bytes(num_entities, args.dim)
    capacity_bytes = gpu_capacity_bytes()
    usable_bytes = capacity_bytes * _GPU_MEM_SAFETY_FRACTION
    if estimated_peak_bytes > usable_bytes:
        print(f"[{args.dataset}] skipping: {num_entities:,} entities at dim={args.dim} is "
              f"estimated to peak at {estimated_peak_bytes / 1e9:.0f} GB GPU memory (calibrated "
              f"from chembl's {_CALIBRATION_ENTITIES:,} entities / {_CALIBRATION_PEAK_BYTES / 1e9:.0f} GB "
              f"peak at dim={_CALIBRATION_DIM}), exceeding this GPU's usable capacity "
              f"({usable_bytes / 1e9:.0f} GB = {_GPU_MEM_SAFETY_FRACTION * 100:.0f}% of "
              f"{capacity_bytes / 1e9:.0f} GB total). Every combo would OOM regardless of model "
              f"choice, so there is no point running the grid at this dim -- skipping instead of "
              f"burning a multi-hour bundle-load + every combo on a guaranteed failure.",
              file=sys.stderr)
        sys.exit(0)

    os.makedirs(os.path.dirname(args.results_path), exist_ok=True)
    done = load_done(args.results_path)
    combos = [(args.dataset, s, m) for s in args.splits for m in args.models]
    todo = [c for c in combos if c not in done]
    print(f"[{args.dataset}] {len(done)}/{len(combos)} combos already done, {len(todo)} to run "
          f"(hparams={hparams}, device={args.device})", file=sys.stderr)

    # Bundle-loading knobs (val_subsample_size/test_subsample_size/filter_source)
    # only matter at load_dataset_bundle() time, not per-model -- pull them out
    # of hparams so they're passed once per split instead of once per model.
    bundle_keys = ('seed', 'val_subsample_size', 'test_subsample_size', 'filter_source')
    bundle_kwargs = {k: hparams[k] for k in bundle_keys if k in hparams}
    model_hparams = {k: v for k, v in hparams.items() if k not in ('filter_source',)}

    t_grid_start = time.time()
    todo_by_split = {}
    for dataset, split, model_name in todo:
        todo_by_split.setdefault((dataset, split), []).append(model_name)

    n_run = 0
    for (dataset, split), model_names in todo_by_split.items():
        split_dir = os.path.join("data", dataset, split)
        if not os.path.exists(os.path.join(split_dir, "train.tsv")):
            print(f"[{args.dataset}] skipping {dataset}/{split} ({len(model_names)} models): "
                  f"{split_dir}/train.tsv missing (data_prep_data03.py stage for this split not "
                  f"finished yet)", file=sys.stderr)
            continue

        print(f"\n=== loading {dataset}/{split} dataset bundle (train/valid/test + filters) "
              f"for {len(model_names)} models ===", file=sys.stderr)
        t_load = time.time()
        bundle = train_eval_ns.load_dataset_bundle(dataset, split, **bundle_kwargs)
        print(f"[{args.dataset}] bundle loaded in {(time.time()-t_load)/60:.1f} min "
              f"(num_entities={bundle['num_entities']:,}, num_train={bundle['train'].shape[0]:,})",
              file=sys.stderr)

        for model_name in model_names:
            n_run += 1
            print(f"\n=== [{n_run}/{len(todo)}] {dataset} / {split} / {model_name} ===", file=sys.stderr)
            t0 = time.time()
            try:
                result = train_eval_ns.run(dataset, split, model_name, device=args.device,
                                            verbose=True, bundle=bundle, **model_hparams)
            except Exception as e:
                print(f"FAILED {dataset}/{split}/{model_name}: {e}", file=sys.stderr)
                import traceback
                traceback.print_exc()
                continue
            result['wall_seconds'] = time.time() - t0
            with open(args.results_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(result) + "\n")
            print(f"--- done in {result['wall_seconds']:.1f}s ({result['wall_seconds']/3600:.2f}h) | "
                  f"test tail MRR(sampled)={result['test']['tail']['mrr']:.4f} "
                  f"head MRR(sampled)={result['test']['head']['mrr']:.4f}", file=sys.stderr)

        del bundle

    print(f"\n[{args.dataset}] grid finished: {n_run} runs in "
          f"{(time.time() - t_grid_start)/3600:.2f}h total", file=sys.stderr)


if __name__ == "__main__":
    main()
