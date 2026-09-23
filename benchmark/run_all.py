#!/usr/bin/env python3
"""Run the full benchmark grid: 8 models x 2 datasets x 2 split strategies
(32 runs), each producing filtered head/tail MRR + Hits@1/5/10 on the test
set. Results are appended to benchmark/results/results.jsonl one line per
finished run (flushed immediately), so the script is safe to interrupt and
resume -- already-finished (dataset, split, model) combos are skipped.
"""
import json
import os
import sys
import time

from models import MODEL_REGISTRY
import train_eval

RESULTS_PATH = "results/results.jsonl"

DATASETS = ["data03", "openbiolink"]
SPLITS = ["random", "random_clean"]
MODELS = list(MODEL_REGISTRY.keys())

HPARAMS = dict(dim=100, epochs=150, batch_size=512, lr=1e-2,
               weight_decay=1e-6, patience=8, eval_every=5, seed=42)


def load_done():
    done = set()
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done.add((rec['dataset'], rec['split'], rec['model']))
    return done


def main():
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    done = load_done()
    combos = [(d, s, m) for d in DATASETS for s in SPLITS for m in MODELS]
    todo = [c for c in combos if c not in done]
    print(f"{len(done)}/{len(combos)} combos already done, {len(todo)} to run", file=sys.stderr)

    t_grid_start = time.time()
    for i, (dataset, split, model_name) in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {dataset} / {split} / {model_name} ===", file=sys.stderr)
        t0 = time.time()
        try:
            result = train_eval.run(dataset, split, model_name, **HPARAMS, verbose=True)
        except Exception as e:
            print(f"FAILED {dataset}/{split}/{model_name}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            continue
        result['wall_seconds'] = time.time() - t0
        with open(RESULTS_PATH, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result) + "\n")
        print(f"--- done in {result['wall_seconds']:.1f}s | "
              f"test tail MRR={result['test']['tail']['mrr']:.4f} "
              f"head MRR={result['test']['head']['mrr']:.4f}", file=sys.stderr)

    print(f"\nGrid finished: {len(todo)} runs in {time.time() - t_grid_start:.1f}s total", file=sys.stderr)


if __name__ == "__main__":
    main()
