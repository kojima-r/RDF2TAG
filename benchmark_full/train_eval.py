#!/usr/bin/env python3
"""Generic trainer + filtered-ranking evaluator shared by all 8 models.

Training: 1-vs-all softmax cross-entropy (a.k.a. KvsAll/LCWA-style scoring,
the regime the KGE-MoS paper itself trains with -- see models.py) computed
independently for the tail-prediction direction (target = the true tail,
scored against every entity) and the head-prediction direction (target = the
true head), per training triple; the two losses are averaged. This is the
same objective, computed the same way, for every one of the 8 models, which
is what makes the comparison apples-to-apples.

Evaluation: standard *filtered* ranking protocol. For a test triple (h,r,t),
every other entity e for which (h,r,e) [tail direction] or (e,r,t) [head
direction] is a KNOWN true triple (train+valid+test) is masked out of the
candidate scores before ranking the true entity -- so a model is never
penalized for also ranking a different, equally-correct answer highly. Ties
are broken optimistically (rank = 1 + #candidates scoring strictly higher).
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from models import MODEL_REGISTRY

DATA_DIR = "data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_vocab_size(dataset):
    def count_lines(path):
        with open(path, 'r', encoding='utf-8') as f:
            return sum(1 for _ in f)
    n_ent = count_lines(os.path.join(DATA_DIR, dataset, "entity2id.tsv"))
    n_rel = count_lines(os.path.join(DATA_DIR, dataset, "relation2id.tsv"))
    return n_ent, n_rel


def load_id_triples(dataset, split, name):
    path = os.path.join(DATA_DIR, dataset, split, f"{name}.tsv")
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            h, r, t = line.rstrip('\n').split('\t')
            rows.append((int(h), int(r), int(t)))
    return torch.tensor(rows, dtype=torch.long)


class _GroupedFilter:
    """Memory- and build-time-efficient replacement for dict[(a, b) -> set[c]],
    backed by a single pair of sorted numpy int64 arrays (encoded (a, b) keys
    + grouped c values) instead of a Python dict of sets.

    At production scale (hundreds of millions to billions of triples) the old
    dict-of-set build_filters() cost hundreds of GB of host RAM -- almost
    entirely Python object/hash-table overhead (each dict entry's tuple key,
    set object, and boxed ints run ~10-50x the raw 2x-int64-per-row data this
    class stores instead) -- and took tens of minutes to hours to build via a
    pure-Python per-triple for-loop. This class fixes both: construction is a
    single vectorized numpy sort, and storage is just two int64 arrays.

    `.get((a, b), default=None)` returns a small read-only numpy int64 slice
    (supporting `in` and iteration, like the set it replaces) or `default` if
    the key has no entries -- a drop-in replacement for the callers below,
    EXCEPT that a non-empty result is never falsy-checkable the way an empty
    set/tuple is (`if not others:` raises on a multi-element numpy array --
    callers must check `is None` instead; see evaluate_sampled())."""
    __slots__ = ('_keys', '_values', '_radix')

    def __init__(self, a, b, c, radix):
        self._radix = np.int64(radix)
        combined = a.astype(np.int64) * self._radix + b.astype(np.int64)
        order = np.argsort(combined, kind='stable')
        self._keys = combined[order]
        self._values = c[order]

    def get(self, key, default=None):
        a, b = key
        k = np.int64(a) * self._radix + np.int64(b)
        lo = np.searchsorted(self._keys, k, side='left')
        hi = np.searchsorted(self._keys, k, side='right')
        if lo == hi:
            return default
        return self._values[lo:hi]


def build_filters(*triple_tensors, num_entities=None, num_relations=None):
    """All-known-true filters, built from every split given (train+valid+test).
    Returns (tail_filter, head_filter), each a _GroupedFilter -- see its
    docstring for why (memory AND build-time, at production scale) this
    replaced the original dict[(a,b) -> set[c]].

    num_entities/num_relations: pass the dataset's true vocab sizes (from
    load_vocab_size) so the (a,b) key encoding can't collide; if omitted
    they're inferred from the max id actually present in triple_tensors."""
    triples = triple_tensors[0] if len(triple_tensors) == 1 else torch.cat(triple_tensors, dim=0)
    arr = triples.numpy()
    h, r, t = arr[:, 0], arr[:, 1], arr[:, 2]

    if num_relations is None:
        num_relations = int(r.max()) + 1 if r.size else 1
    if num_entities is None:
        num_entities = max(int(h.max()) if h.size else 0, int(t.max()) if t.size else 0) + 1

    tail_filter = _GroupedFilter(h, r, t, radix=num_relations)
    head_filter = _GroupedFilter(r, t, h, radix=num_entities)
    return tail_filter, head_filter


@torch.no_grad()
def evaluate(model, triples, tail_filter, head_filter, device, batch_size=256):
    model.eval()
    ranks_tail, ranks_head = [], []
    for start in range(0, len(triples), batch_size):
        batch = triples[start:start + batch_size].to(device)
        h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]
        b = batch.shape[0]

        # ---- tail direction ----
        scores = model.score_tail_all(h, r)
        true_scores = scores.gather(1, t.unsqueeze(1)).squeeze(1)
        rows, cols = [], []
        for i in range(b):
            key = (h[i].item(), r[i].item())
            ti = t[i].item()
            for other in tail_filter.get(key, ()):
                if other != ti:
                    rows.append(i)
                    cols.append(other)
        if rows:
            scores[rows, cols] = float('-inf')
        ranks = (scores > true_scores.unsqueeze(1)).sum(dim=1) + 1
        ranks_tail.extend(ranks.tolist())

        # ---- head direction ----
        scores = model.score_head_all(r, t)
        true_scores = scores.gather(1, h.unsqueeze(1)).squeeze(1)
        rows, cols = [], []
        for i in range(b):
            key = (r[i].item(), t[i].item())
            hi = h[i].item()
            for other in head_filter.get(key, ()):
                if other != hi:
                    rows.append(i)
                    cols.append(other)
        if rows:
            scores[rows, cols] = float('-inf')
        ranks = (scores > true_scores.unsqueeze(1)).sum(dim=1) + 1
        ranks_head.extend(ranks.tolist())

    return ranks_tail, ranks_head


def ranks_to_metrics(ranks):
    ranks_t = torch.tensor(ranks, dtype=torch.float32)
    return {
        'mrr': (1.0 / ranks_t).mean().item(),
        'hits@1': (ranks_t <= 1).float().mean().item(),
        'hits@5': (ranks_t <= 5).float().mean().item(),
        'hits@10': (ranks_t <= 10).float().mean().item(),
    }


def train_one_epoch(model, train_triples, optimizer, device, batch_size):
    model.train()
    perm = torch.randperm(train_triples.shape[0])
    total_loss = 0.0
    n_batches = 0
    for start in range(0, len(perm), batch_size):
        idx = perm[start:start + batch_size]
        batch = train_triples[idx].to(device)
        h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]

        tail_scores = model.score_tail_all(h, r)
        head_scores = model.score_head_all(r, t)
        if model.returns_log_probs:
            loss = F.nll_loss(tail_scores, t) + F.nll_loss(head_scores, h)
        else:
            loss = F.cross_entropy(tail_scores, t) + F.cross_entropy(head_scores, h)
        loss = loss / 2

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(1, n_batches)


def run(dataset, split, model_name, dim=100, epochs=100, batch_size=512, lr=1e-2,
        weight_decay=1e-6, patience=5, eval_every=5, eval_batch_size=256, seed=42,
        device=DEVICE, verbose=True, val_subsample_size=None):
    """val_subsample_size: when set, periodic (every eval_every epochs) early-stopping
    checks are computed on a fixed random subsample of the validation set instead of
    all of it -- at production scale (hundreds of thousands of valid triples), the
    filtered-ranking evaluator's per-row filter-mask construction dominates wall time
    (measured: ~30s per 20k triples), so evaluating the full validation set every few
    epochs would make early-stopping checks cost far more than training itself. The
    final reported test metrics always use the FULL, unsampled test set regardless of
    this setting -- only the periodic training-time early-stopping signal is
    subsampled.
    """
    torch.manual_seed(seed)

    num_entities, num_relations = load_vocab_size(dataset)
    train = load_id_triples(dataset, split, "train")
    valid = load_id_triples(dataset, split, "valid")
    test = load_id_triples(dataset, split, "test")
    tail_filter, head_filter = build_filters(train, valid, test,
                                              num_entities=num_entities, num_relations=num_relations)

    if val_subsample_size is not None and valid.shape[0] > val_subsample_size:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(valid.shape[0], generator=g)[:val_subsample_size]
        valid_for_early_stopping = valid[idx]
    else:
        valid_for_early_stopping = valid

    model_cls = MODEL_REGISTRY[model_name]
    model = model_cls(num_entities, num_relations, dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_mrr = -1.0
    best_state = None
    epochs_since_improve = 0
    history = []

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        avg_loss = train_one_epoch(model, train, optimizer, device, batch_size)

        if epoch % eval_every == 0 or epoch == epochs:
            ranks_tail, _ = evaluate(model, valid_for_early_stopping, tail_filter, head_filter,
                                      device, eval_batch_size)
            val_mrr = ranks_to_metrics(ranks_tail)['mrr']
            history.append({'epoch': epoch, 'train_loss': avg_loss, 'val_tail_mrr': val_mrr})
            if verbose:
                print(f"  [{dataset}/{split}/{model_name}] epoch {epoch} "
                      f"loss={avg_loss:.4f} val_tail_mrr={val_mrr:.4f}", flush=True)
            if val_mrr > best_val_mrr:
                best_val_mrr = val_mrr
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                epochs_since_improve = 0
            else:
                epochs_since_improve += 1
                if epochs_since_improve >= patience:
                    if verbose:
                        print(f"  [{dataset}/{split}/{model_name}] early stopping at epoch {epoch}", flush=True)
                    break
    train_seconds = time.time() - t_start

    if best_state is not None:
        model.load_state_dict(best_state)

    ranks_tail, ranks_head = evaluate(model, test, tail_filter, head_filter, device, eval_batch_size)
    metrics_tail = ranks_to_metrics(ranks_tail)
    metrics_head = ranks_to_metrics(ranks_head)

    n_params = sum(p.numel() for p in model.parameters())

    result = {
        'dataset': dataset,
        'split': split,
        'model': model_name,
        'config': {
            'dim': dim, 'epochs_max': epochs, 'batch_size': batch_size, 'lr': lr,
            'weight_decay': weight_decay, 'patience': patience, 'eval_every': eval_every,
            'seed': seed, 'device': device, 'val_subsample_size': val_subsample_size,
        },
        'dataset_stats': {
            'num_entities': num_entities, 'num_relations': num_relations,
            'num_train': train.shape[0], 'num_valid': valid.shape[0], 'num_test': test.shape[0],
        },
        'num_params': n_params,
        'epochs_run': history[-1]['epoch'] if history else 0,
        'best_val_tail_mrr': best_val_mrr,
        'train_seconds': train_seconds,
        'history': history,
        'test': {
            'head': metrics_head,
            'tail': metrics_tail,
        },
    }

    # A long-lived orchestrator (run_production.py) calls run() once per model
    # in the same process; without this, PyTorch's caching allocator keeps
    # each combo's freed activations reserved rather than returned to the
    # pool, so reserved (not just active) GPU memory creeps upward combo over
    # combo until a later, otherwise-fine combo OOMs on a transient peak that
    # would easily have fit in the actually-free memory (observed: DistMult-MoS
    # OOM'd after TransE+DistMult had already reserved most of the device).
    del model, optimizer, best_state
    torch.cuda.empty_cache()

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--model', required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument('--dim', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val-subsample-size', type=int, default=None)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    res = run(args.dataset, args.split, args.model, dim=args.dim, epochs=args.epochs,
              batch_size=args.batch_size, lr=args.lr, patience=args.patience,
              eval_every=args.eval_every, seed=args.seed, val_subsample_size=args.val_subsample_size)
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
