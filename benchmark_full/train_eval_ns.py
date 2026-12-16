#!/usr/bin/env python3
"""Negative-sampling trainer + sampled-ranking evaluator, for datasets whose
entity count makes train_eval.py's 1-vs-all softmax (a (batch, num_entities)
score matrix, every candidate scored every step) intractable -- i.e. data03
at production scale. See models.py's score_candidates_tail/score_candidates_head
docstring: every one of the 8 models scores an arbitrary, PER-ROW candidate
set instead of the full entity table, verified numerically identical to
score_tail_all/score_head_all when the candidate set happens to be "every
entity" (see the model-equivalence check run before this file was written).

Training: sampled softmax / negative-sampling cross-entropy. For each
training triple (h,r,t), num_neg random tail entities are drawn (uniform over
the vocabulary; any negative that collides with the true tail is bumped by
+1 mod num_entities -- a cheap fix, not a rejection loop) and scored
alongside the true tail (always placed at candidate index 0); the loss is
cross-entropy (or NLL, for the log-prob-returning MoS models) with target
index 0, i.e. a self-normalized softmax over {true} u {num_neg negatives}
instead of over all num_entities candidates. Same for the head direction.
This is the standard negative-sampling approximation to the full 1-vs-all
objective used by train_eval.py (see e.g. word2vec-style sampled softmax,
and how large-entity-count KGE/recommendation systems train in practice).

Entity-table memory/throughput note: data03_full has ~84M entities (see
data_prep_full.py's stage2 output). A DENSE nn.Embedding + plain Adam for
that table would (a) need param+grad+exp_avg+exp_avg_sq ~= 4x its size in
GPU memory even at a modest dim -- at dim=200 that's ~4*84e6*200*4bytes ~=
269GB, far past one H100's 96GB -- and (b) recompute a dense gradient/Adam
update over all 84M rows every step regardless of batch size, since a plain
nn.Embedding produces a dense gradient. Both problems are the same fix: the
*_make_optimizers helper below flips `sparse=True` on every entity-table
nn.Embedding (attribute name 'ent'/'ent_re'/'ent_im' -- the large,
num_entities-sized tables; relation tables stay dense, they're tiny) and
routes its parameters through torch.optim.SparseAdam instead of the plain
Adam used for everything else, so gradients/updates only ever touch the rows
actually looked up that step. (train_eval.py's own model instances are never
touched by this -- it never sets an Embedding's .sparse flag, and its
score_tail_all/score_head_all access the full table via `.weight` directly,
a dense-gradient path either way.)

Evaluation: SAMPLED filtered ranking, the natural extension of train_eval.py's
exact filtered ranking to a setting where scoring every candidate is not
tractable. For each evaluated triple, the candidate pool is the true entity
plus num_eval_candidates random entities; any of those random candidates
that is itself a DIFFERENT known-true answer for the same (h,r) or (r,t)
query is masked to -inf before ranking (exactly like the exhaustive
protocol's filtering, just restricted to this smaller candidate pool). This
gives an unbiased-ish, reproducible (fixed generator seed) approximation of
filtered MRR/Hits@k -- NOT numerically comparable to train_eval.py's
exhaustive-candidate metrics on openbiolink; report_en.html labels these
separately for that reason.
"""
import json
import os
import time

import torch
import torch.nn.functional as F

from models import MODEL_REGISTRY
from train_eval import load_vocab_size, load_id_triples, build_filters

DATA_DIR = "data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _sample_negatives(true_idx, num_entities, num_neg, generator, device):
    """(batch,) true ids -> (batch, num_neg) random negative ids, with any
    negative that collides with its row's true id bumped by +1 mod
    num_entities (cheap, not a rejection loop -- collision probability is
    ~num_neg/num_entities per row anyway, negligible at production scale)."""
    b = true_idx.shape[0]
    neg = torch.randint(0, num_entities, (b, num_neg), generator=generator, device=device)
    collide = neg == true_idx.unsqueeze(1)
    if collide.any():
        neg = torch.where(collide, (neg + 1) % num_entities, neg)
    return neg


def make_optimizers(model, lr, weight_decay):
    """Split model parameters into the big (num_entities, dim) embedding
    tables -- flipped to sparse gradients and optimized with SparseAdam -- and
    everything else (relation tables, ConvE conv towers, MoS gate/proj),
    optimized with plain Adam. See module docstring. Returns a list of 1-2
    optimizers; callers must zero_grad()/step() all of them together."""
    sparse_names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Embedding) and name.split('.')[-1] in ('ent', 'ent_re', 'ent_im'):
            module.sparse = True
            sparse_names.add(name + '.weight')
    sparse_params = [p for n, p in model.named_parameters() if n in sparse_names]
    dense_params = [p for n, p in model.named_parameters() if n not in sparse_names]

    optimizers = []
    if sparse_params:
        # SparseAdam does not support weight_decay.
        optimizers.append(torch.optim.SparseAdam(sparse_params, lr=lr))
    if dense_params:
        optimizers.append(torch.optim.Adam(dense_params, lr=lr, weight_decay=weight_decay))
    return optimizers


def train_one_epoch_ns(model, train_triples, optimizers, device, batch_size,
                        num_entities, num_neg, generator):
    model.train()
    perm = torch.randperm(train_triples.shape[0])
    total_loss = 0.0
    n_batches = 0
    loss_fn = F.nll_loss if model.returns_log_probs else F.cross_entropy
    for start in range(0, len(perm), batch_size):
        idx = perm[start:start + batch_size]
        batch = train_triples[idx].to(device)
        h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]
        b = batch.shape[0]

        neg_tails = _sample_negatives(t, num_entities, num_neg, generator, device)
        neg_heads = _sample_negatives(h, num_entities, num_neg, generator, device)
        cand_tail = torch.cat([t.unsqueeze(1), neg_tails], dim=1)
        cand_head = torch.cat([h.unsqueeze(1), neg_heads], dim=1)

        scores_tail = model.score_candidates_tail(h, r, cand_tail)
        scores_head = model.score_candidates_head(r, t, cand_head)
        target = torch.zeros(b, dtype=torch.long, device=device)
        loss = (loss_fn(scores_tail, target) + loss_fn(scores_head, target)) / 2

        for opt in optimizers:
            opt.zero_grad()
        loss.backward()
        for opt in optimizers:
            opt.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(1, n_batches)


@torch.no_grad()
def evaluate_sampled(model, triples, tail_filter, head_filter, num_entities,
                      device, num_eval_candidates, batch_size, generator):
    model.eval()
    ranks_tail, ranks_head = [], []
    for start in range(0, len(triples), batch_size):
        batch = triples[start:start + batch_size].to(device)
        h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]
        b = batch.shape[0]

        # ---- tail direction ----
        neg = torch.randint(0, num_entities, (b, num_eval_candidates), generator=generator, device=device)
        cand = torch.cat([t.unsqueeze(1), neg], dim=1)  # true always at col 0
        scores = model.score_candidates_tail(h, r, cand)
        mask_rows, mask_cols = [], []
        cand_cpu = cand.tolist()
        for i in range(b):
            key = (h[i].item(), r[i].item())
            ti = t[i].item()
            others = tail_filter.get(key)
            # NOTE: tail_filter.get() returns a numpy array (or None), never an
            # empty-but-truthy-checkable container -- `if not others:` would
            # raise ValueError on a multi-element array, so check `is None`.
            if others is None:
                continue
            for j, cid in enumerate(cand_cpu[i]):
                if j == 0:
                    continue
                if cid in others and cid != ti:
                    mask_rows.append(i)
                    mask_cols.append(j)
        if mask_rows:
            scores[mask_rows, mask_cols] = float('-inf')
        true_scores = scores[:, 0]
        ranks = (scores > true_scores.unsqueeze(1)).sum(dim=1) + 1
        ranks_tail.extend(ranks.tolist())

        # ---- head direction ----
        neg = torch.randint(0, num_entities, (b, num_eval_candidates), generator=generator, device=device)
        cand = torch.cat([h.unsqueeze(1), neg], dim=1)
        scores = model.score_candidates_head(r, t, cand)
        mask_rows, mask_cols = [], []
        cand_cpu = cand.tolist()
        for i in range(b):
            key = (r[i].item(), t[i].item())
            hi = h[i].item()
            others = head_filter.get(key)
            # See the tail-direction branch above for why this must be `is None`.
            if others is None:
                continue
            for j, cid in enumerate(cand_cpu[i]):
                if j == 0:
                    continue
                if cid in others and cid != hi:
                    mask_rows.append(i)
                    mask_cols.append(j)
        if mask_rows:
            scores[mask_rows, mask_cols] = float('-inf')
        true_scores = scores[:, 0]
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


def load_dataset_bundle(dataset, split, seed=42, val_subsample_size=20000,
                         test_subsample_size=None, filter_source='train_valid_test'):
    """Everything run()/run_with_bundle() need from disk for one (dataset,
    split): vocab sizes, train/valid/test id-triples, the known-true filter
    dicts, and the (possibly subsampled) valid/test tensors used for
    early-stopping checks / final reporting. Split out from run() so a grid
    over many MODELS for the same (dataset, split) -- see
    run_production_data03.py -- loads and filters the data ONCE and reuses it,
    instead of repeating this (at data03_full scale: minutes of I/O plus
    building a tail_filter/head_filter dict from ~260M triples) once per model.

    filter_source: which splits build the known-true filter dict from.
    'train_valid_test' (default) is the exact filtered protocol (same as
    train_eval.py). At full data03 scale this dict can get large (tens of
    millions of (h,r)/(r,t) keys); pass 'train' to build it from train only
    (cheaper, slightly less strict filtering -- a valid/test-only alternate
    true answer would then not be masked) if that becomes a bottleneck.
    """
    num_entities, num_relations = load_vocab_size(dataset)
    train = load_id_triples(dataset, split, "train")
    valid = load_id_triples(dataset, split, "valid")
    test = load_id_triples(dataset, split, "test")

    if filter_source == 'train_valid_test':
        tail_filter, head_filter = build_filters(train, valid, test,
                                                  num_entities=num_entities, num_relations=num_relations)
    elif filter_source == 'train':
        tail_filter, head_filter = build_filters(train,
                                                  num_entities=num_entities, num_relations=num_relations)
    else:
        raise ValueError(filter_source)

    if val_subsample_size is not None and valid.shape[0] > val_subsample_size:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(valid.shape[0], generator=g)[:val_subsample_size]
        valid_for_early_stopping = valid[idx]
    else:
        valid_for_early_stopping = valid

    if test_subsample_size is not None and test.shape[0] > test_subsample_size:
        g = torch.Generator().manual_seed(seed + 1)
        idx = torch.randperm(test.shape[0], generator=g)[:test_subsample_size]
        test_for_final_eval = test[idx]
    else:
        test_for_final_eval = test

    return dict(num_entities=num_entities, num_relations=num_relations,
                train=train, valid=valid, test=test,
                tail_filter=tail_filter, head_filter=head_filter,
                valid_for_early_stopping=valid_for_early_stopping,
                test_for_final_eval=test_for_final_eval)


def run(dataset, split, model_name, dim=60, epochs=50, batch_size=4096, lr=1e-2,
        weight_decay=1e-6, patience=5, eval_every=1, num_neg=50, num_eval_candidates=100,
        eval_batch_size=1024, seed=42, device=DEVICE, verbose=True,
        val_subsample_size=20000, test_subsample_size=None, filter_source='train_valid_test',
        bundle=None):
    """bundle: an optional pre-loaded dict from load_dataset_bundle(), to skip
    reloading/re-filtering the same (dataset, split) across repeated calls
    (e.g. once per model in a grid) -- see run_production_data03.py. When
    given, val_subsample_size/test_subsample_size/filter_source are ignored
    here (they only affect what load_dataset_bundle() itself builds)."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if bundle is None:
        bundle = load_dataset_bundle(dataset, split, seed=seed,
                                      val_subsample_size=val_subsample_size,
                                      test_subsample_size=test_subsample_size,
                                      filter_source=filter_source)

    num_entities, num_relations = bundle['num_entities'], bundle['num_relations']
    train = bundle['train']
    valid, test = bundle['valid'], bundle['test']
    tail_filter, head_filter = bundle['tail_filter'], bundle['head_filter']
    valid_for_early_stopping = bundle['valid_for_early_stopping']
    test_for_final_eval = bundle['test_for_final_eval']

    model_cls = MODEL_REGISTRY[model_name]
    model = model_cls(num_entities, num_relations, dim).to(device)
    optimizers = make_optimizers(model, lr, weight_decay)

    best_val_mrr = -1.0
    best_state = None
    epochs_since_improve = 0
    history = []

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        avg_loss = train_one_epoch_ns(model, train, optimizers, device, batch_size,
                                       num_entities, num_neg, gen)

        if epoch % eval_every == 0 or epoch == epochs:
            ranks_tail, _ = evaluate_sampled(model, valid_for_early_stopping, tail_filter, head_filter,
                                              num_entities, device, num_eval_candidates, eval_batch_size, gen)
            val_mrr = ranks_to_metrics(ranks_tail)['mrr']
            history.append({'epoch': epoch, 'train_loss': avg_loss, 'val_tail_mrr': val_mrr})
            if verbose:
                print(f"  [{dataset}/{split}/{model_name}] epoch {epoch} "
                      f"loss={avg_loss:.4f} val_tail_mrr(sampled)={val_mrr:.4f}", flush=True)
            if val_mrr > best_val_mrr:
                best_val_mrr = val_mrr
                # .cpu() here, not .clone(): at data03_full's scale the entity
                # table alone is tens of GB, so cloning it in place on the GPU
                # transiently needs 2x its memory and reliably OOMs (measured:
                # every model failed at exactly this line). Host RAM is
                # abundant (500GB) so staging the checkpoint there instead is
                # the fix; load_state_dict() below copies it back into the
                # live GPU parameters in place, no extra GPU peak.
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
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

    ranks_tail, ranks_head = evaluate_sampled(model, test_for_final_eval, tail_filter, head_filter,
                                               num_entities, device, num_eval_candidates, eval_batch_size, gen)
    metrics_tail = ranks_to_metrics(ranks_tail)
    metrics_head = ranks_to_metrics(ranks_head)

    n_params = sum(p.numel() for p in model.parameters())

    result = {
        'dataset': dataset,
        'split': split,
        'model': model_name,
        'regime': 'negative-sampling+sampled-ranking',
        'config': {
            'dim': dim, 'epochs_max': epochs, 'batch_size': batch_size, 'lr': lr,
            'weight_decay': weight_decay, 'patience': patience, 'eval_every': eval_every,
            'num_neg': num_neg, 'num_eval_candidates': num_eval_candidates,
            'seed': seed, 'device': device, 'val_subsample_size': val_subsample_size,
            'test_subsample_size': test_subsample_size, 'filter_source': filter_source,
        },
        'dataset_stats': {
            'num_entities': num_entities, 'num_relations': num_relations,
            'num_train': train.shape[0], 'num_valid': valid.shape[0], 'num_test': test.shape[0],
            'num_test_evaluated': test_for_final_eval.shape[0],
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

    # See train_eval.run()'s identical cleanup for why: a long-lived
    # orchestrator (run_production_data03.py) reuses one process across all 8
    # models, and without this the caching allocator's reserved (not just
    # active) memory creeps upward combo over combo.
    del model, optimizers, best_state
    torch.cuda.empty_cache()

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--model', required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument('--dim', type=int, default=60)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--eval-every', type=int, default=1)
    parser.add_argument('--num-neg', type=int, default=50)
    parser.add_argument('--num-eval-candidates', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val-subsample-size', type=int, default=20000)
    parser.add_argument('--test-subsample-size', type=int, default=None)
    parser.add_argument('--device', default=DEVICE)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    res = run(args.dataset, args.split, args.model, dim=args.dim, epochs=args.epochs,
              batch_size=args.batch_size, lr=args.lr, patience=args.patience,
              eval_every=args.eval_every, num_neg=args.num_neg,
              num_eval_candidates=args.num_eval_candidates, seed=args.seed,
              val_subsample_size=args.val_subsample_size,
              test_subsample_size=args.test_subsample_size, device=args.device)
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
