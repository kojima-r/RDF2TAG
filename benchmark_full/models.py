#!/usr/bin/env python3
"""The 8 KGE scoring models used by this benchmark, implemented from scratch
in plain PyTorch (no pykeen model code) so that every model shares one
training loop, one loss, and one filtered-ranking evaluator -- an
apples-to-apples comparison across all 8 methods (see train_eval.py).

Every model exposes the same two methods, which is all the trainer/evaluator
need:

    score_tail_all(h_idx, r_idx) -> (batch, num_entities) scores for every
        candidate tail, i.e. one score per candidate for the query "h, r, ?".
    score_head_all(r_idx, t_idx) -> (batch, num_entities) scores for every
        candidate head, i.e. one score per candidate for the query "?, r, t".

This "always score every candidate for the missing slot" design is what lets
a single generic trainer do 1-vs-all softmax cross-entropy (see
train_eval.py) and a single generic evaluator do filtered ranking, for every
model -- translation-based, bilinear, and neural alike -- without any
model-specific training/eval code. It's also exactly how filtered ranking
evaluation has to score things regardless of model, so nothing is wasted.

`model.returns_log_probs` tells the trainer whether score_*_all already
returns a proper (log-)probability distribution over candidates (True, for
the two MoS models -- use NLL loss directly) or raw unnormalized logits
(False, for the other 6 -- apply log_softmax first). Ranking for evaluation
is unaffected either way, since log_softmax is monotonic per row.

Every model additionally exposes a per-example-candidate-set variant, used
only by train_eval_ns.py's negative-sampling trainer/sampled-ranking
evaluator for data03 at production scale (where num_entities is too large to
score "every candidate" -- see score_tail_all above -- so only a small
candidate set of K sampled entities, DIFFERENT PER ROW of the batch, is
scored instead):

    score_candidates_tail(h_idx, r_idx, cand_idx) -> (batch, num_cand) scores,
        cand_idx: (batch, num_cand) long tensor of per-row candidate entity ids.
    score_candidates_head(r_idx, t_idx, cand_idx) -> (batch, num_cand) scores.

These compute exactly the same score function as score_tail_all/
score_head_all, just against a gathered (batch, num_cand, dim) candidate
embedding tensor instead of the full (num_entities, dim) embedding table --
same returns_log_probs semantics apply.

DistMult-MoS / RESCAL-MoS implement the KGE-MoS output layer from
"Breaking Rank Bottlenecks in Knowledge Graph Embeddings" (Nayyeri et al.,
arXiv:2506.22271): the base model's hidden state h_{s,r} (DistMult: h*r
elementwise; RESCAL: h^T M_r) is projected by K per-component heads, each
scored against the full entity matrix and mixed by a learned softmax gate,
giving P(o|s,r) = sum_k pi_k(h_sr) * softmax(f_k(h_sr) E^T). We use a
single-linear-layer f_k (h_sr -> K*dim, reshaped, tanh) rather than the
paper's two-layer MLP per component, as a time-boxed simplification that
keeps the core mixture-of-softmax mechanism intact; see report_en.html.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_neg_l2(query, candidates):
    """-||query_i - candidates_j||_2 for every (i, j) pair -> (B, N)."""
    return -torch.cdist(query, candidates, p=2)


def batched_neg_l2(query, cand_emb):
    """-||query_i - cand_emb_i_k||_2, candidates DIFFERENT per row -> (B, K).
    query: (B, D), cand_emb: (B, K, D)."""
    return -(query.unsqueeze(1) - cand_emb).norm(p=2, dim=-1)


def batched_dot(hidden, cand_emb):
    """sum_d hidden_i_d * cand_emb_i_k_d -> (B, K). hidden: (B, D), cand_emb: (B, K, D)."""
    return torch.einsum('bd,bkd->bk', hidden, cand_emb)


class KGEModel(nn.Module):
    returns_log_probs = False

    def __init__(self, num_entities, num_relations, dim):
        super().__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.dim = dim

    def score_tail_all(self, h_idx, r_idx):
        raise NotImplementedError

    def score_head_all(self, r_idx, t_idx):
        raise NotImplementedError

    def score_candidates_tail(self, h_idx, r_idx, cand_idx):
        raise NotImplementedError

    def score_candidates_head(self, r_idx, t_idx, cand_idx):
        raise NotImplementedError


class TransE(KGEModel):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__(num_entities, num_relations, dim)
        self.ent = nn.Embedding(num_entities, dim)
        self.rel = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    def score_tail_all(self, h_idx, r_idx):
        q = self.ent(h_idx) + self.rel(r_idx)
        return pairwise_neg_l2(q, self.ent.weight)

    def score_head_all(self, r_idx, t_idx):
        q = self.ent(t_idx) - self.rel(r_idx)
        return pairwise_neg_l2(q, self.ent.weight)

    def score_candidates_tail(self, h_idx, r_idx, cand_idx):
        q = self.ent(h_idx) + self.rel(r_idx)
        return batched_neg_l2(q, self.ent(cand_idx))

    def score_candidates_head(self, r_idx, t_idx, cand_idx):
        q = self.ent(t_idx) - self.rel(r_idx)
        return batched_neg_l2(q, self.ent(cand_idx))


class DistMult(KGEModel):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__(num_entities, num_relations, dim)
        self.ent = nn.Embedding(num_entities, dim)
        self.rel = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    def hidden_tail(self, h_idx, r_idx):
        return self.ent(h_idx) * self.rel(r_idx)

    def hidden_head(self, r_idx, t_idx):
        return self.ent(t_idx) * self.rel(r_idx)

    def score_tail_all(self, h_idx, r_idx):
        return self.hidden_tail(h_idx, r_idx) @ self.ent.weight.t()

    def score_head_all(self, r_idx, t_idx):
        return self.hidden_head(r_idx, t_idx) @ self.ent.weight.t()

    def score_candidates_tail(self, h_idx, r_idx, cand_idx):
        return batched_dot(self.hidden_tail(h_idx, r_idx), self.ent(cand_idx))

    def score_candidates_head(self, r_idx, t_idx, cand_idx):
        return batched_dot(self.hidden_head(r_idx, t_idx), self.ent(cand_idx))


class ComplEx(KGEModel):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__(num_entities, num_relations, dim)
        half = dim // 2
        self.half = half
        self.ent_re = nn.Embedding(num_entities, half)
        self.ent_im = nn.Embedding(num_entities, half)
        self.rel_re = nn.Embedding(num_relations, half)
        self.rel_im = nn.Embedding(num_relations, half)
        for e in (self.ent_re, self.ent_im, self.rel_re, self.rel_im):
            nn.init.xavier_uniform_(e.weight)

    def score_tail_all(self, h_idx, r_idx):
        h_re, h_im = self.ent_re(h_idx), self.ent_im(h_idx)
        r_re, r_im = self.rel_re(r_idx), self.rel_im(r_idx)
        q_re = h_re * r_re - h_im * r_im
        q_im = h_re * r_im + h_im * r_re
        return q_re @ self.ent_re.weight.t() + q_im @ self.ent_im.weight.t()

    def score_head_all(self, r_idx, t_idx):
        t_re, t_im = self.ent_re(t_idx), self.ent_im(t_idx)
        r_re, r_im = self.rel_re(r_idx), self.rel_im(r_idx)
        p_re = r_re * t_re + r_im * t_im
        p_im = r_re * t_im - r_im * t_re
        return p_re @ self.ent_re.weight.t() + p_im @ self.ent_im.weight.t()

    def score_candidates_tail(self, h_idx, r_idx, cand_idx):
        h_re, h_im = self.ent_re(h_idx), self.ent_im(h_idx)
        r_re, r_im = self.rel_re(r_idx), self.rel_im(r_idx)
        q_re = h_re * r_re - h_im * r_im
        q_im = h_re * r_im + h_im * r_re
        return batched_dot(q_re, self.ent_re(cand_idx)) + batched_dot(q_im, self.ent_im(cand_idx))

    def score_candidates_head(self, r_idx, t_idx, cand_idx):
        t_re, t_im = self.ent_re(t_idx), self.ent_im(t_idx)
        r_re, r_im = self.rel_re(r_idx), self.rel_im(r_idx)
        p_re = r_re * t_re + r_im * t_im
        p_im = r_re * t_im - r_im * t_re
        return batched_dot(p_re, self.ent_re(cand_idx)) + batched_dot(p_im, self.ent_im(cand_idx))


class RotatE(KGEModel):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__(num_entities, num_relations, dim)
        half = dim // 2
        self.half = half
        self.ent_re = nn.Embedding(num_entities, half)
        self.ent_im = nn.Embedding(num_entities, half)
        self.rel_phase = nn.Embedding(num_relations, half)
        nn.init.xavier_uniform_(self.ent_re.weight)
        nn.init.xavier_uniform_(self.ent_im.weight)
        nn.init.uniform_(self.rel_phase.weight, -math.pi, math.pi)

    def _all_entities_concat(self):
        return torch.cat([self.ent_re.weight, self.ent_im.weight], dim=-1)

    def score_tail_all(self, h_idx, r_idx):
        h_re, h_im = self.ent_re(h_idx), self.ent_im(h_idx)
        theta = self.rel_phase(r_idx)
        r_re, r_im = torch.cos(theta), torch.sin(theta)
        q_re = h_re * r_re - h_im * r_im
        q_im = h_re * r_im + h_im * r_re
        q = torch.cat([q_re, q_im], dim=-1)
        return pairwise_neg_l2(q, self._all_entities_concat())

    def score_head_all(self, r_idx, t_idx):
        t_re, t_im = self.ent_re(t_idx), self.ent_im(t_idx)
        theta = self.rel_phase(r_idx)
        r_re, r_im = torch.cos(theta), torch.sin(theta)
        # target for h: t (.) conj(r), a unit rotation so distances are preserved:
        # ||h*r - t|| == ||h - t*conj(r)||
        q_re = t_re * r_re + t_im * r_im
        q_im = t_im * r_re - t_re * r_im
        q = torch.cat([q_re, q_im], dim=-1)
        return pairwise_neg_l2(q, self._all_entities_concat())

    def _cand_entities_concat(self, cand_idx):
        return torch.cat([self.ent_re(cand_idx), self.ent_im(cand_idx)], dim=-1)

    def score_candidates_tail(self, h_idx, r_idx, cand_idx):
        h_re, h_im = self.ent_re(h_idx), self.ent_im(h_idx)
        theta = self.rel_phase(r_idx)
        r_re, r_im = torch.cos(theta), torch.sin(theta)
        q_re = h_re * r_re - h_im * r_im
        q_im = h_re * r_im + h_im * r_re
        q = torch.cat([q_re, q_im], dim=-1)
        return batched_neg_l2(q, self._cand_entities_concat(cand_idx))

    def score_candidates_head(self, r_idx, t_idx, cand_idx):
        t_re, t_im = self.ent_re(t_idx), self.ent_im(t_idx)
        theta = self.rel_phase(r_idx)
        r_re, r_im = torch.cos(theta), torch.sin(theta)
        q_re = t_re * r_re + t_im * r_im
        q_im = t_im * r_re - t_re * r_im
        q = torch.cat([q_re, q_im], dim=-1)
        return batched_neg_l2(q, self._cand_entities_concat(cand_idx))


class RESCAL(KGEModel):
    def __init__(self, num_entities, num_relations, dim):
        super().__init__(num_entities, num_relations, dim)
        self.ent = nn.Embedding(num_entities, dim)
        self.rel_mat = nn.Embedding(num_relations, dim * dim)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel_mat.weight, gain=1.0 / dim)

    def hidden_tail(self, h_idx, r_idx):
        h_e = self.ent(h_idx)
        m = self.rel_mat(r_idx).view(-1, self.dim, self.dim)
        return torch.bmm(h_e.unsqueeze(1), m).squeeze(1)

    def hidden_head(self, r_idx, t_idx):
        t_e = self.ent(t_idx)
        m = self.rel_mat(r_idx).view(-1, self.dim, self.dim)
        return torch.bmm(m, t_e.unsqueeze(2)).squeeze(2)

    def score_tail_all(self, h_idx, r_idx):
        return self.hidden_tail(h_idx, r_idx) @ self.ent.weight.t()

    def score_head_all(self, r_idx, t_idx):
        return self.hidden_head(r_idx, t_idx) @ self.ent.weight.t()

    def score_candidates_tail(self, h_idx, r_idx, cand_idx):
        return batched_dot(self.hidden_tail(h_idx, r_idx), self.ent(cand_idx))

    def score_candidates_head(self, r_idx, t_idx, cand_idx):
        return batched_dot(self.hidden_head(r_idx, t_idx), self.ent(cand_idx))


class ConvE(KGEModel):
    """A bidirectional variant of ConvE: since we don't augment the relation
    set with explicit inverse relations, head-direction prediction uses a
    separate (same-shaped) conv tower over [t; r] rather than reusing the
    tail tower via an inverse-relation trick.
    """
    def __init__(self, num_entities, num_relations, dim, grid_h=10, channels=16):
        super().__init__(num_entities, num_relations, dim)
        assert dim % grid_h == 0, "dim must be divisible by grid_h for ConvE's 2D reshape"
        self.grid_h = grid_h
        self.grid_w = dim // grid_h
        self.ent = nn.Embedding(num_entities, dim)
        self.rel = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

        def make_tower():
            conv = nn.Conv2d(1, channels, kernel_size=3, padding=1)
            flat_dim = channels * (2 * self.grid_h) * self.grid_w
            fc = nn.Linear(flat_dim, dim)
            return nn.ModuleDict({'conv': conv, 'fc': fc, 'bn': nn.BatchNorm2d(channels)})

        self.tail_tower = make_tower()
        self.head_tower = make_tower()

    def _forward_tower(self, tower, a_emb, b_emb):
        b = a_emb.shape[0]
        img_a = a_emb.view(b, 1, self.grid_h, self.grid_w)
        img_b = b_emb.view(b, 1, self.grid_h, self.grid_w)
        img = torch.cat([img_a, img_b], dim=2)  # stack along height -> (B,1,2*grid_h,grid_w)
        x = F.relu(tower['bn'](tower['conv'](img)))
        x = x.view(b, -1)
        return tower['fc'](x)

    def score_tail_all(self, h_idx, r_idx):
        q = self._forward_tower(self.tail_tower, self.ent(h_idx), self.rel(r_idx))
        return q @ self.ent.weight.t()

    def score_head_all(self, r_idx, t_idx):
        q = self._forward_tower(self.head_tower, self.ent(t_idx), self.rel(r_idx))
        return q @ self.ent.weight.t()

    def score_candidates_tail(self, h_idx, r_idx, cand_idx):
        q = self._forward_tower(self.tail_tower, self.ent(h_idx), self.rel(r_idx))
        return batched_dot(q, self.ent(cand_idx))

    def score_candidates_head(self, r_idx, t_idx, cand_idx):
        q = self._forward_tower(self.head_tower, self.ent(t_idx), self.rel(r_idx))
        return batched_dot(q, self.ent(cand_idx))


class _MoSHead(nn.Module):
    """The KGE-MoS output layer: K softmax components over the entity
    vocabulary, mixed by a learned gate, applied on top of any (batch, dim)
    hidden state. Shared between DistMultMoS and RESCALMoS.
    """
    def __init__(self, dim, k):
        super().__init__()
        self.k = k
        self.dim = dim
        self.gate = nn.Linear(dim, k, bias=False)
        self.proj = nn.Linear(dim, k * dim)

    def log_prob(self, hidden, entity_matrix):
        b = hidden.shape[0]
        pi_logits = self.gate(hidden)                       # (B, K)
        log_pi = F.log_softmax(pi_logits, dim=-1)            # (B, K)
        context = torch.tanh(self.proj(hidden)).view(b, self.k, self.dim)  # (B, K, D)
        logits = torch.einsum('bkd,nd->bkn', context, entity_matrix)       # (B, K, N)
        log_probs_k = F.log_softmax(logits, dim=-1)          # (B, K, N)
        return torch.logsumexp(log_pi.unsqueeze(-1) + log_probs_k, dim=1)  # (B, N)

    def log_prob_candidates(self, hidden, cand_emb):
        """Same as log_prob, but the N candidates come from a (B, num_cand, D)
        tensor DIFFERENT per row (gathered via a per-example cand_idx), instead
        of one (N, D) table shared by the whole batch."""
        b = hidden.shape[0]
        pi_logits = self.gate(hidden)                        # (B, K)
        log_pi = F.log_softmax(pi_logits, dim=-1)             # (B, K)
        context = torch.tanh(self.proj(hidden)).view(b, self.k, self.dim)  # (B, K, D)
        logits = torch.einsum('bkd,bnd->bkn', context, cand_emb)     # (B, K, num_cand)
        log_probs_k = F.log_softmax(logits, dim=-1)           # (B, K, num_cand)
        return torch.logsumexp(log_pi.unsqueeze(-1) + log_probs_k, dim=1)  # (B, num_cand)


class DistMultMoS(DistMult):
    returns_log_probs = True

    def __init__(self, num_entities, num_relations, dim, k=4):
        super().__init__(num_entities, num_relations, dim)
        self.mos = _MoSHead(dim, k)

    def score_tail_all(self, h_idx, r_idx):
        return self.mos.log_prob(self.hidden_tail(h_idx, r_idx), self.ent.weight)

    def score_head_all(self, r_idx, t_idx):
        return self.mos.log_prob(self.hidden_head(r_idx, t_idx), self.ent.weight)

    def score_candidates_tail(self, h_idx, r_idx, cand_idx):
        return self.mos.log_prob_candidates(self.hidden_tail(h_idx, r_idx), self.ent(cand_idx))

    def score_candidates_head(self, r_idx, t_idx, cand_idx):
        return self.mos.log_prob_candidates(self.hidden_head(r_idx, t_idx), self.ent(cand_idx))


class RESCALMoS(RESCAL):
    returns_log_probs = True

    def __init__(self, num_entities, num_relations, dim, k=4):
        super().__init__(num_entities, num_relations, dim)
        self.mos = _MoSHead(dim, k)

    def score_tail_all(self, h_idx, r_idx):
        return self.mos.log_prob(self.hidden_tail(h_idx, r_idx), self.ent.weight)

    def score_head_all(self, r_idx, t_idx):
        return self.mos.log_prob(self.hidden_head(r_idx, t_idx), self.ent.weight)

    def score_candidates_tail(self, h_idx, r_idx, cand_idx):
        return self.mos.log_prob_candidates(self.hidden_tail(h_idx, r_idx), self.ent(cand_idx))

    def score_candidates_head(self, r_idx, t_idx, cand_idx):
        return self.mos.log_prob_candidates(self.hidden_head(r_idx, t_idx), self.ent(cand_idx))


MODEL_REGISTRY = {
    'TransE': TransE,
    'DistMult': DistMult,
    'DistMult-MoS': DistMultMoS,
    'RESCAL': RESCAL,
    'RESCAL-MoS': RESCALMoS,
    'ComplEx': ComplEx,
    'ConvE': ConvE,
    'RotatE': RotatE,
}
