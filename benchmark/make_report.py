#!/usr/bin/env python3
"""Build benchmark/report.html from benchmark/results/results.jsonl and the
per-(dataset, split) stats.json files written by splits.py.
"""
import datetime
import html
import json
import os
import platform
import subprocess
import sys

import torch

RESULTS_PATH = "results/results.jsonl"
PRODUCTION_RESULTS_PATH = "results/results_production.jsonl"
PRODUCTION_DATA03_RESULTS_PATH = "results/results_production_data03.jsonl"
OUT_PATH = "report.html"

DATASETS = ["data03", "openbiolink"]
SPLITS = ["random", "random_clean"]
SPLIT_LABEL = {"random": "Random 80/10/10", "random_clean": "Random + leakage removal"}
DATASET_LABEL = {
    "data03": "data03 (ChEMBL RDF, columns 4-6, hub-neighborhood sample)",
    "openbiolink": "OpenBioLink (HQ)",
}
# Production-scale datasets: openbiolink here is the SAME full dataset as the
# pilot section (180,992 entities), just trained/evaluated at production
# scale (dim=200, full epoch budget, exhaustive filtered ranking -- see
# run_production.py); data03_full is the full ~261M-edge / ~84M-entity data03
# graph (see data_prep_full.py), which is far too large for that exhaustive
# regime and instead uses negative-sampling training + sampled-ranking
# evaluation (see train_eval_ns.py / run_production_data03.py) -- NOT
# numerically comparable to the other three sections' exhaustive-candidate
# metrics, so it gets its own clearly-labeled subsection below.
PRODUCTION_DATASETS = ["openbiolink"]
PRODUCTION_DATASET_LABEL = {"openbiolink": "OpenBioLink (HQ) -- production scale (full dataset, dim=200)"}
DATA03_FULL_DATASET = "data03_full"
DATA03_FULL_LABEL = "data03 -- FULL scale (261,167,578 edges, ~84M entities; negative-sampling regime)"
MODEL_ORDER = ["TransE", "DistMult", "DistMult-MoS", "RESCAL", "RESCAL-MoS", "ComplEx", "ConvE", "RotatE"]


def load_results(path=RESULTS_PATH):
    results = {}
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                results[(rec['dataset'], rec['split'], rec['model'])] = rec
    return results


def load_stats(datasets=DATASETS, splits=SPLITS):
    stats = {}
    for dataset in datasets:
        for split in splits:
            path = os.path.join("data", dataset, split, "stats.json")
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    stats[(dataset, split)] = json.load(f)
    return stats


def fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def pct(x):
    return f"{100 * x:.1f}%"


def git_rev():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                        stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def results_table_html(results, dataset, split, candidate_label="filtered"):
    rows = []
    for model in MODEL_ORDER:
        rec = results.get((dataset, split, model))
        if rec is None:
            rows.append(f"<tr class='missing'><td>{html.escape(model)}</td>"
                         f"<td colspan='10'>not run</td></tr>")
            continue
        h, t = rec['test']['head'], rec['test']['tail']
        avg_mrr = (h['mrr'] + t['mrr']) / 2
        rows.append(
            f"<tr data-avgmrr='{avg_mrr:.6f}'>"
            f"<td class='model'>{html.escape(model)}</td>"
            f"<td>{rec['num_params']:,}</td>"
            f"<td>{rec['epochs_run']}</td>"
            f"<td>{rec['wall_seconds']:.0f}s</td>"
            f"<td class='metric'>{fmt(h['mrr'])}</td>"
            f"<td>{pct(h['hits@1'])}</td>"
            f"<td>{pct(h['hits@5'])}</td>"
            f"<td>{pct(h['hits@10'])}</td>"
            f"<td class='metric'>{fmt(t['mrr'])}</td>"
            f"<td>{pct(t['hits@1'])}</td>"
            f"<td>{pct(t['hits@5'])}</td>"
            f"<td>{pct(t['hits@10'])}</td>"
            f"</tr>"
        )
    # sort by avg MRR desc (rows without data sort last)
    def sort_key(row):
        if 'data-avgmrr' not in row:
            return -1
        import re
        m = re.search(r"data-avgmrr='([\d.]+)'", row)
        return float(m.group(1)) if m else -1
    rows.sort(key=sort_key, reverse=True)

    return f"""
    <table class="results">
      <thead>
        <tr>
          <th rowspan="2">Model</th>
          <th rowspan="2">Params</th>
          <th rowspan="2">Epochs</th>
          <th rowspan="2">Time</th>
          <th colspan="4">Head prediction ({html.escape(candidate_label)})</th>
          <th colspan="4">Tail prediction ({html.escape(candidate_label)})</th>
        </tr>
        <tr>
          <th>MRR</th><th>Hits@1</th><th>Hits@5</th><th>Hits@10</th>
          <th>MRR</th><th>Hits@1</th><th>Hits@5</th><th>Hits@10</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows)}
      </tbody>
    </table>
    """


def stats_table_html(stats, dataset, split):
    s = stats.get((dataset, split))
    if not s:
        return "<p class='muted'>stats.json not found</p>"
    cells = [
        ("entities", f"{s['num_entities']:,}"),
        ("relations", f"{s['num_relations']:,}"),
        ("train", f"{s['num_train']:,}"),
        ("valid", f"{s['num_valid']:,}"),
        ("test", f"{s['num_test']:,}"),
    ]
    if 'num_train_triples_removed_for_leakage' in s:
        cells.append(("train triples removed (leakage)", f"{s['num_train_triples_removed_for_leakage']:,}"))
        cells.append(("valid dropped after cleanup", f"{s['num_valid_dropped_after_cleanup']:,}"))
        cells.append(("test dropped after cleanup", f"{s['num_test_dropped_after_cleanup']:,}"))
    return "<div class='stat-grid'>" + "".join(
        f"<div class='stat'><div class='stat-k'>{html.escape(k)}</div>"
        f"<div class='stat-v'>{v}</div></div>" for k, v in cells
    ) + "</div>"


def main():
    results = load_results()
    stats = load_stats()

    n_expected = len(DATASETS) * len(SPLITS) * len(MODEL_ORDER)
    n_done = len(results)

    sections = []
    for dataset in DATASETS:
        for split in SPLITS:
            sections.append(f"""
            <section class="combo">
              <h3>{html.escape(DATASET_LABEL[dataset])} &mdash; {html.escape(SPLIT_LABEL[split])}</h3>
              {stats_table_html(stats, dataset, split)}
              {results_table_html(results, dataset, split)}
            </section>
            """)

    sample_rec = next(iter(results.values()), None)
    cfg = sample_rec['config'] if sample_rec else {}

    # ---- production-scale sections (openbiolink full-dataset 1-vs-all, and
    # data03 full-scale negative-sampling) -- rendered only if their results
    # files exist, so this report still works before either production grid
    # has produced anything. ----
    prod_results = load_results(PRODUCTION_RESULTS_PATH)
    prod_stats = load_stats(PRODUCTION_DATASETS, SPLITS)
    n_prod_expected = len(PRODUCTION_DATASETS) * len(SPLITS) * len(MODEL_ORDER)
    n_prod_done = len(prod_results)

    prod_sections = []
    for dataset in PRODUCTION_DATASETS:
        for split in SPLITS:
            prod_sections.append(f"""
            <section class="combo">
              <h3>{html.escape(PRODUCTION_DATASET_LABEL[dataset])} &mdash; {html.escape(SPLIT_LABEL[split])}</h3>
              {stats_table_html(prod_stats, dataset, split)}
              {results_table_html(prod_results, dataset, split)}
            </section>
            """)

    data03_results = load_results(PRODUCTION_DATA03_RESULTS_PATH)
    data03_stats = load_stats([DATA03_FULL_DATASET], SPLITS)
    n_data03_expected = len(SPLITS) * len(MODEL_ORDER)
    n_data03_done = len(data03_results)
    data03_sample = next(iter(data03_results.values()), None)
    data03_cfg = data03_sample['config'] if data03_sample else {}

    data03_sections = []
    for split in SPLITS:
        data03_sections.append(f"""
        <section class="combo">
          <h3>{html.escape(DATA03_FULL_LABEL)} &mdash; {html.escape(SPLIT_LABEL[split])}</h3>
          {stats_table_html(data03_stats, DATA03_FULL_DATASET, split)}
          {results_table_html(data03_results, DATA03_FULL_DATASET, split, candidate_label="sampled-filtered")}
        </section>
        """)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0

    generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rev = git_rev()

    html_doc = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KGE Benchmark Report</title>
<style>
  :root {{
    color-scheme: light;
    --bg: #f9f9f7; --surface: #fcfcfb; --text: #0b0b0b; --text2: #52514e;
    --muted: #898781; --border: #e1e0d9; --accent: #2a78d6; --good: #0ca30c;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      color-scheme: dark;
      --bg: #0d0d0d; --surface: #1a1a19; --text: #ffffff; --text2: #c3c2b7;
      --muted: #898781; --border: #2c2c2a; --accent: #3987e5; --good: #0ca30c;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px 16px 64px; background: var(--bg); color: var(--text);
    font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ font-size: 24px; margin: 0 0 4px; }}
  h2 {{ font-size: 18px; margin: 40px 0 12px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ font-size: 15px; margin: 0 0 10px; color: var(--text); }}
  .subtitle {{ color: var(--text2); margin-bottom: 24px; }}
  .muted {{ color: var(--muted); }}
  section.combo {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px; margin-bottom: 20px;
  }}
  table.results {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 10px; }}
  table.results th, table.results td {{
    padding: 6px 8px; text-align: right; border-bottom: 1px solid var(--border);
    font-variant-numeric: tabular-nums;
  }}
  table.results th {{ color: var(--muted); font-weight: 600; text-align: right; }}
  table.results td.model, table.results th:first-child {{ text-align: left; }}
  table.results td.metric {{ font-weight: 600; color: var(--accent); }}
  table.results tr:first-child td {{ background: color-mix(in srgb, var(--good) 10%, transparent); }}
  table.results tr.missing td {{ color: var(--muted); font-style: italic; }}
  .stat-grid {{ display: flex; flex-wrap: wrap; gap: 10px 24px; margin-bottom: 4px; }}
  .stat {{ min-width: 90px; }}
  .stat-k {{ color: var(--muted); font-size: 11px; }}
  .stat-v {{ font-variant-numeric: tabular-nums; font-weight: 600; }}
  table.settings {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  table.settings th, table.settings td {{
    text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--border); vertical-align: top;
  }}
  table.settings th {{ width: 260px; color: var(--text2); font-weight: 600; }}
  ul {{ margin: 4px 0; padding-left: 20px; }}
  code {{ background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 1px 5px; }}
  .progress {{ color: var(--text2); font-size: 12.5px; margin-bottom: 4px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Knowledge Graph Embedding Benchmark</h1>
  <div class="subtitle">Head/Tail prediction &mdash; filtered MRR / Hits@1 / Hits@5 / Hits@10<br>
  Generated {generated_at}{f' &middot; rev {rev}' if rev else ''}</div>
  <div class="progress">Runs completed: {n_done} / {n_expected}</div>

  <h2>Results (pilot scale, ~12,000 entities / &le;60,000 triples)</h2>
  {''.join(sections)}

  <h2>Production-scale results</h2>
  <p class="muted">Full-dataset runs, separate from the pilot-scale comparison above.
  OpenBioLink here is the full 180,992-entity dataset (dim=200, exhaustive filtered ranking --
  see <code>run_production.py</code>); it IS numerically comparable to the OpenBioLink pilot
  rows above (same metric definition, just a larger dataset/embedding dim). Runs completed:
  {n_prod_done} / {n_prod_expected}.</p>
  {''.join(prod_sections) if prod_sections else "<p class='muted'>No production runs recorded yet.</p>"}

  <h2>data03 &mdash; full-scale results (negative-sampling regime)</h2>
  <p class="muted">The full data03 graph (261,167,578 edges across ~400GB of source files,
  {f"{data03_stats.get((DATA03_FULL_DATASET, 'random'), {}).get('num_entities', 0):,}" if data03_stats.get((DATA03_FULL_DATASET, 'random')) else "~84,000,000"}
  entities after vocabulary extraction -- see <code>data_prep_full.py</code>), vs. the
  ~12,000-entity hub-neighborhood sample used everywhere else in this report.
  At this entity count, an exhaustive (batch, num_entities) filtered-ranking evaluation and a
  1-vs-all softmax training objective are both computationally intractable (score matrices and
  entity-table optimizer state would run into the hundreds of GB), so this section uses a
  <strong>different regime</strong>: negative-sampling training (a small sampled-softmax
  candidate set per training triple) and sampled filtered ranking (candidate pool = true entity
  + {data03_cfg.get('num_eval_candidates', 'n/a')} random entities, with any other known-true
  answer among them masked out, same as exhaustive filtering just restricted to this smaller
  pool) &mdash; see <code>train_eval_ns.py</code>. <strong>These numbers are NOT numerically
  comparable</strong> to any other table in this report (different candidate-pool size, different
  training objective, and final test metrics are computed on a
  {data03_cfg.get('test_subsample_size', 'n/a')}-triple random subsample of the full test set
  rather than all of it, for wall-time reasons at this scale). Runs completed:
  {n_data03_done} / {n_data03_expected}.</p>
  {''.join(data03_sections) if data03_sections else "<p class='muted'>No data03 full-scale runs recorded yet.</p>"}

  <h2>Detailed experimental settings</h2>

  <h3>Task &amp; datasets</h3>
  <table class="settings">
    <tr><th>Task</th><td>Head prediction (rank the true head among all entities given (?, r, t)) and
      tail prediction (rank the true tail among all entities given (h, r, ?)), evaluated separately.</td></tr>
    <tr><th>data03</th><td>Columns 4-6 of <code>data03/*.tag.tsv</code> (node1 text / relation text /
      node2 text -- the ChEMBL RDF edges produced by this repository's 00-04 pipeline). data03 has
      261,167,578 edges across ~400GB, far too large to embed directly in this benchmark, so it is reduced
      via <code>benchmark/data_prep.py</code>: (1) a full parallel streaming pass counts every entity's
      degree; (2) entities whose GLOBAL degree falls in [100, 3000] are selected as "hub" candidates
      (deliberately mid-degree, not the very top -- the highest-degree entities are mega-hubs like a
      single ontology class with millions of edges, around which almost no other leaf entity's small
      edge set overlaps; mid-degree hubs such as individual assays/documents/targets/molecules are where
      multiple leaf records genuinely share several hub neighbors at once); (3) a second full streaming
      pass collects effectively ALL triples touching the selected hubs (no leaf-side subsampling loss);
      (4) a hub-first best-first search (a max-heap on pool-degree) grows a connected ~12,000-entity
      subgraph from that pool, and any excess triples beyond the 60,000-triple cap are randomly
      subsampled. The resulting sample is documented, not a claim about the full 261M-edge graph.</td></tr>
    <tr><th>OpenBioLink</th><td>The OpenBioLink "HQ" biomedical link-prediction benchmark (180,992
      entities, 28 relations, ~4.56M triples), fetched via <code>pykeen.datasets.OpenBioLink</code>
      (pykeen used only as a downloader/parser here -- no pykeen model or training code is used anywhere
      in this benchmark). Train+valid+test are recombined into one pool and reduced with the same
      hub-first subgraph sampler used for data03 (target: 12,000 entities / 60,000 triples), so both
      datasets go through an identical final reduction step and are comparable in scale for this
      benchmark. See the per-split entity/relation/triple counts above each results table.</td></tr>
  </table>

  <h3>Train/valid/test split strategies</h3>
  <table class="settings">
    <tr><th>random</th><td>Plain random 80/10/10 split of each dataset's triple pool. Any valid/test
      triple whose head, relation, or tail does not appear anywhere in train is moved INTO train instead
      (repeated to a fixed point) -- a KGE model has no embedding for something it never saw in training,
      so this is a standard inductive-safety fix-up, not a novel step.</td></tr>
    <tr><th>random_clean (random + leakage removal)</th><td>Starts from the exact same random 80/10/10
      assignment above, then removes from train every triple (h, r, t) whose <em>node pair</em> (h, t),
      in EITHER direction, also appears in valid or test -- i.e. both same-direction relations between
      that pair and the reverse-direction relation are stripped from train. This targets the well-known
      trivial-leakage failure mode documented for WN18/FB15k (Toutanova &amp; Chen, 2015) and revisited by
      the RotatE paper: without it, a model can "solve" many test triples by pattern-matching an
      (almost-)identical or inverse edge already seen in training, rather than by learning relational
      structure. Any valid/test triple whose head/relation/tail no longer appears anywhere in the
      shrunken train set afterward is dropped, since it could not be fairly evaluated.</td></tr>
  </table>

  <h3>Models</h3>
  <table class="settings">
    <tr><th>Implementation</th><td>All 8 models are implemented from scratch in plain PyTorch
      (<code>benchmark/models.py</code>), sharing one training loop and one evaluator, rather than using
      pykeen's model/pipeline code -- so every method is trained and evaluated under literally the same
      protocol.</td></tr>
    <tr><th>TransE / DistMult / ComplEx / RotatE / RESCAL / ConvE</th><td>Standard scoring functions
      (TransE: -||h+r-t||; DistMult: &lt;h,r,t&gt;; ComplEx: Re(&lt;h,r,conj(t)&gt;); RotatE: -||h&#8728;r-t||
      with r a unit-modulus complex rotation per dimension; RESCAL: h&#8867;M_r t with a full d&times;d
      relation matrix; ConvE: a small conv2d tower over the reshaped [h;r] "image", projected back to the
      embedding dimension). ConvE here is bidirectional via two separate (same-shaped) conv towers, one
      per prediction direction, since the relation set is not augmented with explicit inverse
      relations.</td></tr>
    <tr><th>DistMult-MoS / RESCAL-MoS</th><td>The KGE-MoS mixture-of-softmaxes output layer from
      <em>"Breaking Rank Bottlenecks in Knowledge Graph Embeddings"</em> (Nayyeri et al., arXiv:2506.22271),
      applied on top of the DistMult/RESCAL hidden state h<sub>s,r</sub>: P(o|s,r) =
      &Sigma;<sub>k=1..K</sub> &pi;<sub>k</sub>(h<sub>s,r</sub>) &middot; softmax(f<sub>k</sub>(h<sub>s,r</sub>) E&#7488;),
      with K=4 components, a linear softmax gate &pi;<sub>k</sub>, and per-component projections f<sub>k</sub>
      implemented as a single shared linear layer (h_sr &rarr; K&times;dim, reshaped, tanh) rather than the
      paper's two-layer MLP per component -- a time-boxed simplification that keeps the core
      mixture-of-softmax mechanism intact. Trained with NLL loss directly against the mixture's
      log-probabilities (the paper's own regime), vs. cross-entropy-over-logits for the other 6
      models.</td></tr>
    <tr><th>Embedding dimension</th><td><code>dim=100</code> for all models. ComplEx and RotatE split
      this into 50 real + 50 imaginary components (so 100 total real numbers per entity, same as the
      others).</td></tr>
  </table>

  <h3>Training objective (identical for all 8 models)</h3>
  <table class="settings">
    <tr><th>Regime</th><td>1-vs-all ("KvsAll"/LCWA-style) softmax cross-entropy, computed independently
      for the tail direction (score every entity as a candidate tail for (h,r), target = the true tail)
      and the head direction (score every entity as a candidate head for (r,t), target = the true head),
      per training triple; the two losses are averaged. This is the regime the KGE-MoS paper itself
      trains with, and using it uniformly for all 8 models (rather than negative-sampling losses more
      typical of TransE/RotatE's original papers) is what makes the drop-in MoS output layer a literal
      drop-in replacement here, and keeps every model's comparison apples-to-apples.</td></tr>
    <tr><th>Optimizer</th><td>Adam, lr={cfg.get('lr', 'n/a')}, weight_decay={cfg.get('weight_decay', 'n/a')}</td></tr>
    <tr><th>Batch size</th><td>{cfg.get('batch_size', 'n/a')}</td></tr>
    <tr><th>Epoch budget / early stopping</th><td>up to {cfg.get('epochs', 'n/a')} epochs, validation
      filtered tail MRR checked every {cfg.get('eval_every', 'n/a')} epochs, early stopping after
      {cfg.get('patience', 'n/a')} checkpoints without improvement; the best-validation-MRR model
      checkpoint (not the final epoch) is restored before final test evaluation.</td></tr>
    <tr><th>Seed</th><td>{cfg.get('seed', 'n/a')} (single run per cell -- no repeated-seed variance
      estimate; see Limitations)</td></tr>
  </table>

  <h3>Evaluation protocol</h3>
  <table class="settings">
    <tr><th>Filtering</th><td>Standard filtered ranking: for test triple (h,r,t), every OTHER entity e for
      which (h,r,e) [tail direction] or (e,r,t) [head direction] is a known true triple in train &cup;
      valid &cup; test is masked out of the candidate scores before ranking the true entity, so a model
      is never penalized for also ranking a different, equally-correct answer highly.</td></tr>
    <tr><th>Ranking</th><td>rank = 1 + (number of remaining candidates scoring strictly higher than the
      true entity) -- ties broken optimistically.</td></tr>
    <tr><th>Metrics</th><td>MRR = mean(1/rank); Hits@k = fraction of test triples with rank &le; k, for
      k &isin; {{1, 5, 10}}. Computed separately for the head-prediction and tail-prediction directions per
      the task definition above.</td></tr>
  </table>

  <h3>Hardware &amp; software</h3>
  <table class="settings">
    <tr><th>GPU</th><td>{gpu_count} &times; {html.escape(gpu_name)}</td></tr>
    <tr><th>CPU / host</th><td>{html.escape(platform.processor() or platform.machine())},
      {os.cpu_count()} logical cores</td></tr>
    <tr><th>Software</th><td>Python {platform.python_version()}, PyTorch {torch.__version__}
      (CUDA {torch.version.cuda}), pykeen (OpenBioLink download/parsing only)</td></tr>
  </table>

  <h3>Limitations</h3>
  <ul>
    <li>Both datasets are reduced to a common ~12,000-entity / &le;60,000-triple scale for this benchmark
      (see dataset construction above); results describe these samples, not the full data03 graph (261M
      edges) or the full published OpenBioLink benchmark.</li>
    <li>Single run per (dataset, split, model) cell, single seed -- no confidence interval / variance
      across seeds.</li>
    <li>Hyperparameters (dim, lr, batch size, epoch budget) are shared across all 8 models rather than
      individually tuned per model, by design (apples-to-apples comparison under one protocol) -- absolute
      numbers should not be compared to each model's own tuned numbers in its original paper.</li>
    <li>DistMult-MoS / RESCAL-MoS use a simplified single-linear-layer f_k instead of the KGE-MoS paper's
      two-layer MLP per component (see Models above).</li>
    <li>ConvE's head-direction scoring uses a second conv tower rather than the inverse-relation trick
      common in some ConvE implementations, since this benchmark's relation set is not augmented with
      explicit inverse relations for the other 7 models either.</li>
  </ul>
</div>
</body>
</html>
"""
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        f.write(html_doc)
    print(f"Wrote {OUT_PATH} ({n_done}/{n_expected} runs)", file=sys.stderr)


if __name__ == "__main__":
    main()
