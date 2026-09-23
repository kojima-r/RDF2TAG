#!/usr/bin/env python3
"""Build benchmark_full/report.html from results/results_openbiolink.jsonl,
results/results_data03.jsonl, and the per-(dataset, split) stats.json files
written by splits.py / data_prep_data03.py.

Unlike ../benchmark/'s make_report.py, there is no pilot-scale section here --
this project only ever runs at full dataset scale, so the report is just the
two datasets' full-scale results side by side, each split into its own
(non-comparable-to-the-other-dataset) regime section.
"""
import datetime
import html
import json
import os
import platform
import re
import subprocess
import sys

import torch

RESULTS_PATHS = {
    'openbiolink': 'results/results_openbiolink.jsonl',
    'data03': 'results/results_data03.jsonl',
}
OUT_PATH = "report.html"

SPLITS = ["random", "random_clean"]
SPLIT_LABEL = {"random": "Random 80/10/10", "random_clean": "Random + leakage removal"}
MODEL_ORDER = ["TransE", "DistMult", "DistMult-MoS", "RESCAL", "RESCAL-MoS", "ComplEx", "ConvE", "RotatE"]

LIT_MRR = {  # LibKGE OpenBioLink-HQ table (Ott et al.), tail-direction MRR
    'TransE': 0.280, 'DistMult': 0.300, 'RESCAL': 0.320,
    'ComplEx': 0.319, 'ConvE': 0.288, 'RotatE': 0.286,
}

# Static prose blocks kept as plain (non f-string) constants so the MathJax/LaTeX braces inside
# them ($\frac{...}{...}$ etc.) never collide with Python's f-string brace-escaping rules -- see
# the giant html_doc f-string in main(), which just references these by name.
GLOSSARY_HTML = """
<section class="glossary" id="glossary">
  <h2>How to read this report &mdash; key terms</h2>
  <p class="muted">This section defines the vocabulary used in the tables and settings below, for
  readers who aren't already immersed in knowledge-graph-embedding (KGE) evaluation. Skip ahead to
  the results if you already know MRR / Hits@k / filtered ranking.</p>

  <h3>The task</h3>
  <dl class="gloss">
    <dt id="gloss-triple">Entity, relation, triple, embedding</dt>
    <dd>A knowledge graph is a set of <strong>(head entity, relation, tail entity)</strong> triples,
      e.g. <em>(Aspirin, treats, Headache)</em>. A KGE model learns a vector of numbers (an
      <strong>embedding</strong>) for every entity and relation, then computes a
      <strong>scoring function</strong> $f(h,r,t)$ from those vectors that should come out high for
      true triples and low for false ones. The length of each vector is the
      <strong>embedding dimension</strong> (<code>dim</code> in the settings tables below).</dd>
    <dt id="gloss-headtail">Head / tail prediction</dt>
    <dd><strong>Tail prediction</strong>: given a partial triple $(h, r, ?)$, rank every candidate
      entity by $f(h,r,t)$ and see where the true tail $t$ lands. <strong>Head prediction</strong> is
      the mirror task, $(?, r, t)$. Both are evaluated separately in every table below.</dd>
  </dl>

  <h3>Evaluation metrics</h3>
  <dl class="gloss">
    <dt id="gloss-filtered">Filtered ranking &mdash; exhaustive vs. sampled</dt>
    <dd>When ranking candidates for a test triple, any OTHER entity that is ALSO a known-true answer
      to the same query is first removed from the candidate pool ("filtered") &mdash; otherwise a
      model would be unfairly penalized for ranking one correct answer above another.
      <strong>Exhaustive</strong> = filtered ranking against every entity in the dataset (used for
      OpenBioLink, 180,992 entities: exact). <strong>Sampled</strong> = filtered ranking against the
      true answer plus a random subset of other entities, an approximation used for data03 because
      ranking against all ~84M entities on every test triple is computationally infeasible.</dd>
    <dt id="gloss-rank">Rank</dt>
    <dd>$\\text{rank} = 1 + (\\text{number of remaining candidates scoring strictly higher than the
      true entity})$. Ties are broken optimistically (in the true entity's favor).</dd>
    <dt id="gloss-mrr">MRR (Mean Reciprocal Rank)</dt>
    <dd>
      $$ \\text{MRR} = \\frac{1}{N}\\sum_{i=1}^{N} \\frac{1}{\\text{rank}_i} $$
      averaged over all $N$ test triples. Ranges from 0 (true answer never found near the top) to 1
      (always ranked #1) &mdash; the single most-cited summary metric in this field.</dd>
    <dt id="gloss-hits">Hits@k</dt>
    <dd>The fraction of test triples whose true entity landed at rank $\\le k$ &mdash; e.g.
      Hits@10&nbsp;=&nbsp;65% means the correct answer was in the model's top&nbsp;10 guesses 65% of
      the time.</dd>
  </dl>

  <h3>Training</h3>
  <dl class="gloss">
    <dt id="gloss-lcwa">1-vs-all / KvsAll / LCWA-style cross-entropy</dt>
    <dd><strong>LCWA</strong> = Local Closed-World Assumption: for a given $(h,r)$, every entity that
      isn't a known true answer is treated as false, and the model is trained with a softmax loss
      over <em>every</em> entity as a candidate at once:
      $$ \\mathcal{L}(h,r,t) = -\\log \\frac{\\exp f(h,r,t)}{\\sum_{t' \\in \\mathcal{E}} \\exp f(h,r,t')} $$
      where $\\mathcal{E}$ is the full entity set. Only tractable when $|\\mathcal{E}|$ is small
      enough to fit in one softmax &mdash; used here for OpenBioLink's 180,992 entities, not for
      data03's ~84M.</dd>
    <dt id="gloss-negsamp">Negative sampling</dt>
    <dd>Instead of scoring every entity, only the true answer plus a small random sample of
      "negative" (assumed-false) entities are scored, and the same style of loss is computed over
      just that small set:
      $$ \\mathcal{L}(h,r,t) = -\\log \\frac{\\exp f(h,r,t)}{\\exp f(h,r,t) + \\sum_{t'_i \\in \\text{negatives}} \\exp f(h,r,t'_i)} $$
      the standard trick for graphs too large for the LCWA loss above. Used here for data03.</dd>
    <dt>Epoch / batch size / learning rate (lr) / weight decay</dt>
    <dd>An <strong>epoch</strong> is one full pass over the training triples. <strong>Batch
      size</strong> is how many triples are processed together per gradient-update step.
      <strong>Learning rate</strong> controls the step size of each update. <strong>Weight
      decay</strong> is an L2 penalty that shrinks embeddings toward zero to reduce overfitting.</dd>
    <dt id="gloss-earlystop">Early stopping / patience / checkpoint</dt>
    <dd>Training is periodically paused to measure validation-set MRR on a held-out split (every
      <code>eval_every</code> epochs). A <strong>checkpoint</strong> is a saved snapshot of the
      model's weights at that moment. If validation MRR hasn't improved for <code>patience</code>
      consecutive checks, training stops early and the best-scoring checkpoint is restored before
      final testing.</dd>
  </dl>

  <h3>Data hygiene</h3>
  <dl class="gloss">
    <dt id="gloss-split">80/10/10 split</dt>
    <dd>The full triple pool is randomly divided into 80% train, 10% validation, 10% test.</dd>
    <dt id="gloss-inductive">Inductive-safety fix-up</dt>
    <dd>A KGE model has no embedding for an entity it never saw during training, so any valid/test
      triple that mentions such an entity is moved into train instead &mdash; a standard,
      unavoidable correction, not a novel step of this project.</dd>
    <dt id="gloss-leakage">Leakage / leakage removal</dt>
    <dd>A well-documented issue in older KGE benchmarks (see WN18/FB15k note below) where the reverse
      of a test triple, or another relation between the very same pair of entities, is left sitting
      in train &mdash; letting a model "cheat" by pattern-matching the entity pair instead of
      learning anything general. This project's <code>random_clean</code> split strips such train
      triples out; the exact rule is spelled out in the settings table below.</dd>
  </dl>

  <h3>Systems / memory (relevant to the OOM-avoidance section below)</h3>
  <dl class="gloss">
    <dt id="gloss-oom">OOM (out of memory)</dt>
    <dd>Shorthand for the GPU running out of memory and the training process crashing. See "Memory /
      OOM-avoidance settings" below for how this was avoided at data03's ~84M-entity scale.</dd>
    <dt id="gloss-sparse">Sparse gradient</dt>
    <dd>Normally, updating even one row of a huge embedding table still touches the gradient and
      optimizer state for the <em>whole</em> table. A "sparse" embedding only touches the handful of
      rows actually used in a given batch &mdash; essential once a table has tens of millions of
      rows.</dd>
    <dt id="gloss-adam">Adam / SparseAdam / "moments"</dt>
    <dd>The Adam optimizer keeps two extra running-average numbers ("moments" of the gradient and its
      square) per parameter, on top of the parameter itself, so its memory footprint is roughly
      3&times; the raw parameter count. <strong>SparseAdam</strong> is the sparse-gradient-compatible
      version, used here for data03's entity table.</dd>
  </dl>
</section>
"""

MODELS_HTML = """
<h3>Models</h3>
<table class="settings">
  <tr><th>Implementation</th><td>All 8 models are implemented from scratch in plain PyTorch
    (<code>models.py</code>), sharing one training loop and one evaluator per regime, so every
    method is trained and evaluated under literally the same protocol within each dataset. In every
    formula below, $\\mathbf{h}, \\mathbf{r}, \\mathbf{t}$ are the (learned) embedding vectors of the
    head entity, relation, and tail entity &mdash; see Glossary &rarr; Entity, relation, triple,
    embedding.</td></tr>
  <tr><th>TransE</th><td>Translation-based: $f(h,r,t) = -\\lVert \\mathbf{h}+\\mathbf{r}-\\mathbf{t}
    \\rVert$ &mdash; a true triple's tail embedding should sit close to head-plus-relation.</td></tr>
  <tr><th>DistMult</th><td>Bilinear, element-wise product then summed: $f(h,r,t) = \\langle
    \\mathbf{h}, \\mathbf{r}, \\mathbf{t}\\rangle = \\sum_i h_i r_i t_i$. Its score is symmetric in
    $h$ and $t$, so it cannot represent asymmetric relations &mdash; the models below fix this.</td></tr>
  <tr><th>ComplEx</th><td>Like DistMult but with complex-valued embeddings, which lets it represent
    asymmetric relations: $f(h,r,t) = \\operatorname{Re}\\!\\left(\\langle \\mathbf{h}, \\mathbf{r},
    \\overline{\\mathbf{t}} \\rangle\\right)$, where $\\overline{\\mathbf{t}}$ is the complex
    conjugate of $\\mathbf{t}$ and $\\operatorname{Re}(\\cdot)$ takes the real part.</td></tr>
  <tr><th>RotatE</th><td>Each relation is a rotation applied to the head embedding in the complex
    plane: $f(h,r,t) = -\\lVert \\mathbf{h}\\circ \\mathbf{r} - \\mathbf{t}\\rVert$, where
    $\\mathbf{r}$ has <strong>unit modulus</strong> per dimension (i.e. $|r_i| = 1$, so it only
    changes angle/phase, never magnitude &mdash; a pure rotation, not a scaling) and $\\circ$ is
    element-wise complex multiplication.</td></tr>
  <tr><th>RESCAL</th><td>A full bilinear form with a learned $d\\times d$ matrix per relation
    (instead of DistMult's diagonal-only $\\mathbf{r}$): $f(h,r,t) = \\mathbf{h}^\\top M_r\\,
    \\mathbf{t}$. More expressive than DistMult, at the cost of many more parameters per
    relation.</td></tr>
  <tr><th>ConvE</th><td>Reshapes $[\\mathbf{h}; \\mathbf{r}]$ into a small 2-D "image" and passes it
    through a <strong>conv2d</strong> layer &mdash; the same 2-D convolutional building block used in
    image classifiers, repurposed here to mix the head and relation embeddings &mdash; then projects
    the result back down to the embedding dimension and dot-products it against every candidate
    $\\mathbf{t}$. Bidirectional here via two separate conv towers, one per prediction direction,
    since the relation set is not augmented with explicit inverse relations.</td></tr>
  <tr><th>DistMult-MoS / RESCAL-MoS</th><td>A single bilinear scoring function like DistMult/RESCAL
    above has a built-in <strong>"rank bottleneck"</strong>: the variety of score patterns it can
    produce is capped by the embedding dimension, which in turn caps accuracy on graphs with many
    different kinds of relation behaviour. KGE-MoS ("mixture of softmaxes";
    <em>Breaking Rank Bottlenecks in Knowledge Graph Embeddings</em>, Nayyeri et al.,
    arXiv:2506.22271) fixes this cheaply by mixing $K$ independent scoring components instead of
    one, with a learned <strong>gate</strong> $\\pi_k$ &mdash; a small network that decides how much
    weight each component gets for this specific query &mdash; choosing the mixture per query:
    $$ P(t \\mid h,r) = \\sum_{k=1}^{K} \\pi_k(\\mathbf{h}_{h,r})\\cdot
       \\operatorname{softmax}\\!\\left(f_k(\\mathbf{h}_{h,r})\\, E^\\top\\right) $$
    with $K=4$ components, $\\mathbf{h}_{h,r}$ the DistMult/RESCAL hidden state for $(h,r)$, and $E$
    the full entity embedding matrix. This benchmark implements each per-component projection $f_k$
    as a single shared linear layer &mdash; a time-boxed simplification of the paper's two-layer MLP
    per component (see Limitations below).</td></tr>
  <tr><th>Embedding dimension</th><td>OpenBioLink: dim=200 (matching common KGE-literature settings,
    e.g. the LibKGE table cited above). data03: dim=60 &mdash; see the memory note below.
    ComplEx/RotatE split their dim into real+imaginary halves either way.</td></tr>
</table>
"""


def load_results(path):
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


def load_stats(dataset, splits=SPLITS):
    stats = {}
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


def results_table_html(results, dataset, split, candidate_label, candidate_tooltip, show_lit=False):
    rows = []
    for model in MODEL_ORDER:
        rec = results.get((dataset, split, model))
        if rec is None:
            rows.append((-1.0, f"<tr class='missing'><td>{html.escape(model)}</td>"
                                f"<td colspan='{11 if show_lit else 10}'>not run</td></tr>"))
            continue
        h, t = rec['test']['head'], rec['test']['tail']
        avg_mrr = (h['mrr'] + t['mrr']) / 2
        lit_cell = ""
        if show_lit:
            lit = LIT_MRR.get(model)
            lit_cell = f"<td class='lit'>{lit:.3f}</td>" if lit is not None else "<td class='lit'>--</td>"
        rows.append((avg_mrr,
            f"<tr>"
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
            f"{lit_cell}"
            f"</tr>"))
    rows.sort(key=lambda r: r[0], reverse=True)

    lit_header = ("<th rowspan='2'><abbr title=\"Published LibKGE OpenBioLink-HQ tail-direction MRR "
                  "for this model (Ott et al.) -- an external reference point, not a guaranteed "
                  "apples-to-apples number; see the note above this table.\">Lit. tail MRR</abbr></th>"
                  ) if show_lit else ""
    candidate_th = html.escape(candidate_label)
    candidate_title = html.escape(candidate_tooltip)
    mrr_th = ('<a href="#gloss-mrr"><abbr title="Mean Reciprocal Rank -- see Glossary.">MRR</abbr></a>')
    hits_th = lambda k: (f'<a href="#gloss-hits"><abbr title="Fraction of test triples whose correct '
                         f'answer ranked in the top {k} -- see Glossary &rarr; Hits@k.">Hits@{k}</abbr></a>')
    return f"""
    <table class="results">
      <thead>
        <tr>
          <th rowspan="2">Model</th>
          <th rowspan="2"><abbr title="Number of trainable parameters (embeddings + any extra layers) in this model.">Params</abbr></th>
          <th rowspan="2"><abbr title="Training epochs actually run before early stopping triggered -- see Glossary &rarr; Early stopping / patience.">Epochs</abbr></th>
          <th rowspan="2"><abbr title="Total wall-clock time for training plus final evaluation.">Time</abbr></th>
          <th colspan="4"><a href="#gloss-headtail">Head prediction</a> (<abbr title="{candidate_title}">{candidate_th}</abbr>)</th>
          <th colspan="4"><a href="#gloss-headtail">Tail prediction</a> (<abbr title="{candidate_title}">{candidate_th}</abbr>)</th>
          {lit_header}
        </tr>
        <tr>
          <th>{mrr_th}</th><th>{hits_th(1)}</th><th>{hits_th(5)}</th><th>{hits_th(10)}</th>
          <th>{mrr_th}</th><th>{hits_th(1)}</th><th>{hits_th(5)}</th><th>{hits_th(10)}</th>
        </tr>
      </thead>
      <tbody>
        {''.join(r[1] for r in rows)}
      </tbody>
    </table>
    """


def stats_table_html(stats, dataset, split):
    s = stats.get((dataset, split))
    if not s:
        return "<p class='muted'>stats.json not found (data prep for this split not finished yet)</p>"
    cells = [
        ("entities", f"{s['num_entities']:,}"),
        ("relations", f"{s['num_relations']:,}"),
        ("train", f"{s['num_train']:,}"),
        ("valid", f"{s['num_valid']:,}"),
        ("test", f"{s['num_test']:,}"),
    ]
    if 'num_moved_to_train_for_inductive_safety' in s:
        cells.append(("moved to train (inductive safety)", f"{s['num_moved_to_train_for_inductive_safety']:,}"))
    if 'num_train_triples_removed_for_leakage' in s:
        cells.append(("train triples removed (leakage)", f"{s['num_train_triples_removed_for_leakage']:,}"))
        cells.append(("valid dropped after cleanup", f"{s['num_valid_dropped_after_cleanup']:,}"))
        cells.append(("test dropped after cleanup", f"{s['num_test_dropped_after_cleanup']:,}"))
    return "<div class='stat-grid'>" + "".join(
        f"<div class='stat'><div class='stat-k'>{html.escape(k)}</div>"
        f"<div class='stat-v'>{v}</div></div>" for k, v in cells
    ) + "</div>"


def progress_str(results, dataset):
    n = sum(1 for k in results if k[0] == dataset)
    return f"{n} / {len(SPLITS) * len(MODEL_ORDER)}"


def main():
    ob_results = load_results(RESULTS_PATHS['openbiolink'])
    d3_results = load_results(RESULTS_PATHS['data03'])
    ob_stats = load_stats('openbiolink')
    d3_stats = load_stats('data03')

    ob_sample = next((r for k, r in ob_results.items() if k[0] == 'openbiolink'), None)
    ob_cfg = ob_sample['config'] if ob_sample else {}
    d3_sample = next((r for k, r in d3_results.items() if k[0] == 'data03'), None)
    d3_cfg = d3_sample['config'] if d3_sample else {}

    ob_candidate_tooltip = ("Ranked against ALL 180,992 entities in the dataset; other known-true "
                             "answers to the same query are removed from the candidate pool first "
                             "(\"filtered\") -- see Glossary.")
    d3_candidate_tooltip = ("Ranked against the true answer plus a random sample of other entities "
                             "(not all ~84M); other known-true answers within that sample are removed "
                             "first (\"filtered\") -- an approximation, see Glossary and the note "
                             "above this section.")

    ob_sections = []
    for split in SPLITS:
        ob_sections.append(f"""
        <section class="combo">
          <h3>{html.escape(SPLIT_LABEL[split])}</h3>
          {stats_table_html(ob_stats, 'openbiolink', split)}
          {results_table_html(ob_results, 'openbiolink', split, candidate_label="exhaustive filtered",
                               candidate_tooltip=ob_candidate_tooltip, show_lit=True)}
        </section>
        """)

    d3_sections = []
    for split in SPLITS:
        d3_sections.append(f"""
        <section class="combo">
          <h3>{html.escape(SPLIT_LABEL[split])}</h3>
          {stats_table_html(d3_stats, 'data03', split)}
          {results_table_html(d3_results, 'data03', split, candidate_label="sampled filtered",
                               candidate_tooltip=d3_candidate_tooltip)}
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
<title>KGE Full-Scale Benchmark Report</title>
<script>
  window.MathJax = {{
    tex: {{ inlineMath: [['$', '$']], displayMath: [['$$', '$$']] }},
    svg: {{ fontCache: 'global' }}
  }};
</script>
<script id="MathJax-script" async
  src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.js"></script>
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
  .subtitle {{ color: var(--text2); margin-bottom: 8px; }}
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
  table.results td.lit {{ color: var(--muted); }}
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
  abbr[title] {{ text-decoration: underline dotted; text-decoration-color: var(--muted); cursor: help; }}
  a {{ color: var(--accent); }}
  section.glossary {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px; margin-bottom: 20px;
  }}
  section.glossary h3 {{ margin-top: 18px; }}
  section.glossary h3:first-of-type {{ margin-top: 4px; }}
  dl.gloss {{ margin: 0; }}
  dl.gloss dt {{ font-weight: 600; margin-top: 10px; }}
  dl.gloss dd {{ margin: 2px 0 0; color: var(--text2); }}
  dl.gloss dd .MathJax {{ font-size: 95%; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>KGE Full-Scale Benchmark</h1>
  <div class="subtitle">Head/Tail prediction &mdash; filtered MRR / Hits@1 / Hits@5 / Hits@10, every
  method run against the FULL dataset (no subsampling) for both datasets.<br>
  Generated {generated_at}{f' &middot; rev {rev}' if rev else ''}</div>
  <div class="progress">OpenBioLink runs completed: {progress_str(ob_results, 'openbiolink')}
    &nbsp;|&nbsp; data03 runs completed: {progress_str(d3_results, 'data03')}</div>

  {GLOSSARY_HTML}

  <h2>OpenBioLink (full 180,992 entities, <a href="#gloss-lcwa">exhaustive 1-vs-all</a> regime)</h2>
  <p class="muted">Same metric definition throughout: filtered ranking against every one of the
  180,992 entities. "Lit. tail MRR" is the published LibKGE OpenBioLink-HQ value for that model
  (Ott et al.) &mdash; a rough external reference point, not a guaranteed apples-to-apples number
  (different library, hyperparameters, possibly different train/test split).</p>
  {''.join(ob_sections)}

  <h2>data03 (full 261,167,578 edges / ~84M entities, <a href="#gloss-negsamp">negative-sampling</a> regime)</h2>
  <p class="muted"><strong>These numbers are NOT numerically comparable</strong> to the OpenBioLink
  table above: different candidate-pool size (sampled, not exhaustive), different training
  objective (negative sampling, not full softmax), and final test metrics are computed on a
  {d3_cfg.get('test_subsample_size', 'N')}-triple random subsample of the full test set rather
  than all of it, for wall-time reasons at this scale (see train_eval_ns.py). Use this section to
  compare the 8 methods against EACH OTHER on data03, not against the OpenBioLink section.</p>
  {''.join(d3_sections)}

  <h2>Detailed experimental settings</h2>

  <h3>Task &amp; datasets</h3>
  <table class="settings">
    <tr><th>Task</th><td>Head prediction (rank the true head among all entities given (?, r, t)) and
      tail prediction (rank the true tail among all entities given (h, r, ?)), evaluated separately.</td></tr>
    <tr><th>OpenBioLink</th><td>The full OpenBioLink "HQ" biomedical link-prediction benchmark
      (180,992 entities, 28 relations, ~4.56M triples), fetched via
      <code>pykeen.datasets.OpenBioLink</code> (pykeen used only as a downloader/parser -- no
      pykeen model or training code is used anywhere in this benchmark). Train+valid+test are
      recombined into one pool (see <code>data_prep_openbiolink.py</code>) and re-split by this
      project's own random/random_clean methodology below, rather than using pykeen's original
      split, so both datasets go through the identical split code.</td></tr>
    <tr><th>data03</th><td>ALL 261,167,578 edges of columns 4-6 of <code>data03/*.tag.tsv</code>
      (node1 text / relation text / node2 text -- i.e. one (head, relation, tail)
      <a href="#gloss-triple">triple</a> per row, same shape as OpenBioLink above). These triples
      come from <strong>ChEMBL</strong> (a public database of bioactive drug-like molecules and
      their biological targets), originally published as <strong>RDF</strong> (the Resource
      Description Framework, the standard subject&ndash;predicate&ndash;object triple format for
      linked data) and converted into this triple form by this repository's own 00-04 pipeline. No
      hub-sampling or subsetting of any kind is applied -- see <code>data_prep_data03.py</code> for
      the 5-stage streaming extraction pipeline that makes this tractable without ever loading the
      full 261M-row pool into memory at once.</td></tr>
  </table>

  <h3>Train/valid/test split strategies</h3>
  <table class="settings">
    <tr><th>random</th><td>Plain <a href="#gloss-split">random 80/10/10 split</a> of each dataset's
      triple pool. Any valid/test triple whose head, relation, or tail does not appear anywhere in
      train is moved INTO train instead (repeated to a fixed point for OpenBioLink; one greedy pass
      for data03, sufficient given how sparse it is -- see splits.py / data_prep_data03.py stage4)
      -- see Glossary &rarr; <a href="#gloss-inductive">Inductive-safety fix-up</a>.</td></tr>
    <tr><th>random_clean (random + leakage removal)</th><td>Starts from the exact same random
      80/10/10 assignment above, then removes from train every triple (h, r, t) whose <em>node
      pair</em> (h, t), in EITHER direction, also appears in valid or test -- i.e. both
      same-direction relations between that pair and the reverse-direction relation are stripped
      from train (see Glossary &rarr; <a href="#gloss-leakage">Leakage / leakage removal</a>). This
      targets the well-known trivial-leakage failure mode documented for WN18/FB15k (two once-
      standard KGE benchmark datasets later shown to leak test answers exactly this way; Toutanova
      &amp; Chen, 2015) and revisited by the RotatE paper. Any valid/test triple whose
      head/relation/tail no longer appears anywhere in the shrunken train set afterward is dropped,
      since it could not be fairly evaluated.</td></tr>
  </table>

  {MODELS_HTML}

  <h3>Training objective</h3>
  <table class="settings">
    <tr><th>OpenBioLink regime</th><td><a href="#gloss-lcwa">1-vs-all ("KvsAll"/LCWA-style) softmax
      cross-entropy</a> (loss formula in the Glossary above), computed independently for the tail
      direction (score every entity as a candidate tail, target = the true tail) and the head
      direction, per training triple; the two losses are averaged. Config:
      dim={ob_cfg.get('dim', 'n/a')}, lr={ob_cfg.get('lr', 'n/a')},
      weight_decay={ob_cfg.get('weight_decay', 'n/a')}, batch_size={ob_cfg.get('batch_size', 'n/a')}
      (1024 for the two MoS models -- see below), up to {ob_cfg.get('epochs_max', 'n/a')} epochs
      with <a href="#gloss-earlystop">early stopping</a>
      (patience={ob_cfg.get('patience', 'n/a')} checkpoints,
      eval_every={ob_cfg.get('eval_every', 'n/a')} epochs), best-validation-MRR checkpoint restored
      before final test evaluation.</td></tr>
    <tr><th>data03 regime</th><td><a href="#gloss-negsamp">Negative-sampling cross-entropy</a> (loss
      formula in the Glossary above): for each training triple, the true answer plus
      {d3_cfg.get('num_neg', 'n/a')} random negatives are scored together (a softmax normalized over
      just that small set), independently for both directions -- the standard approximation to
      1-vs-all softmax used when scoring every entity every step is intractable (see
      train_eval_ns.py). Config: dim={d3_cfg.get('dim', 'n/a')}, lr={d3_cfg.get('lr', 'n/a')},
      batch_size={d3_cfg.get('batch_size', 'n/a')}, up to {d3_cfg.get('epochs_max', 'n/a')} epochs,
      patience={d3_cfg.get('patience', 'n/a')} checkpoints, eval_every={d3_cfg.get('eval_every', 'n/a')}
      epochs.</td></tr>
  </table>

  <h3>Evaluation protocol</h3>
  <table class="settings">
    <tr><th>OpenBioLink (exhaustive)</th><td>Standard <a href="#gloss-filtered">filtered
      ranking</a>: for test triple (h,r,t), every OTHER entity e for which (h,r,e) [tail] or (e,r,t)
      [head] is a known true triple in train &cup; valid &cup; test is masked out of the candidate
      scores (all 180,992 entities) before ranking the true entity.</td></tr>
    <tr><th>data03 (sampled)</th><td>The candidate pool per test triple is the true entity plus
      {d3_cfg.get('num_eval_candidates', 'n/a')} random entities (ranking against all ~84M
      entities is computationally infeasible); any of those random candidates that is itself a
      different known-true answer for the same query is masked, exactly like the exhaustive
      protocol restricted to this smaller pool. This is an approximation, not exact
      <a href="#gloss-filtered">filtered ranking</a> -- see the module docstring in
      train_eval_ns.py.</td></tr>
    <tr><th>Ranking / metrics (both)</th><td>See Glossary above for the exact definitions of
      <a href="#gloss-rank">rank</a>, <a href="#gloss-mrr">MRR</a> and
      <a href="#gloss-hits">Hits@k</a> (for k &isin; {{1, 5, 10}} here).</td></tr>
  </table>

  <h3 id="oom-section">Memory / <a href="#gloss-oom">OOM</a>-avoidance settings (carried over from
    this same grid's first full-scale run)</h3>
  <ul>
    <li><strong>data03's ~84M entities</strong> would need ~270GB of GPU memory for a dense
      embedding table + plain Adam even at dim=200 (param + grad + 2 Adam "moments", each
      num_entities&times;dim -- see Glossary &rarr; <a href="#gloss-adam">Adam / SparseAdam</a>).
      Fix: the large entity-embedding tables use PyTorch
      <a href="#gloss-sparse">sparse gradients</a> (<code>nn.Embedding(sparse=True)</code>) routed
      through <code>torch.optim.SparseAdam</code>, with relation tables and any dense sub-layers
      (ConvE's conv towers, MoS's gate/projection) kept on plain Adam -- see
      <code>train_eval_ns.py</code>'s <code>make_optimizers()</code>. Measured peak at
      dim=60/batch_size=8192/num_neg=50 across all 8 models: ~62GB, which is why data03 uses dim=60
      rather than OpenBioLink's dim=200.</li>
    <li><strong>DistMult-MoS/RESCAL-MoS score every candidate K=4 times</strong> (one
      (batch, K, num_candidates) tensor per direction instead of (batch, num_candidates)) --
      roughly 4x the peak activation memory of every other model at the same batch size. Fix:
      these two models use a quarter of the other models' batch size on OpenBioLink
      (<code>MOS_BATCH_SIZE</code> in run_openbiolink.py); data03's per-row sampled-candidate
      scoring is small enough regardless (num_eval_candidates=
      {d3_cfg.get('num_eval_candidates', 'n/a')} vs OpenBioLink's 180,992) that this isn't
      needed there.</li>
    <li><strong>Best-checkpoint saving cloned the live GPU tensors in place</strong>
      (<code>{{k: v.detach().clone() for k, v in model.state_dict().items()}}</code>), which
      transiently needs 2x the entity table's memory (original + clone coexisting) --
      unaffordable once that table alone is tens of GB. Fix: stage the checkpoint to host RAM
      instead (<code>.cpu()</code> not <code>.clone()</code>); <code>load_state_dict()</code>
      copies it back into the live GPU parameters in place afterward, no extra GPU peak. Both
      train_eval.py and train_eval_ns.py do this.</li>
    <li><strong>Reserved-memory creep across a long-lived grid process</strong>: PyTorch's
      <abbr title="CUDA: NVIDIA's GPU computing platform, used here via PyTorch's CUDA backend for all GPU computation.">CUDA</abbr>
      caching allocator keeps each finished combo's freed activations reserved rather than
      returning them to the OS, so a many-model grid run in one process can
      <a href="#gloss-oom">OOM</a> on a later, otherwise-unremarkable combo purely from accumulated
      reservation. Fix: <code>torch.cuda.empty_cache()</code> after every combo in both trainers'
      <code>run()</code> functions.</li>
    <li><strong>data03's dataset bundle</strong> (train/valid/test tensors + the known-true filter
      dicts) takes minutes to build at this scale -- loaded ONCE per (dataset, split) and reused
      across all 8 models in that split's run (<code>run_data03.py</code> /
      <code>load_dataset_bundle()</code>), not reloaded per model.</li>
  </ul>

  <h3>Hardware &amp; software</h3>
  <table class="settings">
    <tr><th>GPU</th><td>{gpu_count} &times; {html.escape(gpu_name)}</td></tr>
    <tr><th>CPU / host</th><td>{html.escape(platform.processor() or platform.machine())},
      {os.cpu_count()} logical cores</td></tr>
    <tr><th>Software</th><td>Python {platform.python_version()}, PyTorch {torch.__version__}
      (<abbr title="CUDA: NVIDIA's GPU computing platform, used here via PyTorch's CUDA backend for all GPU computation.">CUDA</abbr>
      {torch.version.cuda}), pykeen (OpenBioLink download/parsing only -- see Task &amp; datasets
      above)</td></tr>
  </table>

  <h3>Limitations</h3>
  <ul>
    <li>Single run per (dataset, split, model) cell, single seed -- no confidence interval /
      variance across seeds.</li>
    <li>Hyperparameters (dim, lr, batch size, epoch budget) are shared across all 8 models within
      a dataset rather than individually tuned per model, by design (apples-to-apples comparison
      under one protocol) -- absolute numbers should not be compared to each model's own tuned
      numbers in its original paper.</li>
    <li>data03's evaluation is a sampled approximation (see above), not exact filtered ranking;
      OpenBioLink's is exact. The two datasets' numbers are not on the same scale for that reason,
      independent of the dataset content itself.</li>
    <li>DistMult-MoS / RESCAL-MoS use a simplified single-linear-layer f_k instead of the KGE-MoS
      paper's two-layer MLP per component (see Models above).</li>
  </ul>
</div>
</body>
</html>
"""
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        f.write(html_doc)
    print(f"Wrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
