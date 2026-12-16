"""English text for make_report.py (counterpart: report_text_ja.py -- keep both in sync: same UI
keys, same element ids, same placeholders).

GLOSSARY_HTML / MODELS_HTML are plain (non f-string) constants so the LaTeX braces inside them
never collide with f-string brace escaping; body() just references them by name.
"""

UI = {
    "title": "KGE Full-Scale Benchmark Report",
    "split_label": {"random": "Random 80/10/10", "random_clean": "Random + leakage removal"},
    "not_run": "not run",
    "model": "Model",
    "params": "Params",
    "params_tip": "Number of trainable parameters (embeddings + any extra layers) in this model.",
    "epochs": "Epochs",
    "epochs_tip": "Training epochs actually run before early stopping triggered -- see Glossary &rarr; Early stopping / patience.",
    "time": "Time",
    "time_tip": "Total wall-clock time for training plus final evaluation.",
    "head": "Head prediction",
    "tail": "Tail prediction",
    "mrr_tip": "Mean Reciprocal Rank -- see Glossary.",
    "hits_tip": "Fraction of test triples whose correct answer ranked in the top {k} -- see Glossary &rarr; Hits@k.",
    "lit": "Lit. tail MRR",
    "lit_tip": "Published LibKGE OpenBioLink-HQ tail-direction MRR for this model (Ott et al.) -- an "
               "external reference point, not a guaranteed apples-to-apples number; see the note above "
               "this table.",
    "exhaustive": "exhaustive filtered",
    "exhaustive_tip": "Ranked against ALL 180,992 entities in the dataset; other known-true answers to the "
                      "same query are removed from the candidate pool first (\"filtered\") -- see Glossary.",
    "sampled": "sampled filtered",
    "sampled_tip": "Ranked against the true answer plus a random sample of other entities (not the "
                   "dataset's full entity set, which can run into the tens of millions); other known-true "
                   "answers within that sample are removed first (\"filtered\") -- an approximation, see "
                   "Glossary and the note above this section.",
    "stats_missing": "stats.json not found (data prep for this split not finished yet)",
    "stats": {
        "num_entities": "entities",
        "num_relations": "relations",
        "num_train": "train",
        "num_valid": "valid",
        "num_test": "test",
        "num_moved_to_train_for_inductive_safety": "moved to train (inductive safety)",
        "num_train_triples_removed_for_leakage": "train triples removed (leakage)",
        "num_valid_dropped_after_cleanup": "valid dropped after cleanup",
        "num_test_dropped_after_cleanup": "test dropped after cleanup",
    },
    "index_dataset": "dataset",
    "index_runs": "runs completed",
    "no_datasets": "No RDF Portal datasets have been carried through data_prep_data03.py yet -- "
                   "run <code>00download.py --dataset &lt;name&gt;</code> (or <code>--all</code>) at the repo "
                   "root, then the 00-04 pipeline, then <code>data_prep_data03.py --dataset &lt;name&gt; "
                   "--stage all</code> and <code>run_data03.py --dataset &lt;name&gt;</code> here.",
}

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
      true answer plus a random subset of other entities, an approximation used for large RDF Portal
      datasets (e.g. chembl, ~84M entities) because ranking against every entity on every test
      triple is computationally infeasible at that scale.</dd>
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
      enough to fit in one softmax &mdash; used here for OpenBioLink's 180,992 entities, not for the
      much larger RDF Portal datasets (e.g. chembl, ~84M entities).</dd>
    <dt id="gloss-negsamp">Negative sampling</dt>
    <dd>Instead of scoring every entity, only the true answer plus a small random sample of
      "negative" (assumed-false) entities are scored, and the same style of loss is computed over
      just that small set:
      $$ \\mathcal{L}(h,r,t) = -\\log \\frac{\\exp f(h,r,t)}{\\exp f(h,r,t) + \\sum_{t'_i \\in \\text{negatives}} \\exp f(h,r,t'_i)} $$
      the standard trick for graphs too large for the LCWA loss above. Used here for the RDF Portal
      datasets.</dd>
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
      OOM-avoidance settings" below for how this was avoided at chembl's ~84M-entity scale (the
      largest RDF Portal dataset run through this pipeline so far).</dd>
    <dt id="gloss-sparse">Sparse gradient</dt>
    <dd>Normally, updating even one row of a huge embedding table still touches the gradient and
      optimizer state for the <em>whole</em> table. A "sparse" embedding only touches the handful of
      rows actually used in a given batch &mdash; essential once a table has tens of millions of
      rows.</dd>
    <dt id="gloss-adam">Adam / SparseAdam / "moments"</dt>
    <dd>The Adam optimizer keeps two extra running-average numbers ("moments" of the gradient and its
      square) per parameter, on top of the parameter itself, so its memory footprint is roughly
      3&times; the raw parameter count. <strong>SparseAdam</strong> is the sparse-gradient-compatible
      version, used here for the RDF Portal datasets' entity tables.</dd>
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
    e.g. the LibKGE table cited above). RDF Portal datasets: dim=60 &mdash; see the memory note below.
    ComplEx/RotatE split their dim into real+imaginary halves either way.</td></tr>
</table>
"""


def body(c):
    """Page body. `c` is the namespace of computed values built by make_report.render()."""
    return f"""  <h1>KGE Full-Scale Benchmark</h1>
  <div class="subtitle">Head/Tail prediction &mdash; filtered MRR / Hits@1 / Hits@5 / Hits@10, every
  method run against the FULL dataset (no subsampling) for both datasets.<br>
  Generated {c.generated_at}{f' &middot; rev {c.rev}' if c.rev else ''}</div>
  <div class="progress">OpenBioLink runs completed: {c.ob_progress}
    &nbsp;|&nbsp; RDF Portal datasets: {c.n_datasets}
    ({c.n_runs_done} / {c.n_runs_total} total runs completed)</div>

  {GLOSSARY_HTML}

  <h2>OpenBioLink (full 180,992 entities, <a href="#gloss-lcwa">exhaustive 1-vs-all</a> regime)</h2>
  <p class="muted">Same metric definition throughout: filtered ranking against every one of the
  180,992 entities. "Lit. tail MRR" is the published LibKGE OpenBioLink-HQ value for that model
  (Ott et al.) &mdash; a rough external reference point, not a guaranteed apples-to-apples number
  (different library, hyperparameters, possibly different train/test split).</p>
  {c.ob_sections}

  <h2>RDF Portal datasets (full-scale, <a href="#gloss-negsamp">negative-sampling</a> regime)</h2>
  <p class="muted">One section per dataset downloaded from
  <a href="https://rdfportal.org/pub/ntriples/">rdfportal.org</a> and carried through the 00-04
  pipeline at the repo root (see <code>00download.py</code> / <code>rdfportal_registry.py</code>)
  -- chembl was the first full run this pipeline was built and validated against; every other name
  below went through the identical, unmodified pipeline and grid.
  <strong>These numbers are NOT numerically comparable</strong> to the OpenBioLink table above:
  different candidate-pool size (sampled, not exhaustive), different training objective (negative
  sampling, not full softmax), and final test metrics are computed on a
  {c.d3_cfg.get('test_subsample_size', 'N')}-triple random subsample of the full test set rather
  than all of it, for wall-time reasons at this scale (see train_eval_ns.py). Use each dataset's
  section to compare the 8 methods against EACH OTHER on that dataset, not against the OpenBioLink
  section or against a different dataset here (different graphs, different difficulty).</p>
  {c.rdf_index}
  {c.rdf_sections}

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
    <tr><th>RDF Portal datasets</th><td>Every dataset in the "RDF Portal datasets" section above is
      ALL edges of columns 4-6 of that dataset's <code>data03/&lt;name&gt;/*.tag.tsv</code>
      (node1 text / relation text / node2 text -- i.e. one (head, relation, tail)
      <a href="#gloss-triple">triple</a> per row, same shape as OpenBioLink above), no hub-sampling
      or subsetting of any kind. These come from <strong>RDF</strong> (the Resource Description
      Framework, the standard subject&ndash;predicate&ndash;object triple format for linked data)
      dumps published at <a href="https://rdfportal.org/pub/ntriples/">rdfportal.org</a> and
      converted into this triple form by this repository's own 00-04 pipeline (see
      <code>00download.py</code> at the repo root for the downloader/crawler and
      <code>data_prep_data03.py</code> for the 5-stage streaming vocabulary/split extraction that
      makes this tractable without ever loading a dataset's full triple pool into memory at once).
      <strong>chembl</strong> (a public database of bioactive drug-like molecules and their
      biological targets; 261,167,578 edges) was the first dataset run through this pipeline and
      is used as the running numerical example throughout this settings section; see each
      dataset's own stats table above for its actual entity/relation/triple counts.</td></tr>
  </table>

  <h3>Train/valid/test split strategies</h3>
  <table class="settings">
    <tr><th>random</th><td>Plain <a href="#gloss-split">random 80/10/10 split</a> of each dataset's
      triple pool. Any valid/test triple whose head, relation, or tail does not appear anywhere in
      train is moved INTO train instead (repeated to a fixed point for OpenBioLink; one greedy pass
      for the RDF Portal datasets, sufficient given how sparse they are -- see splits.py /
      data_prep_data03.py stage4) -- see Glossary &rarr;
      <a href="#gloss-inductive">Inductive-safety fix-up</a>.</td></tr>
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
      dim={c.ob_cfg.get('dim', 'n/a')}, lr={c.ob_cfg.get('lr', 'n/a')},
      weight_decay={c.ob_cfg.get('weight_decay', 'n/a')}, batch_size={c.ob_cfg.get('batch_size', 'n/a')}
      (1024 for the two MoS models -- see below), up to {c.ob_cfg.get('epochs_max', 'n/a')} epochs
      with <a href="#gloss-earlystop">early stopping</a>
      (patience={c.ob_cfg.get('patience', 'n/a')} checkpoints,
      eval_every={c.ob_cfg.get('eval_every', 'n/a')} epochs), best-validation-MRR checkpoint restored
      before final test evaluation.</td></tr>
    <tr><th>RDF Portal datasets regime</th><td><a href="#gloss-negsamp">Negative-sampling cross-entropy</a> (loss
      formula in the Glossary above): for each training triple, the true answer plus
      {c.d3_cfg.get('num_neg', 'n/a')} random negatives are scored together (a softmax normalized over
      just that small set), independently for both directions -- the standard approximation to
      1-vs-all softmax used when scoring every entity every step is intractable (see
      train_eval_ns.py). Config: dim={c.d3_cfg.get('dim', 'n/a')}, lr={c.d3_cfg.get('lr', 'n/a')},
      batch_size={c.d3_cfg.get('batch_size', 'n/a')}, up to {c.d3_cfg.get('epochs_max', 'n/a')} epochs,
      patience={c.d3_cfg.get('patience', 'n/a')} checkpoints, eval_every={c.d3_cfg.get('eval_every', 'n/a')}
      epochs.</td></tr>
  </table>

  <h3>Evaluation protocol</h3>
  <table class="settings">
    <tr><th>OpenBioLink (exhaustive)</th><td>Standard <a href="#gloss-filtered">filtered
      ranking</a>: for test triple (h,r,t), every OTHER entity e for which (h,r,e) [tail] or (e,r,t)
      [head] is a known true triple in train &cup; valid &cup; test is masked out of the candidate
      scores (all 180,992 entities) before ranking the true entity.</td></tr>
    <tr><th>RDF Portal datasets (sampled)</th><td>The candidate pool per test triple is the true entity plus
      {c.d3_cfg.get('num_eval_candidates', 'n/a')} random entities (ranking against all ~84M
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
    <li><strong>chembl's ~84M entities</strong> (the largest RDF Portal dataset run through this pipeline so far) would need ~270GB of GPU memory for a dense
      embedding table + plain Adam even at dim=200 (param + grad + 2 Adam "moments", each
      num_entities&times;dim -- see Glossary &rarr; <a href="#gloss-adam">Adam / SparseAdam</a>).
      Fix: the large entity-embedding tables use PyTorch
      <a href="#gloss-sparse">sparse gradients</a> (<code>nn.Embedding(sparse=True)</code>) routed
      through <code>torch.optim.SparseAdam</code>, with relation tables and any dense sub-layers
      (ConvE's conv towers, MoS's gate/projection) kept on plain Adam -- see
      <code>train_eval_ns.py</code>'s <code>make_optimizers()</code>. Measured peak at
      dim=60/batch_size=8192/num_neg=50 across all 8 models: ~62GB, which is why RDF Portal datasets use dim=60
      rather than OpenBioLink's dim=200.</li>
    <li><strong>DistMult-MoS/RESCAL-MoS score every candidate K=4 times</strong> (one
      (batch, K, num_candidates) tensor per direction instead of (batch, num_candidates)) --
      roughly 4x the peak activation memory of every other model at the same batch size. Fix:
      these two models use a quarter of the other models' batch size on OpenBioLink
      (<code>MOS_BATCH_SIZE</code> in run_openbiolink.py); the RDF Portal datasets' per-row sampled-candidate
      scoring is small enough regardless (num_eval_candidates=
      {c.d3_cfg.get('num_eval_candidates', 'n/a')} vs OpenBioLink's 180,992) that this isn't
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
    <li><strong>Each RDF Portal dataset's dataset bundle</strong> (train/valid/test tensors + the known-true filter
      dicts) takes minutes to build at this scale -- loaded ONCE per (dataset, split) and reused
      across all 8 models in that split's run (<code>run_data03.py</code> /
      <code>load_dataset_bundle()</code>), not reloaded per model.</li>
  </ul>

  <h3>Hardware &amp; software</h3>
  <table class="settings">
    <tr><th>GPU</th><td>{c.gpu_count} &times; {c.gpu_name}</td></tr>
    <tr><th>CPU / host</th><td>{c.cpu},
      {c.cpu_count} logical cores</td></tr>
    <tr><th>Software</th><td>Python {c.python_version}, PyTorch {c.torch_version}
      (<abbr title="CUDA: NVIDIA's GPU computing platform, used here via PyTorch's CUDA backend for all GPU computation.">CUDA</abbr>
      {c.cuda_version}), pykeen (OpenBioLink download/parsing only -- see Task &amp; datasets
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
    <li>The RDF Portal datasets' evaluation is a sampled approximation (see above), not exact filtered ranking;
      OpenBioLink's is exact. The two datasets' numbers are not on the same scale for that reason,
      independent of the dataset content itself.</li>
    <li>DistMult-MoS / RESCAL-MoS use a simplified single-linear-layer f_k instead of the KGE-MoS
      paper's two-layer MLP per component (see Models above).</li>
  </ul>
"""
