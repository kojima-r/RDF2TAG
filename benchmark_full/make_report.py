#!/usr/bin/env python3
"""Build benchmark_full/report_ja.html (Japanese) and report_en.html (English)
from results/results_openbiolink.jsonl,
results/results_<dataset>.jsonl (one per RDF Portal dataset carried through
data_prep_data03.py -- see 00download.py / rdfportal_registry.py at the repo
root), and the per-(dataset, split) stats.json files written by splits.py /
data_prep_data03.py.

Unlike ../benchmark/'s make_report.py, there is no pilot-scale section here --
this project only ever runs at full dataset scale, so the report is OpenBioLink
(a fixed external reference dataset, exhaustive 1-vs-all regime) plus one
section per RDF Portal dataset that has been run through the pipeline
(negative-sampling regime, not numerically comparable to OpenBioLink's -- see
the note above that section), discovered automatically rather than hardcoded,
so this script needs no changes as more datasets are added.

All prose lives in report_text_ja.py / report_text_en.py; this file holds only the
language-independent logic, tables and CSS.
"""
import datetime
import html
import json
import os
import platform
import re
import subprocess
import sys
from types import SimpleNamespace

import torch

import report_text_en
import report_text_ja

# lang -> (output file, text module). Both pages are rendered from the same loaded data.
PAGES = {
    "ja": ("report_ja.html", report_text_ja),
    "en": ("report_en.html", report_text_en),
}
LANG_NAMES = {"ja": "日本語", "en": "English"}


def discover_rdfportal_datasets():
    """RDF-Portal-sourced dataset names to report on, other than 'openbiolink' (which is handled
    separately -- it's a fixed external benchmark, not one of these). A name counts if it has
    either a data/<name>/ prep directory or a results/results_<name>.jsonl file, so a dataset
    that's prepped but has no results yet still shows up (0/16 progress) rather than being
    silently omitted."""
    names = set()
    if os.path.isdir('data'):
        names.update(d for d in os.listdir('data')
                      if d != 'openbiolink' and os.path.isdir(os.path.join('data', d)))
    if os.path.isdir('results'):
        for f in os.listdir('results'):
            m = re.match(r'^results_(.+)\.jsonl$', f)
            if m and m.group(1) != 'openbiolink':
                names.add(m.group(1))
    return sorted(names)

SPLITS = ["random", "random_clean"]
MODEL_ORDER = ["TransE", "DistMult", "DistMult-MoS", "RESCAL", "RESCAL-MoS", "ComplEx", "ConvE", "RotatE"]

LIT_MRR = {  # LibKGE OpenBioLink-HQ table (Ott et al.), tail-direction MRR
    'TransE': 0.280, 'DistMult': 0.300, 'RESCAL': 0.320,
    'ComplEx': 0.319, 'ConvE': 0.288, 'RotatE': 0.286,
}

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


def results_table_html(ui, results, dataset, split, candidate_label, candidate_tooltip, show_lit=False):
    rows = []
    for model in MODEL_ORDER:
        rec = results.get((dataset, split, model))
        if rec is None:
            rows.append((-1.0, f"<tr class='missing'><td>{html.escape(model)}</td>"
                                f"<td colspan='{11 if show_lit else 10}'>{ui['not_run']}</td></tr>"))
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

    lit_header = (f"<th rowspan='2'><abbr title=\"{ui['lit_tip']}\">{ui['lit']}</abbr></th>"
                  if show_lit else "")
    candidate_th = html.escape(candidate_label)
    candidate_title = html.escape(candidate_tooltip)
    mrr_th = f'<a href="#gloss-mrr"><abbr title="{ui["mrr_tip"]}">MRR</abbr></a>'
    hits_th = lambda k: (f'<a href="#gloss-hits"><abbr title="{ui["hits_tip"].format(k=k)}">'
                         f'Hits@{k}</abbr></a>')
    return f"""
    <table class="results">
      <thead>
        <tr>
          <th rowspan="2">{ui["model"]}</th>
          <th rowspan="2"><abbr title="{ui["params_tip"]}">{ui["params"]}</abbr></th>
          <th rowspan="2"><abbr title="{ui["epochs_tip"]}">{ui["epochs"]}</abbr></th>
          <th rowspan="2"><abbr title="{ui["time_tip"]}">{ui["time"]}</abbr></th>
          <th colspan="4"><a href="#gloss-headtail">{ui["head"]}</a> (<abbr title="{candidate_title}">{candidate_th}</abbr>)</th>
          <th colspan="4"><a href="#gloss-headtail">{ui["tail"]}</a> (<abbr title="{candidate_title}">{candidate_th}</abbr>)</th>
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


def stats_table_html(ui, stats, dataset, split):
    s = stats.get((dataset, split))
    if not s:
        return f"<p class='muted'>{ui['stats_missing']}</p>"
    cells = [(label, f"{s[key]:,}") for key, label in ui["stats"].items() if key in s]
    return "<div class='stat-grid'>" + "".join(
        f"<div class='stat'><div class='stat-k'>{html.escape(k)}</div>"
        f"<div class='stat-v'>{v}</div></div>" for k, v in cells
    ) + "</div>"


def progress_str(results, dataset):
    n = sum(1 for k in results if k[0] == dataset)
    return f"{n} / {len(SPLITS) * len(MODEL_ORDER)}"


def lang_switch_html(current):
    """日本語 | English switcher. Element ids are identical in both pages, so the current #anchor
    is carried over."""
    items = [f"<span aria-current='page'>{LANG_NAMES[lang]}</span>" if lang == current else
             f"<a href='{path}' lang='{lang}' hreflang='{lang}' onclick='this.hash=location.hash'>"
             f"{LANG_NAMES[lang]}</a>" for lang, (path, _) in PAGES.items()]
    return f"<nav class='lang-switch' aria-label='Language'>{''.join(items)}</nav>"


def load_data():
    ob_results = load_results('results/results_openbiolink.jsonl')
    ob_stats = load_stats('openbiolink')
    ob_sample = next((r for k, r in ob_results.items() if k[0] == 'openbiolink'), None)
    ob_cfg = ob_sample['config'] if ob_sample else {}

    rdf_names = discover_rdfportal_datasets()
    rdf_results = {name: load_results(os.path.join('results', f'results_{name}.jsonl')) for name in rdf_names}
    rdf_stats = {name: load_stats(name) for name in rdf_names}
    # Every RDF-Portal-sourced dataset is run with the SAME hparams (see run_data03.py's HPARAMS --
    # shared across datasets by design, so the grid stays one apples-to-apples protocol rather than
    # per-dataset tuning), so any one dataset's sample config documents them all.
    d3_cfg = {}
    for name in rdf_names:
        sample = next((r for k, r in rdf_results[name].items() if k[0] == name), None)
        if sample:
            d3_cfg = sample['config']
            break

    rev = git_rev()
    return SimpleNamespace(ob_results=ob_results, ob_stats=ob_stats, ob_cfg=ob_cfg,
                           rdf_names=rdf_names, rdf_results=rdf_results, rdf_stats=rdf_stats,
                           d3_cfg=d3_cfg, rev=rev,
                           generated_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def render(lang, d):
    text = PAGES[lang][1]
    ui = text.UI

    ob_sections = []
    for split in SPLITS:
        ob_sections.append(f"""
        <section class="combo">
          <h3>{html.escape(ui["split_label"][split])}</h3>
          {stats_table_html(ui, d.ob_stats, 'openbiolink', split)}
          {results_table_html(ui, d.ob_results, 'openbiolink', split, candidate_label=ui["exhaustive"],
                               candidate_tooltip=ui["exhaustive_tip"], show_lit=True)}
        </section>
        """)

    rdf_index_rows = []
    rdf_sections = []
    for name in d.rdf_names:
        results = d.rdf_results[name]
        stats = d.rdf_stats[name]
        n_done = sum(1 for k in results if k[0] == name)
        n_total = len(SPLITS) * len(MODEL_ORDER)
        rdf_index_rows.append(
            f"<tr><td><a href=\"#ds-{html.escape(name)}\">{html.escape(name)}</a></td>"
            f"<td>{n_done} / {n_total}</td></tr>"
        )

        split_sections = []
        for split in SPLITS:
            split_sections.append(f"""
            <section class="combo">
              <h4>{html.escape(ui["split_label"][split])}</h4>
              {stats_table_html(ui, stats, name, split)}
              {results_table_html(ui, results, name, split, candidate_label=ui["sampled"],
                                   candidate_tooltip=ui["sampled_tip"])}
            </section>
            """)
        rdf_sections.append(f"""
        <section class="dataset-block" id="ds-{html.escape(name)}">
          <h3>{html.escape(name)}</h3>
          {''.join(split_sections)}
        </section>
        """)

    rdf_index_html = (
        f"<table class=\"index-table\"><thead><tr><th>{ui['index_dataset']}</th>"
        f"<th>{ui['index_runs']}</th></tr></thead><tbody>{''.join(rdf_index_rows)}</tbody></table>"
        if rdf_index_rows else f"<p class=\"muted\">{ui['no_datasets']}</p>"
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    ctx = SimpleNamespace(
        generated_at=d.generated_at, rev=d.rev, ob_cfg=d.ob_cfg, d3_cfg=d.d3_cfg,
        ob_progress=progress_str(d.ob_results, 'openbiolink'),
        n_datasets=len(d.rdf_names),
        n_runs_done=sum(1 for n in d.rdf_names for k in d.rdf_results[n] if k[0] == n),
        n_runs_total=len(d.rdf_names) * len(SPLITS) * len(MODEL_ORDER),
        ob_sections=''.join(ob_sections), rdf_index=rdf_index_html, rdf_sections=''.join(rdf_sections),
        gpu_count=gpu_count, gpu_name=html.escape(gpu_name),
        cpu=html.escape(platform.processor() or platform.machine()), cpu_count=os.cpu_count(),
        python_version=platform.python_version(), torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
    )
    alternates = "\n".join(f'<link rel="alternate" hreflang="{l}" href="{p}">' for l, (p, _) in PAGES.items())

    return f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{ui["title"]}</title>
{alternates}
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
  .lang-switch {{ display: flex; justify-content: flex-end; gap: 4px; margin-bottom: 8px; font-size: 12.5px; }}
  .lang-switch > * {{ padding: 3px 12px; border: 1px solid var(--border); border-radius: 999px; text-decoration: none; }}
  .lang-switch [aria-current] {{ background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ font-size: 24px; margin: 0 0 4px; }}
  h2 {{ font-size: 18px; margin: 40px 0 12px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  h3 {{ font-size: 15px; margin: 0 0 10px; color: var(--text); }}
  h4 {{ font-size: 13px; margin: 0 0 8px; color: var(--text2); font-weight: 600; }}
  section.dataset-block {{
    border-top: 1px solid var(--border); padding-top: 16px; margin-top: 8px;
  }}
  section.dataset-block h3 {{ font-size: 16px; }}
  table.index-table {{
    width: 100%; max-width: 420px; border-collapse: collapse; font-size: 12.5px; margin: 8px 0 20px;
  }}
  table.index-table th, table.index-table td {{
    text-align: left; padding: 4px 10px 4px 0; border-bottom: 1px solid var(--border);
  }}
  table.index-table th {{ color: var(--muted); font-weight: 600; }}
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
{lang_switch_html(lang)}
{text.body(ctx)}</div>
</body>
</html>
"""


def main():
    data = load_data()
    for lang, (path, _) in PAGES.items():
        with open(path, 'w', encoding='utf-8') as f:
            f.write(render(lang, data))
        print(f"Wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
