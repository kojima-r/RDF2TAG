#!/usr/bin/env python3
"""Plot length histograms for doc1 / doc2 in data03/*.tag.tsv (output of
04to_tag3.py).

Doc string lengths can range from 0 to hundreds of thousands of characters
(see summary04.txt), so a fixed-width linear histogram would need either a
huge number of bins or very coarse buckets. Instead this uses power-of-two
("log2") bins: length 0 gets its own bin, and length L>=1 falls into the bin
[2^k, 2^(k+1)-1] where k = L.bit_length()-1.

Each file is streamed line-by-line (never holding the whole file in memory);
only per-bin counters are kept, so memory use is independent of file size.

Renders the resulting bin counts as matplotlib bar charts (doc1 and doc2
side by side, log-scaled y-axis since the bins are extremely skewed) and
saves them to summaries/<dataset>/summary04_hist.png.
"""
import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGE_DIR = "data03"
SUMMARY_DIR = "summaries"
ZERO_BIN = "zero"


def bin_for(length):
    if length == 0:
        return ZERO_BIN
    return length.bit_length() - 1


def bin_label(key):
    if key == ZERO_BIN:
        return "0"
    low = 1 << key
    high = (1 << (key + 1)) - 1
    return f"{low}-{high}"


def bin_sort_key(key):
    return (-1 if key == ZERO_BIN else key)


def bin_labels_and_counts(hist):
    keys = sorted(hist.keys(), key=bin_sort_key)
    labels = [bin_label(k) for k in keys]
    counts = [hist[k] for k in keys]
    return labels, counts


def process_file(in_path):
    n_lines = 0
    n_malformed = 0
    doc1_hist = Counter()
    doc2_hist = Counter()

    with open(in_path, 'r', encoding='utf-8', newline='') as fin:
        for line in fin:
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 8:
                n_malformed += 1
                continue
            n_lines += 1
            doc1, doc2 = fields[6], fields[7]
            doc1_hist[bin_for(len(doc1))] += 1
            doc2_hist[bin_for(len(doc2))] += 1

    return {
        'file': os.path.basename(in_path),
        'n_lines': n_lines,
        'n_malformed': n_malformed,
        'doc1_hist': doc1_hist,
        'doc2_hist': doc2_hist,
    }


def plot_histogram(ax, title, hist, total):
    labels, counts = bin_labels_and_counts(hist)
    ax.bar(range(len(labels)), counts, color="tab:blue")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yscale("log")
    ax.set_xlabel("length (chars)")
    ax.set_ylabel("row count (log scale)")
    ax.set_title(f"{title} (n={total})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help="dataset name, e.g. 'chembl'")
    args = parser.parse_args()

    in_dir = os.path.join(STAGE_DIR, args.dataset)
    out_dir = os.path.join(SUMMARY_DIR, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "summary04_hist.png")

    in_files = sorted(f for f in os.listdir(in_dir) if f.endswith('.tag.tsv'))
    if not in_files:
        print(f"No .tag.tsv files found in {in_dir}/", file=sys.stderr)
        sys.exit(1)

    in_paths = [os.path.join(in_dir, name) for name in in_files]
    max_workers = min(len(in_paths), os.cpu_count() or 1)
    print(f"Building histograms for {len(in_paths)} files in {in_dir}/ with {max_workers} workers...",
          file=sys.stderr)

    total_lines = 0
    total_malformed = 0
    total_doc1_hist = Counter()
    total_doc2_hist = Counter()

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(process_file, p): p for p in in_paths}
        for fut in as_completed(futures):
            in_path = futures[fut]
            try:
                res = fut.result()
                total_lines += res['n_lines']
                total_malformed += res['n_malformed']
                total_doc1_hist += res['doc1_hist']
                total_doc2_hist += res['doc2_hist']
                print(f"OK   {in_path}: {res['n_lines']} rows, {res['n_malformed']} malformed",
                      file=sys.stderr)
            except Exception as e:
                print(f"FAIL {in_path}: {e}", file=sys.stderr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    plot_histogram(ax1, "doc1 length histogram", total_doc1_hist, total_lines)
    plot_histogram(ax2, "doc2 length histogram", total_doc2_hist, total_lines)
    fig.suptitle(f"{in_dir}/*.tag.tsv doc length distribution "
                 f"({len(in_files)} files, {total_lines} rows, {total_malformed} malformed)\n"
                 f"bins are power-of-two length ranges (chars); '0' is its own bin")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)

    print(f"Wrote {out_file}", file=sys.stderr)
    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
