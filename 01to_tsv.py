#!/usr/bin/env python3
"""Convert N-Triples (*.nt.gz) files in data00/ into 6-column TSV files in data01/.

Each output line has 6 tab-separated columns:
    1. node1 type   (URI | BLANK | LITERAL)
    2. relation type (always URI, per RDF)
    3. node2 type   (URI | BLANK | LITERAL)
    4. node1 text
    5. relation text
    6. node2 text

Files are streamed line-by-line (gzip decompression + parsing) so the whole
input is never held in memory at once. Multiple input files are processed in
parallel worker processes for large-scale execution.
"""
import gzip
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

IN_DIR = "data00"
OUT_DIR = "data01"

_ESCAPE_RE = re.compile(r'\\(u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|.)', re.DOTALL)
_ECHAR_MAP = {
    't': '\t', 'b': '\b', 'n': '\n', 'r': '\r', 'f': '\f',
    '"': '"', "'": "'", '\\': '\\',
}


def _decode_escapes(raw, is_literal):
    def _sub(m):
        g = m.group(1)
        if g[0] == 'u':
            return chr(int(g[1:5], 16))
        if g[0] == 'U':
            return chr(int(g[1:9], 16))
        if is_literal:
            return _ECHAR_MAP.get(g, g)
        return g
    if '\\' not in raw:
        return raw
    return _ESCAPE_RE.sub(_sub, raw)


def _tsv_escape(s):
    return (s.replace('\\', '\\\\')
             .replace('\t', '\\t')
             .replace('\n', '\\n')
             .replace('\r', '\\r'))


class NTriplesParseError(ValueError):
    pass


def _skip_ws(s, pos):
    n = len(s)
    while pos < n and s[pos] in ' \t':
        pos += 1
    return pos


def _parse_term(s, pos):
    pos = _skip_ws(s, pos)
    if pos >= len(s):
        raise NTriplesParseError("unexpected end of line")
    c = s[pos]
    if c == '<':
        end = s.index('>', pos + 1)
        raw = s[pos + 1:end]
        text = _decode_escapes(raw, is_literal=False)
        return ('URI', text), end + 1
    if s.startswith('_:', pos):
        end = pos + 2
        n = len(s)
        while end < n and s[end] not in ' \t':
            end += 1
        return ('BLANK', s[pos + 2:end]), end
    if c == '"':
        i = pos + 1
        n = len(s)
        while True:
            if s[i] == '\\':
                i += 2
                continue
            if s[i] == '"':
                break
            i += 1
        raw = s[pos + 1:i]
        text = _decode_escapes(raw, is_literal=True)
        end = i + 1
        if s.startswith('^^', end):
            close = s.index('>', end + 2)
            end = close + 1
        elif end < n and s[end] == '@':
            j = end + 1
            while j < n and (s[j].isalnum() or s[j] == '-'):
                j += 1
            end = j
        return ('LITERAL', text), end
    raise NTriplesParseError(f"unrecognized term at position {pos}: {s[pos:pos + 30]!r}")


def parse_ntriples_line(line):
    line = line.strip()
    if not line or line.startswith('#'):
        return None
    (t1, v1), pos = _parse_term(line, 0)
    (t2, v2), pos = _parse_term(line, pos)
    (t3, v3), pos = _parse_term(line, pos)
    return (t1, v1), (t2, v2), (t3, v3)


def convert_file(in_path, out_path):
    n_lines = 0
    n_errors = 0
    with gzip.open(in_path, 'rt', encoding='utf-8', errors='replace', newline='') as fin, \
            open(out_path, 'w', encoding='utf-8', newline='') as fout:
        for lineno, line in enumerate(fin, 1):
            try:
                parsed = parse_ntriples_line(line)
            except Exception as e:
                n_errors += 1
                print(f"[{in_path}:{lineno}] parse error: {e}", file=sys.stderr)
                continue
            if parsed is None:
                continue
            (t1, v1), (t2, v2), (t3, v3) = parsed
            n_lines += 1
            fout.write('\t'.join((
                t1, t2, t3,
                _tsv_escape(v1), _tsv_escape(v2), _tsv_escape(v3),
            )))
            fout.write('\n')
    return in_path, n_lines, n_errors


def out_name_for(in_name):
    base = in_name
    if base.endswith('.nt.gz'):
        base = base[:-len('.nt.gz')]
    elif base.endswith('.gz'):
        base = base[:-len('.gz')]
    return base + '.tsv'


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    in_files = sorted(
        f for f in os.listdir(IN_DIR)
        if f.endswith('.nt.gz')
    )
    if not in_files:
        print(f"No .nt.gz files found in {IN_DIR}/", file=sys.stderr)
        sys.exit(1)

    jobs = []
    for name in in_files:
        in_path = os.path.join(IN_DIR, name)
        out_path = os.path.join(OUT_DIR, out_name_for(name))
        jobs.append((in_path, out_path))

    max_workers = min(len(jobs), os.cpu_count() or 1)
    print(f"Converting {len(jobs)} files with {max_workers} workers...", file=sys.stderr)

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(convert_file, in_path, out_path): in_path
            for in_path, out_path in jobs
        }
        for fut in as_completed(futures):
            in_path = futures[fut]
            try:
                path, n_lines, n_errors = fut.result()
                print(f"OK   {path}: {n_lines} lines written, {n_errors} errors", file=sys.stderr)
            except Exception as e:
                print(f"FAIL {in_path}: {e}", file=sys.stderr)

    print("Done.", file=sys.stderr)


if __name__ == "__main__":
    main()
