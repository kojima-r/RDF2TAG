#!/usr/bin/env python3
"""Hard safety net for long-running benchmark processes (run_data03.py):
watches THIS process's own RSS+swap usage against a ceiling set as a
fraction of the system's TOTAL RAM+swap capacity, and hard-exits the moment
it's crossed.

Why this exists: an oversized dataset (e.g. wikidata's 1.44B entities) can
make dataset-bundle loading / model allocation grow unboundedly over many
hours, eventually exhausting system memory for every other process on this
shared box -- by the time swap itself is nearly exhausted it is too late to
intervene gracefully (the box becomes barely responsive). This watchdog
catches the growth early (default: 80% of total RAM+swap) and exits
immediately instead of silently continuing to grow toward that point.

Usage: call start() once, as early as possible in the target script (before
any heavy allocation), e.g.:
    import mem_guard
    mem_guard.start(label=args.dataset)
"""
import os
import sys
import threading
import time


def _read_total_mem_swap_bytes():
    total_kb = swap_kb = 0
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemTotal:'):
                total_kb = int(line.split()[1])
            elif line.startswith('SwapTotal:'):
                swap_kb = int(line.split()[1])
    return (total_kb + swap_kb) * 1024


def _read_self_usage_bytes():
    rss_kb = swap_kb = 0
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                rss_kb = int(line.split()[1])
            elif line.startswith('VmSwap:'):
                swap_kb = int(line.split()[1])
    return (rss_kb + swap_kb) * 1024


def start(fraction=0.8, check_interval=5.0, label=""):
    """Start a daemon thread enforcing that this process's RSS+swap usage
    stays under `fraction` of total system RAM+swap capacity; hard-exits
    (os._exit, uncatchable) the instant it's exceeded. Returns the computed
    byte ceiling. Call once, early -- the watcher thread runs for the life
    of the process."""
    ceiling = int(_read_total_mem_swap_bytes() * fraction)
    tag = f"[mem_guard{(' ' + label) if label else ''}]"
    print(f"{tag} enforcing {fraction * 100:.0f}% of system RAM+swap = "
          f"{ceiling / 1e9:.1f} GB ceiling on this process's RSS+swap "
          f"(checked every {check_interval:.0f}s)", file=sys.stderr, flush=True)

    def _watch():
        while True:
            time.sleep(check_interval)
            used = _read_self_usage_bytes()
            if used > ceiling:
                sys.stderr.write(
                    f"{tag} process memory (RSS+swap) {used / 1e9:.1f} GB "
                    f"exceeded the {ceiling / 1e9:.1f} GB ceiling "
                    f"({fraction * 100:.0f}% of system RAM+swap) -- exiting "
                    f"immediately to protect the rest of the system.\n")
                sys.stderr.flush()
                os._exit(137)

    threading.Thread(target=_watch, daemon=True, name="mem-guard").start()
    return ceiling
