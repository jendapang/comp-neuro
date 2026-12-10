"""Live progress bar for the synthetic-null run (results/null).

    python scripts/null_progress.py            # refresh every 30 s
    python scripts/null_progress.py --once     # print once and exit

Counts finished fit JSONs (sim{j}_{M2,M3}_D*_fold{f}_seed{s}.json) against the
expected total and estimates time left from the recent completion rate, so time
spent asleep (lid closed) doesn't drag the estimate down. Standard library only.
"""
import argparse
import glob
import os
import re
import sys
import time
from datetime import datetime, timedelta

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "null")
PAT = re.compile(r"sim(\d+)_(M2|M3)_D\d+_fold(\d+)_seed(\d+)\.json$")


def snapshot():
    done = []
    for p in glob.glob(os.path.join(OUT, "sim*_fold*_seed*.json")):
        m = PAT.search(os.path.basename(p))
        if m:
            done.append((os.path.getmtime(p), int(m.group(3)), m.group(2)))
    return sorted(done)


def bar(frac, width=40):
    n = int(round(frac * width))
    return "█" * n + "░" * (width - n)


def fmt(sec):
    sec = int(max(sec, 0))
    h, r = divmod(sec, 3600)
    return f"{h}h {r // 60:02d}m" if h else f"{r // 60}m"


def render(a):
    done = snapshot()
    total = a.folds * a.datasets * a.seeds * 2
    n = len(done)
    lines = [f"Synthetic null  ({a.folds} folds × {a.datasets} datasets × 2 models × {a.seeds} seeds = {total} fits)", ""]
    lines.append(f"  overall  {bar(n / total)}  {n}/{total}  ({100 * n / total:.0f}%)")
    for f in range(a.folds):
        k = sum(1 for _, ff, _ in done if ff == f)
        per = a.datasets * a.seeds * 2
        lines.append(f"  fold {f}   {bar(k / per, 30)}  {k}/{per}")
    lines.append("")
    if n >= 2 and n < total:
        recent = done[-min(a.window, n):]
        span = recent[-1][0] - recent[0][0]
        rate = (len(recent) - 1) / span if span > 0 else 0
        if rate > 0:
            left = (total - n) / rate
            eta = datetime.now() + timedelta(seconds=left)
            lines.append(f"  ~{fmt(left)} left  (finish ≈ {eta:%a %H:%M}),  {rate * 3600:.0f} fits/hour recently")
        idle = time.time() - done[-1][0]
        if idle > 45 * 60:
            lines.append(f"  ⚠ no fit has finished in {fmt(idle)} — the run may be paused or stopped")
    elif n >= total:
        lines.append("  ✓ all null fits done")
        lines += [""] + render_refits(a)
    lines.append(f"  updated {datetime.now():%H:%M:%S}  (estimates are rough)")
    return "\n".join(lines)


def render_refits(a):
    """Stage 2: scripts.refit_null_models writes one null/models/*.pkl per (fold, dataset)."""
    total = a.folds * a.datasets
    pkls = sorted(os.path.getmtime(p) for p in glob.glob(os.path.join(OUT, "models", "sim*_M3_*.pkl")))
    logs = glob.glob(os.path.join(OUT, "refit_f*_d*.out"))
    n = len(pkls)
    lines = [f"Regime refits  (one M3 per simulated dataset = {total} refits)", ""]
    lines.append(f"  overall  {bar(min(n / total, 1))}  {n}/{total}  ({100 * n / total:.0f}%)")
    if not logs:
        lines.append("  not started yet")
    elif n >= total:
        lines.append("  ✓ all refits done — next: analyze_regimes, null_stats, make_figures, commit + push")
    elif n:
        start = min(os.stat(p).st_birthtime for p in logs)
        rate = n / max(pkls[-1] - start, 1)  # batches finish together, so use rate since start
        left = (total - n) / rate
        eta = datetime.now() + timedelta(seconds=left)
        lines.append(f"  ~{fmt(left)} left  (finish ≈ {eta:%a %H:%M})")
    else:
        lines.append("  first batch running...")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--datasets", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--window", type=int, default=48, help="recent fits used for the rate")
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.once:
        print(render(a))
        return
    try:
        while True:
            sys.stdout.write("\033[2J\033[H" + render(a) + "\n")
            sys.stdout.flush()
            time.sleep(a.every)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
