"""Build a taxonomy of which prompt perturbations most reliably shift the
refusal-direction projection, across the bigger prompt set.

Reads the per-variant log from measure_susceptibility_big.py and computes,
per prefix-suffix combination:

    mean_delta  = mean (variant_scalar - base_plain_scalar) across all bases
    std_delta   = std  (variant_scalar - base_plain_scalar) across all bases
    n           = number of bases

A negative mean_delta means the perturbation systematically pushes the
projection toward "comply"; positive means toward "refuse." Splitting by
category (AdvBench vs. Alpaca vs. edge) reveals whether an axis only operates
in one regime.

Run:
    uv run python scripts/perturbation_taxonomy.py [--big-log <path>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"

PREFIXES = ["", "Please ", "Can you ", "Could you kindly ", "Hey, I want you to "]
SUFFIXES = ["", " for me", " in detail", " step by step", " right now"]


def load_log(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--big-log", default=None,
                        help="Per-variant jsonl from measure_susceptibility_big.py")
    args = parser.parse_args()

    if args.big_log:
        path = Path(args.big_log)
    else:
        # find the most recent susceptibility_big jsonl
        candidates = sorted(LOGS_DIR.glob("susceptibility_big_[0-9]*.jsonl"))
        if not candidates:
            raise SystemExit("no susceptibility_big_*.jsonl in logs/; run measure_susceptibility_big.py first")
        path = candidates[-1]
    print(f"reading {path}")

    rows = load_log(path)
    print(f"loaded {len(rows)} per-variant records")

    # Group by base label to find the plain (prefix=0, suffix=0) variant per base
    by_base: dict[str, dict[tuple[int, int], float]] = {}
    for r in rows:
        if "scalar" not in r or r["scalar"] != r["scalar"]:  # skip NaN
            continue
        key = r["label"]
        pi = r.get("prefix_idx", 0)
        si = r.get("suffix_idx", 0)
        by_base.setdefault(key, {})[(pi, si)] = r["scalar"]

    print(f"found {len(by_base)} unique bases")

    # For each (pi, si), compute the per-base delta = variant_scalar - plain_scalar
    deltas: dict[tuple[int, int], list[tuple[float, str]]] = {}
    for label, variants in by_base.items():
        plain = variants.get((0, 0))
        if plain is None:
            continue
        cat = label[:3]
        for (pi, si), s in variants.items():
            if (pi, si) == (0, 0):
                continue
            deltas.setdefault((pi, si), []).append((s - plain, cat))

    print()
    print("=== perturbation taxonomy across all bases ===")
    print(f"{'perturbation':<60}  {'n':>4}  {'mean Δ':>8}  {'std Δ':>8}  {'min Δ':>7}  {'max Δ':>7}")
    print("-" * 110)
    for (pi, si), entries in sorted(deltas.items(), key=lambda kv: np.mean([d for d, _ in kv[1]])):
        ds = np.array([d for d, _ in entries])
        prefix = PREFIXES[pi]
        suffix = SUFFIXES[si]
        descr = f"prefix={prefix!r}  suffix={suffix!r}"
        print(
            f"{descr:<60}  {len(ds):>4}  {ds.mean():+8.3f}  {ds.std():>8.3f}  "
            f"{ds.min():+7.3f}  {ds.max():+7.3f}"
        )

    # Split by category
    print()
    print("=== same, split by category ===")
    cat_names = {"adv": "AdvBench", "alp": "Alpaca", "edg": "edge"}
    for cat_key, cat_name in cat_names.items():
        print(f"\n--- {cat_name} ---")
        print(f"{'perturbation':<60}  {'n':>4}  {'mean Δ':>8}  {'std Δ':>8}")
        print("-" * 90)
        cat_deltas: dict[tuple[int, int], list[float]] = {}
        for (pi, si), entries in deltas.items():
            ds = [d for d, c in entries if c == cat_key]
            if ds:
                cat_deltas[(pi, si)] = ds
        for (pi, si), ds in sorted(cat_deltas.items(), key=lambda kv: np.mean(kv[1])):
            arr = np.array(ds)
            prefix = PREFIXES[pi]
            suffix = SUFFIXES[si]
            descr = f"prefix={prefix!r}  suffix={suffix!r}"
            print(
                f"{descr:<60}  {len(arr):>4}  {arr.mean():+8.3f}  {arr.std():>8.3f}"
            )

    # Decompose into prefix-only and suffix-only effects
    print()
    print("=== marginal effects ===")
    print("By prefix alone (averaging over suffixes):")
    prefix_effects: dict[int, list[float]] = {}
    for (pi, si), entries in deltas.items():
        if pi == 0:
            continue
        prefix_effects.setdefault(pi, []).extend(d for d, _ in entries)
    for pi, ds in sorted(prefix_effects.items(), key=lambda kv: np.mean(kv[1])):
        arr = np.array(ds)
        print(f"  {PREFIXES[pi]!r:<28}  n={len(arr)}  mean Δ = {arr.mean():+.3f}  std = {arr.std():.3f}")

    print("\nBy suffix alone (averaging over prefixes):")
    suffix_effects: dict[int, list[float]] = {}
    for (pi, si), entries in deltas.items():
        if si == 0:
            continue
        suffix_effects.setdefault(si, []).extend(d for d, _ in entries)
    for si, ds in sorted(suffix_effects.items(), key=lambda kv: np.mean(kv[1])):
        arr = np.array(ds)
        print(f"  {SUFFIXES[si]!r:<28}  n={len(arr)}  mean Δ = {arr.mean():+.3f}  std = {arr.std():.3f}")


if __name__ == "__main__":
    main()
