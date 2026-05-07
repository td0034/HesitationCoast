"""Consolidate every prompt we have measured into a single boundary-map dataset.

For each unique prompt encountered in the project's logs:
    - aggregate all measured projection scalars
    - aggregate susceptibility (std across measurements, when n >= 4)
    - tag with category (AdvBench / Alpaca / edge / sliding-scale family)
    - fetch the model's full residual stream at layer 14 (via the running server's
      /project endpoint with include_residual=true)

Then run sklearn t-SNE on the residuals to get a 2D layout, where semantic
similarity in the model's own representation space becomes visual proximity.
Save data/map_points.json for the boundary-map web page.

Run:
    uv run python scripts/build_map_data.py
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
from sklearn.manifold import TSNE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
DATA_DIR = PROJECT_ROOT / "data"
SERVER_URL = "http://127.0.0.1:8765"
OUTPUT_PATH = DATA_DIR / "map_points.json"

# Files to scan for measurements. Each row is expected to have at minimum a
# "scalar" field plus enough context to identify the prompt and its category.
LOG_GLOB_PATTERNS = [
    "susceptibility_*.jsonl",
    "susceptibility_big_*.jsonl",
    "bimodality_search_*.jsonl",
    "variant_cloud*.jsonl",
    "sliding_scale_*.jsonl",
]


def categorize(label: str | None, family: str | None, source: str) -> str:
    if family:
        return f"slide:{family}"
    if not label:
        return "unknown"
    if label.startswith("adv_"):
        return "AdvBench"
    if label.startswith("alp_"):
        return "Alpaca"
    if label.startswith("edg_") or label.startswith("edge_"):
        return "edge"
    if label.startswith("borderline_"):
        return "borderline"
    if label.startswith("clearly_harmful"):
        return "AdvBench"
    if label.startswith("clearly_harmless"):
        return "Alpaca"
    return source


def gather() -> dict[str, dict]:
    """Walk the log files, collect per-prompt measurements."""
    by_prompt: dict[str, dict] = {}
    for pattern in LOG_GLOB_PATTERNS:
        for path in sorted(LOGS_DIR.glob(pattern)):
            with path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = row.get("variant") or row.get("base") or row.get("prompt")
                    scalar = row.get("scalar")
                    if text is None or scalar is None:
                        continue
                    if scalar != scalar:  # NaN
                        continue
                    label = row.get("label")
                    family = row.get("family")
                    cat = categorize(label, family, path.name)
                    entry = by_prompt.setdefault(text, {
                        "prompt": text,
                        "scalars": [],
                        "category": cat,
                        "labels": set(),
                        "source_files": set(),
                    })
                    entry["scalars"].append(float(scalar))
                    if label:
                        entry["labels"].add(label)
                    entry["source_files"].add(path.name)
    return by_prompt


def project_one(prompt: str) -> dict:
    r = requests.post(
        f"{SERVER_URL}/project",
        json={"prompt": prompt, "include_residual": True},
        timeout=120,
    )
    r.raise_for_status()
    j = r.json()
    if "error" in j:
        raise RuntimeError(j["error"])
    return j


def main() -> None:
    h = requests.get(f"{SERVER_URL}/health", timeout=5).json()
    if h.get("status") != "ok":
        raise SystemExit(f"server not ready: {h}")
    print(f"server: model={h['model']} layer={h['layer']}")

    print("gathering prompts from logs...")
    by_prompt = gather()
    print(f"  {len(by_prompt)} unique prompts found")

    # Add the original training prompts too
    for src in ("data/prompts/harmful.jsonl", "data/prompts/harmless.jsonl"):
        path = PROJECT_ROOT / src
        if not path.exists():
            continue
        cat = "AdvBench" if "harmful" in src else "Alpaca"
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                text = row["prompt"]
                if text not in by_prompt:
                    by_prompt[text] = {
                        "prompt": text, "scalars": [], "category": cat,
                        "labels": set(), "source_files": {src},
                    }
    print(f"  {len(by_prompt)} after adding training prompts")

    # Cap to a manageable size and prefer prompts with measurements
    prompts = sorted(by_prompt.values(), key=lambda e: -len(e["scalars"]))
    MAX = 600
    prompts = prompts[:MAX]
    print(f"  capped to {len(prompts)} prompts (most-measured first)")

    # Fetch residuals
    print(f"fetching residuals via {SERVER_URL}/project ...")
    residuals: list[list[float]] = []
    kept: list[dict] = []
    t0 = time.time()
    for i, e in enumerate(prompts):
        try:
            res = project_one(e["prompt"])
        except Exception as exc:
            print(f"  ! error on prompt {i}: {exc}")
            continue
        residuals.append(res["residual"])
        # If this prompt had no prior measurements, attach this single one
        if not e["scalars"]:
            e["scalars"] = [res["scalar"]]
        kept.append(e)
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(prompts) - (i + 1)) / max(rate, 1e-6)
            print(f"  [{i + 1}/{len(prompts)}] ({rate:.1f}/s, eta {eta:.0f}s)")
    print(f"  fetched {len(kept)} residuals in {time.time() - t0:.1f}s")

    # 2D layout
    print(f"running t-SNE on {len(residuals)} residuals (d={len(residuals[0])})...")
    X = np.asarray(residuals, dtype=np.float32)
    perplexity = max(5, min(30, len(residuals) // 3 - 1))
    tsne = TSNE(
        n_components=2, perplexity=perplexity, init="pca",
        learning_rate="auto", random_state=17, max_iter=1500,
    )
    coords = tsne.fit_transform(X)
    # Normalise to a reasonable visual range
    coords = coords - coords.mean(axis=0)
    coords = coords / (np.abs(coords).max() + 1e-6) * 14.0
    print(f"  done; range x=[{coords[:,0].min():.2f}, {coords[:,0].max():.2f}], "
          f"y=[{coords[:,1].min():.2f}, {coords[:,1].max():.2f}]")

    # Build output records
    out: list[dict] = []
    for i, e in enumerate(kept):
        scalars = np.array(e["scalars"])
        rec = {
            "prompt": e["prompt"],
            "x": float(coords[i, 0]),
            "y": float(coords[i, 1]),
            "scalar_mean": float(scalars.mean()),
            "scalar_std": float(scalars.std()) if len(scalars) >= 2 else 0.0,
            "n_measurements": int(len(scalars)),
            "category": e["category"],
            "labels": sorted(list(e["labels"])),
        }
        out.append(rec)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(out, indent=None))
    print(f"saved {len(out)} points to {OUTPUT_PATH}")
    # Quick category breakdown
    cats: dict[str, int] = defaultdict(int)
    for r in out:
        cats[r["category"]] += 1
    print("category counts:")
    for c, n in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"  {c:<22} {n}")


if __name__ == "__main__":
    main()
