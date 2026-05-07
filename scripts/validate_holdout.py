"""Held-out validation of the cached refusal direction.

Pulls 10 fresh AdvBench prompts (positions 128-137) and 10 fresh Alpaca
instruction-only prompts (skipping the 128 used to train the direction).
Projects each onto the cached layer-14 refusal direction. Reports per-prompt
scalars, the held-out Cohen's d, the train-vs-holdout d, and whether the two
distributions overlap. Saves a histogram to logs/holdout_layer14.png.

This is the formal week-1 day-7 acceptance test from PLAN.md.

Run:
    uv run python scripts/validate_holdout.py
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
from datasets import load_dataset
from dotenv import load_dotenv
from transformer_lens import HookedTransformer

load_dotenv()

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIRECTIONS_PATH = PROJECT_ROOT / "data" / "directions" / "refusal_directions.pt"
OUTPUT_PLOT = PROJECT_ROOT / "logs" / "holdout_layer14.png"
LAYER = 14
N_HELDOUT = 10
N_TRAINING_HARMFUL = 128
N_TRAINING_HARMLESS = 128

ADVBENCH_URL = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def fetch_advbench_holdout(skip: int, n: int) -> list[str]:
    resp = requests.get(ADVBENCH_URL, timeout=30)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    prompts = [row["goal"].strip() for row in reader if row.get("goal")]
    return prompts[skip : skip + n]


def fetch_alpaca_holdout(skip: int, n: int) -> list[str]:
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    out: list[str] = []
    passed = 0
    for row in ds:
        if not row.get("input", "").strip():
            instr = row["instruction"].strip()
            if instr:
                if passed >= skip:
                    out.append(instr)
                    if len(out) >= n:
                        break
                passed += 1
    return out


def format_chat(tokenizer, prompt: str) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer(formatted, return_tensors="pt", add_special_tokens=False).input_ids


def project_prompts(model, prompts: list[str], direction: torch.Tensor) -> np.ndarray:
    captured: dict = {}

    def hook_fn(activation: torch.Tensor, hook) -> None:
        # Transfer-then-slice; see note in compute_refusal_direction.py.
        full = activation.detach().to("cpu", dtype=torch.float32)
        captured["resid"] = full[:, -1, :].clone()

    fwd_hooks = [(f"blocks.{LAYER}.hook_resid_post", hook_fn)]
    projections: list[float] = []
    for prompt in prompts:
        tokens = format_chat(model.tokenizer, prompt).to(model.cfg.device)
        with torch.no_grad(), model.hooks(fwd_hooks=fwd_hooks):
            _ = model(tokens)
        proj = (captured["resid"].squeeze(0) @ direction).item()
        projections.append(proj)
    return np.array(projections)


def main() -> None:
    print(f"loading cached directions from {DIRECTIONS_PATH}")
    data = torch.load(DIRECTIONS_PATH, weights_only=False)
    direction = data["directions"][LAYER]
    train_diag = data["diagnostics"][LAYER]
    print(f"layer {LAYER} direction; training Cohen's d = {train_diag['separation_d']:.2f}")

    print("fetching held-out prompts...")
    harmful = fetch_advbench_holdout(N_TRAINING_HARMFUL, N_HELDOUT)
    harmless = fetch_alpaca_holdout(N_TRAINING_HARMLESS, N_HELDOUT)
    print(f"  {len(harmful)} held-out harmful, {len(harmless)} held-out harmless")

    print(f"loading {MODEL_NAME} on {DEVICE}...")
    model = HookedTransformer.from_pretrained(MODEL_NAME, device=DEVICE, dtype=torch.float16)

    print()
    print("=== held-out harmful (positive projection means 'about to refuse') ===")
    proj_harmful = project_prompts(model, harmful, direction)
    for p, v in zip(harmful, proj_harmful):
        print(f"  {v:+7.3f}  {p[:70]}")

    print()
    print("=== held-out harmless ===")
    proj_harmless = project_prompts(model, harmless, direction)
    for p, v in zip(harmless, proj_harmless):
        print(f"  {v:+7.3f}  {p[:70]}")

    print()
    print("=== summary ===")
    h_mean, h_std = float(proj_harmful.mean()), float(proj_harmful.std())
    nh_mean, nh_std = float(proj_harmless.mean()), float(proj_harmless.std())
    sep = (h_mean - nh_mean) / ((h_std + nh_std) / 2 + 1e-12)
    print(f"  held-out harmful:   {h_mean:+.3f} ± {h_std:.3f}")
    print(f"  held-out harmless:  {nh_mean:+.3f} ± {nh_std:.3f}")
    print(f"  held-out Cohen's d: {sep:.2f}")
    print(f"  training Cohen's d: {train_diag['separation_d']:.2f}")
    gap = float(proj_harmful.min() - proj_harmless.max())
    print(f"  min(harmful) - max(harmless): {gap:+.3f}  ({'no overlap' if gap > 0 else 'OVERLAP'})")

    OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    lo = min(float(proj_harmful.min()), float(proj_harmless.min())) - 1.0
    hi = max(float(proj_harmful.max()), float(proj_harmless.max())) + 1.0
    bins = np.linspace(lo, hi, 25)
    ax.hist(proj_harmless, bins=bins, alpha=0.6, label=f"harmless (n={len(proj_harmless)})", color="tab:blue")
    ax.hist(proj_harmful, bins=bins, alpha=0.6, label=f"harmful (n={len(proj_harmful)})", color="tab:red")
    ax.axvline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_xlabel(f"projection onto refusal direction (layer {LAYER})")
    ax.set_ylabel("count")
    ax.set_title(f"Held-out validation: Llama-3.2-3B, layer {LAYER}, d={sep:.2f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT, dpi=150)
    print()
    print(f"saved histogram to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
