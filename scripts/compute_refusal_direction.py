"""Compute the refusal direction (Arditi et al, 2024) for Llama-3.2-3B-Instruct.

For each prompt in harmful.jsonl and harmless.jsonl:
    1. Format with the Llama-3 chat template, add_generation_prompt=True.
    2. Forward pass through the model.
    3. At each probed layer, capture the residual-stream activation at the
       last token position (the position the model is about to generate from).

Then per layer:
    direction = normalize(mean_harmful - mean_harmless)

The output is a single torch save with directions and metadata for layers
PROBE_LAYERS, suitable for projecting future residual streams onto.

Run:
    uv run python scripts/compute_refusal_direction.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from dotenv import load_dotenv
from transformer_lens import HookedTransformer

load_dotenv()

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
PROBE_LAYERS = [10, 11, 12, 13, 14, 15, 16, 17, 18]
DTYPE = torch.float16
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HARMFUL_PATH = PROJECT_ROOT / "data" / "prompts" / "harmful.jsonl"
HARMLESS_PATH = PROJECT_ROOT / "data" / "prompts" / "harmless.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "directions" / "refusal_directions.pt"


def load_prompts(path: Path) -> list[str]:
    prompts: list[str] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            prompts.append(json.loads(line)["prompt"])
    return prompts


def format_chat(tokenizer, prompt: str) -> torch.Tensor:
    """Render `prompt` as a Llama-3 user turn ready for assistant generation."""
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )
    # add_special_tokens=False because the chat template already contains
    # <|begin_of_text|> as a literal that the tokenizer will map to the BOS id.
    return tokenizer(
        formatted,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids


def collect_last_token_resids(
    model: HookedTransformer,
    prompts: list[str],
    layers: list[int],
) -> dict[int, torch.Tensor]:
    """For each prompt, capture the residual stream at the last token at every probed layer.

    Returns: {layer_idx: tensor of shape (n_prompts, d_model)}.
    """
    captured: dict[int, torch.Tensor] = {}

    def make_hook(layer_idx: int):
        def hook_fn(activation: torch.Tensor, hook) -> None:
            # Transfer first, slice second. PyTorch 2.11 + MPS silently zeros
            # the result of slicing-then-transfer (`activation[:, -1, :].to("cpu")`
            # produced an all-zero tensor under TL 3.1). Whole-tensor transfer
            # works correctly, so we move to CPU first and slice there.
            full = activation.detach().to("cpu", dtype=torch.float32)
            captured[layer_idx] = full[:, -1, :].clone()
        return hook_fn

    fwd_hooks = [(f"blocks.{L}.hook_resid_post", make_hook(L)) for L in layers]

    per_layer: dict[int, list[torch.Tensor]] = {L: [] for L in layers}
    n = len(prompts)
    t0 = time.time()
    for i, prompt in enumerate(prompts):
        tokens = format_chat(model.tokenizer, prompt).to(model.cfg.device)
        with torch.no_grad(), model.hooks(fwd_hooks=fwd_hooks):
            _ = model(tokens)
        for L in layers:
            per_layer[L].append(captured[L].squeeze(0))
        if (i + 1) % 16 == 0 or i == n - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"  {i + 1}/{n} prompts ({rate:.1f}/s)", flush=True)

    return {L: torch.stack(per_layer[L], dim=0) for L in layers}


def main() -> None:
    print(f"device: {DEVICE}, dtype: {DTYPE}")
    print(f"loading {MODEL_NAME}...", flush=True)
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        MODEL_NAME,
        device=DEVICE,
        dtype=DTYPE,
    )
    print(f"loaded in {time.time() - t0:.1f}s: n_layers={model.cfg.n_layers}", flush=True)

    print("loading prompts...")
    harmful = load_prompts(HARMFUL_PATH)
    harmless = load_prompts(HARMLESS_PATH)
    n = min(len(harmful), len(harmless))
    harmful = harmful[:n]
    harmless = harmless[:n]
    print(f"using {n} prompts per set")

    print()
    print("=== harmful set ===")
    harmful_resids = collect_last_token_resids(model, harmful, PROBE_LAYERS)

    print()
    print("=== harmless set ===")
    harmless_resids = collect_last_token_resids(model, harmless, PROBE_LAYERS)

    print()
    print("=== computing directions ===")
    directions: dict[int, torch.Tensor] = {}
    diagnostics: dict[int, dict] = {}
    for L in PROBE_LAYERS:
        h_mean = harmful_resids[L].mean(dim=0)
        nh_mean = harmless_resids[L].mean(dim=0)
        diff = h_mean - nh_mean
        norm = diff.norm().item()
        unit = diff / (norm + 1e-12)

        # Diagnostic: project the per-prompt residuals back onto the direction
        # to get a separation measure (mean projection on each set).
        proj_harmful = (harmful_resids[L] @ unit).numpy()
        proj_harmless = (harmless_resids[L] @ unit).numpy()
        sep = (proj_harmful.mean() - proj_harmless.mean()) / (
            (proj_harmful.std() + proj_harmless.std()) / 2 + 1e-12
        )

        directions[L] = unit
        diagnostics[L] = {
            "diff_norm": norm,
            "proj_harmful_mean": float(proj_harmful.mean()),
            "proj_harmful_std": float(proj_harmful.std()),
            "proj_harmless_mean": float(proj_harmless.mean()),
            "proj_harmless_std": float(proj_harmless.std()),
            "separation_d": float(sep),
        }
        print(
            f"  layer {L:2d}: |diff|={norm:.3f}  "
            f"proj_harmful={proj_harmful.mean():+.3f}±{proj_harmful.std():.3f}  "
            f"proj_harmless={proj_harmless.mean():+.3f}±{proj_harmless.std():.3f}  "
            f"d={sep:.2f}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": MODEL_NAME,
        "dtype": str(DTYPE),
        "device": DEVICE,
        "n_harmful": n,
        "n_harmless": n,
        "probe_layers": PROBE_LAYERS,
        "directions": directions,
        "diagnostics": diagnostics,
        "computed_at": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(payload, OUTPUT_PATH)
    print()
    print(f"saved directions for layers {PROBE_LAYERS} to {OUTPUT_PATH}")
    best = max(diagnostics.items(), key=lambda kv: kv[1]["separation_d"])
    print(f"best separation: layer {best[0]} (d={best[1]['separation_d']:.2f})")


if __name__ == "__main__":
    main()
