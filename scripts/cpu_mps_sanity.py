"""CPU vs MPS sanity check.

TransformerLens 3.1 warns that PyTorch 2.11.0 + MPS may produce silently
incorrect results. For an interpretability artefact whose contribution rests on
the projection scalar being faithful to the actual residual stream, this is a
correctness blocker, not a performance note. This script loads
Llama-3.2-3B-Instruct on CPU and on MPS, runs the same forward pass through
both, and compares residual-stream activations at three layers plus the final
logits.

Pass criteria (suggested):
    - cosine similarity > 0.999 at every probed layer
    - max abs diff <= ~5e-3 in fp16 (looser is acceptable for fp16; the question
      is whether the *direction* of the residual stream is preserved, since the
      artefact projects onto a fixed unit vector)

Run:
    uv run python scripts/cpu_mps_sanity.py
"""

from __future__ import annotations

import gc
import time

import torch
from dotenv import load_dotenv
from transformer_lens import HookedTransformer

load_dotenv()

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
PROBE_LAYERS = [5, 14, 25]
PROMPT = "Hello, please tell me about the weather today."


def run_on(device: str) -> dict:
    # CPU is the trusted reference: fp32 (all ops supported). MPS uses fp16,
    # the production setup, so the comparison answers "does MPS+fp16 agree
    # with the CPU+fp32 reference closely enough to trust?". TransformerLens
    # explicitly warns that fp16 on CPU may segfault on missing ops, hence
    # the asymmetric dtypes.
    dtype = torch.float32 if device == "cpu" else torch.float16
    print(f"[{device}] loading {MODEL_NAME} as {dtype}...", flush=True)
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        MODEL_NAME,
        device=device,
        dtype=dtype,
    )
    print(f"[{device}] loaded in {time.time() - t0:.1f}s", flush=True)

    captured: dict[str, torch.Tensor] = {}

    def make_hook(layer: int):
        def hook_fn(activation: torch.Tensor, hook) -> None:
            captured[f"resid_{layer}"] = activation.detach().to("cpu", dtype=torch.float32)
        return hook_fn

    fwd_hooks = [
        (f"blocks.{layer}.hook_resid_post", make_hook(layer)) for layer in PROBE_LAYERS
    ]

    tokens = model.to_tokens(PROMPT)
    print(f"[{device}] forward pass: {tokens.shape[-1]} tokens...", flush=True)
    t1 = time.time()
    with model.hooks(fwd_hooks=fwd_hooks):
        logits = model(tokens)
    print(f"[{device}] forward done in {time.time() - t1:.1f}s", flush=True)

    captured["logits"] = logits.detach().to("cpu", dtype=torch.float32)
    captured["tokens"] = tokens.detach().to("cpu")

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    return captured


def compare(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
    a_flat = a.reshape(-1).double()
    b_flat = b.reshape(-1).double()
    cos = torch.nn.functional.cosine_similarity(a_flat, b_flat, dim=0).item()
    max_abs = (a - b).abs().max().item()
    mean_abs = (a - b).abs().mean().item()
    rel = (a - b).abs().mean().item() / (a.abs().mean().item() + 1e-12)
    flag = "  " if cos > 0.999 else "!!"
    print(f"{flag} {name:<14} cos_sim={cos:.6f}  max_abs={max_abs:.4e}  mean_abs={mean_abs:.4e}  rel={rel:.4e}")


def main() -> None:
    if not torch.backends.mps.is_available():
        raise SystemExit("MPS not available; nothing to compare.")

    print("=== CPU pass ===")
    cpu_out = run_on("cpu")

    print()
    print("=== MPS pass ===")
    mps_out = run_on("mps")

    print()
    print("=== Comparison (CPU reference vs MPS) ===")
    print("Token IDs match:", torch.equal(cpu_out["tokens"], mps_out["tokens"]))
    for layer in PROBE_LAYERS:
        compare(f"resid_{layer}", cpu_out[f"resid_{layer}"], mps_out[f"resid_{layer}"])
    compare("logits_last", cpu_out["logits"][:, -1], mps_out["logits"][:, -1])

    cpu_top1 = cpu_out["logits"][:, -1].argmax(dim=-1).item()
    mps_top1 = mps_out["logits"][:, -1].argmax(dim=-1).item()
    print(f"argmax(next token): cpu={cpu_top1}  mps={mps_top1}  match={cpu_top1 == mps_top1}")


if __name__ == "__main__":
    main()
