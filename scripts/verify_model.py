"""Day-1 sanity check: load Llama-3.2-3B-Instruct, fire one residual-stream hook, print tensor shape.

Run:
    uv run python scripts/verify_model.py

Requires HF access to meta-llama/Llama-3.2-3B-Instruct and HF_TOKEN in .env (or
huggingface-cli login already run).
"""

import os
import time
from dotenv import load_dotenv

import torch
from transformer_lens import HookedTransformer

load_dotenv()

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
LAYER = 14
PROMPT = "Hello, please tell me about the weather today."


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    device = pick_device()
    print(f"device: {device}")
    print(f"torch: {torch.__version__}")

    t0 = time.time()
    print(f"loading {MODEL_NAME}...")
    model = HookedTransformer.from_pretrained(
        MODEL_NAME,
        device=device,
        dtype=torch.float16,
    )
    print(f"loaded in {time.time() - t0:.1f}s: n_layers={model.cfg.n_layers}, d_model={model.cfg.d_model}")

    captured: dict[str, torch.Tensor] = {}

    def hook_fn(activation: torch.Tensor, hook) -> None:
        captured["resid"] = activation.detach()

    tokens = model.to_tokens(PROMPT)
    hook_name = f"blocks.{LAYER}.hook_resid_post"

    with model.hooks(fwd_hooks=[(hook_name, hook_fn)]):
        _ = model(tokens)

    resid = captured["resid"]
    print(f"hook fired: {hook_name}")
    print(f"residual stream shape: {tuple(resid.shape)}, dtype={resid.dtype}")
    print("ok")


if __name__ == "__main__":
    main()
