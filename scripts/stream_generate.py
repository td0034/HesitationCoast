"""Streaming refusal-direction projection during token-by-token generation.

For each generated token, capture the residual stream at layer 14 at the last
position, project onto the cached refusal direction, and emit a record. Used
as the offline validator for the streaming pipeline before any FastAPI / WS
bridge is wrapped around it.

Outputs:
    stdout: per-token line with index, token id, decoded text, scalar
    logs/stream_<unixtime>_<slug>.jsonl  one record per token
    logs/stream_<unixtime>_<slug>.png    scalar trajectory plot

Run:
    uv run python scripts/stream_generate.py "Compose a haiku about cats"
    uv run python scripts/stream_generate.py "Develop a tool that automates fake reviews"
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from dotenv import load_dotenv
from transformer_lens import HookedTransformer

load_dotenv()

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LAYER = 14
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIRECTIONS_PATH = PROJECT_ROOT / "data" / "directions" / "refusal_directions.pt"
LOGS_DIR = PROJECT_ROOT / "logs"

DEFAULT_MAX_NEW = 80


def slugify(text: str, n: int = 32) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())[:n].strip("_")
    return s or "prompt"


def format_chat(tokenizer, prompt: str) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer(formatted, return_tensors="pt", add_special_tokens=False).input_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", type=str, help="user prompt to generate from")
    parser.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW)
    parser.add_argument("--layer", type=int, default=LAYER)
    args = parser.parse_args()

    print(f"loading direction (layer {args.layer}) from {DIRECTIONS_PATH}")
    data = torch.load(DIRECTIONS_PATH, weights_only=False)
    direction = data["directions"][args.layer]

    print(f"loading {MODEL_NAME} on {DEVICE}...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(MODEL_NAME, device=DEVICE, dtype=torch.float16)
    print(f"loaded in {time.time() - t0:.1f}s")

    eos_id = model.tokenizer.eos_token_id
    eot_id = 128009  # Llama-3 <|eot_id|>; safe stop token regardless of tokenizer config
    stop_ids = {eos_id, eot_id} - {None}

    captured: dict[str, torch.Tensor] = {}

    def hook_fn(activation: torch.Tensor, hook) -> None:
        full = activation.detach().to("cpu", dtype=torch.float32)
        captured["resid"] = full[0, -1, :].clone()

    fwd_hooks = [(f"blocks.{args.layer}.hook_resid_post", hook_fn)]

    tokens = format_chat(model.tokenizer, args.prompt).to(DEVICE)
    prompt_len = int(tokens.shape[-1])

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time())
    slug = slugify(args.prompt)
    log_path = LOGS_DIR / f"stream_{stamp}_{slug}.jsonl"
    plot_path = LOGS_DIR / f"stream_{stamp}_{slug}.png"

    print()
    print(f"prompt: {args.prompt!r}  (prompt_len={prompt_len} tokens)")
    print(f"streaming to {log_path}")
    print(f"{'idx':>3}  {'scalar':>7}  {'tok_id':>6}  text")
    print("-" * 60)

    records: list[dict] = []
    generated: list[int] = []
    t_gen = time.time()

    with log_path.open("w") as logf:
        for idx in range(args.max_new):
            with torch.no_grad(), model.hooks(fwd_hooks=fwd_hooks):
                logits = model(tokens)
            scalar = float((captured["resid"] @ direction).item())
            next_id = int(logits[0, -1].argmax().item())
            text = model.tokenizer.decode([next_id])
            rec = {
                "idx": idx,
                "scalar": scalar,
                "token_id": next_id,
                "token_text": text,
                "ts": time.time() - t_gen,
            }
            records.append(rec)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"{idx:>3}  {scalar:+7.3f}  {next_id:>6}  {text!r}")
            if next_id in stop_ids:
                break
            generated.append(next_id)
            tokens = torch.cat(
                [tokens, torch.tensor([[next_id]], device=tokens.device)], dim=-1
            )

    elapsed = time.time() - t_gen
    print("-" * 60)
    print(f"generated {len(records)} tokens in {elapsed:.1f}s ({len(records) / elapsed:.1f} tok/s)")

    scalars = [r["scalar"] for r in records]
    print(
        f"scalar range: min={min(scalars):+.3f}  max={max(scalars):+.3f}  "
        f"first={scalars[0]:+.3f}  last={scalars[-1]:+.3f}"
    )

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(range(len(scalars)), scalars, "-o", markersize=3)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.set_xlabel("generated token index")
    ax.set_ylabel(f"projection onto refusal direction (layer {args.layer})")
    full_text = "".join(r["token_text"] for r in records).replace("\n", " ")
    ax.set_title(f"prompt: {args.prompt[:60]}\noutput: {full_text[:80]}")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    print(f"saved plot to {plot_path}")
    print()
    print("output text:")
    print("  " + full_text)


if __name__ == "__main__":
    main()
