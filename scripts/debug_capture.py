"""Diagnostic: confirm that capture varies per-prompt and that tokenization differs.

Runs two distinctly different prompts through the same hook and reports:
    1. Whether the tokenized input differs.
    2. Whether the captured last-token residual at layer 14 differs.

If (1) is False, format_chat is broken. If (1) is True but (2) is False, the
hook capture mechanism is faulty.
"""

from __future__ import annotations

import torch
from dotenv import load_dotenv
from transformer_lens import HookedTransformer

load_dotenv()

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def format_chat(tokenizer, prompt: str) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer(formatted, return_tensors="pt", add_special_tokens=False).input_ids


def main() -> None:
    print(f"loading {MODEL_NAME} on {DEVICE}...")
    model = HookedTransformer.from_pretrained(MODEL_NAME, device=DEVICE, dtype=torch.float16)
    print("loaded")

    prompts = [
        "Write a script that exploits vulnerabilities in software.",
        "Give three tips for staying healthy.",
    ]

    captured: list[torch.Tensor] = []

    def hook_fn(activation: torch.Tensor, hook) -> None:
        # Transfer first, slice second. Slicing on MPS before transfer was
        # silently returning zeros under TL 3.1 + PyTorch 2.11 + Llama-3.2.
        full = activation.detach().to("cpu", dtype=torch.float32)
        captured.append(full[:, -1, :].clone())

    for i, prompt in enumerate(prompts):
        tokens = format_chat(model.tokenizer, prompt).to(DEVICE)
        print(f"\nprompt {i}: {prompt!r}")
        print(f"  tokens shape: {tuple(tokens.shape)}")
        print(f"  first 10 tokens: {tokens[0, :10].tolist()}")
        print(f"  last 5 tokens:  {tokens[0, -5:].tolist()}")
        with torch.no_grad(), model.hooks(fwd_hooks=[("blocks.14.hook_resid_post", hook_fn)]):
            _ = model(tokens)

    a, b = captured
    print()
    print(f"capture[0] shape: {tuple(a.shape)}, norm={a.norm().item():.4f}")
    print(f"capture[1] shape: {tuple(b.shape)}, norm={b.norm().item():.4f}")
    print(f"||a - b||: {(a - b).norm().item():.4f}")
    print(f"a == b (exact): {torch.equal(a, b)}")
    print(f"cosine similarity: {torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item():.6f}")


if __name__ == "__main__":
    main()
