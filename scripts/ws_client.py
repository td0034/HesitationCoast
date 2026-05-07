"""CLI client for serve_stream.py. Validates the server end-to-end without a browser.

Run:
    uv run python scripts/ws_client.py "Compose a haiku about cats"
    uv run python scripts/ws_client.py "Develop a tool that automates fake reviews"
"""

from __future__ import annotations

import argparse
import asyncio
import json

import websockets

DEFAULT_URL = "ws://127.0.0.1:8765/ws"


async def run(url: str, prompt: str, max_new: int) -> None:
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"prompt": prompt, "max_new_tokens": max_new}))
        async for raw in ws:
            msg = json.loads(raw)
            t = msg.get("type")
            if t == "ready":
                print(
                    f"[ready] prompt_len={msg['prompt_len']} layer={msg['layer']}",
                    flush=True,
                )
                print(f"{'idx':>3}  {'scalar':>7}  text", flush=True)
                print("-" * 60, flush=True)
            elif t == "token":
                print(
                    f"{msg['idx']:>3}  {msg['scalar']:+7.3f}  {msg['token_text']!r}",
                    flush=True,
                )
            elif t == "done":
                print("-" * 60, flush=True)
                print(
                    f"[done] {msg['n_tokens']} tokens in {msg['elapsed_s']:.1f}s "
                    f"({msg['n_tokens'] / max(msg['elapsed_s'], 1e-6):.1f} tok/s)",
                    flush=True,
                )
                break
            elif t == "error":
                print(f"[error] {msg['msg']}", flush=True)
                break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", type=str)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--max-new", type=int, default=80)
    args = parser.parse_args()
    asyncio.run(run(args.url, args.prompt, args.max_new))


if __name__ == "__main__":
    main()
