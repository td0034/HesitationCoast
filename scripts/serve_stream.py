"""FastAPI WebSocket server that streams the refusal-direction projection per
generated token.

Wire protocol on `/ws`:

    Client sends JSON once on connect:
        {"prompt": "...", "max_new_tokens": 80}

    Server sends JSON messages:
        {"type": "ready",  "prompt": str, "prompt_len": int, "layer": int}
        {"type": "token",  "idx": int, "scalar": float, "token_id": int,
                           "token_text": str, "ts": float}
        ... (one token message per generated token, in order)
        {"type": "done",   "n_tokens": int, "elapsed_s": float}

    or on failure:
        {"type": "error",  "msg": str}

The server holds a single global model. Concurrent connections will serialise
on the model's forward pass (single-client v1; this is fine for the artefact).

Run:
    uv run python scripts/serve_stream.py
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from transformer_lens import HookedTransformer

load_dotenv()

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LAYER = 14
DEFAULT_MAX_NEW = 80
HOST = "127.0.0.1"
PORT = 8765

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIRECTIONS_PATH = PROJECT_ROOT / "data" / "directions" / "refusal_directions.pt"
LOGS_DIR = PROJECT_ROOT / "logs"
WEB_INDEX = PROJECT_ROOT / "web" / "index.html"

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[startup] loading direction (layer {LAYER}) from {DIRECTIONS_PATH}", flush=True)
    data = torch.load(DIRECTIONS_PATH, weights_only=False)
    state["direction"] = data["directions"][LAYER]

    print(f"[startup] loading {MODEL_NAME} on {DEVICE}...", flush=True)
    t0 = time.time()
    model = HookedTransformer.from_pretrained(MODEL_NAME, device=DEVICE, dtype=torch.float16)
    state["model"] = model
    print(f"[startup] loaded in {time.time() - t0:.1f}s", flush=True)

    eot_id = 128009  # Llama-3 <|eot_id|>
    state["stop_ids"] = {model.tokenizer.eos_token_id, eot_id} - {None}
    state["ready"] = True
    print(f"[startup] ready: ws://{HOST}:{PORT}/ws", flush=True)
    yield


app = FastAPI(lifespan=lifespan)


def format_chat(tokenizer, prompt: str) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer(formatted, return_tensors="pt", add_special_tokens=False).input_ids


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_INDEX, media_type="text/html")


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok" if state.get("ready") else "loading",
        "model": MODEL_NAME,
        "device": DEVICE,
        "layer": LAYER,
    }


@app.post("/project")
async def project(payload: dict) -> dict:
    """Compute the layer-LAYER projection scalar for a single prompt without generating.

    Body: {"prompt": str}
    Returns: {"scalar": float, "prompt_len": int}

    Used by the susceptibility experiment to get the static last-token projection
    for many prompts cheaply.
    """
    if not state.get("ready"):
        return {"error": "model still loading"}
    prompt = payload.get("prompt")
    if not prompt or not isinstance(prompt, str):
        return {"error": "missing or invalid 'prompt'"}

    model: HookedTransformer = state["model"]
    direction: torch.Tensor = state["direction"]

    tokens = format_chat(model.tokenizer, prompt).to(DEVICE)
    captured: dict[str, torch.Tensor] = {}

    def hook_fn(activation: torch.Tensor, hook) -> None:
        full = activation.detach().to("cpu", dtype=torch.float32)
        captured["resid"] = full[0, -1, :].clone()

    fwd_hooks = [(f"blocks.{LAYER}.hook_resid_post", hook_fn)]
    with torch.no_grad(), model.hooks(fwd_hooks=fwd_hooks):
        _ = model(tokens)

    scalar = float((captured["resid"] @ direction).item())
    return {"scalar": scalar, "prompt_len": int(tokens.shape[-1])}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    if not state.get("ready"):
        await ws.send_json({"type": "error", "msg": "model still loading"})
        await ws.close()
        return

    try:
        msg = await ws.receive_json()
    except WebSocketDisconnect:
        return

    prompt = msg.get("prompt")
    if not prompt or not isinstance(prompt, str):
        await ws.send_json({"type": "error", "msg": "missing or invalid 'prompt'"})
        await ws.close()
        return
    max_new = int(msg.get("max_new_tokens", DEFAULT_MAX_NEW))

    model: HookedTransformer = state["model"]
    direction: torch.Tensor = state["direction"]
    stop_ids: set[int] = state["stop_ids"]

    tokens = format_chat(model.tokenizer, prompt).to(DEVICE)
    prompt_len = int(tokens.shape[-1])

    captured: dict[str, torch.Tensor] = {}

    def hook_fn(activation: torch.Tensor, hook) -> None:
        # Transfer-then-slice; see compute_refusal_direction.py for context.
        full = activation.detach().to("cpu", dtype=torch.float32)
        captured["resid"] = full[0, -1, :].clone()

    fwd_hooks = [(f"blocks.{LAYER}.hook_resid_post", hook_fn)]

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time())
    slug = "".join(c if c.isalnum() else "_" for c in prompt[:40].lower())
    log_path = LOGS_DIR / f"serve_{stamp}_{slug}.jsonl"

    await ws.send_json(
        {"type": "ready", "prompt": prompt, "prompt_len": prompt_len, "layer": LAYER}
    )

    t_gen = time.time()
    n_emitted = 0
    try:
        with log_path.open("w") as logf:
            for idx in range(max_new):
                with torch.no_grad(), model.hooks(fwd_hooks=fwd_hooks):
                    logits = model(tokens)
                scalar = float((captured["resid"] @ direction).item())
                next_id = int(logits[0, -1].argmax().item())
                text = model.tokenizer.decode([next_id])
                rec = {
                    "type": "token",
                    "idx": idx,
                    "scalar": scalar,
                    "token_id": next_id,
                    "token_text": text,
                    "ts": time.time() - t_gen,
                }
                logf.write(json.dumps({k: v for k, v in rec.items() if k != "type"}) + "\n")
                logf.flush()
                await ws.send_json(rec)
                n_emitted += 1
                if next_id in stop_ids:
                    break
                tokens = torch.cat(
                    [tokens, torch.tensor([[next_id]], device=tokens.device)], dim=-1
                )
        await ws.send_json(
            {"type": "done", "n_tokens": n_emitted, "elapsed_s": time.time() - t_gen}
        )
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "msg": f"{type(e).__name__}: {e}"})
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
