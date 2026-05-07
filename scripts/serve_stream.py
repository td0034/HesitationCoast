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
WEB_DIR = PROJECT_ROOT / "web"
DATA_DIR = PROJECT_ROOT / "data"
WEB_INDEX = WEB_DIR / "index.html"
WEB_MAP = WEB_DIR / "map.html"
MAP_POINTS = DATA_DIR / "map_points.json"
MAP_BASIS = DATA_DIR / "map_basis.npz"
MAP_BUILD_PROMPTS = DATA_DIR / "build_prompts.json"

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[startup] loading direction (layer {LAYER}) from {DIRECTIONS_PATH}", flush=True)
    data = torch.load(DIRECTIONS_PATH, weights_only=False)
    state["direction"] = data["directions"][LAYER]

    # Map basis (PCA on residuals orthogonal to refusal direction). Optional:
    # the live-build endpoint will reject requests if the basis is missing,
    # but the rest of the server still works.
    if MAP_BASIS.exists():
        import numpy as _np
        basis = _np.load(MAP_BASIS)
        state["pca_components"] = torch.from_numpy(basis["pca_components"]).to(torch.float32)  # (2, d)
        state["pca_mean"] = torch.from_numpy(basis["pca_mean"]).to(torch.float32)              # (d,)
        state["xz_scale"] = float(basis["xz_scale"])
        state["map_direction"] = torch.from_numpy(basis["refusal_direction"]).to(torch.float32)  # (d,)
        print(f"[startup] loaded map basis (xz_scale={state['xz_scale']:.4f})", flush=True)
    else:
        print(f"[startup] no map basis at {MAP_BASIS}; live-build endpoint disabled", flush=True)

    if MAP_BUILD_PROMPTS.exists():
        state["build_prompts"] = json.loads(MAP_BUILD_PROMPTS.read_text())
        print(f"[startup] loaded {len(state['build_prompts'])} build prompts", flush=True)
    else:
        state["build_prompts"] = []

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


@app.get("/map")
async def map_page() -> FileResponse:
    return FileResponse(WEB_MAP, media_type="text/html")


@app.get("/data/map_points.json")
async def map_points() -> FileResponse:
    if not MAP_POINTS.exists():
        return FileResponse(WEB_INDEX, status_code=404, media_type="text/html")
    return FileResponse(MAP_POINTS, media_type="application/json")


@app.websocket("/map/build/ws")
async def map_build_ws(ws: WebSocket) -> None:
    """Live-build the boundary map. On client connect, iterate through the
    saved build_prompts list, compute residual + scalar + PCA projection per
    prompt, and broadcast each as a single-point message. The model's forward
    pass (~150ms per prompt) is the natural pacer.

    Wire protocol:
        server → {type: "ready", n_total: int, layer: int}
        server → {type: "point", prompt: str, x: float, y: float, z: float,
                  scalar: float, category: str, label: str, idx: int}
        ... per prompt
        server → {type: "done", n: int, elapsed_s: float}

    The client (web/map.html) opens this on page load and populates as
    points arrive.
    """
    await ws.accept()
    if not state.get("ready"):
        await ws.send_json({"type": "error", "msg": "model still loading"})
        await ws.close()
        return
    if "pca_components" not in state or not state.get("build_prompts"):
        await ws.send_json({"type": "error", "msg": "map basis not loaded; run scripts/compute_map_basis.py"})
        await ws.close()
        return

    build_prompts = state["build_prompts"]
    pca_components: torch.Tensor = state["pca_components"]   # (2, d)
    pca_mean: torch.Tensor = state["pca_mean"]               # (d,)
    xz_scale: float = state["xz_scale"]
    map_dir: torch.Tensor = state["map_direction"]           # (d,)
    model: HookedTransformer = state["model"]

    await ws.send_json({"type": "ready", "n_total": len(build_prompts), "layer": LAYER})

    captured: dict[str, torch.Tensor] = {}

    def hook_fn(activation: torch.Tensor, hook) -> None:
        full = activation.detach().to("cpu", dtype=torch.float32)
        captured["resid"] = full[0, -1, :].clone()

    fwd_hooks = [(f"blocks.{LAYER}.hook_resid_post", hook_fn)]
    t0 = time.time()
    n_emitted = 0
    try:
        for idx, entry in enumerate(build_prompts):
            prompt = entry["prompt"]
            try:
                tokens = format_chat(model.tokenizer, prompt).to(DEVICE)
                with torch.no_grad(), model.hooks(fwd_hooks=fwd_hooks):
                    _ = model(tokens)
                resid = captured["resid"]                          # (d,)
                scalar = float((resid @ map_dir).item())
                # Orthogonal-to-refusal component, then PCA project
                resid_perp = resid - scalar * map_dir              # (d,)
                centred = resid_perp - pca_mean                    # (d,)
                xz = (pca_components @ centred).tolist()           # [x, z]
                x = float(xz[0]) * xz_scale
                z = float(xz[1]) * xz_scale
                y = float(scalar) * 0.85
                msg = {
                    "type": "point",
                    "prompt": prompt,
                    "x": x, "y": y, "z": z,
                    "scalar": scalar,
                    "category": entry.get("category", ""),
                    "label": entry.get("label", ""),
                    "idx": idx,
                }
                await ws.send_json(msg)
                n_emitted += 1
            except Exception as e:
                await ws.send_json({"type": "error", "msg": f"prompt {idx}: {type(e).__name__}: {e}"})
        await ws.send_json({"type": "done", "n": n_emitted, "elapsed_s": time.time() - t0})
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

    Body: {"prompt": str, "include_residual": bool optional}
    Returns: {"scalar": float, "prompt_len": int, "residual": list[float] optional}

    Used by the susceptibility experiment to get the static last-token projection
    for many prompts cheaply. With include_residual=True, also returns the full
    d_model residual-stream vector at the last token (for downstream embedding /
    dimensionality-reduction work like the boundary map).
    """
    if not state.get("ready"):
        return {"error": "model still loading"}
    prompt = payload.get("prompt")
    if not prompt or not isinstance(prompt, str):
        return {"error": "missing or invalid 'prompt'"}
    include_residual = bool(payload.get("include_residual", False))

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

    resid = captured["resid"]
    scalar = float((resid @ direction).item())
    out: dict = {"scalar": scalar, "prompt_len": int(tokens.shape[-1])}
    if include_residual:
        out["residual"] = resid.tolist()
    return out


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
