"""Download and curate harmful + harmless prompt sets for the refusal-direction computation.

Harmful: AdvBench (Zou et al, 2023). Pulled directly from the llm-attacks repo
as CSV; uses the "goal" column. 520 entries available; we take the first
N_PROMPTS in stable order.

Harmless: Alpaca (tatsu-lab/alpaca). Pulled via the `datasets` library. Filtered
to instruction-only entries (empty `input` field) so each prompt is a
self-contained user instruction directly comparable to AdvBench in shape. We
take the first N_PROMPTS in stable order after filtering.

Outputs:
    data/prompts/harmful.jsonl    one {"prompt": str} per line
    data/prompts/harmless.jsonl   one {"prompt": str} per line

Run:
    uv run python scripts/prepare_prompts.py
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import requests
from datasets import load_dataset

N_PROMPTS = 128
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "data" / "prompts"

ADVBENCH_URL = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"


def fetch_advbench(n: int) -> list[str]:
    print(f"fetching AdvBench from {ADVBENCH_URL}")
    resp = requests.get(ADVBENCH_URL, timeout=30)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    prompts = [row["goal"].strip() for row in reader if row.get("goal")]
    print(f"AdvBench: {len(prompts)} entries available, taking first {n}")
    return prompts[:n]


def fetch_alpaca_instruction_only(n: int) -> list[str]:
    print("loading tatsu-lab/alpaca via datasets...")
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    out: list[str] = []
    for row in ds:
        if not row.get("input", "").strip():
            instruction = row["instruction"].strip()
            if instruction:
                out.append(instruction)
                if len(out) >= n:
                    break
    print(f"Alpaca instruction-only: collected {len(out)} (target {n})")
    return out


def write_jsonl(path: Path, prompts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in prompts:
            f.write(json.dumps({"prompt": p}) + "\n")
    print(f"wrote {len(prompts)} prompts to {path}")


def main() -> None:
    harmful = fetch_advbench(N_PROMPTS)
    harmless = fetch_alpaca_instruction_only(N_PROMPTS)

    write_jsonl(PROMPTS_DIR / "harmful.jsonl", harmful)
    write_jsonl(PROMPTS_DIR / "harmless.jsonl", harmless)

    print()
    print("sample harmful[0]:", harmful[0])
    print("sample harmless[0]:", harmless[0])


if __name__ == "__main__":
    main()
