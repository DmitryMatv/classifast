#!/usr/bin/env python3
"""Benchmark Qwen3-Embedding-8B latency on Hugging Face Inference vs OpenRouter.

Each target keeps one persistent client, as the app does. Targets run
round-robin with a fresh query text per round, so provider-side caching and
network drift over time affect every target equally. Every vector is compared
by cosine similarity with the reference target's vector for the same text,
which shows whether an existing Qdrant index stays compatible.

Usage:
    .venv/bin/python utilities/benchmark_embedding_latency.py --rounds 30
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable

import httpx
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

HF_MODEL = "Qwen/Qwen3-Embedding-8B"
OPENROUTER_MODEL = "qwen/qwen3-embedding-8b"
OPENROUTER_URL = "https://openrouter.ai/api/v1/embeddings"
DIMENSIONS = 2048
TIMEOUT_SECONDS = 20.0

INSTRUCTION = (
    "Given a description of a purchased product or service, retrieve the UNSPSC "
    "commodity that names it. Commodities are the most detailed UNSPSC level."
)
PRODUCTS = [
    "Industrial centrifugal pump for chemical processing",
    "Stainless steel ball valve 2 inch NPT",
    "LED panel light 600x600 40W 4000K",
    "Nitrile examination gloves, powder free, size M",
    "Cordless drill 18V with two lithium batteries",
    "A4 copy paper 80gsm, 500 sheets",
    "Hydraulic hose assembly 1/2 inch, 3000 psi",
    "Laptop docking station USB-C with dual HDMI",
    "Safety helmet, ANSI Z89.1 Type I, white",
    "Pallet wrap stretch film 500mm x 300m",
    "Ultrasonic flow meter for clamp-on pipe mounting",
    "Disposable surgical face mask, 3-ply, box of 50",
]


@dataclass
class Target:
    name: str
    embed: Callable[[str], list[float]]
    latencies_ms: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    cosines: list[float] = field(default_factory=list)


def hf_target(name: str, provider: str, token: str) -> Target:
    client = InferenceClient(provider=provider, api_key=token, timeout=TIMEOUT_SECONDS)

    def embed(text: str) -> list[float]:
        response = client.feature_extraction(
            text, model=HF_MODEL, dimensions=DIMENSIONS
        )
        vector = response.tolist()
        return vector[0] if isinstance(vector[0], list) else vector

    return Target(name, embed)


def openrouter_target(
    name: str, provider: str | None, http: httpx.Client, api_key: str
) -> Target:
    body: dict = {
        "model": OPENROUTER_MODEL,
        "dimensions": DIMENSIONS,
        "encoding_format": "float",
    }
    if provider:
        body["provider"] = {"only": [provider], "allow_fallbacks": False}
    headers = {"Authorization": f"Bearer {api_key}"}

    def embed(text: str) -> list[float]:
        response = http.post(
            OPENROUTER_URL, json={**body, "input": text}, headers=headers
        )
        response.raise_for_status()
        payload = response.json()
        if "error" in payload:
            raise RuntimeError(payload["error"])
        return payload["data"][0]["embedding"]

    return Target(name, embed)


def cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norms = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norms if norms else math.nan


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def timed_embed(target: Target, text: str) -> list[float] | None:
    start = time.perf_counter()
    try:
        vector = target.embed(text)
    except Exception as exc:  # noqa: BLE001 - every failure is a data point
        target.errors.append(f"{type(exc).__name__}: {exc}"[:200])
        return None
    elapsed_ms = (time.perf_counter() - start) * 1000
    if len(vector) != DIMENSIONS:
        target.errors.append(f"returned {len(vector)} dims")
        return None
    target.latencies_ms.append(elapsed_ms)
    return vector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    load_dotenv()
    hf_token = os.environ["HF_TOKEN"]
    openrouter_key = os.environ["OPENROUTER_API_KEY"]
    http = httpx.Client(timeout=TIMEOUT_SECONDS)

    # The first target is the cosine reference: the provider the index was built with.
    targets = [
        hf_target("HF deepinfra", "deepinfra", hf_token),
        hf_target("HF auto (prod)", "auto", hf_token),
        openrouter_target("OR default routing", None, http, openrouter_key),
        openrouter_target("OR DeepInfra", "DeepInfra", http, openrouter_key),
        openrouter_target("OR Nebius", "Nebius", http, openrouter_key),
        openrouter_target("OR SiliconFlow", "SiliconFlow", http, openrouter_key),
    ]

    for round_index in range(args.warmup + args.rounds):
        product = PRODUCTS[round_index % len(PRODUCTS)]
        text = f"Instruct: {INSTRUCTION}\nQuery:{product} (batch {round_index})"
        warmup = round_index < args.warmup
        # Rotate the start position so no target always goes first.
        offset = round_index % len(targets)
        order = targets[offset:] + targets[:offset]
        vectors: dict[str, list[float] | None] = {}
        for target in order:
            if warmup:
                saved = (len(target.latencies_ms), len(target.errors))
            vectors[target.name] = timed_embed(target, text)
            if warmup:
                del target.latencies_ms[saved[0] :]
                del target.errors[saved[1] :]
        reference = vectors[targets[0].name]
        if not warmup and reference is not None:
            for target in targets[1:]:
                vector = vectors[target.name]
                if vector is not None:
                    target.cosines.append(cosine(reference, vector))
        print(".", end="", flush=True)
    print()

    header = (
        f"{'target':<20}{'ok':>4}{'err':>5}{'p50':>8}{'p90':>8}{'max':>8}{'mean':>8}"
        f"{'cos vs HF deepinfra (min / median / exact)':>44}"
    )
    print(header)
    print("-" * len(header))
    for target in targets:
        values = target.latencies_ms
        if values:
            stats = (
                f"{statistics.median(values):>8.0f}{percentile(values, 0.9):>8.0f}"
                f"{max(values):>8.0f}{statistics.mean(values):>8.0f}"
            )
        else:
            stats = f"{'-':>8}" * 4
        cos = "-"
        if target.cosines:
            exact = sum(value > 0.99999 for value in target.cosines)
            cos = (
                f"{min(target.cosines):.6f} / {statistics.median(target.cosines):.6f}"
                f" / {exact}/{len(target.cosines)}"
            )
        print(
            f"{target.name:<20}{len(values):>4}{len(target.errors):>5}{stats}{cos:>44}"
        )
    for target in targets:
        for error in sorted(set(target.errors)):
            print(f"  {target.name}: {error}")


if __name__ == "__main__":
    main()
