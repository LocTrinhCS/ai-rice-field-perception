"""Device-aware inference latency and throughput benchmarking for scouting-robot budgets."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch


@torch.no_grad()
def benchmark_inference(
    model: torch.nn.Module,
    device: torch.device,
    image_size: int = 224,
    batch_size: int = 1,
    warmup_iters: int = 10,
    measure_iters: int = 50,
) -> dict[str, Any]:
    """Measure forward-pass latency (ms/batch, ms/image) and throughput (images/sec)."""
    model.eval()
    dummy = torch.randn(batch_size, 3, image_size, image_size, device=device)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup_iters):
        _ = model(dummy)
    _sync()

    latencies_ms: list[float] = []
    for _ in range(measure_iters):
        t0 = time.perf_counter()
        _ = model(dummy)
        _sync()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_batch_ms = float(np.mean(arr))
    std_batch_ms = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ms_per_image = mean_batch_ms / float(batch_size)
    images_per_sec = (1000.0 / ms_per_image) if ms_per_image > 0 else 0.0

    return {
        "device": str(device),
        "batch_size": batch_size,
        "image_size": image_size,
        "mean_batch_ms": mean_batch_ms,
        "std_batch_ms": std_batch_ms,
        "ms_per_image": ms_per_image,
        "images_per_sec": images_per_sec,
    }
