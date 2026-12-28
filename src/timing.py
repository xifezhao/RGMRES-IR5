"""Synchronized CUDA/CPU timing utilities and hardware/software environment probe."""

from __future__ import annotations

import platform
import subprocess
import time
from typing import Any, Callable, Dict, List
import numpy as np
import scipy
import torch

from .precision import enforce_strict_ieee_fp32


def sync_time(device: torch.device) -> float:
    """Return synchronized wall-clock timestamp in seconds."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def benchmark_callable(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 1,
    trials: int = 3,
) -> Dict[str, Any]:
    """Run warm-up + repeated synchronized trials and return median/mean/std timing + last result.

    If a solver fails to converge (status != 'Conv'), avoids wasting repeated trials on NC/Ovf/Sing.
    """
    last_out = None
    t_warm = 0.0
    for _ in range(warmup):
        t0 = time.perf_counter()
        last_out = fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_warm = time.perf_counter() - t0

    if last_out is not None and getattr(last_out, "status", "Conv") != "Conv":
        return {
            "result": last_out,
            "median_s": float(t_warm),
            "mean_s": float(t_warm),
            "std_s": 0.0,
            "trials_s": [float(t_warm)],
        }

    times: List[float] = []
    for _ in range(trials):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            start.record()
            last_out = fn()
            end.record()
            torch.cuda.synchronize(device)
            times.append(start.elapsed_time(end) / 1000.0)
        else:
            t0 = time.perf_counter()
            last_out = fn()
            times.append(time.perf_counter() - t0)
        if getattr(last_out, "status", "Conv") != "Conv":
            break

    return {
        "result": last_out,
        "median_s": float(np.median(times)),
        "mean_s": float(np.mean(times)),
        "std_s": float(np.std(times)),
        "trials_s": times,
    }


def collect_env_metadata() -> Dict[str, Any]:
    """Capture complete hardware/software fingerprint for SISC reproducibility."""
    tf32_status = enforce_strict_ieee_fp32()
    meta: Dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "tf32_verification": tf32_status,
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        meta["gpu_name"] = props.name
        meta["gpu_total_memory_gb"] = round(props.total_memory / (1024**3), 2)
        meta["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        meta["gpu_multi_processor_count"] = props.multi_processor_count
        try:
            smi = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.STDOUT,
            ).strip()
            meta["nvidia_smi"] = smi
        except Exception as e:
            meta["nvidia_smi"] = f"unavailable ({e})"
    else:
        meta["gpu_name"] = "CPU-only"
    return meta
