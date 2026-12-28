"""Five-precision unit roundoff lattice and strict IEEE arithmetic enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import torch


@dataclass(frozen=True)
class PrecisionLattice:
    """Five-precision unit roundoff lattice u_r <= u <= u_g <= u_p <= u_f."""

    u_f_name: str = "fp16"
    u_p_name: str = "fp32"
    u_g_name: str = "fp32"
    u_name: str = "fp64"
    u_r_name: str = "dd"

    @property
    def u_f(self) -> float:
        return {"fp16": 2.0**-11, "bf16": 2.0**-8, "fp32": 2.0**-24, "fp64": 2.0**-53}[self.u_f_name]

    @property
    def u_p(self) -> float:
        return {"fp16": 2.0**-11, "fp32": 2.0**-24, "fp64": 2.0**-53}[self.u_p_name]

    @property
    def u_g(self) -> float:
        return {"fp32": 2.0**-24, "fp64": 2.0**-53}[self.u_g_name]

    @property
    def u(self) -> float:
        return {"fp64": 2.0**-53, "fp32": 2.0**-24}[self.u_name]

    @property
    def u_r(self) -> float:
        return {"dd": 2.0**-106, "fp64": 2.0**-53}[self.u_r_name]

    @property
    def torch_u_p(self) -> torch.dtype:
        return {"fp16": torch.float16, "fp32": torch.float32, "fp64": torch.float64}[self.u_p_name]

    @property
    def torch_u_g(self) -> torch.dtype:
        return {"fp32": torch.float32, "fp64": torch.float64}[self.u_g_name]

    @property
    def torch_u(self) -> torch.dtype:
        return {"fp64": torch.float64, "fp32": torch.float32}[self.u_name]


LATTICE_IR5 = PrecisionLattice("fp16", "fp32", "fp32", "fp64", "dd")
LATTICE_IR5_FP64RES = PrecisionLattice("fp16", "fp32", "fp32", "fp64", "fp64")
LATTICE_IR3 = PrecisionLattice("fp16", "fp64", "fp64", "fp64", "dd")


def enforce_strict_ieee_fp32() -> Dict[str, object]:
    """Explicitly disable TF32 Tensor Core truncation and reduced-precision FP16/BF16 reductions.

    Returns a verification dictionary recorded in runtime metadata logs.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
        # Keep standard IEEE FP16 behavior predictable
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    status = {
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": (
            torch.get_float32_matmul_precision()
            if hasattr(torch, "get_float32_matmul_precision")
            else "unavailable"
        ),
    }
    assert status["cuda_matmul_allow_tf32"] is False, "Failed to disable CUDA matmul TF32!"
    assert status["cudnn_allow_tf32"] is False, "Failed to disable cuDNN TF32!"
    return status


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device if available and preferred, else CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
