"""Hardware/backend detection across CUDA, AMD ROCm and Intel XPU.

The rest of the codebase only talks to the :class:`Backend` returned by
:func:`detect_backend`, so adding a new accelerator is a single-file change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch

from .utils import get_logger

logger = get_logger()


@dataclass
class Backend:
    kind: str               # "cuda" | "rocm" | "xpu" | "mps" | "cpu"
    device_type: str        # torch device string family: "cuda" | "xpu" | "mps" | "cpu"
    device_count: int
    supports_bf16: bool
    names: List[str] = field(default_factory=list)

    @property
    def is_gpu(self) -> bool:
        return self.kind in {"cuda", "rocm", "xpu", "mps"}

    @property
    def is_multi_gpu(self) -> bool:
        return self.device_count > 1

    def recommended_dtype(self, prefer_bf16: bool = True):
        if self.kind == "cpu":
            return torch.float32
        if prefer_bf16 and self.supports_bf16:
            return torch.bfloat16
        return torch.float16

    def summary(self) -> str:
        gpus = ", ".join(self.names) if self.names else "n/a"
        return (
            f"backend={self.kind} devices={self.device_count} "
            f"bf16={'yes' if self.supports_bf16 else 'no'} [{gpus}]"
        )


def _cuda_bf16_supported() -> bool:
    try:
        return torch.cuda.is_bf16_supported()
    except Exception:
        return False


def detect_backend() -> Backend:
    """Inspect the running machine and return the best available training backend."""
    # CUDA *and* ROCm both surface through torch.cuda; distinguish via torch.version.hip.
    if torch.cuda.is_available():
        is_rocm = getattr(torch.version, "hip", None) is not None
        count = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(i) for i in range(count)]
        return Backend(
            kind="rocm" if is_rocm else "cuda",
            device_type="cuda",
            device_count=count,
            supports_bf16=_cuda_bf16_supported(),
            names=names,
        )

    # Intel GPUs via torch.xpu (intel-extension-for-pytorch or torch>=2.4 native XPU).
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        count = torch.xpu.device_count()
        try:
            names = [torch.xpu.get_device_name(i) for i in range(count)]
        except Exception:
            names = [f"xpu:{i}" for i in range(count)]
        # bf16 is broadly supported on recent Intel GPUs; assume yes, fall back at runtime.
        return Backend(
            kind="xpu",
            device_type="xpu",
            device_count=count,
            supports_bf16=True,
            names=names,
        )

    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return Backend(
            kind="mps", device_type="mps", device_count=1,
            supports_bf16=False, names=["Apple MPS"],
        )

    return Backend(
        kind="cpu", device_type="cpu", device_count=0,
        supports_bf16=False, names=["CPU"],
    )


def quantization_supported(backend: Backend) -> bool:
    """bitsandbytes is reliable on CUDA; partial/experimental elsewhere."""
    if backend.kind == "cuda":
        return True
    # ROCm has a bitsandbytes build but coverage varies by GPU arch; XPU has no support.
    return backend.kind == "rocm"


def unsloth_supported(backend: Backend) -> bool:
    """Unsloth's fast kernels are CUDA-first. Treat anything else as unsupported."""
    return backend.kind == "cuda"


def resolve_device_map(backend: Backend, requested: Optional[str], num_gpus_wanted: int):
    """Decide the ``device_map`` passed to ``from_pretrained``.

    - "auto": let accelerate shard the model across all visible GPUs (needed for big models).
    - "single": place the whole model on device 0.
    - explicit JSON-like strings are passed through untouched.
    """
    if requested and requested not in {"auto", "single"}:
        return requested
    if backend.kind == "cpu":
        return None
    if requested == "single" or num_gpus_wanted <= 1:
        return {"": 0}
    # Default for multi-GPU: shard across devices so arbitrarily large models fit.
    return "auto"
