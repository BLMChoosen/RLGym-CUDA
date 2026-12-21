"""Optional ``torch.compile`` helper utilities with safe Windows/Triton fallback."""

from __future__ import annotations

import importlib.util
import warnings
from typing import TypeVar

import torch

T = TypeVar("T")


def is_triton_available() -> bool:
    """Return ``True`` if the ``triton`` package is importable in the active environment."""
    return importlib.util.find_spec("triton") is not None


def maybe_compile(
    target: T,
    enabled: bool = False,
    backend: str = "inductor",
    mode: str = "default",
) -> T:
    """Optionally compile a module or callable with ``torch.compile`` and safe fallback.

    When ``enabled`` is ``False``, returns ``target`` unmodified with zero overhead.
    When ``enabled`` is ``True`` and ``backend == "inductor"`` without a working
    ``triton`` installation (e.g., Windows + Python 3.14 ``cp314``), emits a warning
    documenting the ``TritonMissing`` fallback and returns ``target`` uncompiled.
    Any backend compilation failure also falls back cleanly to ``target`` with a warning.
    """
    if not enabled:
        return target

    if not hasattr(torch, "compile"):
        warnings.warn(
            "torch.compile is unavailable in this PyTorch build; falling back to eager execution.",
            RuntimeWarning,
            stacklevel=2,
        )
        return target

    if backend == "inductor" and not is_triton_available():
        warnings.warn(
            "torch.compile(backend='inductor') skipped due to TritonMissing "
            "(triton package is not installed in this environment); falling back to eager execution.",
            RuntimeWarning,
            stacklevel=2,
        )
        return target

    try:
        if backend == "inductor":
            return torch.compile(target, backend=backend, mode=mode)  # type: ignore[return-value]
        return torch.compile(target, backend=backend)  # type: ignore[return-value]
    except Exception as exc:
        warnings.warn(
            f"torch.compile(backend={backend!r}) failed ({type(exc).__name__}: {exc}); "
            "falling back to eager execution.",
            RuntimeWarning,
            stacklevel=2,
        )
        return target


__all__ = ["is_triton_available", "maybe_compile"]
