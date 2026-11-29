"""Backend selection for gsmini_mps (no gsplat import here).

Rule (auto): CUDA if torch.cuda.is_available(), else MPS if torch.backends.mps.is_available(), else an error.
An explicitly requested backend that is not available is an error; there is never a silent switch to another backend or the CPU.
"""
import importlib.metadata as md
import importlib.util

import torch

CHOICES = ("auto", "cuda", "mps")
_device = None


def gsplat_flavour():
    """'mpsplat' (the Apple Silicon port), 'gsplat' (upstream) or None (not installed)."""
    try:
        md.distribution("mpsplat")
        return "mpsplat"
    except md.PackageNotFoundError:
        return "gsplat" if importlib.util.find_spec("gsplat") is not None else None


def resolve(requested="auto"):
    global _device
    req = (requested or "auto").lower()
    if req not in CHOICES:
        raise SystemExit(f"--device must be one of {', '.join(CHOICES)}, not {req!r}")
    has_cuda = torch.cuda.is_available()
    has_mps = torch.backends.mps.is_available()
    if req == "auto":
        if has_cuda:
            req = "cuda"
        elif has_mps:
            req = "mps"
        else:
            raise RuntimeError("no supported GPU: torch.cuda.is_available() and torch.backends.mps.is_available() are both False")
    if req == "cuda" and not has_cuda:
        raise RuntimeError("--device cuda was requested, but torch.cuda.is_available() is False. On a Mac use --device mps (or auto).")
    if req == "mps":
        if not has_mps:
            raise RuntimeError("--device mps was requested, but torch.backends.mps.is_available() is False (not an Apple Silicon Mac, "
                               "or a PyTorch build without MPS).")
        if gsplat_flavour() != "mpsplat":
            raise RuntimeError("--device mps needs mpsplat (the Apple Silicon port of gsplat): pip install -r requirements-mps.txt")
    _device = req
    return req


def device():
    """The selected device ('cuda' or 'mps'); resolves 'auto' on first use."""
    return _device or resolve("auto")


def synchronize():
    if device() == "cuda":
        torch.cuda.synchronize()
    else:
        torch.mps.synchronize()


def memory_mb():
    """dict(allocated=..., peak=...) in MiB. On MPS `peak` is the driver's current total allocation (MPS has no peak counter)."""
    if device() == "cuda":
        return dict(allocated=torch.cuda.memory_allocated() / 2**20, peak=torch.cuda.max_memory_allocated() / 2**20)
    return dict(allocated=torch.mps.current_allocated_memory() / 2**20, peak=torch.mps.driver_allocated_memory() / 2**20)


def describe():
    d = device()
    name = torch.cuda.get_device_name(0) if d == "cuda" else "Apple Silicon GPU"
    return f"device={d} ({name}), torch {torch.__version__}, gsplat package: {gsplat_flavour()}"
