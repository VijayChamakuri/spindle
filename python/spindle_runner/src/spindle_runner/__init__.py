"""Spindle model runner.

M0 ships only configuration parsing and a deterministic fake provider. The real
PyTorch model runner and Triton kernels arrive from M1 onward (see AGENTS.md).
"""

__version__ = "0.0.0"

__all__ = ["__version__"]
