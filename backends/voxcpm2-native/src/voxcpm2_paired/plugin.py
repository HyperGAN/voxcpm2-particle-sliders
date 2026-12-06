"""Resolve the product entry points for the installed training cohort."""

from importlib.metadata import version

if version("particlegan") == "0.16.0":
    from voxcpm2_native.factory import INFERENCE, TRAINING
else:
    from .factory import INFERENCE, TRAINING

__all__ = ["INFERENCE", "TRAINING"]
