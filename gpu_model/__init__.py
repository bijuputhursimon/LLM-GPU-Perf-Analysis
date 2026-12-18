"""Analytical roofline-style GPU model for studying matrix multiplication."""

from .hardware import GPU, GPU_PRESETS, make_gpu
from .kernel import TilingConfig, GEMMKernel
from .cost_model import estimate_time, achieved_flops, arithmetic_intensity
from .sweep import sweep_tilings, find_optimal
from .llm import LLMConfig, MODEL_PRESETS, make_llm

__all__ = [
    "LLMConfig",
    "MODEL_PRESETS",
    "make_llm",
    "GPU",
    "GPU_PRESETS",
    "make_gpu",
    "TilingConfig",
    "GEMMKernel",
    "estimate_time",
    "achieved_flops",
    "arithmetic_intensity",
    "sweep_tilings",
    "find_optimal",
]