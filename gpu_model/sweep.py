"""Sweep tiling configurations over matrix sizes to find optimal strategies."""

import itertools
from dataclasses import dataclass

from .hardware import GPU
from .kernel import GEMMKernel, TilingConfig
from .cost_model import estimate_time, achieved_flops


@dataclass
class SweepResult:
    m: int
    n: int
    k: int
    config: TilingConfig
    time_s: float
    flops: float
    efficiency: float


def default_config_space() -> list:
    """A reasonable search space of tiling configurations.

    Includes small tiles (BM/BN = 32) so that small matrices can fill more SMs
    and avoid severe wave-quantization penalties.
    """
    configs = []
    for bm, bn in itertools.product([32, 64, 128, 256], repeat=2):
        for bk in [4, 8, 16]:
            for tm, tn in itertools.product([2, 4, 8, 16], repeat=2):
                if tm * tn > 256:  # register pressure heuristic
                    continue
                cfg = TilingConfig(bm=bm, bn=bn, bk=bk, tm=tm, tn=tn)
                configs.append(cfg)
    return configs


def sweep_tilings(
    gpu: GPU,
    m: int,
    n: int,
    k: int,
    configs: list | None = None,
) -> list:
    """Evaluate all configs for one problem size; return sorted results."""
    if configs is None:
        configs = default_config_space()
    results = []
    for cfg in configs:
        if not cfg.is_valid(gpu):
            continue
        kernel = GEMMKernel(gpu, cfg)
        t = estimate_time(gpu, kernel, m, n, k)
        f = kernel.total_flops(m, n, k) / t
        results.append(
            SweepResult(
                m=m, n=n, k=k, config=cfg,
                time_s=t, flops=f, efficiency=f / gpu.peak_flops,
            )
        )
    results.sort(key=lambda r: r.time_s)
    return results


def find_optimal(gpu: GPU, m: int, n: int, k: int, configs: list | None = None) -> SweepResult:
    """Best (fastest) tiling config for the given problem size."""
    results = sweep_tilings(gpu, m, n, k, configs)
    if not results:
        raise ValueError("No valid tiling configs for this GPU")
    return results[0]