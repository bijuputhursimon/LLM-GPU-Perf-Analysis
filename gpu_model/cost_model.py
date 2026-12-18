"""Cost model: predict GEMM time from hardware + tiling + problem size."""

import math

from .hardware import GPU
from .kernel import GEMMKernel, TilingConfig


def arithmetic_intensity(m: int, n: int, k: int) -> float:
    """FLOPs per byte of minimum DRAM traffic."""
    return (2.0 * m * n * k) / (4.0 * (m * k + k * n + m * n))


def roofline_bound(gpu: GPU, ai: float) -> float:
    """Roofline: max achievable FLOPS given arithmetic intensity."""
    return min(gpu.peak_flops, gpu.dram_bandwidth_bytes_per_s * ai)


def estimate_time(gpu: GPU, kernel: GEMMKernel, m: int, n: int, k: int) -> float:
    """Estimated wall-clock time (seconds) for the GEMM.

    Model:
      compute_time   = total_flops / effective_flops
      memory_time    = max over hierarchy levels of (traffic / bandwidth)
      time           = max(compute, memory) + launch overhead

    Effective FLOPS is derated by:
      - tail effect: wasted work when tiles don't divide M, N, K evenly
      - occupancy: threads per block vs max threads per SM
      - shared-memory pressure: large tiles reduce L1 bandwidth headroom
      - parallel efficiency: wave quantization and SM under-saturation
    """
    cfg = kernel.config
    flops = kernel.total_flops(m, n, k)

    # --- Tail effect: padded problem size vs actual ---
    padded_m = math.ceil(m / cfg.bm) * cfg.bm
    padded_n = math.ceil(n / cfg.bn) * cfg.bn
    padded_k = math.ceil(k / cfg.bk) * cfg.bk
    tail_efficiency = (m * n * k) / (padded_m * padded_n * padded_k)

    # --- Occupancy derate ---
    # Blocks per SM is limited by thread count; a partial last wave of
    # blocks across all SMs leaves SMs idle (wave quantization).
    tpb = cfg.threads_per_block
    occupancy = min(1.0, tpb / gpu.max_threads_per_sm)

    grid_blocks = kernel.grid_blocks(m, n)
    blocks_per_sm = max(1, int(gpu.max_threads_per_sm // tpb))
    slots = gpu.num_sms * blocks_per_sm
    # Effective parallelism: blocks resident per round / available slots.
    # Covers both under-saturation (grid < slots) and wave quantization
    # (partial last round when grid > slots).
    waves = grid_blocks / slots if slots > 0 else 0.0
    if grid_blocks < slots:
        # Under-saturation: only grid_blocks/slots of SMs are busy.
        parallel_eff = grid_blocks / slots
    else:
        # Wave quantization: partial last wave leaves SMs idle.
        parallel_eff = waves / math.ceil(waves)

    # --- Shared-memory pressure derate on L1 bandwidth ---
    tile_bytes = (cfg.bm * cfg.bk + cfg.bk * cfg.bn) * 4
    sm_pressure = min(1.0, (gpu.l1_bytes * 0.75) / max(tile_bytes, 1))

    effective_flops = (
        gpu.peak_flops * tail_efficiency * occupancy * sm_pressure * parallel_eff
    )

    compute_time = flops / effective_flops

    # --- Memory time: bottleneck across hierarchy ---
    dram_time = kernel.global_traffic_bytes(m, n, k) / gpu.dram_bandwidth_bytes_per_s
    l2_time = kernel.l2_traffic_bytes(m, n, k) / gpu.l2_bandwidth_bytes_per_s
    l1_time = kernel.l1_traffic_bytes(m, n, k) / gpu.l1_bandwidth

    # Double buffering hides L1 latency behind compute; without it, add latency.
    if not cfg.double_buffer:
        l1_time += (k / cfg.bk) * gpu.l1_latency_cycles / gpu.clock_hz

    memory_time = max(dram_time, l2_time, l1_time)

    return max(compute_time, memory_time) + gpu.launch_overhead_s


def achieved_flops(gpu: GPU, kernel: GEMMKernel, m: int, n: int, k: int) -> float:
    """Predicted achieved FLOPS."""
    t = estimate_time(gpu, kernel, m, n, k)
    return kernel.total_flops(m, n, k) / t


def efficiency(gpu: GPU, kernel: GEMMKernel, m: int, n: int, k: int) -> float:
    """Fraction of peak FLOPS achieved (0..1)."""
    return achieved_flops(gpu, kernel, m, n, k) / gpu.peak_flops