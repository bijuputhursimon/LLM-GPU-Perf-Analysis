"""Parameterized tiled GEMM kernel model.

Models C[M,N] = A[M,K] @ B[K,N] with a standard 3-level tiling:
  - block tile (BM x BN x BK) per thread block, staged through L1/shared
  - per-thread register tile (TM x TN)
  - grid of ceil(M/BM) x ceil(N/BN) blocks
"""

from dataclasses import dataclass


@dataclass
class TilingConfig:
    """Knobs of the tiling strategy."""

    bm: int = 128          # block tile rows
    bn: int = 128          # block tile cols
    bk: int = 8            # block tile depth (K step)
    tm: int = 8            # per-thread tile rows
    tn: int = 8            # per-thread tile cols
    vector_width: int = 4  # float4-style vectorized loads
    double_buffer: bool = True

    @property
    def threads_per_block(self) -> int:
        return (self.bm // self.tm) * (self.bn // self.tn)

    @property
    def flops_per_thread_tile(self) -> float:
        """FLOPs one thread computes per BK step: TM*TN*K MACs = 2*TM*TN*BK."""
        return 2.0 * self.tm * self.tn * self.bk

    def is_valid(self, gpu) -> bool:
        """Basic feasibility checks against hardware limits."""
        tpb = self.threads_per_block
        if tpb == 0 or tpb > gpu.max_threads_per_sm:
            return False
        # Shared memory for one (or two, if double-buffered) A and B tiles.
        tile_bytes = (self.bm * self.bk + self.bk * self.bn) * 4
        needed = tile_bytes * (2 if self.double_buffer else 1)
        return needed <= gpu.l1_bytes

    def describe(self) -> str:
        return (
            f"BM={self.bm} BN={self.bn} BK={self.bk} "
            f"TM={self.tm} TN={self.tn} vec={self.vector_width} "
            f"db={self.double_buffer}"
        )


class GEMMKernel:
    """Analytical model of a tiled GEMM kernel on a given GPU."""

    def __init__(self, gpu, config: TilingConfig):
        self.gpu = gpu
        self.config = config

    def grid_blocks(self, m: int, n: int) -> int:
        import math
        return math.ceil(m / self.config.bm) * math.ceil(n / self.config.bn)

    def total_flops(self, m: int, n: int, k: int) -> float:
        return 2.0 * m * n * k

    def global_traffic_bytes(self, m: int, n: int, k: int) -> float:
        """Minimum DRAM traffic: read A, B once; write C once (FP32)."""
        return 4.0 * (m * k + k * n + m * n)

    def l1_traffic_bytes(self, m: int, n: int, k: int) -> float:
        """Traffic through L1/shared: each block loads its A and B tiles.

        A tile loads: (M/BM * N/BN blocks) * (BM * K) elements for A,
        plus (BK-staged) B tile loads of (BK * BN) per K step.
        """
        import math
        blocks_m = math.ceil(m / self.config.bm)
        blocks_n = math.ceil(n / self.config.bn)
        a_bytes = blocks_m * blocks_n * self.config.bm * k * 4
        b_bytes = blocks_m * blocks_n * k * self.config.bn * 4
        return 4.0 * (a_bytes + b_bytes)

    def l2_traffic_bytes(self, m: int, n: int, k: int) -> float:
        """L2 sees DRAM traffic plus reuse misses; approximate as DRAM
        traffic when working set fits, else full tile traffic."""
        working_set = 4.0 * (m * k + k * n + m * n)
        if working_set <= self.gpu.l2_bytes:
            return self.global_traffic_bytes(m, n, k)
        # Partial reuse: each A row-panel reused across N/BN blocks in L2.
        import math
        reuse = max(1, min(math.ceil(n / self.config.bn), 8))
        return self.global_traffic_bytes(m, n, k) * (1.0 + 1.0 / reuse)