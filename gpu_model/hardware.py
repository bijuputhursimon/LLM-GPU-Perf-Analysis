"""Parameterized GPU hardware model.

All bandwidths in bytes/s, clocks in Hz, sizes in bytes.

Parameter provenance (published spec vs. engineering assumption) for every
GPU preset is documented in SOURCES.md at the repository root.
"""

from dataclasses import dataclass


@dataclass
class MemoryLevel:
    """One level of the memory hierarchy."""

    name: str
    capacity_bytes: float
    bandwidth_bytes_per_s: float
    latency_cycles: float


@dataclass
class GPU:
    """Generic parameterized GPU.

    Defaults approximate an NVIDIA GeForce RTX 5090 Laptop GPU
    (Blackwell GB203, ~82 SMs, ~2.4 GHz boost, 24 GB GDDR7 on a
    256-bit bus). Laptop TGP varies by OEM (95-150 W), so clocks and
    sustained bandwidth are representative mid-range values; override
    freely in the GUI.
    """

    name: str = "RTX 5090 Laptop (GB203)"
    clock_ghz: float = 2.40

    # Compute
    fp32_flops_per_cycle_per_sm: float = 256  # 128 FP32 cores * 2 (FMA)
    num_sms: int = 82

    # Memory hierarchy
    l1_bytes: float = 128 * 1024          # shared+L1 per SM (Blackwell)
    l1_bandwidth_bytes_per_cycle_per_sm: float = 128.0
    l1_latency_cycles: float = 33.0
    l2_bytes: float = 64 * 1024 * 1024    # GB203-class L2
    l2_bandwidth_bytes_per_s: float = 9.0e12
    l2_latency_cycles: float = 260.0
    dram_bandwidth_bytes_per_s: float = 8.96e11  # GDDR7 28 Gbps * 256-bit / 8
    dram_latency_cycles: float = 600.0

    # VRAM capacity (bytes) — RTX 5090 Laptop has 24 GB GDDR7.
    # Used by the LLM model to check weights + KV cache fit.
    vram_bytes: float = 24e9

    # Execution limits
    max_threads_per_sm: int = 2048
    max_registers_per_thread: int = 255
    warp_size: int = 32

    # Kernel launch overhead (seconds)
    launch_overhead_s: float = 5e-6

    # Memory technology label (shown on the architecture diagram)
    memory_type: str = "GDDR7"

    @property
    def clock_hz(self) -> float:
        return self.clock_ghz * 1e9

    @property
    def peak_flops(self) -> float:
        """Peak FP32 FLOPS (each FMA counts as 2 FLOPs)."""
        return self.fp32_flops_per_cycle_per_sm * self.num_sms * self.clock_hz

    @property
    def l1_bandwidth(self) -> float:
        return self.l1_bandwidth_bytes_per_cycle_per_sm * self.clock_hz * self.num_sms

    def memory_levels(self) -> list:
        return [
            MemoryLevel("L1", self.l1_bytes, self.l1_bandwidth, self.l1_latency_cycles),
            MemoryLevel("L2", self.l2_bytes, self.l2_bandwidth_bytes_per_s, self.l2_latency_cycles),
            MemoryLevel("DRAM", float("inf"), self.dram_bandwidth_bytes_per_s, self.dram_latency_cycles),
        ]


# Named GPU presets. The default GPU() dataclass values are the RTX 5090
# Laptop entry, so GPU() keeps working unchanged for backward compatibility.
GPU_PRESETS: dict = {
    "RTX 5090 Laptop": {},  # use dataclass defaults
    "Intel D270 (Crescent Island)": {
        "name": "Intel D270 (Xe3P Crescent Island)",
        # Intel D270: 32 Xe3P cores, 256 XMX engines, 32 MB unified L2,
        # 160 GB LPDDR5X @ 1.5 TB/s, PCIe 5.0, 350 W. AI inference/HPC
        # only (no graphics hardware). Announced at OCP Global Summit 2026.
        "clock_ghz": 1.80,  # assumption: Xe3P clock not published; 1.5-2.0 GHz range
        # Assumption: each Xe3P vector engine ~512 FP32 FLOPs/cycle (16 x 512-bit
        # XVE + FMA). The headline 1.3 PFLOPS FP8 figure comes from the 256 XMX
        # engines and is NOT captured by this FP32 roofline model.
        "fp32_flops_per_cycle_per_sm": 512,
        "num_sms": 32,
        "l1_bytes": 256 * 1024,  # assumption: larger Xe vector scratchpad/L1
        "l1_bandwidth_bytes_per_cycle_per_sm": 256.0,
        "l1_latency_cycles": 33.0,
        "l2_bytes": 32 * 1024 * 1024,  # 32 MB unified L2 (published)
        "l2_bandwidth_bytes_per_s": 5.0e12,  # assumption
        "l2_latency_cycles": 220.0,
        "dram_bandwidth_bytes_per_s": 1.5e12,  # LPDDR5X 1.5 TB/s (published)
        "dram_latency_cycles": 800.0,  # assumption: LPDDR higher latency than GDDR7
        "vram_bytes": 160e9,  # 160 GB LPDDR5X (ODM configs up to 480 GB)
        "max_threads_per_sm": 2048,
        "max_registers_per_thread": 255,
        "warp_size": 32,
        "launch_overhead_s": 8e-6,  # assumption: PCIe-attached accelerator
        "memory_type": "LPDDR5X",
    },
    "Intel B70 (Battlemage)": {
        "name": "Intel Arc Pro B70 (BMG-G31 Battlemage)",
        # Intel Arc Pro B70 workstation GPU: BMG-G31 "Big Battlemage" die
        # (TSMC N5, 27.7B transistors, 368 mm2), 32 Xe2 cores (4096 ALUs,
        # 256 XMX tensor cores), 24 MB L2, 32 GB GDDR6 on 256-bit bus at
        # 19 Gbps = 608 GB/s, boost 2800 MHz -> 22.94 TFLOPS FP32,
        # 230 W TDP, PCIe 5.0 x16. Launch Q1 2026 (~$949).
        "clock_ghz": 2.80,  # boost clock (published)
        # 22.94 TFLOPS / (32 cores * 2.8 GHz) = 256 FP32 FLOPs/cycle/core.
        # The 256 XMX engines (FP16/BF16 matrix ops) are NOT captured by
        # this FP32 roofline model.
        "fp32_flops_per_cycle_per_sm": 256,
        "num_sms": 32,  # Xe2 vector engines
        "l1_bytes": 256 * 1024,  # assumption: Xe2 scratchpad/L1 per core
        "l1_bandwidth_bytes_per_cycle_per_sm": 256.0,  # assumption
        "l1_latency_cycles": 33.0,
        "l2_bytes": 24 * 1024 * 1024,  # 24 MB unified L2 (published)
        "l2_bandwidth_bytes_per_s": 4.0e12,  # assumption
        "l2_latency_cycles": 220.0,
        "dram_bandwidth_bytes_per_s": 6.08e11,  # GDDR6 19 Gbps * 256-bit / 8
        "dram_latency_cycles": 600.0,  # assumption: GDDR6-class latency
        "vram_bytes": 32e9,  # 32 GB GDDR6 (published)
        "max_threads_per_sm": 2048,
        "max_registers_per_thread": 255,
        "warp_size": 32,
        "launch_overhead_s": 8e-6,  # assumption: PCIe-attached discrete GPU
        "memory_type": "GDDR6",
    },
}


def make_gpu(name: str = "RTX 5090 Laptop", **overrides) -> GPU:
    """Build a GPU from a named preset, applying any overrides."""
    if name not in GPU_PRESETS:
        raise KeyError(f"Unknown GPU '{name}'. "
                       f"Available: {', '.join(GPU_PRESETS)}")
    return GPU(**GPU_PRESETS[name], **overrides)