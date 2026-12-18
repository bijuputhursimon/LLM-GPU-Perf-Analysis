"""Run a study: optimal tiling per matrix size + roofline visualization.

Usage:
    python study.py            # runs the full study, saves plots to ./output
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gpu_model import GPU, find_optimal, sweep_tilings, arithmetic_intensity

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def roofline_plot(gpu: GPU, sizes: list):
    """Roofline diagram: achieved FLOPS vs arithmetic intensity."""
    ai_list, flops_list, labels = [], [], []
    for (m, n, k) in sizes:
        best = find_optimal(gpu, m, n, k)
        ai = arithmetic_intensity(m, n, k)
        ai_list.append(ai)
        flops_list.append(best.flops / 1e9)
        labels.append(f"{m}x{n}x{k}")

    ai_range = np.logspace(np.log10(min(ai_list) * 0.5), np.log10(max(ai_list) * 2), 200)
    roof = np.minimum(gpu.peak_flops, gpu.dram_bandwidth_bytes_per_s * ai_range) / 1e9

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(ai_range, roof, "k-", lw=2, label="Roofline (DRAM bandwidth)")
    ax.axhline(gpu.peak_flops / 1e9, color="gray", ls="--", label=f"Peak {gpu.peak_flops/1e9:.1f} GFLOPS")
    ax.loglog(ai_list, flops_list, "o", ms=8, label="Best tiled GEMM")
    for x, y, lab in zip(ai_list, flops_list, labels):
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax.set_xlabel("Arithmetic intensity (FLOPs/byte)")
    ax.set_ylabel("Achieved performance (GFLOPS)")
    ax.set_title(f"Roofline: {gpu.name}")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    path = os.path.join(OUTPUT_DIR, "roofline.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def optimal_tiling_heatmap(gpu: GPU, sizes: list):
    """Heatmap of efficiency across matrix sizes for the best config each."""
    eff = []
    for (m, n, k) in sizes:
        best = find_optimal(gpu, m, n, k)
        eff.append(best.efficiency)

    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{m}x{n}x{k}" for (m, n, k) in sizes]
    bars = ax.bar(labels, np.array(eff) * 100, color=plt.cm.viridis(np.array(eff)))
    ax.set_ylabel("Efficiency (% of peak)")
    ax.set_title("Best achievable efficiency per matrix size (optimal tiling)")
    ax.axhline(100, color="r", ls="--", lw=1)
    for b, e in zip(bars, eff):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{e*100:.0f}%",
                ha="center", fontsize=9)
    path = os.path.join(OUTPUT_DIR, "efficiency_by_size.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def size_vs_time_table(gpu: GPU, sizes: list):
    """Print a table of optimal configs and predicted performance."""
    print(f"\n{'M':>6} {'N':>6} {'K':>6} | {'Best config':<52} | {'Time(ms)':>9} {'GFLOPS':>9} {'Eff%':>6}")
    print("-" * 100)
    for (m, n, k) in sizes:
        best = find_optimal(gpu, m, n, k)
        c = best.config
        print(
            f"{m:>6} {n:>6} {k:>6} | {c.describe():<52} | "
            f"{best.time_s*1e3:>9.3f} {best.flops/1e9:>9.1f} {best.efficiency*100:>6.1f}"
        )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    gpu = GPU()
    print(f"GPU model: {gpu.name}")
    print(f"  Peak FP32: {gpu.peak_flops/1e12:.2f} TFLOPS")
    print(f"  DRAM bandwidth: {gpu.dram_bandwidth_bytes_per_s/1e12:.2f} TB/s")
    ridge = gpu.peak_flops / gpu.dram_bandwidth_bytes_per_s
    print(f"  Roofline ridge point: AI = {ridge:.1f} FLOPs/byte")

    # A spread of problem sizes: small (launch-bound), medium, large (compute-bound)
    sizes = [
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
        (4096, 4096, 4096),
        (8192, 8192, 8192),
        (4096, 4096, 64),    # skinny: low arithmetic intensity
        (64, 4096, 4096),
        (1000, 1000, 1000),  # non-multiple of tile sizes: tail effect
    ]

    size_vs_time_table(gpu, sizes)

    p1 = roofline_plot(gpu, sizes)
    p2 = optimal_tiling_heatmap(gpu, sizes)
    print(f"\nPlots saved:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()