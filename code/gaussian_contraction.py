"""Plot contraction bounds from the full-state period matrices in Theorem 3.1."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigvals

from check_contraction import METHODS, endpoint_metric, harmonic_step, relative_deficit


BASE = {"h": 2.0**-16, "kappa": 2, "a": 4, "xi": 2**13}
BLUE = "#165a82"
OCHRE = "#976212"


def gap_bounds(method, h, kappa, a, xi):
    """Common-metric lower bound and slow Gaussian mode upper bound on q."""
    max_step = 1 / (4 * xi) if method == "EM" else 4e-3 / a
    if not (4 <= a <= xi / 105 and 0 < h <= max_step):
        raise ValueError(f"Parameters outside the short-memory theorem for {method}")

    step = a * h / 4
    decay = 4 * xi / a
    coupling = 2 * np.sqrt(decay)

    def period(curvature):
        return harmonic_step(method, coupling, decay, step, curvature, cut=True)

    metric = endpoint_metric(method, coupling, decay, step, period(0))
    unit = 16 / a**2
    slow = period(unit / kappa)
    lower = step * min(relative_deficit(matrix, metric, step) for matrix in (slow, period(unit)))

    # If 1 + delta is a multiplier, its squared-modulus deficit is
    # -2 Re(delta) - |delta|^2. Evaluate this directly for small gaps.
    delta = eigvals(slow - np.eye(3))
    upper = np.min(-2 * delta.real - abs(delta)**2)
    if not 0 < lower <= upper < 1:
        raise ArithmeticError(f"Inconsistent gap bounds for {method}: {lower}, {upper}")
    return lower, upper


def envelope(methods, params):
    bounds = [gap_bounds(method, **params) for method in methods]
    return np.min(bounds, axis=0)[0], np.max(bounds, axis=0)[1]


def main():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
        "pdf.fonttype": 42, "axes.linewidth": 0.6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 3.95), layout="constrained")
    sweeps = (
        ("h", np.exp2(np.arange(-22, -14)), r"(a)  Step size $h$"),
        ("kappa", np.exp2(np.arange(9)), r"(b)  Condition number $\kappa$"),
        ("a", np.exp2(np.arange(2, 7)), r"(c)  Effective friction $a$"),
    )
    ratios = []
    for ax, (key, grid, title) in zip(axes.flat, sweeps):
        values = []
        for value in grid:
            params = {**BASE, key: value}
            lower, upper = envelope(METHODS, params)
            scale = params["h"] / (params["kappa"] * params["a"])
            values.append((lower / scale, upper / scale))
        ratios.extend(values)
        lower, upper = np.asarray(values).T
        ax.fill_between(grid, lower, upper, color=BLUE, alpha=0.12)
        ax.plot(grid, upper, "o-", color=BLUE, ms=3, lw=1, label="Upper bound")
        ax.plot(grid, lower, "s--", color=OCHRE, ms=3, lw=0.9, label="Lower bound")
        ax.set(xscale="log", title=title, ylabel=r"Scaled gap $\kappa a q/h$",
               ylim=(1.976, 2.158), yticks=[2, 2.05, 2.10, 2.15])
        ticks = grid[::2] if len(grid) > 5 else grid
        if ticks[-1] != grid[-1]:
            ticks = np.append(ticks, grid[-1])
        labels = ([rf"$2^{{{int(np.log2(x))}}}$" for x in ticks] if key == "h"
                  else [str(int(x)) for x in ticks])
        ax.set_xticks(ticks, labels=labels)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=8)

    ax = axes[1, 1]
    grid = np.exp2(np.arange(9, 21))
    groups = (("Splittings", METHODS[1:], BLUE, "o", "-"),
              ("EM", ("EM",), OCHRE, "s", "--"))
    for label, methods, color, marker, style in groups:
        values = []
        for xi in grid:
            step = min(BASE["h"], 1 / (4 * xi)) if label == "EM" else BASE["h"]
            lower, upper = envelope(methods, {**BASE, "h": step, "xi": xi})
            values.append((lower, upper))
            scale = step / (BASE["kappa"] * BASE["a"])
            ratios.append((lower / scale, upper / scale))
        lower, upper = np.asarray(values).T
        ax.fill_between(grid, lower, upper, color=color, alpha=0.18)
        ax.plot(grid, lower, ls=style, marker=marker, ms=3, mfc="white",
                color=color, lw=0.9, label=label)
        ax.plot(grid, upper, ls=style, color=color, lw=0.9)
        print(f"{label}: interval at xi={grid[-1]:g}: [{lower[-1]:.9g}, {upper[-1]:.9g}]")
    ax.set(xscale="log", yscale="log", ylabel=r"Gap $q$",
           title=r"(d)  Memory decay rate $\xi$")
    ticks = np.exp2([9, 12, 14, 17, 20])
    ax.set_xticks(ticks, labels=[rf"$2^{{{int(np.log2(x))}}}$" for x in ticks])
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.minorticks_off()
        ax.grid(axis="y", color="#dadada", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
        ax.title.set_size(10)

    lower, upper = np.asarray(ratios).T
    print(f"All scaled gap intervals lie between {lower.min():.9f} and {upper.max():.9f}.")
    output = Path(__file__).resolve().parents[1] / "figures" / "gaussian_contraction.pdf"
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
