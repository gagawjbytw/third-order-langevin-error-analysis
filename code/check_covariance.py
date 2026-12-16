"""Verify the manuscript's Gaussian matrix identities and covariance expansions.

Run: python code/check_covariance.py (SymPy and mpmath).
Add --plot-bias to regenerate the short-memory bias figure (Matplotlib).
"""
import argparse
from pathlib import Path

import mpmath as mp
import sympy as sp


def check_continuous_metric():
    lam = sp.symbols("lambda")
    drift = sp.Matrix([[0, 1, 0], [-lam, 0, 4], [0, -4, -4]])
    metric = sp.Matrix([[16, 4, 4], [4, 11, 4], [4, 4, 8]]) / 16
    loss = -(drift.T * metric + metric * drift)
    assert loss == sp.Matrix([[8*lam, 11*lam, 4*lam], [11*lam, 24, 0], [4*lam, 0, 32]]) / 16
    identity = sp.eye(3)
    matrices = [metric - identity/4, 3*identity/2 - metric, loss.subs(lam, 1) - identity/16]
    expected = [(3/4, 17/64, 3/128), (1/2, 11/32, 59/256), (7/16, 5/32, 109/512)]
    for matrix, minors in zip(matrices, expected):
        assert [matrix[:i, :i].det() for i in (1, 2, 3)] == [sp.Rational(x) for x in minors]


def check_verlet():
    h, lam, z = sp.symbols("h lambda z")
    # R denotes the thermostat map of one O stage, of length h or h/2.
    thermostat = sp.Matrix(2, 2, sp.symbols("a b c d"))
    k = 1 - h**2 * lam/4
    u = 1 - h**2 * lam/2
    for word, covariance in [("BAOAB", sp.diag(1/lam, k, 1)),
                             ("OBABO", sp.diag(1/(lam*k), 1, 1))]:
        jacobian, noise = sp.eye(3), sp.zeros(3)
        for letter in word:
            duration = h / word.count(letter)
            stage, innovation = sp.eye(3), sp.zeros(3)
            if letter == "A":
                stage[0, 1] = duration
            elif letter == "B":
                stage[1, 0] = -lam * duration
            else:
                stage = sp.diag(1, thermostat)
                innovation = sp.diag(0, sp.eye(2) - thermostat * thermostat.T)
            jacobian = stage * jacobian
            noise = stage * noise * stage.T + innovation
        assert (jacobian * covariance * jacobian.T + noise - covariance).applyfunc(sp.factor) == sp.zeros(3)
        full = thermostat ** word.count("O")
        polynomial = (z**3 - (u*(1 + full[0, 0]) + full[1, 1])*z**2
                      + (full[0, 0] + u*(full[1, 1] + full.det()))*z - full.det())
        assert sp.expand(jacobian.charpoly(z).as_expr() - polynomial) == 0
        assert sp.factor(polynomial.subs(z, -1) + (1+u)*(sp.eye(2)+full).det()) == 0
        boundary = (z+1) * (z*sp.eye(2) - full*sp.diag(-1, 1)).det()
        assert sp.factor(polynomial.subs(lam, 4/h**2) - boundary) == 0


def covariance_stage(coefficients, drift, diffusion, fraction):
    """Apply a single stage to the covariance Taylor series through degree three."""
    result = [sp.zeros(3) for _ in coefficients]
    for degree, value in enumerate(coefficients):
        for j in range(4 - degree):
            result[degree+j] += value * fraction**j / sp.factorial(j)
            value = drift*value + value*drift.T
            if degree == j == 0:
                value += diffusion
    return result


def check_symmetric_splittings():
    g, xi, lam = sp.symbols("gamma xi lambda")
    free = sp.Matrix([[0, 1, 0], [0, 0, g], [0, -g, -xi]])
    kick = sp.zeros(3)
    kick[1, 0] = -lam
    drift = free + kick
    corrections = {
        "BUB": sp.Matrix([[1, 0, -g], [0, -2*lam, 0], [-g, 0, 0]]) / 12,
        "UBU": sp.Matrix([[-4, 0, g], [0, 2*lam, 0], [g, 0, 0]]) / 24,
    }
    for word, correction in corrections.items():
        series = [sp.diag(1/lam, 1, 1)] + [sp.zeros(3) for _ in range(3)]
        for letter in word:
            stage, noise = (free, sp.diag(0, 0, 2*xi)) if letter == "U" else (kick, sp.zeros(3))
            series = covariance_stage(series, stage, noise, sp.Rational(1, word.count(letter)))
        assert all(term.applyfunc(sp.expand) == sp.zeros(3) for term in series[1:3])
        assert (drift*correction + correction*drift.T + series[3]).applyfunc(sp.expand) == sp.zeros(3)


def stationary_covariance(word, h, coupling, decay):
    """Return the original-grid covariance for a one-dimensional standard Gaussian."""
    free = mp.matrix([[0, 1, 0], [0, 0, coupling], [0, -coupling, -decay]])
    block = mp.zeros(6)
    block[:3, :3], block[3:, 3:], block[2, 5] = free, -free.T, 2*decay
    flow = mp.expm(h/word.count("U") * block)
    transition = flow[:3, :3]
    gramian = flow[:3, 3:] * transition.T
    kick = mp.eye(3)
    kick[1, 0] = -h/word.count("B")
    step, innovation = mp.eye(3), mp.zeros(3)
    for letter in word:
        stage, noise = (transition, gramian) if letter == "U" else (kick, mp.zeros(3))
        step, innovation = stage*step, stage*innovation*stage.T + noise
    # Stack the three rows of the stationary discrete Lyapunov equation.
    system = mp.eye(9)
    for i in range(9):
        for j in range(9):
            system[i, j] -= step[i//3, j//3] * step[i%3, j%3]
    rhs = mp.matrix([innovation[i//3, i%3] for i in range(9)])
    entries = mp.lu_solve(system, rhs)
    return mp.matrix([[entries[3*i+j] for j in range(3)] for i in range(3)])


def check_auxiliary_limit():
    with mp.workdps(56):
        integral = 1 - mp.exp(-1)
        for word, rule in [("BUB", (1 + mp.exp(-1))/2), ("UBU", mp.exp(-mp.mpf(".5")))]:
            limit = 2 * (integral - rule) / integral
            for power in (3, 5, 7, 9):
                h = mp.mpf(10) ** -power
                fast, slow = 1/h, 4/(1 - 4*h)
                covariance = stationary_covariance(word, h, mp.sqrt(slow*fast), slow + fast)
                coefficient = covariance[0, 2] / h**mp.mpf("1.5")
                print(f"{word}, h=1e-{power}: covariance(x,z)/h^(3/2) = {mp.nstr(coefficient, 12)}")
            assert abs(coefficient - limit) < mp.mpf("1e-6")


def plot_short_memory_bias():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.size": 10, "mathtext.fontset": "cm",
        "pdf.fonttype": 42, "axes.linewidth": 0.6,
    })
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True, layout="constrained")
    with mp.workdps(56):
        steps = [10 ** (-mp.mpf(j) / 2) for j in range(6, 13)]
        plot_steps = [float(h) for h in steps]
        styles = (("BUB", "#0072B2", "-", "o"), ("UBU", "#876100", ":", "s"))
        for offset, (word, color, line, marker) in enumerate(styles):
            biases = [[], []]
            for h in steps:
                decay = 1/h
                covariance = stationary_covariance(word, h, 2*mp.sqrt(decay), decay)
                for values, cov in zip(biases, (covariance, covariance[:2, :2])):
                    eigenvalues = mp.eigsy(cov, eigvals_only=True)
                    values.append(float(mp.sqrt(mp.fsum((mp.sqrt(e) - 1)**2 for e in eigenvalues))))
            for ax, values, state in zip(axes, biases, ("full", "slow")):
                ax.loglog(plot_steps, values, color=color, linestyle=line, marker=marker,
                          markevery=(offset, 2), markersize=4, linewidth=1.2, label=word)
                slope = mp.log(values[-2] / values[-1]) / mp.log(steps[-2] / steps[-1])
                print(f"{word} {state} bias, finest-grid slope: {float(slope):.4f}")
    for ax, title, power, label, scale in zip(
        axes, (r"Full state $(X,V,Z)$", r"Slow marginal $(X,V)$"),
        (1.5, 2), (r"$h^{3/2}$", r"$h^2$"), (0.3, 0.6),
    ):
        ax.loglog(plot_steps, [scale * h**power for h in plot_steps], "--",
                  color="#555555", linewidth=0.9, label=label)
        ax.set(title=title, xlabel=r"Step size $h$")
        ax.minorticks_off()
        ax.grid(axis="y", color="#dddcd7", linewidth=0.45)
        ax.legend(loc="upper left", frameon=False)
    axes[0].set_ylabel(r"Stationary $\mathcal{W}_2$ error")
    figures_dir = Path(__file__).resolve().parents[1] / "arxiv" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "gaussian_short_memory_bias.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-bias", action="store_true", help="regenerate the short-memory bias figure")
    args = parser.parse_args()
    check_continuous_metric()
    check_verlet()
    check_symmetric_splittings()
    check_auxiliary_limit()
    print("Gaussian covariance and metric checks passed.")
    if args.plot_bias:
        plot_short_memory_bias()
