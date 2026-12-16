"""Reproduce the three logistic benchmarks with fixed, matched parameters.

Run python code/logistic_regression.py --workers 6 from the project.
Needs NumPy, SciPy, Matplotlib, scikit-learn and threadpoolctl. All steps
use a full training gradient in physical units. The real data ship with sklearn.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, roots_hermitenorm
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
CHAINS = 96
STEPS = 50_000
STRIDE = 500
BUDGET = np.arange(0, STEPS + 1, STRIDE)
REPEATS = 24
PRIOR_VARIANCE = 10.0
H = 1e-3          # normalized time increment
A = 4.0           # normalized effective friction
XI = 4.0          # normalized auxiliary decay, regime F
WORDS = ("BAOAB", "OBABO", "BUB", "UBU")
KINETIC = tuple("UD-" + word for word in WORDS)
THIRD = tuple("GLE-" + word for word in WORDS)
METHODS = ("OD", "UD", *KINETIC, *THIRD)


@dataclass(frozen=True)
class Settings:
    name: str
    seed: int


EXPERIMENTS = (Settings("benchmark", 127), Settings("synthetic", 128), Settings("real", 129))


@dataclass
class Data:
    train: np.ndarray
    labels: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray

    def gradient(self, position):
        residual = self.train @ position.T
        expit(residual, out=residual)
        residual -= self.labels[:, None]
        return residual.T @ self.train + position / PRIOR_VARIANCE

    def accuracy(self, position):
        prediction = self.test @ position.T >= 0
        return (prediction == self.test_labels[:, None]).mean(axis=0)


def with_intercept(features):
    return np.column_stack((np.ones(len(features)), features))


def dataset(settings):
    rng = np.random.default_rng(settings.seed)
    if settings.name == "real":
        features, labels = load_breast_cancer(return_X_y=True)
        # In the bundled dataset target 0 denotes malignant.
        labels = (labels == 0).astype(int)
        train, test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, stratify=labels, random_state=settings.seed
        )
        scaler = StandardScaler().fit(train)
        return Data(with_intercept(scaler.transform(train)), y_train,
                    with_intercept(scaler.transform(test)), y_test)
    if settings.name == "benchmark":
        features = with_intercept(rng.uniform(-2, 2, size=(800, 1)))
        truth = np.array([-0.8, 2.2])
        n_train = 200
    else:
        features = np.sqrt(10) * rng.standard_normal((5000, 31))
        truth = np.sqrt(10) * rng.standard_normal(31)
        n_train = 4000
    labels = rng.binomial(1, expit(features @ truth))
    return Data(features[:n_train], labels[:n_train], features[n_train:], labels[n_train:])


def predictive_quadrature(data, order):
    """Two-dimensional posterior predictive probabilities by adaptive Gauss-Hermite quadrature."""
    mode, hessian = posterior_mode(data)
    nodes, weights = roots_hermitenorm(order)
    coordinates = np.array(np.meshgrid(nodes, nodes)).reshape(2, -1)
    parameters = mode[:, None] + np.linalg.solve(np.linalg.cholesky(hessian).T, coordinates)
    scores = data.train @ parameters
    energy = (np.logaddexp(0, scores).sum(axis=0) - data.labels @ scores
              + (parameters**2).sum(axis=0) / (2 * PRIOR_VARIANCE))
    log_weights = (np.log(np.outer(weights, weights)).ravel() - energy
                   + 0.5 * (coordinates**2).sum(axis=0))
    return expit(data.test @ parameters) @ np.exp(log_weights - logsumexp(log_weights))


def apply_matrix(matrix, batch):
    # The same small state-space matrix acts on each chain and spatial coordinate.
    return (matrix @ batch.reshape(len(matrix), -1)).reshape(batch.shape)


@dataclass(frozen=True)
class Choice:
    step: float
    friction: float = 0.
    coupling: float = 0.
    decay: float = 0.


def posterior_mode(data):
    def value(x):
        signed_scores = (1 - 2 * data.labels) * (data.train @ x)
        return np.logaddexp(0, signed_scores).sum() + x @ x / (2 * PRIOR_VARIANCE)

    def hessian(x):
        probs = expit(data.train @ x)
        return (data.train.T * (probs * (1 - probs))) @ data.train + np.eye(len(x)) / PRIOR_VARIANCE

    fit = minimize(value, np.zeros(data.train.shape[1]), method="trust-exact",
                   jac=lambda x: data.gradient(x[None, :])[0], hess=hessian,
                   options={"gtol": 1e-7})
    if np.linalg.norm(data.gradient(fit.x[None, :])) > 1e-5:
        raise ArithmeticError("Posterior mode failed its gradient check")
    return fit.x, hessian(fit.x)


def curvature_bound(data):
    return 1 / PRIOR_VARIANCE + np.linalg.eigvalsh(data.train.T @ data.train)[-1] / 4


def validation_split(settings, full):
    train, val = train_test_split(np.arange(len(full.labels)), test_size=.2,
                                  stratify=full.labels, random_state=2000 + settings.seed)
    fit_x, val_x = full.train[train], full.train[val]
    if settings.name == "real":
        # Refitting to this subset cancels the earlier affine standardization.
        scaler = StandardScaler().fit(fit_x[:, 1:])
        fit_x = with_intercept(scaler.transform(fit_x[:, 1:]))
        val_x = with_intercept(scaler.transform(val_x[:, 1:]))
    return Data(fit_x, full.labels[train], val_x, full.labels[val])


def matched_choice(method, curvature):
    """Convert the fixed normalized parameters to physical units."""
    scale = np.sqrt(curvature)
    if method == "OD":
        # Euler step for the overdamped equation with mobility 1/(a sqrt(L)).
        return Choice(H / (A * curvature))
    if method == "UD" or method in KINETIC:
        return Choice(H / scale, friction=A * scale)
    if method not in THIRD:
        raise ValueError(method)
    if not (4 <= A <= XI and 0 < A * H / 4 <= .001):
        raise ValueError("Outside the contraction and bias theorems")
    return Choice(H / scale, coupling=np.sqrt(A * XI) * scale, decay=XI * scale)


def free_drift(method, choice):
    if method == "UD" or method in KINETIC:
        return np.array([[0, 1], [0, -choice.friction]], dtype=float)
    g = choice.coupling
    return np.array([[0, 1, 0], [0, 0, g], [0, -g, -choice.decay]], dtype=float)


class FreeFlow:
    def __init__(self, method, choice):
        h = choice.step
        drift = free_drift(method, choice)
        dim = len(drift)
        damping = choice.friction if method == "UD" or method in KINETIC else choice.decay
        noise = np.zeros_like(drift)
        noise[-1, -1] = 2 * damping
        block = np.block([[drift, noise], [np.zeros_like(drift), -drift.T]])
        # Form the Gramian on a short interval and double it by Gaussian composition.
        # This avoids cancellation from the growing block of the Van Loan exponential.
        # The three-coordinate position variance is of order t^5. Subdivision
        # also resolves this small entry when the norm of the block is small.
        halvings = max(3 if dim == 3 else 0, int(np.ceil(np.log2(max(1., h * np.linalg.norm(drift, 1))))))
        small = expm((h / 2 ** (halvings + 1)) * block)
        self.half = small[:dim, :dim]
        covariance = small[:dim, dim:] @ self.half.T
        for _ in range(halvings):
            covariance = covariance + self.half @ covariance @ self.half.T
            self.half = self.half @ self.half
        # Evaluate the mean separately to avoid accumulating squaring errors.
        if dim == 3:
            self.half = expm((h / 2) * drift)
        self.full = self.half @ self.half
        self.factor = np.linalg.cholesky((covariance + covariance.T) / 2)
        # These linear combinations of the free innovations recover sqrt(2*damping) dW.
        if method == "UD" or method in KINETIC:
            weights = [damping, 1.]
        else:
            weights = [choice.coupling, damping / choice.coupling, 1.]
        direction = weights @ self.factor / np.sqrt(damping * h)
        if not np.isclose(direction @ direction, 1., rtol=1e-9):
            raise ArithmeticError("Incorrect integrated Brownian variance")
        displacement = direction / np.linalg.norm(direction) - np.eye(dim)[0]
        norm = np.linalg.norm(displacement)
        if norm > 1e-13:
            unit = displacement / norm
            self.factor = self.factor @ (np.eye(dim) - 2 * np.outer(unit, unit))
        if method == "UD":
            frozen = np.zeros((dim + 1, dim + 1))
            frozen[:dim, :dim] = drift
            frozen[1, dim] = 1
            self.force_column = expm(h * frozen)[:dim, dim, None, None]

    def innovations(self, normals):
        first, second = (apply_matrix(self.factor, z) for z in normals)
        return first, second, apply_matrix(self.half, first) + second


def run_stages(method, stages, state, gradient, cached, h, flow, noise, stochastic_stage):
    for letter in stages:
        count = method.count(letter)
        duration = h / count
        if letter == "A":
            state[0] += duration * state[1]
            cached = None
        elif letter == "B":
            if cached is None:
                cached = gradient(state[0])
            state[1] -= duration * cached
        else:
            transition = flow.full if count == 1 else flow.half
            innovation = noise[2] if count == 1 else noise[stochastic_stage]
            stochastic_stage += 1
            if letter == "O":
                state[1:] = apply_matrix(transition[1:, 1:], state[1:]) + innovation[1:]
            else:  # U evolves the entire state.
                state = apply_matrix(transition, state) + innovation
                cached = None
    return state, cached, stochastic_stage


def advance_to_position(method, state, gradient, pending, h, flow, noise):
    if method == "UD":
        return (apply_matrix(flow.full, state) + noise[2]
                - flow.force_column * gradient(state[0])), None

    # Only the chronological word determines the drift and kick durations.
    method = method.split("-", 1)[1]
    cached = None
    if pending is not None:
        closing_stages, prev_noise, prev_stage = pending
        state, cached, _ = run_stages(method, closing_stages, state, gradient, cached, h,
                                      flow, prev_noise, prev_stage)
    cutoff = max(i for i, letter in enumerate(method) if letter in ("A", "U")) + 1
    state, cached, stage_index = run_stages(method, method[:cutoff], state, gradient, cached, h,
                                            flow, noise, 0)
    closing = method[cutoff:]
    next_pending = (closing, noise, stage_index) if closing else None
    return state, next_pending


@dataclass
class Run:
    accuracies: np.ndarray  # rows are recorded budgets, columns are replicates
    probability_error: np.ndarray | None


def simulate_method(method, choice, settings, data, chains, seed, reference=None):
    rng = np.random.default_rng(seed)
    position = .1 * rng.standard_normal((chains, data.train.shape[1]))
    # Draw equilibrium momenta independently of the shared position and driving noise.
    momentum_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    velocity, auxiliary = momentum_rng.standard_normal((2, *position.shape))
    state = np.stack((position, velocity, auxiliary))
    if method == "UD" or method in KINETIC:
        state = state[:2]
    if method != "OD":
        flow = FreeFlow(method, choice)
    acc = np.empty((len(BUDGET), chains))
    error = np.empty(len(BUDGET)) if reference is not None else None
    pending = None
    calls_used = 0

    def counted_gradient(x):
        nonlocal calls_used
        calls_used += 1
        return data.gradient(x)

    for k in range(STEPS + 1):
        if k % STRIDE == 0:
            j = k // STRIDE
            scores = data.test @ state[0].T
            acc[j] = ((scores >= 0) == data.test_labels[:, None]).mean(axis=0)
            if reference is not None:
                error[j] = np.sqrt(np.mean((expit(scores).mean(axis=1) - reference)**2))
        if calls_used != k:
            raise ArithmeticError(f"{method}: expected {k} gradient calls for X_{k}, used {calls_used}")
        if k == STEPS:
            break
        # First independent normal on each half step drives its Brownian increment.
        normals = rng.standard_normal((2, 3, *position.shape))
        h = choice.step
        if method == "OD":
            standard = (normals[0, 0] + normals[1, 0]) / np.sqrt(2)
            state[0] += -h * counted_gradient(state[0]) + np.sqrt(2 * h) * standard
        else:
            noise = flow.innovations(normals[:, :len(state)])
            state, pending = advance_to_position(method, state, counted_gradient, pending, h, flow, noise)
        if not np.isfinite(state).all():
            raise FloatingPointError(f"{settings.name} {method}, step {k + 1}")
    return Run(acc, error)


def simulate_job(job):
    settings, method, choice, data, seed, reference = job
    with threadpool_limits(limits=1, user_api="blas"):
        return simulate_method(method, choice, settings, data, CHAINS, seed, reference)


def setup(settings):
    data = dataset(settings)
    curvature = curvature_bound(data)
    choices = {method: matched_choice(method, curvature) for method in METHODS}
    reference, target = None, None
    if settings.name == "benchmark":
        coarse, reference = (predictive_quadrature(data, n) for n in (40, 64))
        if np.max(np.abs(coarse - reference)) >= 1e-12:
            raise ArithmeticError("Refine predictive quadrature")
    else:
        pilot = validation_split(settings, data)
        mode, _ = posterior_mode(pilot)
        target = .5 + .95 * (pilot.accuracy(mode[None, :])[0] - .5)
    return data, curvature, choices, reference, target


def jobs(settings, setup_data):
    data, _, choices, reference, _ = setup_data
    seeds = [10000 + settings.seed]
    if reference is not None:
        seeds.extend(40000 + settings.seed + i for i in range(REPEATS))
    for seed in seeds:
        for method, choice in choices.items():
            yield settings, method, choice, data, seed, reference


def crossings(values, target):
    """Gradient count at the first of three consecutive qualifying checkpoints."""
    above = np.atleast_2d(values) >= target
    hits = above[:, :-2] & above[:, 1:-1] & above[:, 2:]
    return np.where(hits.any(axis=1), BUDGET[hits.argmax(axis=1)], np.inf)


def bootstrap_interval(samples):
    # Empirical quantiles also handle failure to cross by the last checkpoint.
    return np.quantile(samples, [.025, .975], axis=0, method="inverted_cdf")


def write_rows(filename, rows):
    if not rows:
        return
    with (ROOT / "code" / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_classification(settings, runs, target, weights):
    """Family means and paired comparisons of corresponding splitting methods."""
    acc = {m: run.accuracies * 100 for m, run in runs.items()}
    ud = np.mean([acc[m] for m in KINETIC], axis=0)
    gle = np.mean([acc[m] for m in THIRD], axis=0)
    differences = np.stack([acc[g] - acc[u] for g, u in zip(THIRD, KINETIC)])
    # The four differences in a chain share the same bootstrap index.
    low, high = bootstrap_interval(weights @ differences.mean(axis=0).T)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.55, 3.13))
    fig.subplots_adjust(left=.082, right=.98, top=.885, bottom=.32, wspace=.28)
    x = BUDGET[1:] / 1000
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xticks([.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
        ax.set_xlim(.48, 52)
        ax.set_xlabel("Full gradients per chain (thousands)", fontsize=9)
        ax.minorticks_off()
        ax.grid(axis="y", lw=.5, color="#dadde2")
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(length=3)
    left.set_title("(a) Mean test accuracy", fontsize=10)
    left.set_ylabel("Accuracy (%)")
    left.set_ylim(48, 100)
    left.axhline(target * 100, lw=.9, ls=":", color="#575757")
    series = [(acc["OD"], "Overdamped", "#535353", "--", None),
              (acc["UD"], "Frozen force", "#997111", ":", "d"),
              (ud, "Underdamped", "#15528c", "-", "o"),
              (gle, "Third order", "#a12b3e", "-", "s")]
    for i, (values, name, color, style, marker) in enumerate(series):
        left.plot(x, values[1:].mean(axis=1), color=color, label=name, ls=style,
                  marker=marker, mfc="white", mew=.75, ms=3.4, markevery=(i, 9), lw=1.1)
    right.set_title("(b) Third order minus underdamped", fontsize=10)
    right.set_ylabel("Difference (percentage points)")
    right.fill_between(x, low[1:], high[1:], color="#c8d8e8", alpha=.75, lw=0)
    right.axhline(0., color="#535353", ls=":", lw=.9)
    colors = ["#15528c", "#a12b3e", "#027b6c", "#734985"]
    for i, (word, color, marker) in enumerate(zip(WORDS, colors, ["o", "s", "^", "D"])):
        right.plot(x, differences[i, 1:].mean(axis=1), label=word, color=color,
                   lw=.8, marker=marker, mfc="white", mew=.8, ms=3.5, markevery=(i, 5))
    for ax in (left, right):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.265), ncol=2,
                  fontsize=8.5, columnspacing=1.25, handlelength=2, frameon=False)
    path = ROOT / "arxiv" / "figures" / f"logistic_{settings.name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return [dict(experiment=settings.name, gradient_calls=b,
                 **{w: differences[i, k].mean() for i, w in enumerate(WORDS)},
                 mean_difference_pp=differences[:, k].mean(),
                 lower_pp=low[k], upper_pp=high[k])
            for k, b in enumerate(BUDGET)]


def summarize(experiments, results):
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    parameters, curves, costs, ensembles, contrasts = [], [], [], [], []
    for settings, setup_data in experiments.items():
        data, curvature, choices, reference, target = setup_data
        runs = {m: results[settings.name, m, 10000 + settings.seed] for m in METHODS}
        if reference is None:
            rng = np.random.default_rng(30000 + settings.seed)
            weights = rng.multinomial(CHAINS, np.full(CHAINS, 1 / CHAINS), size=2000) / CHAINS
            contrasts.extend(plot_classification(settings, runs, target, weights))
        for m, run in runs.items():
            c = choices[m]
            parameters.append(dict(experiment=settings.name, method=m, configuration="matched",
                                   curvature_bound=curvature, step=c.step, friction=c.friction,
                                   coupling=c.coupling, decay=c.decay,
                                   normalized_step=H if m != "OD" else None,
                                   normalized_friction=A if m != "OD" else None,
                                   normalized_decay=XI if m in THIRD else None,
                                   canonical_step=A * H / 4 if m in THIRD else None))
            mean = run.accuracies.mean(axis=1)
            sd = run.accuracies.std(axis=1, ddof=1)
            for k, b in enumerate(BUDGET):
                curves.append(dict(experiment=settings.name, method=m, iteration=b, chains=CHAINS,
                                   mean_accuracy=mean[k], sd_accuracy=sd[k], configuration="matched",
                                   gradient_calls=b, target_accuracy=target,
                                   predictive_rmse=None if reference is None else run.probability_error[k]))
            first = lo = hi = first_rmse = median_rmse_cost = median_mean_error = None
            if reference is None:
                first = crossings(mean, target)[0]
                boot = crossings(weights @ run.accuracies.T, target)
                lo, hi = bootstrap_interval(boot)
            else:
                first_rmse = crossings(-run.probability_error, -.05)[0]
                seeds = [40000 + settings.seed + i for i in range(REPEATS)]
                errors = np.stack([results[settings.name, m, i].probability_error for i in seeds])
                repeated_costs = crossings(-errors, -.05)
                median_rmse_cost = np.median(repeated_costs)
                median_mean_error = np.median(errors[:, 1:].mean(axis=1))
                for seed, e, t in zip(seeds, errors, repeated_costs):
                    ensembles.append(dict(method=m, seed=seed, first_sustained_cost=t,
                                          mean_rmse=e[1:].mean(),
                                          **{f"rmse_{b}": v for b, v in zip(BUDGET, e)}))
            costs.append(dict(experiment=settings.name, method=m, configuration="matched",
                              gradient_limit=STEPS, checkpoint_spacing=STRIDE,
                              target_accuracy=target, first_sustained_cost=first,
                              bootstrap_low=lo, bootstrap_high=hi, final_mean_accuracy=mean[-1],
                              predictive_rmse_cost_at_005=first_rmse,
                              extra_rmse_median_cost=median_rmse_cost,
                              extra_median_of_mean_rmse=median_mean_error))
            print(settings.name, m, "first qualifying gradient budget",
                  first if reference is None else first_rmse)
    # Keep the parameter file name for compatibility with the previous release.
    write_rows("logistic_tuning.csv", parameters)
    write_rows("logistic_accuracy.csv", curves)
    write_rows("logistic_costs.csv", costs)
    write_rows("logistic_predictive.csv", ensembles)
    write_rows("logistic_paired.csv", contrasts)


def main(workers):
    experiments = {s: setup(s) for s in EXPERIMENTS}
    tasks = [job for s, config in experiments.items() for job in jobs(s, config)]
    # Start the largest data set first. Seeds and estimates are independent of job order.
    tasks.sort(key=lambda job: -job[3].train.size)
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, run in zip(tasks, pool.map(simulate_job, tasks)):
            settings, method, _, _, seed, _ = job
            results[settings.name, method, seed] = run
    summarize(experiments, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="parallel simulation processes")
    with threadpool_limits(limits=1, user_api="blas"):
        main(parser.parse_args().workers)
