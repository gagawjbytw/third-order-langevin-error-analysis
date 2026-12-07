"""Tune and reproduce the three logistic-regression figures and their gradient budgets.

Run: python code/logistic_regression.py
Uses NumPy, SciPy, Matplotlib, scikit-learn and threadpoolctl. The real dataset
ships with scikit-learn. All steps use the full training gradient in physical units.
"""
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
STEPS = 20
PLOT_STEPS = 5
PRIOR_VARIANCE = 10.0
# Color, line style, and marker. The markers are staggered on the plotted curves.
STYLES = {
    "BAOAB": ("#6d3a93", "-", "P"), "OBABO": ("#6d3a93", "--", "X"),
    "BUB": ("#b22c63", "-", "s"), "UBU": ("#b22c63", "--", "o"),
}


@dataclass(frozen=True)
class Settings:
    name: str
    seed: int
    overdamped_step: float
    inertial_step: float
    friction: float
    coupling: float
    memory_decay: float


EXPERIMENTS = (
    Settings("benchmark", 127, 0.012, 0.06, 4, 4, 4),
    Settings("synthetic", 128, 0.0003, 0.003, 4, 20, 15),
    Settings("real", 129, 0.0003, 0.003, 35, 35, 35),
)


@dataclass
class Data:
    train: np.ndarray
    labels: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray

    def gradient(self, position):
        probability = expit(self.train @ position.T)
        return (probability - self.labels[:, None]).T @ self.train + position / PRIOR_VARIANCE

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


def free_drift(method, choice):
    if method == "UD":
        return np.array([[0, 1], [0, -choice.friction]], dtype=float)
    g = choice.coupling
    return np.array([[0, 1, 0], [0, 0, g], [0, -g, -choice.decay]], dtype=float)


class FreeFlow:
    def __init__(self, method, choice):
        h = choice.step
        drift = free_drift(method, choice)
        dim = len(drift)
        damping = choice.friction if method == "UD" else choice.decay
        noise = np.zeros_like(drift)
        noise[-1, -1] = 2 * damping
        block = np.block([[drift, noise], [np.zeros_like(drift), -drift.T]])
        # Form the Gramian on a short interval and double it by Gaussian composition.
        # This avoids cancellation from the growing block of the Van Loan exponential.
        halvings = max(0, int(np.ceil(np.log2(max(1., h * np.linalg.norm(drift, 1))))))
        small = expm((h / 2 ** (halvings + 1)) * block)
        self.half = small[:dim, :dim]
        covariance = small[:dim, dim:] @ self.half.T
        for _ in range(halvings):
            covariance = covariance + self.half @ covariance @ self.half.T
            self.half = self.half @ self.half
        self.full = self.half @ self.half
        self.factor = np.linalg.cholesky((covariance + covariance.T) / 2)
        # These linear combinations of the free innovations recover sqrt(2*damping) dW.
        if method == "UD":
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


METHODS = ("OD", "UD", *STYLES)
BUDGET = np.arange(STEPS + 1)
PILOT_CHAINS = 16
SCALED_STEPS = (.15, .35, .65, 1., 1.6, 2.4)
KINETIC_RATIOS = (.125, .25, .5, 1., 2., 4.)
THERMOSTAT_RATIOS = ((.35, .35), (.7, .7), (1., 2.), (1.5, 1.5), (2., 4.), (3., 6.))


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


def training_geometry(data):
    mode, hessian = posterior_mode(data)
    curvatures = np.r_[1 / PRIOR_VARIANCE, np.linalg.eigvalsh(hessian)]
    curvature = 1 / PRIOR_VARIANCE + np.linalg.eigvalsh(data.train.T @ data.train)[-1] / 4
    return curvature, curvatures, mode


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


def original_choice(method, settings):
    if method == "OD":
        return Choice(settings.overdamped_step)
    if method == "UD":
        return Choice(settings.inertial_step, friction=settings.friction)
    return Choice(settings.inertial_step, coupling=settings.coupling, decay=settings.memory_decay)


def candidate_grid(method, curvature):
    scale = np.sqrt(curvature)
    if method == "OD":
        return [Choice(c / curvature) for c in np.geomspace(1 / 16, 8, 36)]
    if method == "UD":
        return [Choice(s / scale, friction=r * scale)
                for s in SCALED_STEPS for r in KINETIC_RATIOS]
    return [Choice(s / scale, coupling=g * scale, decay=v * scale)
            for s in SCALED_STEPS for g, v in THERMOSTAT_RATIOS]


def refinement_grid(method, base):
    if method == "OD":
        return [Choice(base.step * f) for f in np.geomspace(.5, 4, 24)]
    return [Choice(base.step * f, base.friction * r, base.coupling * r, base.decay * r)
            for f in 2 ** np.array([-.5, .25, .75, 1.25])
            for r in 2 ** np.array([-1., -.5, 0., .5, 1., 1.5])]


def harmonic_radius(method, choice, curvatures):
    """Maximum harmonic spectral radius at the prior and the local posterior curvatures."""
    h = choice.step
    if method == "OD":
        return np.max(abs(1 - h * curvatures))
    drift = free_drift(method, choice)
    dim = len(drift)
    identity = np.eye(dim)
    kick = np.zeros((len(curvatures), dim, dim))
    kick[:, 1, 0] = -curvatures
    if method == "UD":
        aug = np.zeros((dim + 1, dim + 1))
        aug[:dim, :dim], aug[1, dim] = drift, 1.
        exact = expm(h * aug)
        matrix = exact[:dim, :dim] + exact[:dim, dim, None] @ kick[:, 1:2, :]
    else:
        matrix = identity
        for letter in method:
            t = h / method.count(letter)
            if letter == "A":
                stage = identity.copy()
                stage[0, 1] = t
            elif letter == "B":
                stage = identity + t * kick
            else:
                generator = drift.copy()
                if letter == "O":
                    generator[0, 1] = 0.
                stage = expm(t * generator)
            matrix = stage @ matrix
    return np.max(abs(np.linalg.eigvals(matrix)))


@dataclass
class Run:
    accuracies: np.ndarray  # rows are completed iterations, columns are replicates
    probability_error: np.ndarray | None


def simulate_method(method, choice, settings, data, chains, seed, reference=None):
    rng = np.random.default_rng(seed)
    position = .1 * rng.standard_normal((chains, data.train.shape[1]))
    # Draw equilibrium momenta independently of the shared position and driving noise.
    momentum_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    velocity, auxiliary = momentum_rng.standard_normal((2, *position.shape))
    state = np.stack((position, velocity, auxiliary))
    if method == "UD":
        state = state[:2]
    if method != "OD":
        flow = FreeFlow(method, choice)
    acc = np.empty((STEPS + 1, chains))
    error = np.empty(STEPS + 1) if reference is not None else None
    pending = None
    calls_used = 0

    def counted_gradient(x):
        nonlocal calls_used
        calls_used += 1
        return data.gradient(x)

    for k in range(STEPS + 1):
        scores = data.test @ state[0].T
        acc[k] = ((scores >= 0) == data.test_labels[:, None]).mean(axis=0)
        if reference is not None:
            error[k] = np.sqrt(np.mean((expit(scores).mean(axis=1) - reference)**2))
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


def calibrate(settings, full):
    pilot = validation_split(settings, full)
    fit_l, fit_modes, mode = training_geometry(pilot)
    full_l, full_modes, _ = training_geometry(full)
    target = .5 + .95 * (pilot.accuracy(mode[None, :])[0] - .5)
    pilot_reference = None
    if settings.name == "benchmark":
        coarse, pilot_reference = (predictive_quadrature(pilot, n) for n in (40, 64))
        if not np.allclose(coarse, pilot_reference, atol=1e-8, rtol=0):
            raise ArithmeticError("Refine validation predictive quadrature")
    locked, audit = {}, []
    for method in METHODS:
        baseline = original_choice(method, settings)
        fit_choices = [baseline, *candidate_grid(method, fit_l)]
        full_choices = [baseline, *candidate_grid(method, full_l)]
        best_index, best_score = None, -np.inf
        rows = []
        coarse_count = len(fit_choices)
        for i in range(coarse_count + 24):
            if i == coarse_count:
                if best_index is None:
                    raise ArithmeticError(f"No eligible coarse candidate for {method}")
                fit_choices.extend(refinement_grid(method, fit_choices[best_index]))
                full_choices.extend(refinement_grid(method, full_choices[best_index]))
            params, final = fit_choices[i], full_choices[i]
            rho = harmonic_radius(method, params, fit_modes)
            refit_rho = harmonic_radius(method, final, full_modes)
            val_acc, val_rmse = None, None
            if max(rho, refit_rho) < 1:
                run = simulate_method(method, params, settings, pilot, PILOT_CHAINS,
                                      20000 + settings.seed, pilot_reference)
                val_acc = float(run.accuracies[1:].mean())
                if pilot_reference is not None:
                    val_rmse = float(run.probability_error[1:].mean())
                    objective = -val_rmse
                else:
                    objective = val_acc
                if objective > best_score:
                    best_index, best_score = i, objective
            rows.append(dict(experiment=settings.name, method=method, candidate=i,
                             fit_step=params.step, fit_friction=params.friction,
                             fit_coupling=params.coupling, fit_decay=params.decay,
                             full_step=final.step, full_friction=final.friction,
                             full_coupling=final.coupling, full_decay=final.decay,
                             fit_harmonic_radius=rho, full_harmonic_radius=refit_rho,
                             mean_validation_accuracy=val_acc,
                             mean_validation_rmse=val_rmse, selected=0))
        if best_index is None:
            raise ArithmeticError(f"No eligible candidate for {method}")
        rows[best_index]["selected"] = 1
        audit.extend(rows)
        locked[method] = full_choices[best_index]
    return locked, audit, target


def sustained_cost(values, target):
    """First budget followed by two more consecutive budgets meeting the target."""
    above = values >= target
    hits = np.flatnonzero(above[:-2] & above[1:-1] & above[2:])
    return int(hits[0]) if hits.size else None


def crossing_samples(values, target):
    """Crossing times for rows of mean curves, with infinity for right censoring."""
    above = values >= target
    hits = above[:, :-2] & above[:, 1:-1] & above[:, 2:]
    return np.where(hits.any(axis=1), hits.argmax(axis=1), np.inf)


def predictive_repeats(settings, locked, data, reference):
    """Repeat the quadrature diagnostic on fresh ensembles with frozen parameters."""
    errors = {}
    for method in METHODS:
        curves = []
        for i in range(24):
            run = simulate_method(method, locked[method], settings, data, CHAINS,
                                  40000 + settings.seed + i, reference)
            curves.append(run.probability_error)
        errors[method] = np.stack(curves)
    return errors


def plot(settings, runs, target):
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, top=.90, bottom=.32, wspace=.16)
    iterations = np.arange(PLOT_STEPS + 1)
    stats = {}
    for method, run in runs.items():
        accuracy = run.accuracies[:PLOT_STEPS + 1]
        stats[method] = accuracy.mean(axis=1), accuracy.std(axis=1, ddof=1)
    for ax, title in zip(axes, ("(a) Overdamped Langevin", "(b) Underdamped Langevin",
                                "(c) Third order Langevin")):
        ax.set(xlim=(0, PLOT_STEPS), ylim=(0., 1.04), xticks=iterations,
               yticks=np.linspace(0, 1, 6), xlabel="Iteration")
        ax.text(.5, -.265, title, ha="center", va="top", transform=ax.transAxes, fontsize=9.8)
        ax.set_axisbelow(True)
        ax.grid(True, color="#dedede", linewidth=.5)
        ax.axhline(target, color="#9c3829", ls=":", lw=1.1, zorder=4, label="Accuracy target")
    axes[0].set_ylabel("Mean test accuracy")
    for ax in axes[1:]:
        ax.plot(iterations, stats["OD"][0], color="#323232", ls=(0, (5, 2.5)), lw=1.05,
                zorder=6, label="Tuned overdamped")
    blue, shade = "#174eaa", "#8cbadd"
    for ax, method in zip(axes, ("OD", "UD")):
        mean, sd = stats[method]
        ax.fill_between(iterations, mean - sd, mean + sd, color=shade, lw=0, alpha=.65)
        ax.plot(iterations, mean, color=blue, lw=1.3)
    handles = []
    lower = np.min([stats[m][0] - stats[m][1] for m in STYLES], axis=0)
    upper = np.max([stats[m][0] + stats[m][1] for m in STYLES], axis=0)
    axes[2].fill_between(iterations, lower, upper, color="#c0ced8", lw=0, alpha=.8)
    for i, (method, (color, style, marker)) in enumerate(STYLES.items()):
        line, = axes[2].plot(iterations, stats[method][0], color=color, ls=style, marker=marker,
                             lw=.85, ms=3, mew=.65, mfc="white", markevery=(i, len(STYLES)),
                             label=method)
        handles.append(line)
    for ax, method in zip(axes[:2], ("OD", "UD")):
        full_mean = runs[method].accuracies.mean(axis=1)
        k = sustained_cost(full_mean, target)
        if k is not None and k <= PLOT_STEPS:
            ax.plot(k, full_mean[k], marker="o", mfc="white", mec=blue, ms=4, zorder=7)
    guides, labels = axes[1].get_legend_handles_labels()
    fig.legend(guides, labels, loc="upper center", ncol=2, frameon=False, fontsize=8,
               borderaxespad=.1, columnspacing=1.4)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=8.2, frameon=False, handlelength=1.9, columnspacing=1.3)
    path = ROOT / "figures" / f"logistic_{settings.name}.pdf"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_rows(filename, rows):
    with (ROOT / "code" / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(settings, locked, data, target):
    reference = None
    repeats = {}
    if settings.name == "benchmark":
        coarse, reference = (predictive_quadrature(data, n) for n in (40, 64))
        if not np.allclose(coarse, reference, atol=1e-8, rtol=0):
            raise ArithmeticError("Refine predictive quadrature")
        errors = predictive_repeats(settings, locked, data, reference)
        repeats = {method: crossing_samples(-curves, -.05) for method, curves in errors.items()}
        for budget in (2, 20):
            for method, curves in errors.items():
                values = curves[:, budget]
                wins_od = np.count_nonzero(values < errors["OD"][:, budget])
                wins_ud = np.count_nonzero(values < errors["UD"][:, budget])
                print(f"Benchmark b={budget:2} {method:5} median RMSE={np.median(values):.6f}, "
                      f"paired wins vs OD={wins_od}/{len(values)}, vs UD={wins_ud}/{len(values)}")
    rng = np.random.default_rng(30000 + settings.seed)
    weights = rng.multinomial(CHAINS, np.full(CHAINS, 1 / CHAINS), size=2000) / CHAINS
    curves, summaries = [], []
    for label in ("original", "tuned"):
        runs, costs = {}, {}
        for method in METHODS:
            params = locked[method] if label == "tuned" else original_choice(method, settings)
            run = simulate_method(method, params, settings, data, CHAINS, 10000 + settings.seed,
                                  reference)
            runs[method] = run
            means, sds = run.accuracies.mean(axis=1), run.accuracies.std(axis=1, ddof=1)
            costs[method] = sustained_cost(means, target)
            for k in range(STEPS + 1):
                curves.append(dict(experiment=settings.name, method=method, iteration=k, chains=CHAINS,
                                   mean_accuracy=means[k], sd_accuracy=sds[k], configuration=label,
                                   gradient_calls=k, target_accuracy=target,
                                   predictive_rmse=None if reference is None else run.probability_error[k]))
            boot_hits = crossing_samples(weights @ run.accuracies.T, target)
            if method == "OD":
                od_boot = boot_hits
            bounds = np.quantile(boot_hits, [.025, .975], method="inverted_cdf")
            rmse_cost = None if reference is None else sustained_cost(-run.probability_error, -.05)
            repeated = repeats.get(method) if label == "tuned" else None
            summaries.append(dict(experiment=settings.name, configuration=label, method=method,
                                  step=params.step, kinetic_friction=params.friction,
                                  coupling=params.coupling, memory_decay=params.decay,
                                  target_accuracy=target, first_sustained_cost=costs[method],
                                  bootstrap_low=bounds[0], bootstrap_high=bounds[1],
                                  bootstrap_fraction_faster_than_od=np.mean(boot_hits < od_boot),
                                  mean_accuracy_at_budget20=means[-1],
                                  predictive_rmse_cost_at_005=rmse_cost,
                                  extra_rmse_ensembles=0 if repeated is None else len(repeated),
                                  extra_rmse_median_cost=None if repeated is None else np.median(repeated),
                                  extra_rmse_faster_than_od=None if repeated is None else
                                  int(np.sum(repeated < repeats["OD"]))))
        if label == "tuned" and settings.name != "benchmark":
            plot(settings, runs, target)
    return curves, summaries


def main():
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    frozen = []
    audit = []
    for settings in EXPERIMENTS:
        data = dataset(settings)
        locked, trials, target = calibrate(settings, data)
        frozen.append((settings, locked, data, target))
        audit.extend(trials)
    write_rows("logistic_tuning.csv", audit)
    curves, summaries = [], []
    for experiment in frozen:
        points, costs = evaluate(*experiment)
        curves.extend(points)
        summaries.extend(costs)
    write_rows("logistic_accuracy.csv", curves)
    write_rows("logistic_costs.csv", summaries)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
