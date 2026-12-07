"""Recheck the harmonic stability criteria and Appendix A endpoint estimates.

Run: python code/check_contraction.py (NumPy and SciPy).
"""
import numpy as np
from scipy import linalg


METHODS = ("EM", "BAOAB", "OBABO", "BUB", "UBU")
# A symmetric method's one-force period can start at an intermediate stage.
CUTS = {"BAOAB": "ABAO", "OBABO": "ABOB", "BUB": ("B", "U"), "UBU": ("U", "B")}


def harmonic_step(method, coupling, decay, h, curvature, *, cut=False):
    identity = np.eye(3)
    drift = np.zeros((3, 3))
    drift[0, 1] = 1
    kick = np.zeros_like(drift)
    kick[1, 0] = -curvature
    thermostat = np.zeros_like(drift)
    thermostat[1:, 1:] = [[0, coupling], [-coupling, -decay]]
    free = drift + thermostat
    if method == "EM":
        return identity + h * (free + kick)
    generators = {"A": drift, "B": kick, "O": thermostat, "U": free}
    word = CUTS.get(method, method) if cut else method
    step = identity
    for stage in word:
        step = linalg.expm(h / word.count(stage) * generators[stage]) @ step
    return step


def check_stability():
    checked = 0
    for coupling, decay in [(0.2, 4), (4, 4), (200, 4), (.1, 100), (3, .2), (8, 16)]:
        for curvature in [.02, .8, 1.5]:
            for h in [.015, .25, .97, 2.5, 4.2]:
                for method in METHODS:
                    step = harmonic_step(method, coupling, decay, h, curvature)
                    b = -np.trace(step)
                    c = (b**2 - np.trace(step @ step)) / 2
                    d = -linalg.det(step)
                    margins = [1 - abs(d), 1 - d**2 - abs(c - d*b),
                               1 + b + c + d, 1 - b + c - d]
                    # The strict Schur inequalities are inconclusive at roundoff scale.
                    if min(abs(x) for x in margins) < 1e-10:
                        continue
                    stable = max(abs(linalg.eigvals(step))) < 1
                    assert stable == (min(margins) > 0), (method, h, curvature)
                    if method in ("BAOAB", "OBABO"):
                        assert stable == (h**2 * curvature < 4)
                    checked += 1
    print(f"Schur criteria and harmonic stability: {checked} strict comparisons.")


def endpoint_metric(method, coupling, decay, h, zero_step):
    if decay < 420:
        thermostat = np.array([[0., coupling], [-coupling, -decay]])
        # Evaluate I - R without subtracting two nearly equal matrices.
        if method == "EM":
            difference = -h * thermostat
        else:
            augmented = np.zeros((4, 4))
            augmented[:2, :2] = thermostat
            augmented[:2, 2:] = np.eye(2)
            difference = -thermostat @ linalg.expm(h * augmented)[:2, 2:]
        shear = np.eye(3)
        shear[0, 1:] = linalg.solve(difference.T, zero_step[0, 1:])
        assert linalg.norm(shear[0, 1:] - [.25, 1/coupling]) < 463*h
        velocity_metric = [[1/decay + 1/8, 1/(2*coupling)], [1/(2*coupling), 1/decay]]
        return shear.T @ linalg.block_diag(1., velocity_metric) @ shear

    slow = 8 / (1 + np.sqrt(1 - 16/decay))
    rates = np.array([slow, decay - slow])
    theta = np.sqrt(rates[0] / rates[1])
    modes = np.array([[1, -theta], [-theta, 1]])
    difference = h * rates if method == "EM" else -np.expm1(-h * rates)
    shear = np.diag([1., 1/slow, 1/slow])
    shear[0, 1:] = (zero_step[0, 1:] @ modes) / difference
    transform = shear @ linalg.block_diag(1., linalg.inv(modes))
    return transform.T @ transform


def relative_deficit(step, metric, h):
    increment = step - np.eye(3)
    loss = -(metric @ increment + increment.T @ metric + increment.T @ metric @ increment)
    return linalg.eigvalsh(loss, metric)[0] / h


def check_endpoints():
    checked = 0
    for decay in [4., 5., 16., 63., 200., 419.99, 420., 800., 20000., 1e6]:
        coupling = 2 * np.sqrt(decay)
        for method in METHODS:
            h = 1e-9 if decay < 420 else (1/(4*decay) if method == "EM" else 1e-3)
            zero, unit = (harmonic_step(method, coupling, decay, h, c, cut=True) for c in (0., 1.))
            metric = endpoint_metric(method, coupling, decay, h, zero)
            assert relative_deficit(zero, metric, h) > -1e-4
            lower = .25 - 1e-4 if decay >= 420 else .01
            assert relative_deficit(unit, metric, h) > lower, (method, decay)
            for c in [.003, .12, .5, 1.]:
                step = harmonic_step(method, coupling, decay, h, c, cut=True)
                assert linalg.norm(step - ((1-c)*zero + c*unit)) < 1e-8
                gap = (1 - max(abs(linalg.eigvals(step)))**2) / (h*c)
                assert 0 < gap < (2.01 if decay >= 420 else 7521), (method, decay, c)
            checked += 1
    print(f"Appendix A: {checked} scheme/thermostat pairs, four curvatures per pair.")


if __name__ == "__main__":
    check_stability()
    check_endpoints()
