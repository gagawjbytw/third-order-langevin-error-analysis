"""Check the two- and three-coordinate implementations used in logistic_regression."""
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import expm
from threadpoolctl import threadpool_limits

import logistic_regression as lr


def check_flow(method, choice):
    """Check half-step covariance by quadrature, independently of the block exponential."""
    flow = lr.FreeFlow(method, choice)
    drift = lr.free_drift(method, choice)
    h = choice.step
    t = h / 2
    rate = choice.decay or choice.friction
    points, weights = np.polynomial.legendre.leggauss(12)
    columns = np.array([expm(t * (p + 1) * drift / 2)[:, -1] for p in points])
    gramian = rate * t * (columns.T * weights) @ columns
    covariance = flow.factor @ flow.factor.T
    assert_allclose(covariance, gramian, atol=1e-30, rtol=2e-10)
    assert_allclose(flow.full, expm(h * drift), atol=2e-15)
    for trend, noise in ((flow.half, covariance),
                         (flow.full, covariance + flow.half @ covariance @ flow.half.T)):
        r = trend[1:, 1:]
        assert_allclose(r @ r.T + noise[1:, 1:], np.eye(len(r)), atol=2e-15)
    if choice.friction:
        decay = np.exp(-choice.friction * h)
        integral = -np.expm1(-choice.friction * h) / choice.friction
        assert_allclose(flow.full, [[1., integral], [0., decay]], atol=2e-15)
        if method == "UD":
            assert_allclose(flow.force_column.ravel(), [(h - integral) / choice.friction,
                                                       integral], rtol=1e-11)


def check_word(method, choice):
    """Compare lazy endpoint kicks with complete steps and uncached gradients."""
    flow = lr.FreeFlow(method, choice)
    word = method.split("-")[1]
    h = choice.step
    rng = np.random.default_rng(611)
    dims = (len(flow.full), 4, 3)
    lazy = rng.normal(size=dims)
    direct = lazy.copy()
    pending, calls = None, 0

    def gradient(x):
        return x + .25 * np.sin(x)

    def counted(x):
        nonlocal calls
        calls += 1
        return gradient(x)

    for k in range(1, 13):
        noise = flow.innovations(rng.standard_normal((2, *dims)))
        lazy, pending = lr.advance_to_position(method, lazy, counted, pending, h, flow, noise)
        assert calls == k, (method, k, calls)
        j = 0
        for letter in word:
            dt = h / word.count(letter)
            if letter == "A":
                direct[0] += dt * direct[1]
            elif letter == "B":
                direct[1] -= dt * gradient(direct[0])
            else:
                start = 1 if letter == "O" else 0
                exp = expm(dt * lr.free_drift(method, choice))[start:, start:]
                eta = noise[j if dt < h else 2][start:]
                direct[start:] = np.einsum("ij,jkl->ikl", exp, direct[start:]) + eta
                j += 1
        assert_allclose(lazy[0], direct[0], rtol=0, atol=2e-14)


def check():
    for settings in lr.EXPERIMENTS:
        L = lr.curvature_bound(lr.dataset(settings))
        for method in lr.METHODS:
            choice = lr.matched_choice(method, L)
            if method == "OD":
                assert_allclose(choice.step * lr.A * L, lr.H)
                continue
            h = choice.step * np.sqrt(L)
            if method in lr.THIRD:
                xi = choice.decay / np.sqrt(L)
                a = (choice.coupling / np.sqrt(L))**2 / xi
                assert 4 <= a <= xi and 0 < a * h / 4 <= 1e-3 + 1e-18
            else:
                assert_allclose(choice.friction / np.sqrt(L), lr.A)
            assert_allclose(h, lr.H)
            check_flow(method, choice)
            if method != "UD":
                check_word(method, choice)
    print("Parameters, Gaussian flows, staged positions and gradient counts passed.")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        check()
