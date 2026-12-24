"""Paired step-halving experiment for the nonquadratic potential in Section 7.
Run with Python 3, NumPy and mpmath. Outputs are written next to this file.
"""
import csv
import os
from pathlib import Path

for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import mpmath as mp
import numpy as np


def gibbs(rng, n):
    """Rejection from N(0,1) with acceptance exp((cos(x)-1)/2)."""
    samples = []
    count = 0
    while count < n:
        x = rng.standard_normal(n)
        keep = rng.random(n) < np.exp((np.cos(x)-1)/2)
        samples.append(x[keep])
        count += keep.sum()
    return np.vstack((np.concatenate(samples)[:n], rng.standard_normal((2,n)) / np.sqrt(1.5)))


def free(dt, xi):
    """Exact force-free linear transition and innovation factor, calculated at high precision."""
    with mp.workdps(60):
        gamma = 2*mp.sqrt(xi)
        drift = mp.matrix([[0, 1, 0], [0, 0, gamma], [0, -gamma, -xi]])
        block = mp.zeros(6)
        block[:3, :3], block[3:, 3:] = drift, -drift.T
        block[2, 5] = 2*mp.mpf(xi)/mp.mpf('1.5')
        exp = mp.expm(dt*block)
        e = exp[:3,:3]
        q = exp[:3,3:] * e.T
        chol = mp.cholesky((q+q.T)/2)
        return np.array(e.tolist(), dtype=float), np.array(chol.tolist(), dtype=float)


def simulate(j, n, seed, fixed):
    h = 2.0**(-j)
    xi = 4 if fixed else 2**j
    rng = np.random.Generator(np.random.PCG64(seed))
    e, g = free(h/4, xi)
    # Check four quarter stages against one exact full stage.
    step, cov = np.eye(3), np.zeros((3,3))
    for _ in range(4):
        step, cov = e @ step, e @ cov @ e.T + g @ g.T
    ef, gf = free(h, xi)
    np.testing.assert_allclose(step, ef, rtol=2e-13, atol=1e-22)
    np.testing.assert_allclose(cov, gf @ gf.T, rtol=2e-13, atol=1e-27)
    # The rows are BUB(h), UBU(h), BUB(h/2) twice and UBU(h/2) twice.
    # The columns are kick times 0, 1/4, 1/2, 3/4, 1 in units of h.
    weights = np.array([[.5,0,0,0,.5], [0,0,1,0,0],
                        [.25,0,.5,0,.25], [0,.5,0,.5,0]])
    assert np.all(weights.sum(axis=1) == 1)
    kicks = [[(k, -h*w/1.5) for k,w in enumerate(col) if w] for col in weights.T]
    y = np.repeat(gibbs(rng,n)[None,:,:],4,axis=0)
    for _ in range(2**j):
        for quarter, events in enumerate(kicks):
            for k, scale in events:
                x = y[k,0]
                y[k,1] += scale * (x + 0.5*np.sin(x))
            if quarter < 4:
                noise = np.einsum('ij,jn->in', g, rng.standard_normal((3,n)))
                y = np.einsum('ij,mjn->min', e, y)
                y += noise[None,:,:]
    assert np.isfinite(y).all()
    records = []
    for k, name in enumerate(("BUB","UBU")):
        for dim, label in ((3,"full"), (2,"slow")):
            sq = np.sum((y[k,:dim]-y[k+2,:dim])**2, axis=0)
            rms = np.sqrt(sq.mean())
            se = sq.std(ddof=1)/(2*rms*np.sqrt(n))
            records.append(dict(method=name, regime="fixed" if fixed else "transition",
                                j=j, h=h, xi=xi, projection=label, pairs=n, seed=seed,
                                rms=rms, se=se, relative_se=se/rms))
    return records


if __name__ == "__main__":
    np.seterr(all="raise")
    records = []
    for fixed in (False,True):
        for j in range(10,14):
            records.extend(simulate(j, 4096, 271800 + 10*int(fixed) + j, fixed))
            print([(row["regime"], j, row["method"], row["projection"],
                    f'{row["rms"]:.6g}', f'{100*row["relative_se"]:.2f}%') for row in records[-4:]], flush=True)
    out = Path(__file__).with_name("step_halving.csv")
    with out.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for i in (0,16):
        print("Observed slopes", np.log2([records[i+k]["rms"]/records[i+12+k]["rms"] for k in range(4)])/3)
