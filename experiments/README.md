# Reproducing Section 7

These experiments accompany *Uniform accuracy and order reduction for third-order Langevin splittings*. They require no external datasets.

The reported runs used Python 3.9.6, mpmath 1.3.0, NumPy 2.0.2 and Matplotlib 3.9.4. In a virtual environment, run these commands from the parent of this directory.

```sh
python3 -m pip install -r experiments/requirements.txt
python3 experiments/gaussian.py
python3 experiments/figures.py
python3 experiments/step_halving.py
```

The first experiment writes `transition.csv` and `memory_sweep.csv` here. The plotting script reads them and writes the two PDF figures in the parent directory. To redraw the figures using the supplied data, run only `figures.py` after installing the dependencies. The last command regenerates `step_halving.csv` and prints the slopes for Table 2 in the order BUB full state, BUB marginal, UBU full state, UBU marginal.

## Gaussian stationary distances

- Figure 1 uses transition.csv. The program solves for the invariant covariance
  at 56 decimal digits of working precision with h xi = 1. The reported slopes
  use the last two step sizes for each method.
- Figure 2 uses the h = 0.0001 slice of memory_sweep.csv. The full sweep covers
  four methods, three step sizes and 81 values of b = h xi, at 112 decimal digits.
  The code checks the discrete Lyapunov residual, symmetry and the explicit
  covariances of BAOAB and OBABO. The reported peak locations are grid maxima.
- In both files, full and slow are the Wasserstein distances for (X,V,Z)
  and (X,V). The normalized columns divide by h^(3/2) and h^2 respectively.
  For BUB and UBU, scaled_cross and limit compare the position–auxiliary
  covariance divided by h^(3/2) with its fixed-b limit.

## Coupled paths for the nonquadratic potential

Table 2 uses step_halving.csv. The program compares paths at time 1 for
h = 2^(-j), j = 10 through 13. Each setting uses 4096 independent initial
draws from the Gibbs law. Within a draw the two methods and both step sizes
share the same initial state and Gaussian innovations over intervals of length
h/4. The free transition matrices and noise factors are computed at 60 decimal
digits, checked by composing four quarter steps, and used in double precision.

The NumPy generator is PCG64 with seed 271800 + j for the transition regime
(xi = 1/h) and 271810 + j for the fixed regime (xi = 4). Each pair uses a
single value of xi. The file records the seed, the root-mean-square difference
(rms), its delta-method standard error (se) and their ratio se/rms. The slope
is log2(rms at j = 10 / rms at j = 13) / 3 before rounding. These are coupled
finite-time differences. Stationary distances are computed only in the
Gaussian experiments.
