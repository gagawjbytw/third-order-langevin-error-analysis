# Third-order Langevin error analysis

Code and data for *Uniform accuracy and order reduction for third-order Langevin splittings* by Yahui Wang, Yingli Wang and Yinhao Wu. The code is released under the [MIT License](LICENSE).

## Numerical experiments in Section 7

| Result | Experiment | Files |
| --- | --- | --- |
| [Figure 1](gaussian_short_memory_bias.pdf) | Gaussian stationary errors for BUB and UBU at fixed step size to memory time ratio | [Gaussian solver](experiments/gaussian.py) · [Data](experiments/transition.csv) |
| [Figure 2](memory_sweep.pdf) | Memory sweep for BAOAB, OBABO, BUB and UBU at three step sizes | [Gaussian solver](experiments/gaussian.py) · [Data](experiments/memory_sweep.csv) |
| Table 2 | Coupled step halving at time 1 for a nonquadratic potential | [Simulation](experiments/step_halving.py) · [Data and seeds](experiments/step_halving.csv) |

The figures measure stationary Wasserstein distances. Table 2 measures root-mean-square differences between two paths driven by the same noise.

Run from the repository root in a Python virtual environment. No external data are needed for Section 7.

```sh
python3 -m pip install -r experiments/requirements.txt
python3 experiments/gaussian.py
python3 experiments/figures.py
python3 experiments/step_halving.py
```

The [experiment guide](experiments/README.md) gives the working precision, random seeds, column definitions and slope calculations. The [plotting script](experiments/figures.py) also runs directly on the supplied CSV files.
