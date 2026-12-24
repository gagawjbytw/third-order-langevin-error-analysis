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

## Earlier manuscript

The [original experiments](code/README.md) and [figures](arxiv/figures/) for *Quantitative Convergence and Uniform Error Bounds for Third-Order Langevin Samplers* remain available under their original paths.

<details>
<summary>Instructions and figure numbers for the earlier manuscript</summary>

The [experiment guide](code/README.md) documents the parameters, seeds, software versions and five CSV files. Run the following from the repository root in a Python 3.12 virtual environment.

```sh
python -m pip install numpy scipy matplotlib sympy mpmath scikit-learn threadpoolctl
python code/check_covariance.py --plot-bias
python code/check_logistic.py
python code/logistic_regression.py --workers 6
```

The logistic benchmarks compare the third-order and underdamped versions of BAOAB, OBABO, BUB and UBU at matched step size and effective friction. Overdamped Euler and the frozen-force underdamped scheme complete the ten-method comparison. The runs use 96 chains and 50,000 gradients per chain, with predictions recorded every 500 gradients.

| Manuscript result | Files |
| --- | --- |
| Figure 1 | [Gaussian short-memory bias](arxiv/figures/gaussian_short_memory_bias.pdf) |
| Table 4 | [Predictive errors](code/logistic_accuracy.csv), [threshold costs](code/logistic_costs.csv) and [24 paired repeats](code/logistic_predictive.csv) |
| Figure 2 | [Synthetic logistic regression](arxiv/figures/logistic_synthetic.pdf) |
| Figure 3 | [Wisconsin logistic regression](arxiv/figures/logistic_real.pdf) |
| Logistic parameters and comparisons | [Fixed parameter settings](code/logistic_tuning.csv) and [paired accuracy differences](code/logistic_paired.csv) |

The scripts regenerate the three paper figures in `arxiv/figures/` and the CSV files in `code/`. The Wisconsin dataset ships with scikit-learn.

### Additional contraction checks

Run `python code/check_contraction.py` to check harmonic stability and the endpoint estimates. For a separate illustration of contraction bounds, create the `figures/` directory and run `python code/gaussian_contraction.py`.

</details>
