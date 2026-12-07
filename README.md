# Third-order Langevin error analysis

Code and numerical results for *Quantitative Convergence and Uniform Error Bounds for Third-Order Langevin Samplers*.

## Run the experiments

From the repository root, use Python 3.10 or later and install the dependencies in a virtual environment.

```sh
python -m pip install numpy scipy matplotlib sympy mpmath scikit-learn threadpoolctl
mkdir -p figures
```

| Command | Output |
| --- | --- |
| `python code/check_contraction.py` | Numerical checks of harmonic stability and contraction bounds |
| `python code/check_covariance.py --plot-bias` | Symbolic covariance checks and the Gaussian short-memory bias figure |
| `python code/gaussian_contraction.py` | Gaussian contraction figure |
| `python code/logistic_regression.py` | Bayesian logistic regression benchmarks, figures, and CSV summaries |

The scripts write plots to `figures/`. The logistic regression script regenerates the three CSV files in `code/`: `logistic_tuning.csv` records parameter selection, `logistic_accuracy.csv` records performance by gradient budget, and `logistic_costs.csv` summarizes the cost of reaching the accuracy targets. The Wisconsin Diagnostic Breast Cancer dataset is included with scikit-learn.
