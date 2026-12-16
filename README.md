# Third-order Langevin error analysis

Code and numerical results for *Quantitative Convergence and Uniform Error Bounds for Third-Order Langevin Samplers*.

## Reproduce the paper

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

## Additional contraction checks

Run `python code/check_contraction.py` to check harmonic stability and the endpoint estimates. For a separate illustration of contraction bounds, create the `figures/` directory and run `python code/gaussian_contraction.py`.
