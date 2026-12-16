# Reproducing Section 6

Run these commands from the project root. The scripts use the existing three logistic datasets and one Gaussian example. The Wisconsin data are bundled with scikit-learn.

    python code/check_covariance.py --plot-bias
    python code/check_logistic.py
    python code/logistic_regression.py --workers 6

The first command checks the Gaussian identities and regenerates Figure 1. The second checks the physical parameters, the Gaussian covariance against independent numerical quadrature, and the position obtained by deferring endpoint kicks against full steps without caching. The third regenerates Figures 2 and 3 and all five CSV files. Use fewer workers to reduce CPU use. The seed for each job is independent of the worker count.

The reported run used Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, Matplotlib 3.9.2, scikit-learn 1.5.1, threadpoolctl 3.5.0, SymPy 1.14.0 and mpmath 1.3.0. The full run uses 270 batches of 96 chains and 50,000 full gradients per chain. It can take several minutes on a multicore machine.

## Methods and budgets

- OD is overdamped Euler with mobility equal to the reciprocal of the physical friction. UD is the frozen-force underdamped method.
- UD- and GLE- denote the underdamped and third-order implementations of BAOAB, OBABO, BUB and UBU. The two versions of each splitting share the physical step and effective friction.
- All third-order logistic runs use normalized step 0.001, coupling 4 and decay 4 (regime F). The physical rates are computed from the full training matrix. These parameters are fixed across the three datasets in normalized units.
- Each reported position at budget b uses exactly b full training gradients per chain. Positions are scored every 500 gradients including zero. The first of three consecutive qualifying checkpoints gives the reported cost. An infinite cost means the condition was never sustained on the grid. A blank field is inapplicable.
- Dataset seeds are 127, 128 and 129. The first ensemble uses the dataset seed plus 10,000. The two-dimensional benchmark also uses 24 independent ensembles starting at the dataset seed plus 40,000. Each ensemble pairs methods by chain index. Bootstrap resampling on the classification tasks uses the dataset seed plus 30,000.

## Data files

| File | Contents |
| --- | --- |
| logistic_tuning.csv | Fixed physical parameters, normalized scales and curvature bounds. The filename is retained for compatibility. There is no parameter search. |
| logistic_accuracy.csv | First-ensemble mean and sample standard deviation of individual classifier accuracy, and ensemble predictive RMSE for the two-parameter model. Accuracy is a fraction. |
| logistic_costs.csv | Threshold costs and bootstrap intervals for classification, plus first-ensemble and median repeated costs for predictive RMSE. |
| logistic_predictive.csv | Predictive RMSE at all checkpoints for each of the 24 additional ensembles, with mean over the 100 positive budgets. |
| logistic_paired.csv | Third-order minus underdamped classification accuracy by ordering in percentage points. Intervals are pointwise paired bootstrap intervals for the mean over the four orderings, conditional on the data. |

Table 4 uses the predictive RMSE columns at 1,000, 10,000 and 50,000 gradients and the predictive costs. Figures 2 and 3 use the accuracy and paired difference files. The posterior predictive error threshold is 0.05. Classification thresholds use a validation subset to set the target only. All chains use the full training data.
