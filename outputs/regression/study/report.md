# H2 Average Daily Rate regression results

Used 55,930 training and 11,887 validation bookings, then evaluated all frozen configurations on 11,513 test bookings.
Selection used mean RMSE on the same five group-disjoint training folds. The separate validation and test scores show performance outside those folds.

| Model | Configuration | CV RMSE | Validation RMSE | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | baseline | 30.20 | 22.99 | 16.37 | 577.98 | 24.04 | 0.641 |
| Linear Regression | tuned | 30.10 | 22.86 | 16.33 | 575.35 | 23.99 | 0.643 |
| CatBoost | baseline | 25.96 | 39.17 | 13.08 | 604.17 | 24.58 | 0.625 |
| CatBoost | tuned | 25.12 | 19.24 | 13.40 | 1126.68 | 33.57 | 0.300 |
| Random Forest | baseline | 26.30 | 18.53 | 14.70 | 2350.15 | 48.48 | -0.459 |
| Random Forest | tuned | 26.86 | 19.71 | 13.25 | 423.07 | 20.57 | 0.737 |
| Linear Regression | pca | 34.75 | 28.44 | 21.24 | 895.68 | 29.93 | 0.444 |

The deployment choice is **CatBoost (tuned)** with CV RMSE 25.12. Its test RMSE is 33.57. The mean test residual (actual minus predicted ADR) is -1.41.
Random Forest (tuned) had the lowest observed test RMSE at 20.57. The deployment choice was frozen before looking at the test results.
The independent PCA comparison retained 20 components and 95.01% of training variance. Its CV RMSE was 34.75 versus 30.20 for the original linear baseline.

## Tuning results

- Linear Regression moved from CV RMSE 30.20 to 30.10, a reduction of 0.10. The search took 51.0 seconds.
- CatBoost moved from CV RMSE 25.96 to 25.12, a reduction of 0.84. The search took 815.1 seconds.
- Random Forest moved from CV RMSE 26.30 to 26.86, an increase of 0.56. The search took 67.8 seconds.

## Error diagnostics

Residual standard deviation ranges from 14.34 to 59.78 across predicted-rate quartiles. The widest spread is in (125.223, 454.909]. The largest test error for the selected model is 388.26 ADR units.
A set of 65 test bookings with recorded ADR 75.00 and predicted ADR 454.91 accounts for 72.3% of the selected model's squared test error.
The deployed configuration produced 45 negative predictions. The linear baseline produced 55. The reported metrics use the models' original predictions.
The fitted linear baseline intercept is 92.816. Interpret the coefficients in the transformed feature space, bearing in mind dependencies between indicator columns and correlated booking information.

The figures and tables in this directory include per-fold search results, absolute errors, coefficient estimates, residuals and explained variance. The experiment methods and leakage decisions are described in the [ADR regression guide](../../../docs/regression.md).

[Supplementary KNN results](knn/comparison.csv) are reported separately from the frozen comparison.
