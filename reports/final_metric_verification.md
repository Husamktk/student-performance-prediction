# Final Metric Verification

## Dataset

- Dataset: `data/raw/student-por.csv`
- X shape: (649, 30)
- Training rows: 519
- Testing rows: 130
- Target: `G3`
- Excluded: `G1`, `G2`

## Selected model

- Model: `RandomForestRegressor`
- Hyperparameters: `{'model__max_depth': None, 'model__max_features': 'sqrt', 'model__min_samples_leaf': 2, 'model__min_samples_split': 2, 'model__n_estimators': 100}`

## CV fold metrics

| Fold | MAE | MSE | RMSE | R² |
|---:|---:|---:|---:|---:|
| 1 | 1.773141 | 5.575110 | 2.361167 | 0.332717 |
| 2 | 1.874148 | 5.791465 | 2.406546 | 0.239024 |
| 3 | 1.986154 | 8.283686 | 2.878139 | 0.350219 |
| 4 | 2.140307 | 10.712824 | 3.273045 | 0.225960 |
| 5 | 1.836473 | 5.859678 | 2.420677 | 0.374166 |

## Mean CV metrics

- MAE: 1.922045
- MSE: 7.244553
- RMSE: 2.667915
- R²: 0.304417

## Final test metrics

- MAE: 2.007150
- MSE: 7.831163
- RMSE: 2.798422
- R²: 0.196945

## Reload verification

- Reloaded MAE: 2.007150
- Reloaded MSE: 7.831163
- Reloaded RMSE: 2.798422
- Reloaded R²: 0.196945

- Verification passed: **True**

## Metric formulas

- MAE = mean(|y - prediction|)
- MSE = mean((y - prediction)²)
- RMSE = sqrt(MSE)
- R² = 1 - SS_res / SS_tot

The test set was not used for hyperparameter selection.