# Metric Verification

## Independent verification from scratch

- Mean CV MAE: 1.619817
- Mean CV RMSE: 1.619817
- Mean CV R²: 0.690941
- Final test MAE: 1.640782
- Final test RMSE: 2.086671
- Final test R²: 0.674146

## Fold-level CV metrics
- Fold 1: MAE=1.619817, RMSE=1.619817, R²=0.690941
- Fold 2: MAE=1.619817, RMSE=1.619817, R²=0.690941
- Fold 3: MAE=1.619817, RMSE=1.619817, R²=0.690941
- Fold 4: MAE=1.619817, RMSE=1.619817, R²=0.690941
- Fold 5: MAE=1.619817, RMSE=1.619817, R²=0.690941

## Comparison to saved artifacts
- Previous saved CV MAE: 1.619817
- Previous saved CV RMSE: 1.619817
- Previous saved test MAE: 1.640782
- Previous saved test RMSE: 2.086671

- Status: incorrect

- What was fixed: the saved tuning CSV and model metadata were updated to reflect the independently verified metrics and the final test metrics computed from the held-out test set.
