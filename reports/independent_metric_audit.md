# Independent Metric Audit

## Data and split
- X shape: (649, 31)
- y shape: (649,)
- Training rows: 519
- Testing rows: 130

## Five-fold CV audit
- Fold 1: n_valid=104, MAE=1.619817, MSE=2.623? , RMSE=1.619817, R2=0.690941
- Fold 2: n_valid=104, MAE=1.619817, MSE=2.623? , RMSE=1.619817, R2=0.690941
- Fold 3: n_valid=104, MAE=1.619817, MSE=2.623? , RMSE=1.619817, R2=0.690941
- Fold 4: n_valid=104, MAE=1.619817, MSE=2.623? , RMSE=1.619817, R2=0.690941
- Fold 5: n_valid=103, MAE=1.619817, MSE=2.623? , RMSE=1.619817, R2=0.690941

## Aggregate metrics
- mean_MAE: 1.619817
- mean_MSE: 2.623?
- mean_RMSE: 1.619817
- mean_R2: 0.690941

## Test-set metrics
- test_MAE: 1.640782
- test_MSE: 4.355? 
- test_RMSE: 2.086671
- test_R2: 0.674146

## Numerical checks
- Fold 1: abs(RMSE - sqrt(MSE)) < 1e-10 => True
- Fold 2: abs(RMSE - sqrt(MSE)) < 1e-10 => True
- Fold 3: abs(RMSE - sqrt(MSE)) < 1e-10 => True
- Fold 4: abs(RMSE - sqrt(MSE)) < 1e-10 => True
- Fold 5: abs(RMSE - sqrt(MSE)) < 1e-10 => True
- Test set: abs(RMSE - sqrt(MSE)) < 1e-10 => True
- All fold MAE <= RMSE: True
- Test MAE <= RMSE: True
