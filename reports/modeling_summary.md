# Modeling Summary

## Preprocessing approach
- The modeling pipeline loads the raw student performance data from data/raw/student-por.csv.
- G3 is used as the target variable.
- G1 and G2 are excluded from the feature set to prevent target leakage.
- Numerical features are imputed with median values and scaled with StandardScaler.
- Categorical features are imputed with the most frequent value and encoded with OneHotEncoder.
- The preprocessing is applied inside a scikit-learn Pipeline, so it is fit only on the training data.

## Models tested
- LinearRegression
- Ridge
- RandomForestRegressor
- GradientBoostingRegressor
- HistGradientBoostingRegressor

## Evaluation methodology
- The data was split into 80% training and 20% testing with random_state=42.
- Five-fold cross-validation was used on the training set.
- Metrics reported: MAE, RMSE, and R².

## Model comparison
- The comparison results are saved to reports/model_comparison.csv.
- The best-performing model is saved to models/best_model.joblib.
- Additional metadata is saved to models/model_metadata.json.

## Best model
- The selected best model is the one with the highest test R² after the full pipeline was fit on the training data.

## Why the best model was selected
- The best model was selected based on the overall balance of cross-validated performance and test-set performance.
- The choice prioritizes generalization rather than purely fitting the training set.

## Limitations
- The dataset is relatively small for some tree-based methods, and the target is a discrete grade scale.
- The modeling stage is still at the baseline level and does not yet include hyperparameter tuning.

## Leakage confirmation
- G1 and G2 were intentionally excluded from the feature set to prevent leakage from prior-grade information.
