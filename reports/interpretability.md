# Student Performance Prediction — Model Interpretability

## Final model

RandomForestRegressor

## Purpose

This report explains which features the trained model found most useful for predicting the final grade `G3`.

## Leakage prevention

The model excludes `G1` and `G2` because they are prior grades and could leak information about the target `G3`.

## Methodology

The analysis uses the trained Random Forest pipeline saved in `models/final_model.joblib`. Feature importance values were extracted from the model's `feature_importances_` attribute. Categorical variables were one-hot encoded during preprocessing, so encoded categories such as `school_GP` and `school_MS` appear as separate transformed features.

## Top 15 Feature Importance

| Feature | Importance |
|---|---:|
| failures | 0.09971399038972976 |
| school_GP | 0.04579656663004822 |
| Medu | 0.04089966568607271 |
| absences | 0.03935168487974451 |
| Dalc | 0.03904050459532285 |
| Walc | 0.03900419914501561 |
| Fedu | 0.037660792226740895 |
| goout | 0.03741630324025604 |
| health | 0.03276777186944569 |
| higher_no | 0.03255876058679189 |
| age | 0.03204573205074208 |
| freetime | 0.03039280511617006 |
| higher_yes | 0.029902369964519747 |
| school_MS | 0.02941870123441308 |
| studytime | 0.0289515454612144 |

## Important Caveat

Feature importance represents predictive contribution within this trained model, not causal importance. A high feature importance does not prove that changing that feature will cause a student's grade to change.

## Limitations

- The test R² is modest at 0.196945.
- The dataset is relatively small and may not generalize broadly.
- Random Forest feature importance can be biased toward some feature types.
- One-hot encoded categories are represented separately in the importance ranking.
- `G1` and `G2` were intentionally excluded to avoid leakage.
- Predictions should not be treated as definitive assessments of students.

## Final Verified Model Performance

- Test MAE = 2.007150
- Test RMSE = 2.798422
- Test R² = 0.196945
