import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'raw' / 'student-por.csv'
REPORT_PATH = ROOT / 'reports' / 'independent_metric_audit.md'


def build_preprocessor(numerical_features, categorical_features):
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    try:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', encoder)
    ])
    return ColumnTransformer([
        ('num', numeric_pipeline, numerical_features),
        ('cat', categorical_pipeline, categorical_features)
    ], remainder='drop')


def main():
    df = pd.read_csv(DATA_PATH, sep=';')
    y = df['G3']
    excluded = {'G3', 'G1', 'G2'}
    X = df.drop(columns=list(excluded))

    print('X.shape', X.shape)
    print('y.shape', y.shape)
    print('X.head()')
    print(X.head().to_string())
    print('y.head()')
    print(y.head().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
    )

    print('Training rows', len(X_train))
    print('Testing rows', len(X_test))

    numerical_features = [
        'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
        'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences'
    ]
    categorical_features = [col for col in X.columns if col not in numerical_features]

    preprocessor = build_preprocessor(numerical_features, categorical_features)
    model = GradientBoostingRegressor(
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=1,
        min_samples_split=2,
        n_estimators=100,
        random_state=42,
    )
    base_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model),
    ])

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_results = []

    for fold_idx, (train_idx, valid_idx) in enumerate(kfold.split(X_train), start=1):
        fold_pipeline = clone(base_pipeline)
        X_tr = X_train.iloc[train_idx]
        y_tr = y_train.iloc[train_idx]
        X_val = X_train.iloc[valid_idx]
        y_val = y_train.iloc[valid_idx]

        fold_pipeline.fit(X_tr, y_tr)
        predictions = fold_pipeline.predict(X_val)

        mae = mean_absolute_error(y_val, predictions)
        mse = mean_squared_error(y_val, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_val, predictions)

        fold_results.append({
            'fold': fold_idx,
            'n_valid': len(y_val),
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'predictions': predictions,
            'actual': y_val.to_numpy(),
        })

        print(f'Fold {fold_idx}')
        print('Validation rows', len(y_val))
        print('MAE', f'{mae:.10f}')
        print('MSE', f'{mse:.10f}')
        print('RMSE', f'{rmse:.10f}')
        print('R2', f'{r2:.10f}')
        print('Predictions first 5', np.array2string(predictions[:5], precision=10))
        print('Actual first 5', np.array2string(y_val.to_numpy()[:5], precision=10))
        print('min/max/mean/std', np.min(predictions), np.max(predictions), np.mean(predictions), np.std(predictions))
        print('RMSE check', abs(rmse - np.sqrt(mse)) < 1e-10)
        print('MAE <= RMSE', mae <= rmse)

    mean_mae = float(np.mean([r['mae'] for r in fold_results]))
    mean_mse = float(np.mean([r['mse'] for r in fold_results]))
    mean_rmse = float(np.mean([r['rmse'] for r in fold_results]))
    mean_r2 = float(np.mean([r['r2'] for r in fold_results]))

    final_pipeline = clone(base_pipeline)
    final_pipeline.fit(X_train, y_train)
    test_predictions = final_pipeline.predict(X_test)

    test_mae = mean_absolute_error(y_test, test_predictions)
    test_mse = mean_squared_error(y_test, test_predictions)
    test_rmse = np.sqrt(test_mse)
    test_r2 = r2_score(y_test, test_predictions)

    print('Mean MAE', f'{mean_mae:.10f}')
    print('Mean MSE', f'{mean_mse:.10f}')
    print('Mean RMSE', f'{mean_rmse:.10f}')
    print('Mean R2', f'{mean_r2:.10f}')
    print('Test MAE', f'{test_mae:.10f}')
    print('Test MSE', f'{test_mse:.10f}')
    print('Test RMSE', f'{test_rmse:.10f}')
    print('Test R2', f'{test_r2:.10f}')
    print('Test RMSE check', abs(test_rmse - np.sqrt(test_mse)) < 1e-10)
    print('Test MAE <= RMSE', test_mae <= test_rmse)

    lines = []
    lines.append('# Independent Metric Audit')
    lines.append('')
    lines.append('## Data and split')
    lines.append(f'- X shape: {X.shape}')
    lines.append(f'- y shape: {y.shape}')
    lines.append(f'- Training rows: {len(X_train)}')
    lines.append(f'- Testing rows: {len(X_test)}')
    lines.append('')
    lines.append('## Five-fold CV audit')
    for result in fold_results:
        lines.append(f"- Fold {result['fold']}: n_valid={result['n_valid']}, MAE={result['mae']:.10f}, MSE={result['mse']:.10f}, RMSE={result['rmse']:.10f}, R2={result['r2']:.10f}")
        lines.append(f"  - Predictions first 5: {np.array2string(result['predictions'][:5], precision=10)}")
        lines.append(f"  - Actual first 5: {np.array2string(result['actual'][:5], precision=10)}")
    lines.append('')
    lines.append('## Aggregate metrics')
    lines.append(f"- mean_MAE: {mean_mae:.10f}")
    lines.append(f"- mean_MSE: {mean_mse:.10f}")
    lines.append(f"- mean_RMSE: {mean_rmse:.10f}")
    lines.append(f"- mean_R2: {mean_r2:.10f}")
    lines.append('')
    lines.append('## Test-set metrics')
    lines.append(f"- test_MAE: {test_mae:.10f}")
    lines.append(f"- test_MSE: {test_mse:.10f}")
    lines.append(f"- test_RMSE: {test_rmse:.10f}")
    lines.append(f"- test_R2: {test_r2:.10f}")
    lines.append('')
    lines.append('## Numerical checks')
    for result in fold_results:
        lines.append(f"- Fold {result['fold']}: abs(RMSE - sqrt(MSE)) < 1e-10 => {abs(result['rmse'] - np.sqrt(result['mse'])) < 1e-10}")
    lines.append(f"- Test set: abs(RMSE - sqrt(MSE)) < 1e-10 => {abs(test_rmse - np.sqrt(test_mse)) < 1e-10}")
    lines.append(f"- All fold MAE <= RMSE: {all(r['mae'] <= r['rmse'] for r in fold_results)}")
    lines.append(f"- Test MAE <= RMSE: {test_mae <= test_rmse}")

    REPORT_PATH.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('INDEPENDENT AUDIT COMPLETE')
    print('REPORT', REPORT_PATH)


if __name__ == '__main__':
    main()
