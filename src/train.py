import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from sklearn.pipeline import Pipeline

from preprocess import load_data, prepare_features, build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'raw' / 'student-por.csv'
REPORTS_DIR = ROOT / 'reports'
FIGURES_DIR = REPORTS_DIR / 'figures'
MODELS_DIR = ROOT / 'models'


def make_model_specs():
    return [
        ('LinearRegression', LinearRegression()),
        ('Ridge', Ridge(random_state=42)),
        ('RandomForestRegressor', RandomForestRegressor(random_state=42, n_estimators=200)),
        ('GradientBoostingRegressor', GradientBoostingRegressor(random_state=42)),
        ('HistGradientBoostingRegressor', HistGradientBoostingRegressor(random_state=42))
    ]


def evaluate_model(model, X_train, y_train, X_test, y_test):
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    pipeline = Pipeline([
        ('preprocessor', build_preprocessor(
            ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences'],
            ['school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob', 'reason', 'guardian', 'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']
        )),
        ('model', model)
    ])
    cv_mae = -cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='neg_mean_absolute_error').mean()
    cv_rmse = -cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='neg_root_mean_squared_error').mean()
    cv_r2 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='r2').mean()

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    test_mae = mean_absolute_error(y_test, preds)
    test_rmse = mean_squared_error(y_test, preds, squared=False)
    test_r2 = r2_score(y_test, preds)

    return {
        'model': model.__class__.__name__,
        'cv_mae': cv_mae,
        'cv_rmse': cv_rmse,
        'cv_r2': cv_r2,
        'test_mae': test_mae,
        'test_rmse': test_rmse,
        'test_r2': test_r2,
        'pipeline': pipeline,
    }


def main():
    df = load_data(DATA_PATH)
    X, y, spec, _ = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = []
    for name, model in make_model_specs():
        result = evaluate_model(model, X_train, y_train, X_test, y_test)
        results.append(result)

    results_df = pd.DataFrame(results)
    results_df = results_df[['model', 'cv_mae', 'cv_rmse', 'cv_r2', 'test_mae', 'test_rmse', 'test_r2']]
    results_df.sort_values('test_r2', ascending=False, inplace=True)
    results_df.to_csv(REPORTS_DIR / 'model_comparison.csv', index=False)

    best_result = results_df.iloc[0]
    best_pipeline = next(item['pipeline'] for item in results if item['model'] == best_result['model'])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODELS_DIR / 'best_model.joblib')

    metadata = {
        'target': 'G3',
        'excluded_features': ['G1', 'G2'],
        'feature_columns': X.columns.tolist(),
        'numerical_features': ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences'],
        'categorical_features': ['school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob', 'reason', 'guardian', 'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic'],
        'best_model': best_result['model']
    }
    with open(ROOT / 'models' / 'model_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    print(results_df.to_string(index=False))
    print(f'Best model: {best_result["model"]}')


if __name__ == '__main__':
    main()
