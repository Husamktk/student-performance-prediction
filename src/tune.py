import json
from pathlib import Path
from math import sqrt

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "student-por.csv"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATA
# ============================================================

def load_data():
    return pd.read_csv(DATA_PATH, sep=";")


def prepare_features(df):
    target = "G3"
    excluded = ["G1", "G2", "G3"]

    feature_columns = [
        column for column in df.columns
        if column not in excluded
    ]

    X = df[feature_columns].copy()
    y = df[target].copy()

    numerical_features = [
        "age",
        "Medu",
        "Fedu",
        "traveltime",
        "studytime",
        "failures",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
    ]

    categorical_features = [
        column
        for column in feature_columns
        if column not in numerical_features
    ]

    return (
        X,
        y,
        feature_columns,
        numerical_features,
        categorical_features,
    )


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor(
    numerical_features,
    categorical_features,
):

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    try:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )
    except TypeError:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
        )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                encoder,
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_pipeline,
                numerical_features,
            ),
            (
                "cat",
                categorical_pipeline,
                categorical_features,
            ),
        ],
        remainder="drop",
    )


# ============================================================
# MODELS + SEARCH SPACES
# ============================================================

def create_model_searches(
    preprocessor,
):

    models = []

    # --------------------------------------------------------
    # Gradient Boosting
    # --------------------------------------------------------

    gbr = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                GradientBoostingRegressor(
                    random_state=42
                ),
            ),
        ]
    )

    gbr_params = {
        "model__n_estimators": [50, 100, 150, 200],
        "model__learning_rate": [
            0.01,
            0.05,
            0.1,
            0.2,
        ],
        "model__max_depth": [2, 3, 4, 5],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    }

    models.append(
        (
            "GradientBoostingRegressor",
            gbr,
            gbr_params,
        )
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    rf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    rf_params = {
        "model__n_estimators": [
            100,
            200,
            300,
        ],
        "model__max_depth": [
            None,
            5,
            10,
            15,
            20,
        ],
        "model__min_samples_split": [
            2,
            5,
            10,
        ],
        "model__min_samples_leaf": [
            1,
            2,
            4,
        ],
        "model__max_features": [
            "sqrt",
            "log2",
            1.0,
        ],
    }

    models.append(
        (
            "RandomForestRegressor",
            rf,
            rf_params,
        )
    )

    # --------------------------------------------------------
    # Hist Gradient Boosting
    # --------------------------------------------------------

    hgb = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                HistGradientBoostingRegressor(
                    random_state=42
                ),
            ),
        ]
    )

    hgb_params = {
        "model__max_iter": [
            100,
            200,
            300,
        ],
        "model__learning_rate": [
            0.01,
            0.05,
            0.1,
        ],
        "model__max_leaf_nodes": [
            15,
            31,
            63,
        ],
        "model__l2_regularization": [
            0.0,
            0.1,
            1.0,
        ],
    }

    models.append(
        (
            "HistGradientBoostingRegressor",
            hgb,
            hgb_params,
        )
    )

    return models


# ============================================================
# INDEPENDENT CV METRICS
# ============================================================

def calculate_cv_metrics(
    pipeline,
    X_train,
    y_train,
):

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    fold_results = []

    for fold_number, (train_idx, valid_idx) in enumerate(
        kfold.split(X_train),
        start=1,
    ):

        X_fold_train = X_train.iloc[train_idx]
        X_fold_valid = X_train.iloc[valid_idx]

        y_fold_train = y_train.iloc[train_idx]
        y_fold_valid = y_train.iloc[valid_idx]

        fold_pipeline = clone(pipeline)

        fold_pipeline.fit(
            X_fold_train,
            y_fold_train,
        )

        predictions = fold_pipeline.predict(
            X_fold_valid
        )

        mae = mean_absolute_error(
            y_fold_valid,
            predictions,
        )

        mse = mean_squared_error(
            y_fold_valid,
            predictions,
        )

        rmse = sqrt(mse)

        r2 = r2_score(
            y_fold_valid,
            predictions,
        )

        fold_results.append(
            {
                "fold": fold_number,
                "n_valid": len(valid_idx),
                "mae": mae,
                "mse": mse,
                "rmse": rmse,
                "r2": r2,
            }
        )

    return fold_results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("STUDENT PERFORMANCE MODEL TUNING")
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    df = load_data()

    print(f"Dataset shape: {df.shape}")

    # --------------------------------------------------------
    # Prepare features
    # --------------------------------------------------------

    (
        X,
        y,
        feature_columns,
        numerical_features,
        categorical_features,
    ) = prepare_features(df)

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    print("\nExcluded columns:")
    print(["G1", "G2", "G3"])

    print("\nTarget:")
    print("G3")

    # --------------------------------------------------------
    # Train / test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    print("\nSplit:")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")

    # --------------------------------------------------------
    # Preprocessor
    # --------------------------------------------------------

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features,
    )

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    model_searches = create_model_searches(
        preprocessor
    )

    tuning_results = []

    # --------------------------------------------------------
    # Hyperparameter tuning
    # --------------------------------------------------------

    for (
        model_name,
        pipeline,
        param_grid,
    ) in model_searches:

        print("\n" + "-" * 70)
        print(f"TUNING: {model_name}")
        print("-" * 70)

        search_cv = KFold(
            n_splits=5,
            shuffle=True,
            random_state=42,
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=20,
            scoring="neg_root_mean_squared_error",
            cv=search_cv,
            random_state=42,
            n_jobs=-1,
            refit=True,
        )

        search.fit(
            X_train,
            y_train,
        )

        best_pipeline = search.best_estimator_

        print("Best parameters:")
        print(search.best_params_)

        print(
            f"Best CV RMSE from search: "
            f"{-search.best_score_:.6f}"
        )

        # ----------------------------------------------------
        # Independent CV audit
        # ----------------------------------------------------

        fold_results = calculate_cv_metrics(
            best_pipeline,
            X_train,
            y_train,
        )

        mean_cv_mae = np.mean(
            [row["mae"] for row in fold_results]
        )

        mean_cv_mse = np.mean(
            [row["mse"] for row in fold_results]
        )

        mean_cv_rmse = np.mean(
            [row["rmse"] for row in fold_results]
        )

        mean_cv_r2 = np.mean(
            [row["r2"] for row in fold_results]
        )

        # ----------------------------------------------------
        # Final test evaluation
        # ----------------------------------------------------

        best_pipeline.fit(
            X_train,
            y_train,
        )

        test_predictions = best_pipeline.predict(
            X_test
        )

        test_mae = mean_absolute_error(
            y_test,
            test_predictions,
        )

        test_mse = mean_squared_error(
            y_test,
            test_predictions,
        )

        test_rmse = sqrt(test_mse)

        test_r2 = r2_score(
            y_test,
            test_predictions,
        )

        print("\nCV fold results:")

        for row in fold_results:

            print(
                f"Fold {row['fold']}: "
                f"MAE={row['mae']:.6f}, "
                f"MSE={row['mse']:.6f}, "
                f"RMSE={row['rmse']:.6f}, "
                f"R2={row['r2']:.6f}"
            )

        print("\nMean CV metrics:")
        print(f"MAE : {mean_cv_mae:.6f}")
        print(f"MSE : {mean_cv_mse:.6f}")
        print(f"RMSE: {mean_cv_rmse:.6f}")
        print(f"R2  : {mean_cv_r2:.6f}")

        print("\nTest metrics:")
        print(f"MAE : {test_mae:.6f}")
        print(f"MSE : {test_mse:.6f}")
        print(f"RMSE: {test_rmse:.6f}")
        print(f"R2  : {test_r2:.6f}")

        tuning_results.append(
            {
                "model": model_name,
                "best_params": json.dumps(
                    search.best_params_,
                    sort_keys=True,
                ),
                "cv_mae": mean_cv_mae,
                "cv_mse": mean_cv_mse,
                "cv_rmse": mean_cv_rmse,
                "cv_r2": mean_cv_r2,
                "test_mae": test_mae,
                "test_mse": test_mse,
                "test_rmse": test_rmse,
                "test_r2": test_r2,
            }
        )

    # --------------------------------------------------------
    # Model selection
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        tuning_results
    )

    results_df.sort_values(
        "cv_rmse",
        ascending=True,
        inplace=True,
    )

    results_df.reset_index(
        drop=True,
        inplace=True,
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results_path = (
        REPORTS_DIR /
        "tuning_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    # --------------------------------------------------------
    # Train final selected model
    # --------------------------------------------------------

    best_model_name = results_df.iloc[0]["model"]

    best_params_json = results_df.iloc[0][
        "best_params"
    ]

    best_params = json.loads(
        best_params_json
    )

    model_lookup = {
        name: (
            pipeline,
            params,
        )
        for name, pipeline, params
        in model_searches
    }

    final_base_pipeline = model_lookup[
        best_model_name
    ][0]

    final_pipeline = clone(
        final_base_pipeline
    )

    final_pipeline.set_params(
        **best_params
    )

    final_pipeline.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------------
    # Independent final test verification
    # --------------------------------------------------------

    final_predictions = final_pipeline.predict(
        X_test
    )

    final_mae = mean_absolute_error(
        y_test,
        final_predictions,
    )

    final_mse = mean_squared_error(
        y_test,
        final_predictions,
    )

    final_rmse = sqrt(final_mse)

    final_r2 = r2_score(
        y_test,
        final_predictions,
    )

    # --------------------------------------------------------
    # Save final model
    # --------------------------------------------------------

    model_path = (
        MODELS_DIR /
        "final_model.joblib"
    )

    joblib.dump(
        final_pipeline,
        model_path,
    )

    # --------------------------------------------------------
    # Reload saved model
    # --------------------------------------------------------

    reloaded_model = joblib.load(
        model_path
    )

    reloaded_predictions = (
        reloaded_model.predict(X_test)
    )

    reload_mae = mean_absolute_error(
        y_test,
        reloaded_predictions,
    )

    reload_mse = mean_squared_error(
        y_test,
        reloaded_predictions,
    )

    reload_rmse = sqrt(
        reload_mse
    )

    reload_r2 = r2_score(
        y_test,
        reloaded_predictions,
    )

    # --------------------------------------------------------
    # Verification
    # --------------------------------------------------------

    verification_passed = (
        np.isclose(
            final_mae,
            reload_mae,
        )
        and np.isclose(
            final_rmse,
            reload_rmse,
        )
        and np.isclose(
            final_r2,
            reload_r2,
        )
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    best_row = results_df.iloc[0]

    metadata = {
        "target": "G3",
        "excluded_features": [
            "G1",
            "G2",
        ],
        "feature_columns": feature_columns,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "model": best_model_name,
        "best_params": best_params,
        "split": {
            "test_size": 0.20,
            "random_state": 42,
        },
        "cross_validation": {
            "n_splits": 5,
            "shuffle": True,
            "random_state": 42,
            "folds": [
                row
                for row in calculate_cv_metrics(
                    final_pipeline,
                    X_train,
                    y_train,
                )
            ],
            "mean_mae": float(
                best_row["cv_mae"]
            ),
            "mean_mse": float(
                best_row["cv_mse"]
            ),
            "mean_rmse": float(
                best_row["cv_rmse"]
            ),
            "mean_r2": float(
                best_row["cv_r2"]
            ),
        },
        "test_metrics": {
            "mae": float(final_mae),
            "mse": float(final_mse),
            "rmse": float(final_rmse),
            "r2": float(final_r2),
        },
        "reloaded_model_metrics": {
            "mae": float(reload_mae),
            "mse": float(reload_mse),
            "rmse": float(reload_rmse),
            "r2": float(reload_r2),
        },
        "reload_verification_passed": bool(
            verification_passed
        ),
    }

    metadata_path = (
        MODELS_DIR /
        "final_model_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Verification report
    # --------------------------------------------------------

    report_path = (
        REPORTS_DIR /
        "final_metric_verification.md"
    )

    report_lines = [
        "# Final Metric Verification",
        "",
        "## Dataset",
        "",
        f"- Dataset: `data/raw/student-por.csv`",
        f"- X shape: {X.shape}",
        f"- Training rows: {len(X_train)}",
        f"- Testing rows: {len(X_test)}",
        "- Target: `G3`",
        "- Excluded: `G1`, `G2`",
        "",
        "## Selected model",
        "",
        f"- Model: `{best_model_name}`",
        f"- Hyperparameters: `{best_params}`",
        "",
        "## CV fold metrics",
        "",
        "| Fold | MAE | MSE | RMSE | R² |",
        "|---:|---:|---:|---:|---:|",
    ]

    final_fold_results = calculate_cv_metrics(
        final_pipeline,
        X_train,
        y_train,
    )

    for row in final_fold_results:

        report_lines.append(
            f"| {row['fold']} | "
            f"{row['mae']:.6f} | "
            f"{row['mse']:.6f} | "
            f"{row['rmse']:.6f} | "
            f"{row['r2']:.6f} |"
        )

    report_lines.extend(
        [
            "",
            "## Mean CV metrics",
            "",
            f"- MAE: {np.mean([r['mae'] for r in final_fold_results]):.6f}",
            f"- MSE: {np.mean([r['mse'] for r in final_fold_results]):.6f}",
            f"- RMSE: {np.mean([r['rmse'] for r in final_fold_results]):.6f}",
            f"- R²: {np.mean([r['r2'] for r in final_fold_results]):.6f}",
            "",
            "## Final test metrics",
            "",
            f"- MAE: {final_mae:.6f}",
            f"- MSE: {final_mse:.6f}",
            f"- RMSE: {final_rmse:.6f}",
            f"- R²: {final_r2:.6f}",
            "",
            "## Reload verification",
            "",
            f"- Reloaded MAE: {reload_mae:.6f}",
            f"- Reloaded MSE: {reload_mse:.6f}",
            f"- Reloaded RMSE: {reload_rmse:.6f}",
            f"- Reloaded R²: {reload_r2:.6f}",
            "",
            f"- Verification passed: **{verification_passed}**",
            "",
            "## Metric formulas",
            "",
            "- MAE = mean(|y - prediction|)",
            "- MSE = mean((y - prediction)²)",
            "- RMSE = sqrt(MSE)",
            "- R² = 1 - SS_res / SS_tot",
            "",
            "The test set was not used for hyperparameter selection.",
        ]
    )

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # FINAL TERMINAL OUTPUT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL SELECTED MODEL")
    print("=" * 70)

    print(
        f"Model: {best_model_name}"
    )

    print(
        f"Hyperparameters: {best_params}"
    )

    print("\nFinal CV metrics:")

    for row in final_fold_results:

        print(
            f"Fold {row['fold']}: "
            f"MAE={row['mae']:.6f}, "
            f"MSE={row['mse']:.6f}, "
            f"RMSE={row['rmse']:.6f}, "
            f"R2={row['r2']:.6f}"
        )

    print(
        f"\nMean CV MAE: "
        f"{np.mean([r['mae'] for r in final_fold_results]):.6f}"
    )

    print(
        f"Mean CV RMSE: "
        f"{np.mean([r['rmse'] for r in final_fold_results]):.6f}"
    )

    print(
        f"Mean CV R2: "
        f"{np.mean([r['r2'] for r in final_fold_results]):.6f}"
    )

    print("\nFinal test metrics:")

    print(
        f"Test MAE: {final_mae:.6f}"
    )

    print(
        f"Test MSE: {final_mse:.6f}"
    )

    print(
        f"Test RMSE: {final_rmse:.6f}"
    )

    print(
        f"Test R2: {final_r2:.6f}"
    )

    print("\nReloaded model verification:")

    print(
        f"Reloaded MAE: {reload_mae:.6f}"
    )

    print(
        f"Reloaded MSE: {reload_mse:.6f}"
    )

    print(
        f"Reloaded RMSE: {reload_rmse:.6f}"
    )

    print(
        f"Reloaded R2: {reload_r2:.6f}"
    )

    print(
        f"\nVerification passed: "
        f"{verification_passed}"
    )

    print("\nArtifacts created:")
    print(results_path)
    print(model_path)
    print(metadata_path)
    print(report_path)


if __name__ == "__main__":
    main()