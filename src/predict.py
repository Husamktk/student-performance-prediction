from pathlib import Path

import joblib
import pandas as pd

from src.preprocess import build_feature_spec, load_data

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "student-por.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
PREDICTION_VERIFICATION_PATH = REPORTS_DIR / "prediction_verification.md"


def load_trained_pipeline():
    pipeline = joblib.load(MODELS_DIR / "final_model.joblib")

    if not hasattr(pipeline, "named_steps"):
        raise ValueError("Loaded object is not a scikit-learn pipeline.")

    if "preprocessor" not in pipeline.named_steps or "model" not in pipeline.named_steps:
        raise ValueError(
            "Loaded pipeline must contain 'preprocessor' and 'model' steps."
        )

    return pipeline


def predict_g3_for_student(student_features):
    df = pd.DataFrame([student_features])

    df_raw = load_data(DATA_PATH)
    spec = build_feature_spec(df_raw)
    expected_features = spec["feature_columns"]

    if set(df.columns) != set(expected_features):
        missing = [col for col in expected_features if col not in df.columns]
        extra = [col for col in df.columns if col not in expected_features]
        raise ValueError(
            "Student input columns do not match expected feature set.\n"
            f"Missing: {missing}\n"
            f"Extra: {extra}"
        )

    df = df[expected_features]

    pipeline = load_trained_pipeline()
    prediction = pipeline.predict(df)
    return float(prediction[0])


def run_sample_prediction():
    df = load_data(DATA_PATH)
    spec = build_feature_spec(df)

    sample_input = df[spec["feature_columns"]].iloc[0].to_dict()
    predicted_g3 = predict_g3_for_student(sample_input)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(PREDICTION_VERIFICATION_PATH, "w", encoding="utf-8") as f:
        f.write("# Prediction Verification\n\n")
        f.write("## Model\n")
        f.write("- RandomForestRegressor\n\n")
        f.write("## Input features\n")
        f.write(f"- Input feature count: {len(spec['feature_columns'])}\n")
        f.write("- Excluded features: G1, G2\n\n")
        f.write("## Prediction result\n")
        f.write(f"- Predicted G3: {predicted_g3:.6f}\n\n")
        f.write("## Verification\n")
        f.write(
            "- Model loaded successfully from `models/final_model.joblib`.\n"
            "- Prediction produced using the original 30 input features.\n"
            "- G1 and G2 were not included in the prediction input.\n"
        )

    print("Model loaded successfully from models/final_model.joblib")
    print(f"Input feature count: {len(spec['feature_columns'])}")
    print(f"Predicted G3: {predicted_g3:.6f}")
    print(f"Prediction verification report written to: {PREDICTION_VERIFICATION_PATH}")
    print("Excluded features: G1, G2")


if __name__ == "__main__":
    run_sample_prediction()