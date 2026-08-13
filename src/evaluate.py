from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from preprocess import load_data, prepare_features
from sklearn.model_selection import train_test_split


def load_final_pipeline():
    return joblib.load(MODELS_DIR / 'final_model.joblib')

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'raw' / 'student-por.csv'
REPORTS_DIR = ROOT / 'reports'
FIGURES_DIR = REPORTS_DIR / 'figures'
MODELS_DIR = ROOT / 'models'


def make_evaluation_plots():
    df = load_data(DATA_PATH)
    X, y, spec, _ = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = load_final_pipeline()
    preds = pipeline.predict(X_test)

    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_theme(style='whitegrid')

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, preds, alpha=0.7)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual G3')
    plt.ylabel('Predicted G3')
    plt.title('Actual vs Predicted')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'actual_vs_predicted.png', dpi=300)
    plt.close()

    residuals = y_test - preds
    plt.figure(figsize=(6, 6))
    plt.scatter(preds, residuals, alpha=0.7)
    plt.axhline(0, color='red', linestyle='--')
    plt.xlabel('Predicted G3')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'residual_plot.png', dpi=300)
    plt.close()

    comparison = pd.read_csv(REPORTS_DIR / 'model_comparison.csv')
    plt.figure(figsize=(8, 4))
    sns.barplot(data=comparison, x='model', y='test_r2')
    plt.xticks(rotation=45, ha='right')
    plt.title('Model Comparison by Test R²')
    plt.ylabel('Test R²')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'model_comparison_chart.png', dpi=300)
    plt.close()

    print('Saved evaluation plots to', FIGURES_DIR)


if __name__ == '__main__':
    make_evaluation_plots()
