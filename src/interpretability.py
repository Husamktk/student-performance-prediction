import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from preprocess import load_data, build_feature_spec

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'raw' / 'student-por.csv'
REPORTS_DIR = ROOT / 'reports'
FIGURES_DIR = REPORTS_DIR / 'figures'
MODELS_DIR = ROOT / 'models'


def generate_feature_importance_report():
    df = load_data(DATA_PATH)
    spec = build_feature_spec(df)
    model = joblib.load(MODELS_DIR / 'final_model.joblib')

    preprocessor = model.named_steps['preprocessor']
    model_step = model.named_steps['model']

    transformed_feature_names = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == 'num':
            transformed_feature_names.extend(columns)
        elif name == 'cat':
            if hasattr(transformer, 'named_steps') and 'encoder' in transformer.named_steps:
                encoder = transformer.named_steps['encoder']
                if hasattr(encoder, 'get_feature_names_out'):
                    feature_names = encoder.get_feature_names_out(columns)
                    transformed_feature_names.extend(feature_names)
                else:
                    transformed_feature_names.extend(columns)
            else:
                transformed_feature_names.extend(columns)

    if hasattr(model_step, 'feature_importances_'):
        importances = model_step.feature_importances_
        importance_df = pd.DataFrame({
            'feature': transformed_feature_names,
            'importance': importances,
        })
    else:
        importance_df = pd.DataFrame({'feature': transformed_feature_names, 'importance': 0.0})

    importance_df = importance_df.sort_values('importance', ascending=False).head(15)
    importance_df.to_csv(REPORTS_DIR / 'feature_importance.csv', index=False)

    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_theme(style='whitegrid')
    plt.figure(figsize=(9, 5))
    sns.barplot(data=importance_df, x='importance', y='feature', orient='h')
    plt.title('Top predictive features')
    plt.xlabel('Relative importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'feature_importance.png', dpi=300)
    plt.close()

    with open(REPORTS_DIR / 'interpretability_summary.md', 'w', encoding='utf-8') as f:
        f.write('# Interpretability Summary\n\n')
        f.write('Feature importance reflects predictive contribution in the trained model, not causation.\n\n')
        f.write('Top features:\n')
        for _, row in importance_df.iterrows():
            f.write(f"- {row['feature']}: {row['importance']:.4f}\n")

    print('Saved feature importance outputs to', REPORTS_DIR)
    print('Saved feature importance figure to', FIGURES_DIR)


if __name__ == '__main__':
    generate_feature_importance_report()
