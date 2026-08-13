from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / 'data' / 'raw' / 'student-por.csv'


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, sep=';')
    return df


def build_feature_spec(df: pd.DataFrame):
    target = 'G3'
    excluded = {'G3', 'G1', 'G2'}
    feature_columns = [col for col in df.columns if col not in excluded]

    numerical_features = [
        'age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
        'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences'
    ]
    categorical_features = [
        col for col in feature_columns if col not in numerical_features
    ]

    return {
        'target': target,
        'feature_columns': feature_columns,
        'numerical_features': numerical_features,
        'categorical_features': categorical_features,
    }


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

    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, numerical_features),
        ('cat', categorical_pipeline, categorical_features)
    ], remainder='drop')

    return preprocessor


def prepare_features(df: pd.DataFrame):
    spec = build_feature_spec(df)
    X = df[spec['feature_columns']]
    y = df['G3']
    preprocessor = build_preprocessor(spec['numerical_features'], spec['categorical_features'])
    return X, y, spec, preprocessor
