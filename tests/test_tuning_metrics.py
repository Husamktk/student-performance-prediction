import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'src'))

from tune import compute_regression_metrics


def test_compute_regression_metrics_returns_distinct_mae_and_rmse():
    y_true = [0, 2, 4]
    y_pred = [0, 1, 6]

    metrics = compute_regression_metrics(y_true, y_pred)

    assert metrics['mae'] == 1.0
    assert metrics['rmse'] == math.sqrt(2.0)
