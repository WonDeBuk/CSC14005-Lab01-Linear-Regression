"""Metrics, model comparison and coefficient tables."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from . import config


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def cv_rmse_folds(model, X, y) -> np.ndarray:
    """RMSE of each fold of a shuffled K-fold on the training set."""
    folds = KFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    scores = []
    for train, val in folds.split(X):
        fitted = clone(model).fit(X.iloc[train], y.iloc[train])
        scores.append(np.sqrt(mean_squared_error(y.iloc[val], fitted.predict(X.iloc[val]))))
    return np.array(scores)


def nadeau_bengio_test(rmse_a: np.ndarray, rmse_b: np.ndarray, n_train: int) -> dict[str, float]:
    """Corrected resampled t-test (Nadeau & Bengio, 2003) on per-fold RMSE.

    Folds share training data, so the plain paired t-test understates the variance;
    the correction inflates it by (1/k + n_val/n_fit).
    """
    diff = rmse_a - rmse_b
    k = len(diff)
    n_val = n_train / k
    var = diff.var(ddof=1) * (1 / k + n_val / (n_train - n_val))
    t = diff.mean() / np.sqrt(var)
    return {"mean_diff": float(diff.mean()), "t": float(t), "p": float(2 * stats.t.sf(abs(t), k - 1))}


def holm_adjust(pvalues) -> np.ndarray:
    """Holm step-down adjustment: controls the family-wise error rate at alpha.

    Valid under any dependence between the tests (the CV comparisons share folds).
    """
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def coverage_by_quartile(y_true, lower, upper):
    """Share of y_true inside [lower, upper], overall and by quartile of y_true.

    Quartile bins are half-open: [min, Q1), [Q1, Q2), [Q2, Q3), [Q3, max].
    Returns (inside mask, quartile cut points, overall coverage, coverage per quartile).
    """
    y = np.asarray(y_true, dtype=float)
    inside = (y >= np.asarray(lower)) & (y <= np.asarray(upper))
    qs = np.quantile(y, [0.25, 0.5, 0.75])
    masks = [y < qs[0], (y >= qs[0]) & (y < qs[1]), (y >= qs[1]) & (y < qs[2]), y >= qs[2]]
    return inside, qs, float(inside.mean()), [float(inside[m].mean()) for m in masks]


def coefficients(model) -> pd.DataFrame:
    """Coefficients in g/km per original unit (standardized models are mapped back)."""
    names = model.named_steps["prep"].get_feature_names_out()
    est = model.named_steps["model"]
    coef, intercept = np.asarray(est.coef_, dtype=float), float(est.intercept_)
    if "scale" in model.named_steps:
        scaler = model.named_steps["scale"]
        coef = coef / scaler.scale_
        intercept -= float(coef @ scaler.mean_)
    return pd.DataFrame({"feature": ["(intercept)", *names], "coefficient": [intercept, *coef]})
