"""Forecast error metrics."""
import numpy as np


def mape(y_true, y_pred):
    """Mean Absolute Percentage Error, in %. Skips days where actual = 0."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def rmse(y_true, y_pred):
    """Root Mean Squared Error, in sales units."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def wape(y_true, y_pred):
    """Weighted APE, in %: total absolute error / total actual sales. Stable on low-volume series."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    total = np.abs(y_true).sum()
    return np.nan if total == 0 else np.abs(y_true - y_pred).sum() / total * 100
