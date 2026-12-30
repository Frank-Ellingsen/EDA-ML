"""Checks of a trained model: can its numbers be trusted? Judged on size, not p-values, which flag anything in large files."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve
from statsmodels.stats.stattools import durbin_watson

from src import viz_style as ft

OK, WATCH, BAD = "✅ OK", "⚠️ Look at", "❌ Broken"


def _grade(value, watch, bad) -> str:
    return BAD if value >= bad else WATCH if value >= watch else OK


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor: 1 = no overlap with the other columns, over 5 = mostly explained by them."""
    X = X.loc[:, X.std() > 1e-12]
    out = {}
    for c in X:
        others = np.column_stack([np.ones(len(X)), X.drop(columns=c)])
        fit = others @ np.linalg.lstsq(others, X[c], rcond=None)[0]
        left = ((X[c] - fit) ** 2).sum() / ((X[c] - X[c].mean()) ** 2).sum()
        out[c] = 1 / left if left > 1e-10 else np.inf
    return pd.Series(out, dtype=float).sort_values(ascending=False)


def regression_checks(X: pd.DataFrame, y, fitted, r2_test: float, numeric: list) -> dict:
    """The assumptions behind linear regression, checked on the training rows. Returns the table and a normal plot."""
    y, fitted = np.asarray(y, float), np.asarray(fitted, float)
    res = y - fitted
    sd = res.std()
    total = ((y - y.mean()) ** 2).sum()
    r2_train = 1 - (res ** 2).sum() / total if total else np.nan
    rows = []
    add = lambda name, value, status, text: rows.append({"Assumption": name, "Measured": value, "Status": status, "Meaning": text})
    if sd <= 1e-9 * max(1, np.abs(y).max()):
        add("Error", "0", WATCH, "The model is exactly right. Check whether a feature is calculated from the target.")
        return {"table": pd.DataFrame(rows), "fig": None}

    # Curvature: does the squared prediction explain what the line leaves behind?
    z = (fitted - fitted.mean()) / (fitted.std() or 1)
    bend = np.column_stack([np.ones_like(z), z, z ** 2])
    curve = 1 - ((res - bend @ np.linalg.lstsq(bend, res, rcond=None)[0]) ** 2).sum() / (res ** 2).sum()
    add("Straight line", f"{curve:.0%} of the error is a curve", _grade(curve, 0.05, 0.15),
        "If the error is curved, a straight line fits badly. Try log, square or a tree model.")
    dw = float(durbin_watson(res))
    add("Independent errors", f"Durbin-Watson {dw:.2f}", _grade(abs(dw - 2), 0.5, 1),
        "Close to 2 is good. A deviation means that neighbouring rows resemble each other. If the data is in date order, use Forecasting.")
    skew, tail = float(stats.skew(res)), float(stats.kurtosis(res))
    add("Normally distributed errors", f"Skewness {skew:+.2f}, kurtosis {tail:+.1f}", _grade(max(abs(skew), abs(tail) / 3), 0.5, 1),
        "Affects measures of uncertainty most, accuracy less. The log of the target often helps.")
    spread = float(stats.spearmanr(fitted, np.abs(res))[0]) if np.ptp(fitted) else 0.0
    add("Even spread", f"Correlation {spread:+.2f} between prediction and error", _grade(abs(spread), 0.2, 0.4),
        "If the error grows with the level, large predictions are less certain than RMSE suggests.")
    numeric = [c for c in numeric if c in X]
    v = vif(X[numeric]) if len(numeric) > 1 else pd.Series(dtype=float)
    if len(v):
        add("Distinct features", f"Highest VIF {v.iloc[0]:.1f} ({v.index[0]})", _grade(v.iloc[0], 5, 10),
            "Above 5: the feature is explained by the others, and the coefficients become unstable. Remove one, or use Ridge.")
    q, r = np.linalg.qr(np.column_stack([np.ones(len(X)), X]))
    q = q[:, np.abs(np.diag(r)) > 1e-8 * np.abs(np.diag(r)).max()]
    h = np.clip((q ** 2).sum(axis=1), 0, 1 - 1e-9)
    p = q.shape[1]
    cook = res ** 2 / (p * (res ** 2).sum() / max(1, len(y) - p)) * h / (1 - h) ** 2
    add("No single row decides", f"Highest Cook's distance {cook.max():.2f}", _grade(cook.max(), 0.5, 1),
        f"Above 1: one row moves the result a lot. Look at row {X.index[int(cook.argmax())]}.")
    gap = r2_train - r2_test
    add("Not overfitted", f"R² {r2_train:.2f} in training, {r2_test:.2f} in the test", _grade(gap, 0.1, 0.25),
        "Much better in training than in the test: the model has learned noise. Use fewer features or more regularization.")

    fig, ax = plt.subplots(figsize=(6, 4.6))
    (x_q, y_q), _ = stats.probplot(res / sd, dist="norm")
    if len(x_q) > 2000:
        keep = np.unique(np.r_[0:200, np.linspace(200, len(x_q) - 201, 1600).astype(int), len(x_q) - 200:len(x_q)])
        x_q, y_q = x_q[keep], y_q[keep]
    ax.scatter(x_q, y_q, s=14, color=ft.TEAL, alpha=0.6, edgecolors="none")
    ends = [min(x_q[0], y_q[0]), max(x_q[-1], y_q[-1])]
    ax.plot(ends, ends, color=ft.REFERENCE, ls="--", lw=1.4)
    ft.style_axes(ax, "Do the errors follow a normal distribution?", "Dots on the line = yes · off the line at the ends = more large errors",
                  xlabel="Expected (standard deviations)", ylabel="Measured error (standard deviations)", grid_axis="both")
    fig.tight_layout()
    return {"table": pd.DataFrame(rows), "fig": fig}


def calibration_plot(actual, probability):
    """When the model says 70 %, does it happen 70 % of the time?"""
    share, said = calibration_curve(actual, probability, n_bins=min(10, max(3, len(actual) // 20)), strategy="quantile")
    miss = float(np.mean(np.abs(share - said)))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot([0, 1], [0, 1], color=ft.REFERENCE, ls="--", lw=1.4)
    ax.plot(said, share, color=ft.TEAL, marker="o", ms=5, lw=2)
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ft.style_axes(ax, f"The probabilities are off by {100 * miss:.0f} percentage points on average",
                  "Below the line: the model is too sure · above: too cautious", xlabel="Probability from the model",
                  ylabel="Share that really were positive", grid_axis="both")
    fig.tight_layout()
    return fig
