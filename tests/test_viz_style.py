"""The shared chart style."""
import pandas as pd

from src import viz_style as ft


def test_correlations_use_coolwarm_from_minus_one_to_one():
    """Weak correlations must look weak: the scale does not stretch to the values in the file."""
    corr = pd.DataFrame([[1, 0.1, -0.2], [0.1, 1, 0.05], [-0.2, 0.05, 1]], index=list("abc"), columns=list("abc"))
    fig = ft.correlation_heatmap(corr)
    mesh = fig.axes[0].collections[0]
    assert mesh.get_cmap().name == "coolwarm" and mesh.get_clim() == (-1, 1)
    low, high = mesh.to_rgba([-1, 1])
    assert low[2] > low[0] and high[0] > high[2]                       # blue below zero, red above
    assert "blue = negative, red = positive" in " ".join(t.get_text() for t in fig.axes[0].texts)
