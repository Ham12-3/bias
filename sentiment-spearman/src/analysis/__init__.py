"""
Analysis modules for Spearman correlation and visualization.
"""

from src.analysis.plots import PlotError, generate_all_plots
from src.analysis.spearman import compute_spearman_analysis, join_sentiment_returns

__all__ = [
    "compute_spearman_analysis",
    "join_sentiment_returns",
    "generate_all_plots",
    "PlotError",
]
