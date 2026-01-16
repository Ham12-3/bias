"""
Visualization module for sentiment and price analysis.

Generates time series and scatter plots using matplotlib.
Never saves blank plots - raises error if data is insufficient.
"""

from pathlib import Path
from typing import Optional, Tuple

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy import stats

from src.config import PipelineConfig
from src.diagnostics import DataQualityError
from src.logging_utils import get_logger

logger = get_logger(__name__)

# Set matplotlib style
plt.style.use('seaborn-v0_8-whitegrid')


class PlotError(Exception):
    """Raised when plotting fails due to insufficient data."""
    pass


def verify_plot_saved(path: Path, min_size: int = 1000) -> None:
    """
    Verify a plot file was saved with content.

    Args:
        path: Path to plot file
        min_size: Minimum file size in bytes

    Raises:
        PlotError: If file doesn't exist or is too small
    """
    if not path.exists():
        raise PlotError(f"Plot file not created: {path}")

    size = path.stat().st_size
    logger.info(f"Saved plot: {path} ({size} bytes)")

    if size < min_size:
        raise PlotError(f"Plot file suspiciously small ({size} bytes): {path}")


def save_error_plot(output_path: Path, message: str) -> None:
    """
    Save a plot with an error message instead of blank.

    Args:
        output_path: Where to save the error plot
        message: Error message to display
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.text(0.5, 0.5, message,
            ha='center', va='center',
            fontsize=14, color='red',
            transform=ax.transAxes,
            wrap=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title("Plot Error", fontsize=16, color='red')

    plt.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close(fig)

    logger.warning(f"Saved error plot: {output_path}")


def setup_figure(figsize: Tuple[int, int] = (10, 6)) -> Tuple[plt.Figure, plt.Axes]:
    """Create a new figure with consistent styling."""
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def plot_sentiment_timeseries(
    df: pd.DataFrame,
    output_path: Path,
    asset: str,
) -> None:
    """
    Plot sentiment metrics over time.

    Args:
        df: DataFrame with 'date', 'mean_sentiment', 'weighted_sentiment' columns
        output_path: Path to save the plot
        asset: Asset name for title

    Raises:
        PlotError: If data is insufficient
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate data
    if df.empty:
        msg = f"No data to plot: DataFrame is empty for {asset}"
        save_error_plot(output_path, msg)
        raise PlotError(msg)

    if 'date' not in df.columns:
        msg = "No 'date' column in DataFrame"
        save_error_plot(output_path, msg)
        raise PlotError(msg)

    if len(df) < 2:
        msg = f"Insufficient data: only {len(df)} rows (need at least 2)"
        save_error_plot(output_path, msg)
        raise PlotError(msg)

    logger.info(f"Plotting sentiment timeseries with {len(df)} data points")

    fig, ax = setup_figure(figsize=(12, 6))

    # Convert dates
    dates = pd.to_datetime(df["date"])

    # Plot both sentiment measures
    if "mean_sentiment" in df.columns:
        ax.plot(dates, df["mean_sentiment"], label="Mean Sentiment", color="#2196F3", linewidth=1.5)
    if "weighted_sentiment" in df.columns:
        ax.plot(dates, df["weighted_sentiment"], label="Weighted Sentiment", color="#FF9800", linewidth=1.5, alpha=0.8)

    # Add zero line
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    # Formatting
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Sentiment Score", fontsize=11)
    ax.set_title(f"Daily Sentiment for {asset} ({len(df)} days)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left")

    # Format x-axis dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.xticks(rotation=45)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    verify_plot_saved(output_path)


def plot_price_timeseries(
    df: pd.DataFrame,
    output_path: Path,
    asset: str,
) -> None:
    """
    Plot price over time.

    Args:
        df: DataFrame with 'date' and 'close' columns
        output_path: Path to save the plot
        asset: Asset name for title

    Raises:
        PlotError: If data is insufficient
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate data
    if df.empty:
        msg = f"No data to plot: DataFrame is empty for {asset}"
        save_error_plot(output_path, msg)
        raise PlotError(msg)

    if 'close' not in df.columns:
        msg = "No 'close' column in DataFrame"
        save_error_plot(output_path, msg)
        raise PlotError(msg)

    if len(df) < 2:
        msg = f"Insufficient data: only {len(df)} rows (need at least 2)"
        save_error_plot(output_path, msg)
        raise PlotError(msg)

    logger.info(f"Plotting price timeseries with {len(df)} data points")

    fig, ax = setup_figure(figsize=(12, 6))

    dates = pd.to_datetime(df["date"])

    ax.plot(dates, df["close"], color="#4CAF50", linewidth=1.5)

    # Formatting
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Price (USD)", fontsize=11)
    ax.set_title(f"Daily Price for {asset} ({len(df)} days)", fontsize=13, fontweight="bold")

    # Format price axis with commas
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    # Format x-axis dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.xticks(rotation=45)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    verify_plot_saved(output_path)


def plot_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    output_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    add_trendline: bool = True,
) -> None:
    """
    Create a scatter plot with optional trendline.

    Args:
        df: DataFrame with data
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        output_path: Path to save the plot
        title: Plot title
        x_label: X-axis label
        y_label: Y-axis label
        add_trendline: Whether to add linear best fit line

    Raises:
        PlotError: If data is insufficient
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Validate columns exist
    if x_col not in df.columns:
        msg = f"Column '{x_col}' not found in DataFrame"
        save_error_plot(output_path, msg)
        raise PlotError(msg)

    if y_col not in df.columns:
        msg = f"Column '{y_col}' not found in DataFrame"
        save_error_plot(output_path, msg)
        raise PlotError(msg)

    # Get clean data (no NaN)
    mask = ~(df[x_col].isna() | df[y_col].isna())
    x = df.loc[mask, x_col].values
    y = df.loc[mask, y_col].values

    # Validate we have enough data
    if len(x) < 3:
        msg = f"Insufficient data for scatter plot: only {len(x)} valid points (need at least 3)"
        save_error_plot(output_path, msg)
        raise PlotError(msg)

    logger.info(f"Plotting scatter with {len(x)} data points: {x_col} vs {y_col}")

    fig, ax = setup_figure(figsize=(10, 8))

    # Scatter plot
    ax.scatter(x, y, alpha=0.6, color="#2196F3", edgecolors="white", linewidth=0.5, s=50)

    # Add trendline
    if add_trendline and len(x) > 2:
        # Linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        x_line = np.linspace(x.min(), x.max(), 100)
        y_line = slope * x_line + intercept

        ax.plot(x_line, y_line, color="#F44336", linewidth=2, linestyle="--",
                label=f"Trend (R²={r_value**2:.3f})")

        # Compute and display Spearman correlation
        rho, pvalue = stats.spearmanr(x, y)
        stats_text = f"Spearman ρ = {rho:.3f}\np-value = {pvalue:.4f}\nn = {len(x)}"
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
                fontsize=10, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        ax.legend(loc="upper right")

    # Formatting
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(f"{title} (n={len(x)})", fontsize=13, fontweight="bold")

    # Add zero lines if appropriate
    if x.min() < 0 < x.max():
        ax.axvline(x=0, color="gray", linestyle=":", alpha=0.5)
    if y.min() < 0 < y.max():
        ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    verify_plot_saved(output_path)


def generate_all_plots(
    config: PipelineConfig,
    joined_df: pd.DataFrame,
) -> None:
    """
    Generate all visualization plots.

    Args:
        config: Pipeline configuration
        joined_df: Joined DataFrame with sentiment and returns

    Raises:
        PlotError: If any plot fails
    """
    asset = config.asset.asset
    output_dir = config.paths.reports_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Generating plots for {asset}...")
    logger.info(f"Joined data has {len(joined_df)} rows")

    # Validate we have data
    if joined_df.empty:
        raise DataQualityError(f"Cannot generate plots: joined DataFrame is empty for {asset}")

    if len(joined_df) < 3:
        raise DataQualityError(f"Cannot generate plots: only {len(joined_df)} rows (need at least 3)")

    plots_saved = []

    # Time series plots
    try:
        path = output_dir / "sentiment_timeseries.png"
        plot_sentiment_timeseries(
            df=joined_df,
            output_path=path,
            asset=asset,
        )
        plots_saved.append(path)
    except PlotError as e:
        logger.error(f"Sentiment timeseries plot failed: {e}")
        raise

    try:
        path = output_dir / "price_timeseries.png"
        plot_price_timeseries(
            df=joined_df,
            output_path=path,
            asset=asset,
        )
        plots_saved.append(path)
    except PlotError as e:
        logger.error(f"Price timeseries plot failed: {e}")
        raise

    # Scatter plots for mean sentiment
    horizons = ["1d", "3d", "7d"]
    for horizon in horizons:
        ret_col = f"fwd_return_{horizon}"
        if ret_col not in joined_df.columns:
            logger.warning(f"Column {ret_col} not found, skipping scatter plot")
            continue

        try:
            path = output_dir / f"scatter_mean_{horizon}.png"
            plot_scatter(
                df=joined_df,
                x_col="mean_sentiment",
                y_col=ret_col,
                output_path=path,
                title=f"Mean Sentiment vs {horizon} Forward Return ({asset})",
                x_label="Mean Daily Sentiment",
                y_label=f"{horizon} Forward Return",
            )
            plots_saved.append(path)
        except PlotError as e:
            logger.error(f"Scatter plot (mean, {horizon}) failed: {e}")
            raise

    # Scatter plots for weighted sentiment
    for horizon in horizons:
        ret_col = f"fwd_return_{horizon}"
        if ret_col not in joined_df.columns:
            continue

        try:
            path = output_dir / f"scatter_weighted_{horizon}.png"
            plot_scatter(
                df=joined_df,
                x_col="weighted_sentiment",
                y_col=ret_col,
                output_path=path,
                title=f"Weighted Sentiment vs {horizon} Forward Return ({asset})",
                x_label="Weighted Daily Sentiment",
                y_label=f"{horizon} Forward Return",
            )
            plots_saved.append(path)
        except PlotError as e:
            logger.error(f"Scatter plot (weighted, {horizon}) failed: {e}")
            raise

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info(f"PLOTS SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"Successfully saved {len(plots_saved)} plots:")
    for path in plots_saved:
        size = path.stat().st_size
        logger.info(f"  {path.name}: {size} bytes")
    logger.info(f"{'='*60}\n")
