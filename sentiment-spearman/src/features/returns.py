"""
Forward returns calculation module.

Computes forward-looking returns at various horizons for correlation analysis.
"""

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.logging_utils import get_logger
from src.utils import save_dataframe, validate_dataframe

logger = get_logger(__name__)


def calculate_forward_returns(
    df: pd.DataFrame,
    horizons: List[int] = [1, 3, 7],
    price_col: str = "close",
) -> pd.DataFrame:
    """
    Calculate forward returns at specified horizons.

    Forward return at horizon h is defined as:
        fwd_return_h = close[t+h] / close[t] - 1

    Args:
        df: DataFrame with price data (must have 'date' and price_col columns)
        horizons: List of forward horizons in days
        price_col: Name of the price column

    Returns:
        DataFrame with original data plus forward return columns
    """
    validate_dataframe(df, ["date", price_col], "Price data")

    df = df.copy()

    # Ensure sorted by date
    df = df.sort_values("date").reset_index(drop=True)

    logger.info(f"Calculating forward returns for horizons: {horizons}")

    for h in horizons:
        col_name = f"fwd_return_{h}d"

        # Shift price forward by h days and calculate return
        future_price = df[price_col].shift(-h)
        df[col_name] = (future_price / df[price_col]) - 1

        # Log statistics (excluding NaN values)
        valid_returns = df[col_name].dropna()
        if len(valid_returns) > 0:
            logger.debug(
                f"  {col_name}: mean={valid_returns.mean():.4f}, "
                f"std={valid_returns.std():.4f}, "
                f"valid_rows={len(valid_returns)}"
            )

    # Log how many rows have all forward returns
    all_horizons = [f"fwd_return_{h}d" for h in horizons]
    complete_rows = df.dropna(subset=all_horizons)
    logger.info(f"Rows with complete forward returns: {len(complete_rows)} / {len(df)}")

    return df


def compute_forward_returns(
    config: PipelineConfig,
    prices_df: pd.DataFrame,
    horizons: List[int] = [1, 3, 7],
) -> pd.DataFrame:
    """
    Compute forward returns and save to processed directory.

    Args:
        config: Pipeline configuration
        prices_df: Price DataFrame with 'date' and 'close' columns
        horizons: Return horizons to calculate

    Returns:
        DataFrame with forward returns
    """
    asset = config.asset.asset

    # Calculate returns
    returns_df = calculate_forward_returns(prices_df, horizons=horizons)

    # Save processed data
    output_path = config.paths.processed_dir / f"daily_returns_{asset}.csv"
    save_dataframe(returns_df, output_path)

    return returns_df
