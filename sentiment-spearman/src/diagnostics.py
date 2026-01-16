"""
Data quality diagnostics module.

Provides functions to inspect and validate data at each pipeline stage.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Set, Tuple

from src.logging_utils import get_logger

logger = get_logger(__name__)


def normalize_date_column(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """
    Normalize date column to string format YYYY-MM-DD.

    This ensures consistent date handling across all pipeline stages.

    Args:
        df: DataFrame with date column
        date_col: Name of the date column

    Returns:
        DataFrame with normalized date column as string YYYY-MM-DD
    """
    df = df.copy()

    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in DataFrame")

    # Convert to datetime first (handles various input formats)
    df[date_col] = pd.to_datetime(df[date_col], utc=True, errors='coerce')

    # Remove timezone and convert to date-only string
    df[date_col] = df[date_col].dt.tz_localize(None).dt.strftime('%Y-%m-%d')

    return df


def print_dataframe_summary(df: pd.DataFrame, name: str, date_col: str = "date") -> None:
    """
    Print comprehensive summary of a DataFrame.

    Args:
        df: DataFrame to summarize
        name: Name for logging
        date_col: Date column name
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"DATA QUALITY SUMMARY: {name}")
    logger.info(f"{'='*60}")

    logger.info(f"Row count: {len(df)}")
    logger.info(f"Columns: {list(df.columns)}")

    if len(df) == 0:
        logger.warning(f"WARNING: {name} is EMPTY!")
        return

    if date_col in df.columns:
        logger.info(f"Date column type: {df[date_col].dtype}")
        logger.info(f"Min date: {df[date_col].min()}")
        logger.info(f"Max date: {df[date_col].max()}")
        logger.info(f"Unique dates: {df[date_col].nunique()}")

        # Check for date format issues
        sample_date = df[date_col].iloc[0]
        logger.info(f"Sample date value: '{sample_date}' (type: {type(sample_date).__name__})")

    # NaN counts
    nan_counts = df.isna().sum()
    if nan_counts.any():
        logger.info(f"NaN counts per column:")
        for col, count in nan_counts.items():
            if count > 0:
                logger.info(f"  {col}: {count} ({100*count/len(df):.1f}%)")
    else:
        logger.info("No NaN values found")

    # Head and tail
    logger.info(f"\nFirst 3 rows:")
    for idx, row in df.head(3).iterrows():
        logger.info(f"  {dict(row)}")

    logger.info(f"\nLast 3 rows:")
    for idx, row in df.tail(3).iterrows():
        logger.info(f"  {dict(row)}")

    logger.info(f"{'='*60}\n")


def print_join_diagnostics(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    name1: str,
    name2: str,
    join_col: str = "date"
) -> Tuple[int, Set[str], Set[str]]:
    """
    Print detailed diagnostics about joining two DataFrames.

    Args:
        df1: First DataFrame
        df2: Second DataFrame
        name1: Name of first DataFrame
        name2: Name of second DataFrame
        join_col: Column to join on

    Returns:
        Tuple of (overlap_count, dates_only_in_df1, dates_only_in_df2)
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"JOIN DIAGNOSTICS: {name1} + {name2}")
    logger.info(f"{'='*60}")

    # Get unique dates as sets of strings
    dates1 = set(df1[join_col].astype(str).unique())
    dates2 = set(df2[join_col].astype(str).unique())

    logger.info(f"{name1} unique dates: {len(dates1)}")
    logger.info(f"{name2} unique dates: {len(dates2)}")

    # Check date formats match
    if dates1:
        sample1 = list(dates1)[0]
        logger.info(f"{name1} sample date: '{sample1}' (len={len(sample1)})")
    if dates2:
        sample2 = list(dates2)[0]
        logger.info(f"{name2} sample date: '{sample2}' (len={len(sample2)})")

    # Compute overlap
    overlap = dates1 & dates2
    only_in_1 = dates1 - dates2
    only_in_2 = dates2 - dates1

    logger.info(f"\nOverlapping dates: {len(overlap)}")
    logger.info(f"Dates only in {name1}: {len(only_in_1)}")
    logger.info(f"Dates only in {name2}: {len(only_in_2)}")

    if len(overlap) == 0:
        logger.error("CRITICAL: ZERO OVERLAPPING DATES!")
        logger.error(f"This will result in an empty joined dataset.")

        # Show sample dates from each
        logger.error(f"\nSample dates from {name1}:")
        for d in sorted(list(dates1))[:5]:
            logger.error(f"  '{d}'")
        logger.error(f"\nSample dates from {name2}:")
        for d in sorted(list(dates2))[:5]:
            logger.error(f"  '{d}'")
    else:
        # Show some examples of non-overlapping dates
        if only_in_1:
            logger.info(f"\n10 example dates in {name1} but not {name2}:")
            for d in sorted(list(only_in_1))[:10]:
                logger.info(f"  '{d}'")

        if only_in_2:
            logger.info(f"\n10 example dates in {name2} but not {name1}:")
            for d in sorted(list(only_in_2))[:10]:
                logger.info(f"  '{d}'")

    logger.info(f"{'='*60}\n")

    return len(overlap), only_in_1, only_in_2


def print_returns_diagnostics(df: pd.DataFrame) -> None:
    """
    Print diagnostics for forward returns columns.

    Args:
        df: DataFrame with forward return columns
    """
    logger.info(f"\n{'='*60}")
    logger.info("FORWARD RETURNS DIAGNOSTICS")
    logger.info(f"{'='*60}")

    logger.info(f"Total rows: {len(df)}")

    return_cols = [c for c in df.columns if c.startswith('fwd_return_')]

    for col in return_cols:
        if col in df.columns:
            valid = df[col].notna().sum()
            nan = df[col].isna().sum()
            logger.info(f"{col}: {valid} valid, {nan} NaN ({100*nan/len(df):.1f}% missing)")

            if valid > 0:
                logger.info(f"  Range: [{df[col].min():.4f}, {df[col].max():.4f}]")
                logger.info(f"  Mean: {df[col].mean():.4f}")

    # Check if we have enough valid returns
    if return_cols:
        all_valid = df.dropna(subset=return_cols)
        logger.info(f"\nRows with ALL forward returns valid: {len(all_valid)}")

        if len(all_valid) < 15:
            logger.warning(f"WARNING: Only {len(all_valid)} rows have all forward returns!")
            logger.warning("This may be because:")
            logger.warning("  1. Dataset is too short (need at least 7 extra days for 7d returns)")
            logger.warning("  2. Price data has gaps")

    logger.info(f"{'='*60}\n")


class DataQualityError(Exception):
    """Raised when data quality checks fail."""
    pass


def validate_joined_data(
    df: pd.DataFrame,
    min_rows: int = 15,
    stage_info: str = ""
) -> None:
    """
    Validate joined dataset has sufficient data.

    Args:
        df: Joined DataFrame
        min_rows: Minimum required rows
        stage_info: Additional context about what stage failed

    Raises:
        DataQualityError: If validation fails
    """
    if len(df) < min_rows:
        msg = f"""
{'='*60}
PIPELINE FAILED: INSUFFICIENT DATA
{'='*60}

Joined dataset has only {len(df)} rows (minimum required: {min_rows}).

{stage_info}

COMMON CAUSES:
1. Date format mismatch between sentiment and price data
2. Timezone offset causing dates to shift by 1 day
3. Keyword filtering too strict (no matching Reddit posts)
4. Date range too short for forward returns calculation
5. No overlapping dates between data sources

DEBUGGING STEPS:
1. Check the data quality summaries above
2. Look at the join diagnostics for date overlap
3. Verify date formats match (should be 'YYYY-MM-DD' strings)
4. Try increasing --days parameter
5. Try --mode dataset to use sample data

{'='*60}
"""
        raise DataQualityError(msg)


def verify_file_saved(path: Path, min_size: int = 100) -> None:
    """
    Verify a file was saved and has content.

    Args:
        path: Path to file
        min_size: Minimum file size in bytes

    Raises:
        DataQualityError: If file is missing or too small
    """
    if not path.exists():
        raise DataQualityError(f"File not saved: {path}")

    size = path.stat().st_size
    logger.info(f"Saved: {path} ({size} bytes)")

    if size < min_size:
        raise DataQualityError(f"File too small ({size} bytes): {path}")
