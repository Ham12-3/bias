"""
Spearman correlation analysis module.

Computes rank correlations between sentiment metrics and forward returns.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.config import PipelineConfig
from src.diagnostics import (
    DataQualityError,
    normalize_date_column,
    print_dataframe_summary,
    print_join_diagnostics,
    print_returns_diagnostics,
    validate_joined_data,
)
from src.logging_utils import get_logger
from src.utils import save_dataframe, validate_dataframe

logger = get_logger(__name__)


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """
    Compute Spearman rank correlation coefficient and p-value.

    Args:
        x: First variable array
        y: Second variable array

    Returns:
        Tuple of (rho, p-value)
    """
    # Remove NaN pairs
    mask = ~(np.isnan(x) | np.isnan(y))
    x_clean = x[mask]
    y_clean = y[mask]

    if len(x_clean) < 3:
        logger.warning("Not enough data points for correlation")
        return np.nan, np.nan

    rho, pvalue = stats.spearmanr(x_clean, y_clean)

    return float(rho), float(pvalue)


def join_sentiment_returns(
    sentiment_df: pd.DataFrame,
    returns_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join daily sentiment with daily returns on date.

    Performs careful date normalization to ensure proper joining.

    Args:
        sentiment_df: Daily sentiment DataFrame
        returns_df: Daily returns DataFrame (with forward returns)

    Returns:
        Joined DataFrame
    """
    validate_dataframe(sentiment_df, ["date", "mean_sentiment"], "Sentiment data")
    validate_dataframe(returns_df, ["date", "close"], "Returns data")

    logger.info("Joining sentiment and returns data...")

    # CRITICAL: Normalize dates to consistent string format
    logger.info("Normalizing date columns to YYYY-MM-DD string format...")

    sentiment_df = sentiment_df.copy()
    returns_df = returns_df.copy()

    # Convert sentiment dates
    sentiment_df['date'] = pd.to_datetime(sentiment_df['date']).dt.strftime('%Y-%m-%d')

    # Convert returns dates
    returns_df['date'] = pd.to_datetime(returns_df['date']).dt.strftime('%Y-%m-%d')

    # Print diagnostics before join
    print_dataframe_summary(sentiment_df, "Sentiment (pre-join)", "date")
    print_dataframe_summary(returns_df, "Returns (pre-join)", "date")

    # Join diagnostics
    overlap_count, only_sent, only_ret = print_join_diagnostics(
        sentiment_df, returns_df,
        "Sentiment", "Returns",
        "date"
    )

    # Build detailed stage info for error reporting
    stage_info = f"""
STAGE: Join Sentiment + Returns

Sentiment data:
  - Rows: {len(sentiment_df)}
  - Date range: {sentiment_df['date'].min()} to {sentiment_df['date'].max()}
  - Unique dates: {sentiment_df['date'].nunique()}

Returns data:
  - Rows: {len(returns_df)}
  - Date range: {returns_df['date'].min()} to {returns_df['date'].max()}
  - Unique dates: {returns_df['date'].nunique()}

Join result:
  - Overlapping dates: {overlap_count}
  - Dates only in sentiment: {len(only_sent)}
  - Dates only in returns: {len(only_ret)}
"""

    if overlap_count == 0:
        raise DataQualityError(
            f"ZERO overlapping dates between sentiment and returns!\n{stage_info}"
        )

    # Inner join on date
    joined = pd.merge(
        sentiment_df,
        returns_df,
        on="date",
        how="inner",
    )

    logger.info(f"Joined dataset (before dropping NaNs): {len(joined)} rows")
    print_dataframe_summary(joined, "Joined (before NaN drop)", "date")

    return joined, stage_info


def compute_correlations(
    df: pd.DataFrame,
    sentiment_cols: List[str] = ["mean_sentiment", "weighted_sentiment", "post_count"],
    return_cols: List[str] = ["fwd_return_1d", "fwd_return_3d", "fwd_return_7d"],
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Compute Spearman correlations between sentiment metrics and forward returns.

    Args:
        df: Joined DataFrame with sentiment and return columns
        sentiment_cols: Sentiment metric column names
        return_cols: Forward return column names

    Returns:
        Nested dict: {sentiment_col: {return_col: (rho, pvalue)}}
    """
    results = {}

    for sent_col in sentiment_cols:
        if sent_col not in df.columns:
            logger.warning(f"Sentiment column {sent_col} not found, skipping")
            continue

        results[sent_col] = {}

        for ret_col in return_cols:
            if ret_col not in df.columns:
                logger.warning(f"Return column {ret_col} not found, skipping")
                continue

            rho, pvalue = spearman_correlation(
                df[sent_col].values,
                df[ret_col].values,
            )

            results[sent_col][ret_col] = (rho, pvalue)

            # Log significant correlations
            sig = "***" if pvalue < 0.01 else "**" if pvalue < 0.05 else "*" if pvalue < 0.1 else ""
            logger.info(f"  {sent_col} vs {ret_col}: ρ={rho:.4f}, p={pvalue:.4f} {sig}")

    return results


def generate_report(
    correlations: Dict,
    joined_df: pd.DataFrame,
    asset: str,
    output_dir: Path,
) -> None:
    """
    Generate JSON and Markdown reports for the analysis.

    Args:
        correlations: Correlation results dict
        joined_df: Joined DataFrame
        asset: Asset identifier
        output_dir: Output directory for reports
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare report data
    report_data = {
        "asset": asset,
        "generated_at": datetime.utcnow().isoformat(),
        "date_range": {
            "start": str(joined_df["date"].min()),
            "end": str(joined_df["date"].max()),
        },
        "row_count": len(joined_df),
        "correlations": {},
    }

    # Convert correlations to serializable format
    for sent_col, ret_dict in correlations.items():
        report_data["correlations"][sent_col] = {}
        for ret_col, (rho, pvalue) in ret_dict.items():
            report_data["correlations"][sent_col][ret_col] = {
                "rho": rho if not np.isnan(rho) else None,
                "pvalue": pvalue if not np.isnan(pvalue) else None,
            }

    # Save JSON report
    json_path = output_dir / f"spearman_{asset}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    # Verify JSON was saved
    json_size = json_path.stat().st_size
    logger.info(f"Saved JSON report: {json_path} ({json_size} bytes)")

    if json_size < 100:
        raise DataQualityError(f"JSON report too small: {json_size} bytes")

    # Generate Markdown report
    md_lines = [
        f"# Spearman Correlation Report: {asset}",
        "",
        f"**Generated:** {report_data['generated_at']}",
        "",
        "## Summary",
        "",
        f"- **Date Range:** {report_data['date_range']['start']} to {report_data['date_range']['end']}",
        f"- **Data Points:** {report_data['row_count']}",
        "",
        "## Spearman Correlations",
        "",
        "| Sentiment Metric | Return Horizon | ρ (rho) | p-value | Significance |",
        "|------------------|----------------|---------|---------|--------------|",
    ]

    for sent_col, ret_dict in correlations.items():
        for ret_col, (rho, pvalue) in ret_dict.items():
            if np.isnan(rho):
                continue

            sig = "***" if pvalue < 0.01 else "**" if pvalue < 0.05 else "*" if pvalue < 0.1 else "-"
            md_lines.append(
                f"| {sent_col} | {ret_col} | {rho:.4f} | {pvalue:.4f} | {sig} |"
            )

    md_lines.extend([
        "",
        "**Significance levels:** *** p<0.01, ** p<0.05, * p<0.1",
        "",
        "## Interpretation",
        "",
        "- Positive ρ: Higher sentiment tends to precede higher returns",
        "- Negative ρ: Higher sentiment tends to precede lower returns (contrarian)",
        "- This is correlation, not causation",
        "",
        "---",
        "*Generated by sentiment-spearman pipeline*",
    ])

    md_path = output_dir / f"REPORT_{asset}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    # Verify markdown was saved
    md_size = md_path.stat().st_size
    logger.info(f"Saved Markdown report: {md_path} ({md_size} bytes)")


def compute_spearman_analysis(
    config: PipelineConfig,
    sentiment_df: pd.DataFrame,
    returns_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Run complete Spearman correlation analysis.

    Args:
        config: Pipeline configuration
        sentiment_df: Daily sentiment DataFrame
        returns_df: Daily returns DataFrame

    Returns:
        Tuple of (joined DataFrame, correlations dict)
    """
    asset = config.asset.asset

    # Print input diagnostics
    print_dataframe_summary(sentiment_df, "Input: Daily Sentiment", "date")
    print_returns_diagnostics(returns_df)

    # Join datasets (now returns stage_info too)
    joined_df, stage_info = join_sentiment_returns(sentiment_df, returns_df)

    # Track rows before dropping
    rows_before = len(joined_df)

    # Drop rows with missing forward returns
    return_cols = ["fwd_return_1d", "fwd_return_3d", "fwd_return_7d"]
    available_cols = [c for c in return_cols if c in joined_df.columns]

    if not available_cols:
        raise DataQualityError("No forward return columns found in joined data!")

    joined_df = joined_df.dropna(subset=available_cols)
    rows_after = len(joined_df)

    logger.info(f"Dropped {rows_before - rows_after} rows with missing forward returns")
    logger.info(f"Final joined dataset: {rows_after} rows")

    # Print final diagnostics
    print_dataframe_summary(joined_df, "Joined (after NaN drop)", "date")

    # Update stage info
    stage_info += f"""
After dropping NaN forward returns:
  - Rows before: {rows_before}
  - Rows after: {rows_after}
  - Dropped: {rows_before - rows_after}
"""

    # Validate we have enough data
    validate_joined_data(joined_df, min_rows=15, stage_info=stage_info)

    # Save joined dataset
    output_path = config.paths.processed_dir / f"joined_{asset}.csv"
    save_dataframe(joined_df, output_path)

    # Compute correlations
    logger.info("Computing Spearman correlations...")
    correlations = compute_correlations(joined_df)

    # Validate we got correlation results
    if not correlations:
        raise DataQualityError("No correlations computed - check input data")

    # Generate reports
    generate_report(correlations, joined_df, asset, config.paths.reports_dir)

    return joined_df, correlations
