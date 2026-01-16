"""
Main pipeline orchestration script.

Runs the complete sentiment-spearman analysis pipeline with comprehensive diagnostics:
1. Fetch price data (CoinGecko)
2. Fetch Reddit posts (with mode fallback: api -> rss -> dataset)
3. Compute sentiment scores (VADER)
4. Calculate forward returns
5. Run Spearman correlation analysis
6. Generate visualizations and reports

Usage:
    python -m src.pipeline.run_pipeline --asset BTC --days 30 --mode auto
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.analysis import compute_spearman_analysis, generate_all_plots, PlotError
from src.config import PipelineConfig
from src.data_sources.prices import fetch_prices
from src.data_sources.reddit import IngestionMode, detect_credentials, fetch_reddit_posts
from src.diagnostics import (
    DataQualityError,
    print_dataframe_summary,
    print_returns_diagnostics,
)
from src.features import compute_daily_sentiment, compute_forward_returns
from src.logging_utils import ProgressLogger, setup_logging

# Initialize logger after setup
logger = None


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Reddit sentiment vs price movement Spearman correlation analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run with defaults (BTC, 30 days, auto mode)
    python -m src.pipeline.run_pipeline

    # Run for 180 days
    python -m src.pipeline.run_pipeline --days 180

    # Force use of sample dataset (no API calls)
    python -m src.pipeline.run_pipeline --mode dataset

    # Try RSS feeds only (no API credentials needed)
    python -m src.pipeline.run_pipeline --mode public

    # Force refresh of cached data
    python -m src.pipeline.run_pipeline --force

Ingestion Modes:
    auto       - Try reddit_api -> public RSS -> local dataset (default)
    reddit_api - Use PRAW with API credentials (requires .env)
    public     - Use Reddit RSS feeds (no credentials needed)
    dataset    - Use local CSV file only
        """,
    )

    parser.add_argument(
        "--asset",
        type=str,
        default="BTC",
        help="Asset to analyze (default: BTC). Supported crypto: BTC, ETH, SOL, DOGE, XRP, ADA",
    )

    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Number of days to analyze (default: 30)",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "reddit_api", "public", "dataset"],
        help="Reddit data ingestion mode (default: auto)",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Force refresh of cached data",
    )

    parser.add_argument(
        "--subreddits",
        type=str,
        default=None,
        help="Comma-separated subreddits to search (default: Bitcoin,CryptoCurrency)",
    )

    parser.add_argument(
        "--keywords",
        type=str,
        default=None,
        help="Comma-separated keywords to filter posts (default: bitcoin,btc)",
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> PipelineConfig:
    """Build pipeline configuration from CLI arguments."""
    config = PipelineConfig()

    # Asset configuration
    config.asset.asset = args.asset.upper()
    config.asset.days = args.days

    # Override subreddits if provided
    if args.subreddits:
        config.asset.subreddits = [s.strip() for s in args.subreddits.split(",")]

    # Override keywords if provided
    if args.keywords:
        config.asset.keywords = [k.strip().lower() for k in args.keywords.split(",")]

    # Pipeline options
    config.force_refresh = args.force
    config.log_level = args.log_level

    return config


def verify_output_files(config: PipelineConfig, asset: str) -> None:
    """Verify all expected output files exist and have content."""
    logger.info("\n" + "=" * 60)
    logger.info("OUTPUT FILE VERIFICATION")
    logger.info("=" * 60)

    files_to_check = [
        (config.paths.processed_dir / f"joined_{asset}.csv", "Joined dataset"),
        (config.paths.reports_dir / f"spearman_{asset}.json", "Spearman JSON"),
        (config.paths.reports_dir / f"REPORT_{asset}.md", "Markdown report"),
        (config.paths.reports_dir / "sentiment_timeseries.png", "Sentiment plot"),
        (config.paths.reports_dir / "price_timeseries.png", "Price plot"),
        (config.paths.reports_dir / "scatter_mean_1d.png", "Scatter mean 1d"),
        (config.paths.reports_dir / "scatter_mean_3d.png", "Scatter mean 3d"),
        (config.paths.reports_dir / "scatter_mean_7d.png", "Scatter mean 7d"),
    ]

    all_ok = True
    for path, name in files_to_check:
        if path.exists():
            size = path.stat().st_size
            status = "OK" if size > 100 else "SMALL"
            logger.info(f"  [{status}] {name}: {path.name} ({size} bytes)")
            if size < 100:
                all_ok = False
        else:
            logger.error(f"  [MISSING] {name}: {path}")
            all_ok = False

    logger.info("=" * 60)

    if not all_ok:
        logger.warning("Some output files are missing or too small!")

    return all_ok


def run_pipeline(config: PipelineConfig, mode: IngestionMode = "auto") -> bool:
    """
    Run the complete sentiment-spearman pipeline.

    Args:
        config: Pipeline configuration
        mode: Reddit data ingestion mode

    Returns:
        True if pipeline completed successfully, False otherwise
    """
    global logger
    logger = setup_logging(level=config.log_level, name="sentiment-spearman")

    asset = config.asset.asset
    days = config.asset.days

    logger.info("=" * 60)
    logger.info("SENTIMENT-SPEARMAN PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Asset: {asset}")
    logger.info(f"Period: {days} days")
    logger.info(f"Mode: {mode}")
    logger.info(f"Subreddits: {config.asset.subreddits}")
    logger.info(f"Keywords: {config.asset.keywords}")
    logger.info("=" * 60)

    # Check for credentials upfront
    if mode == "auto" and not detect_credentials():
        logger.info("")
        logger.info("*" * 60)
        logger.info("NOTE: Reddit API credentials not found in environment.")
        logger.info("      Will use fallback data sources (RSS or sample data).")
        logger.info("      To use Reddit API, create .env file with:")
        logger.info("        REDDIT_CLIENT_ID=your_id")
        logger.info("        REDDIT_CLIENT_SECRET=your_secret")
        logger.info("*" * 60)
        logger.info("")

    try:
        # Step 1: Fetch price data
        with ProgressLogger(logger, "Fetching price data from CoinGecko"):
            prices_df = fetch_prices(config, force=config.force_refresh)

            # DIAGNOSTICS: Raw prices
            print_dataframe_summary(prices_df, "RAW PRICES", "date")

            if prices_df.empty:
                raise DataQualityError("Price data is empty!")

            logger.info(f"Price range: ${prices_df['close'].min():,.2f} - ${prices_df['close'].max():,.2f}")

        # Step 2: Fetch Reddit data (with mode fallback)
        with ProgressLogger(logger, f"Fetching Reddit data (mode={mode})"):
            reddit_df = fetch_reddit_posts(config, mode=mode, force=config.force_refresh)

            # DIAGNOSTICS: Raw Reddit
            print_dataframe_summary(reddit_df, "RAW REDDIT", "date")

            if reddit_df.empty:
                raise DataQualityError("Reddit data is empty!")

        # Step 3: Compute sentiment scores
        with ProgressLogger(logger, "Computing sentiment scores"):
            sentiment_df = compute_daily_sentiment(config, reddit_df)

            # DIAGNOSTICS: Daily sentiment
            print_dataframe_summary(sentiment_df, "DAILY SENTIMENT", "date")

            if sentiment_df.empty:
                raise DataQualityError("Daily sentiment is empty!")

            logger.info(f"Mean sentiment: {sentiment_df['mean_sentiment'].mean():.4f}")

        # Step 4: Calculate forward returns
        with ProgressLogger(logger, "Calculating forward returns"):
            returns_df = compute_forward_returns(config, prices_df)

            # DIAGNOSTICS: Forward returns
            print_returns_diagnostics(returns_df)

            if returns_df.empty:
                raise DataQualityError("Returns data is empty!")

        # Step 5: Run Spearman analysis (includes join + validation)
        with ProgressLogger(logger, "Running Spearman correlation analysis"):
            joined_df, correlations = compute_spearman_analysis(
                config, sentiment_df, returns_df
            )
            logger.info(f"Final joined dataset: {len(joined_df)} rows")

        # Step 6: Generate visualizations
        with ProgressLogger(logger, "Generating visualizations"):
            generate_all_plots(config, joined_df)

        # Verify all outputs
        verify_output_files(config, asset)

        # Summary
        logger.info("")
        logger.info("=" * 60)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY")
        logger.info("=" * 60)
        logger.info("")
        logger.info("FILES CREATED:")
        logger.info(f"  Raw data:     {config.paths.raw_reddit_dir}")
        logger.info(f"  Raw prices:   {config.paths.raw_prices_dir}")
        logger.info(f"  Processed:    {config.paths.processed_dir}")
        logger.info(f"  Reports:      {config.paths.reports_dir}")
        logger.info("")
        logger.info("KEY OUTPUTS:")
        logger.info(f"  - REPORT_{asset}.md        (analysis summary)")
        logger.info(f"  - spearman_{asset}.json    (correlation data)")
        logger.info(f"  - sentiment_timeseries.png")
        logger.info(f"  - price_timeseries.png")
        logger.info(f"  - scatter_*.png            (6 scatter plots)")
        logger.info("")

        # Print key correlations
        if correlations:
            logger.info("KEY CORRELATIONS:")
            for sent_col in ["mean_sentiment", "weighted_sentiment"]:
                if sent_col in correlations:
                    for ret_col, (rho, pval) in correlations[sent_col].items():
                        sig = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
                        logger.info(f"  {sent_col} vs {ret_col}: ρ={rho:.4f} (p={pval:.4f}) {sig}")

        logger.info("")
        logger.info(f"FINAL JOINED ROW COUNT: {len(joined_df)}")
        logger.info("=" * 60)

        return True

    except DataQualityError as e:
        logger.error(f"\nDATA QUALITY ERROR:\n{e}")
        return False

    except PlotError as e:
        logger.error(f"\nPLOT ERROR: {e}")
        return False

    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        return False


def main() -> int:
    """
    Main entry point for CLI.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    args = parse_args()
    config = build_config(args)

    success = run_pipeline(config, mode=args.mode)

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
