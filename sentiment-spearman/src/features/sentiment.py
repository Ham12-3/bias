"""
Sentiment analysis module using VADER sentiment analyzer.

VADER (Valence Aware Dictionary and sEntiment Reasoner) is specifically
attuned to sentiments expressed in social media.
"""

from pathlib import Path
from typing import Optional

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.config import PipelineConfig
from src.logging_utils import ProgressLogger, get_logger
from src.utils import save_dataframe, validate_dataframe

logger = get_logger(__name__)


class SentimentAnalyzer:
    """
    Wrapper around VADER sentiment analyzer.
    """

    def __init__(self):
        """Initialize the VADER sentiment analyzer."""
        self.analyzer = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> float:
        """
        Analyze sentiment of text and return compound score.

        The compound score ranges from -1 (most negative) to +1 (most positive).

        Args:
            text: Text to analyze

        Returns:
            Compound sentiment score in range [-1, 1]
        """
        if not text or not isinstance(text, str):
            return 0.0

        scores = self.analyzer.polarity_scores(text)
        return scores["compound"]

    def analyze_batch(self, texts: list) -> list:
        """
        Analyze sentiment of multiple texts.

        Args:
            texts: List of texts to analyze

        Returns:
            List of compound sentiment scores
        """
        return [self.analyze(text) for text in texts]


def score_posts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add sentiment scores to Reddit posts DataFrame.

    Args:
        df: DataFrame with 'title' and 'selftext' columns

    Returns:
        DataFrame with added 'sentiment' column
    """
    validate_dataframe(df, ["title", "selftext"], "Reddit posts")

    analyzer = SentimentAnalyzer()

    logger.info(f"Scoring sentiment for {len(df)} posts...")

    # Combine title and selftext for analysis
    df = df.copy()
    df["combined_text"] = df["title"].fillna("") + " " + df["selftext"].fillna("")

    # Score each post
    df["sentiment"] = df["combined_text"].apply(analyzer.analyze)

    # Drop temporary column
    df = df.drop(columns=["combined_text"])

    logger.info(f"Sentiment scores - mean: {df['sentiment'].mean():.3f}, "
                f"std: {df['sentiment'].std():.3f}")

    return df


def aggregate_daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate post-level sentiment to daily level.

    Creates two sentiment measures:
    - mean_sentiment: Simple average of all posts
    - weighted_sentiment: Weighted by (score + 1) to account for post popularity

    Args:
        df: DataFrame with 'date', 'sentiment', and 'score' columns

    Returns:
        DataFrame with daily sentiment aggregations
    """
    validate_dataframe(df, ["date", "sentiment", "score"], "Scored posts")

    logger.info("Aggregating to daily sentiment...")

    # Add weight column (score + 1 to avoid zeros)
    df = df.copy()
    df["weight"] = df["score"].clip(lower=0) + 1

    # Group by date
    daily = df.groupby("date").agg(
        mean_sentiment=("sentiment", "mean"),
        weighted_sentiment=pd.NamedAgg(
            column="sentiment",
            aggfunc=lambda x: (x * df.loc[x.index, "weight"]).sum() / df.loc[x.index, "weight"].sum()
        ),
        post_count=("sentiment", "count"),
        total_score=("score", "sum"),
        total_comments=("num_comments", "sum"),
    ).reset_index()

    # Sort by date
    daily = daily.sort_values("date").reset_index(drop=True)

    logger.info(f"Aggregated to {len(daily)} daily records")
    logger.info(f"Date range: {daily['date'].min()} to {daily['date'].max()}")

    return daily


def compute_daily_sentiment(
    config: PipelineConfig,
    reddit_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute daily sentiment from Reddit posts.

    Args:
        config: Pipeline configuration
        reddit_df: Raw Reddit posts DataFrame

    Returns:
        DataFrame with daily sentiment metrics
    """
    asset = config.asset.asset

    # Score individual posts
    scored_df = score_posts(reddit_df)

    # Aggregate to daily
    daily_sentiment = aggregate_daily_sentiment(scored_df)

    # Save processed data
    output_path = config.paths.processed_dir / f"daily_sentiment_{asset}.csv"
    save_dataframe(daily_sentiment, output_path)

    return daily_sentiment
