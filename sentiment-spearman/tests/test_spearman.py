"""
Unit tests for Spearman correlation analysis.
"""

import numpy as np
import pandas as pd
import pytest

from src.analysis.spearman import (
    compute_correlations,
    join_sentiment_returns,
    spearman_correlation,
)


class TestSpearmanCorrelation:
    """Tests for Spearman correlation function."""

    def test_perfect_positive_correlation(self):
        """Test Spearman on perfectly monotonic increasing data."""
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])

        rho, pvalue = spearman_correlation(x, y)

        # Perfect positive correlation should be 1.0
        assert np.isclose(rho, 1.0)
        assert pvalue < 0.001

    def test_perfect_negative_correlation(self):
        """Test Spearman on perfectly monotonic decreasing data."""
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y = np.array([100, 90, 80, 70, 60, 50, 40, 30, 20, 10])

        rho, pvalue = spearman_correlation(x, y)

        # Perfect negative correlation should be -1.0
        assert np.isclose(rho, -1.0)
        assert pvalue < 0.001

    def test_no_correlation(self):
        """Test Spearman on uncorrelated data."""
        # Random-like data that has no clear monotonic relationship
        np.random.seed(42)
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y = np.array([5, 2, 8, 1, 9, 3, 7, 4, 6, 10])

        rho, pvalue = spearman_correlation(x, y)

        # Should be close to 0 (within reasonable bounds)
        assert abs(rho) < 0.5

    def test_handles_nan_values(self):
        """Test that NaN values are properly excluded."""
        x = np.array([1, 2, np.nan, 4, 5, 6, np.nan, 8, 9, 10])
        y = np.array([10, 20, 30, np.nan, 50, 60, 70, 80, 90, 100])

        rho, pvalue = spearman_correlation(x, y)

        # Should still compute correlation for valid pairs
        assert not np.isnan(rho)
        assert not np.isnan(pvalue)

    def test_insufficient_data(self):
        """Test with insufficient data points."""
        x = np.array([1, 2])
        y = np.array([10, np.nan])  # Only 1 valid pair

        rho, pvalue = spearman_correlation(x, y)

        # Should return NaN
        assert np.isnan(rho)
        assert np.isnan(pvalue)

    def test_monotonic_nonlinear_relationship(self):
        """Test that Spearman captures monotonic nonlinear relationships."""
        # Exponential relationship - perfectly monotonic but not linear
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y = np.exp(x)

        rho, pvalue = spearman_correlation(x, y)

        # Spearman should be 1.0 for any monotonic relationship
        assert np.isclose(rho, 1.0)

    def test_rank_based_correlation(self):
        """Test that Spearman is truly rank-based."""
        # Same ranks, different magnitudes
        x1 = np.array([1, 2, 3, 4, 5])
        y1 = np.array([10, 20, 30, 40, 50])

        x2 = np.array([1, 2, 3, 4, 5])
        y2 = np.array([1000, 2000, 3000, 4000, 5000])

        rho1, _ = spearman_correlation(x1, y1)
        rho2, _ = spearman_correlation(x2, y2)

        # Both should have the same Spearman correlation
        assert np.isclose(rho1, rho2)


class TestJoinSentimentReturns:
    """Tests for joining sentiment and returns data."""

    def test_basic_join(self):
        """Test basic inner join on date."""
        sentiment_df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "mean_sentiment": [0.1, 0.2, 0.3],
            "weighted_sentiment": [0.15, 0.25, 0.35],
        })

        returns_df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "close": [100, 110, 105],
            "fwd_return_1d": [0.10, -0.045, 0.05],
        })

        result = join_sentiment_returns(sentiment_df, returns_df)

        assert len(result) == 3
        assert "mean_sentiment" in result.columns
        assert "close" in result.columns
        assert "fwd_return_1d" in result.columns

    def test_join_with_missing_dates(self):
        """Test join when dates don't fully overlap."""
        sentiment_df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "mean_sentiment": [0.1, 0.2, 0.3, 0.4],
        })

        returns_df = pd.DataFrame({
            "date": ["2024-01-02", "2024-01-03", "2024-01-05"],
            "close": [110, 105, 120],
        })

        result = join_sentiment_returns(sentiment_df, returns_df)

        # Only 2 overlapping dates
        assert len(result) == 2
        assert "2024-01-02" in result["date"].values
        assert "2024-01-03" in result["date"].values

    def test_join_no_overlap_raises(self):
        """Test that no overlapping dates raises error."""
        sentiment_df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02"],
            "mean_sentiment": [0.1, 0.2],
        })

        returns_df = pd.DataFrame({
            "date": ["2024-02-01", "2024-02-02"],
            "close": [100, 110],
        })

        with pytest.raises(ValueError, match="No overlapping dates"):
            join_sentiment_returns(sentiment_df, returns_df)


class TestComputeCorrelations:
    """Tests for computing correlations."""

    def test_computes_all_pairs(self):
        """Test that correlations are computed for all specified pairs."""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30).strftime("%Y-%m-%d").tolist(),
            "mean_sentiment": np.random.uniform(-0.5, 0.5, 30),
            "weighted_sentiment": np.random.uniform(-0.5, 0.5, 30),
            "post_count": np.random.randint(1, 100, 30),
            "fwd_return_1d": np.random.uniform(-0.05, 0.05, 30),
            "fwd_return_3d": np.random.uniform(-0.10, 0.10, 30),
        })

        result = compute_correlations(
            df,
            sentiment_cols=["mean_sentiment", "weighted_sentiment"],
            return_cols=["fwd_return_1d", "fwd_return_3d"],
        )

        # Check structure
        assert "mean_sentiment" in result
        assert "weighted_sentiment" in result
        assert "fwd_return_1d" in result["mean_sentiment"]
        assert "fwd_return_3d" in result["mean_sentiment"]

        # Check values are tuples of (rho, pvalue)
        rho, pvalue = result["mean_sentiment"]["fwd_return_1d"]
        assert isinstance(rho, float)
        assert isinstance(pvalue, float)
        assert -1 <= rho <= 1
        assert 0 <= pvalue <= 1

    def test_handles_missing_columns(self):
        """Test graceful handling of missing columns."""
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "mean_sentiment": [0.1],
            "fwd_return_1d": [0.05],
        })

        result = compute_correlations(
            df,
            sentiment_cols=["mean_sentiment", "nonexistent_col"],
            return_cols=["fwd_return_1d", "fwd_return_7d"],
        )

        # Should compute for available columns
        assert "mean_sentiment" in result
        assert "nonexistent_col" not in result
