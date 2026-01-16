"""
Unit tests for sentiment analysis module.
"""

import numpy as np
import pandas as pd
import pytest

from src.features.sentiment import (
    SentimentAnalyzer,
    aggregate_daily_sentiment,
    score_posts,
)


class TestSentimentAnalyzer:
    """Tests for VADER sentiment analyzer wrapper."""

    @pytest.fixture
    def analyzer(self):
        """Create analyzer instance."""
        return SentimentAnalyzer()

    def test_positive_sentiment(self, analyzer):
        """Test that positive text gets positive score."""
        text = "This is amazing! Great news, very happy and excited!"
        score = analyzer.analyze(text)

        assert score > 0
        assert -1 <= score <= 1

    def test_negative_sentiment(self, analyzer):
        """Test that negative text gets negative score."""
        text = "This is terrible. Awful news, very sad and disappointed."
        score = analyzer.analyze(text)

        assert score < 0
        assert -1 <= score <= 1

    def test_neutral_sentiment(self, analyzer):
        """Test that neutral text gets score close to zero."""
        text = "The meeting is scheduled for 3pm on Tuesday."
        score = analyzer.analyze(text)

        assert -0.3 <= score <= 0.3  # Roughly neutral

    def test_empty_string(self, analyzer):
        """Test that empty string returns 0."""
        score = analyzer.analyze("")
        assert score == 0.0

    def test_none_input(self, analyzer):
        """Test that None returns 0."""
        score = analyzer.analyze(None)
        assert score == 0.0

    def test_score_range(self, analyzer):
        """Test that all scores are in valid range."""
        texts = [
            "AMAZING! Best day ever!!!",
            "terrible horrible no good very bad",
            "just a regular sentence",
            "BTC to the moon!!! 🚀🚀🚀",
            "crash dump disaster sell sell sell",
        ]

        for text in texts:
            score = analyzer.analyze(text)
            assert -1 <= score <= 1, f"Score {score} out of range for: {text}"

    def test_batch_analysis(self, analyzer):
        """Test batch analysis returns correct shape."""
        texts = ["good", "bad", "neutral"]
        scores = analyzer.analyze_batch(texts)

        assert len(scores) == 3
        assert all(-1 <= s <= 1 for s in scores)


class TestScorePosts:
    """Tests for scoring Reddit posts."""

    def test_basic_scoring(self):
        """Test basic post scoring."""
        df = pd.DataFrame({
            "title": ["Great news!", "Terrible news!", "Regular update"],
            "selftext": ["Very happy", "Very sad", "Nothing special"],
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        })

        result = score_posts(df)

        assert "sentiment" in result.columns
        assert len(result) == 3

        # Check relative ordering (positive should be higher than negative)
        assert result.iloc[0]["sentiment"] > result.iloc[1]["sentiment"]

    def test_preserves_columns(self):
        """Test that original columns are preserved."""
        df = pd.DataFrame({
            "id": ["abc123"],
            "title": ["Test"],
            "selftext": ["Test content"],
            "score": [100],
            "num_comments": [50],
        })

        result = score_posts(df)

        assert "id" in result.columns
        assert "title" in result.columns
        assert "selftext" in result.columns
        assert "score" in result.columns
        assert "num_comments" in result.columns
        assert "sentiment" in result.columns

    def test_missing_selftext(self):
        """Test handling of missing selftext."""
        df = pd.DataFrame({
            "title": ["Great news!"],
            "selftext": [None],
        })

        result = score_posts(df)
        assert "sentiment" in result.columns
        assert len(result) == 1

    def test_missing_columns_raises(self):
        """Test that missing required columns raises error."""
        df = pd.DataFrame({
            "title": ["Test"],
            # Missing 'selftext' column
        })

        with pytest.raises(ValueError):
            score_posts(df)


class TestAggregateDailySentiment:
    """Tests for daily sentiment aggregation."""

    def test_basic_aggregation(self):
        """Test basic daily aggregation."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "sentiment": [0.5, 0.3, -0.2],
            "score": [100, 50, 200],
            "num_comments": [10, 5, 20],
        })

        result = aggregate_daily_sentiment(df)

        assert len(result) == 2  # Two unique dates
        assert "mean_sentiment" in result.columns
        assert "weighted_sentiment" in result.columns
        assert "post_count" in result.columns

    def test_mean_sentiment(self):
        """Test mean sentiment calculation."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01"],
            "sentiment": [0.4, 0.6],
            "score": [100, 100],
            "num_comments": [10, 10],
        })

        result = aggregate_daily_sentiment(df)

        # Mean of 0.4 and 0.6 is 0.5
        assert np.isclose(result.iloc[0]["mean_sentiment"], 0.5)

    def test_weighted_sentiment(self):
        """Test weighted sentiment calculation."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01"],
            "sentiment": [0.8, 0.2],
            "score": [100, 0],  # First post has much higher score
            "num_comments": [10, 5],
        })

        result = aggregate_daily_sentiment(df)

        # Weighted by (score + 1), so first post dominates
        # Weights: 101, 1 -> Total 102
        # Weighted sum: 0.8*101 + 0.2*1 = 81 / 102 ≈ 0.794
        weighted = result.iloc[0]["weighted_sentiment"]
        assert weighted > 0.7  # Should be closer to 0.8 than 0.2

    def test_post_count(self):
        """Test post count aggregation."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-02"],
            "sentiment": [0.1, 0.2, 0.3, 0.4],
            "score": [10, 20, 30, 40],
            "num_comments": [1, 2, 3, 4],
        })

        result = aggregate_daily_sentiment(df)

        # 3 posts on day 1, 1 post on day 2
        day1 = result[result["date"] == "2024-01-01"].iloc[0]
        day2 = result[result["date"] == "2024-01-02"].iloc[0]

        assert day1["post_count"] == 3
        assert day2["post_count"] == 1

    def test_negative_scores_clipped(self):
        """Test that negative scores are clipped to 0 for weighting."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-01"],
            "sentiment": [0.5, 0.5],
            "score": [-10, 10],  # Negative score should be clipped to 0
            "num_comments": [5, 5],
        })

        result = aggregate_daily_sentiment(df)

        # Should not raise and should compute a value
        assert not pd.isna(result.iloc[0]["weighted_sentiment"])

    def test_sorted_by_date(self):
        """Test that results are sorted by date."""
        df = pd.DataFrame({
            "date": ["2024-01-03", "2024-01-01", "2024-01-02"],
            "sentiment": [0.1, 0.2, 0.3],
            "score": [10, 20, 30],
            "num_comments": [1, 2, 3],
        })

        result = aggregate_daily_sentiment(df)

        dates = result["date"].tolist()
        assert dates == sorted(dates)
