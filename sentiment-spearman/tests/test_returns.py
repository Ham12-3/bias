"""
Unit tests for forward returns calculation.
"""

import numpy as np
import pandas as pd
import pytest

from src.features.returns import calculate_forward_returns


class TestForwardReturns:
    """Tests for forward returns calculation."""

    def test_basic_forward_return_1d(self):
        """Test 1-day forward return calculation."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            "close": [100.0, 110.0, 105.0, 115.0, 120.0],
        })

        result = calculate_forward_returns(df, horizons=[1])

        # Day 0: 110/100 - 1 = 0.10
        assert np.isclose(result.loc[0, "fwd_return_1d"], 0.10)

        # Day 1: 105/110 - 1 = -0.0454...
        assert np.isclose(result.loc[1, "fwd_return_1d"], -0.0454545, rtol=1e-4)

        # Day 2: 115/105 - 1 = 0.0952...
        assert np.isclose(result.loc[2, "fwd_return_1d"], 0.0952381, rtol=1e-4)

        # Day 3: 120/115 - 1 = 0.0434...
        assert np.isclose(result.loc[3, "fwd_return_1d"], 0.0434782, rtol=1e-4)

        # Day 4: Should be NaN (no future price)
        assert pd.isna(result.loc[4, "fwd_return_1d"])

    def test_forward_return_3d(self):
        """Test 3-day forward return calculation."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            "close": [100.0, 102.0, 104.0, 106.0, 108.0],
        })

        result = calculate_forward_returns(df, horizons=[3])

        # Day 0: 106/100 - 1 = 0.06
        assert np.isclose(result.loc[0, "fwd_return_3d"], 0.06)

        # Day 1: 108/102 - 1 = 0.0588...
        assert np.isclose(result.loc[1, "fwd_return_3d"], 0.0588235, rtol=1e-4)

        # Days 2, 3, 4: Should be NaN
        assert pd.isna(result.loc[2, "fwd_return_3d"])
        assert pd.isna(result.loc[3, "fwd_return_3d"])
        assert pd.isna(result.loc[4, "fwd_return_3d"])

    def test_forward_return_7d(self):
        """Test 7-day forward return calculation."""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=10).strftime("%Y-%m-%d").tolist(),
            "close": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
        })

        result = calculate_forward_returns(df, horizons=[7])

        # Day 0: 107/100 - 1 = 0.07
        assert np.isclose(result.loc[0, "fwd_return_7d"], 0.07)

        # Day 1: 108/101 - 1 = 0.0693...
        assert np.isclose(result.loc[1, "fwd_return_7d"], 0.0693069, rtol=1e-4)

        # Day 2: 109/102 - 1 = 0.0686...
        assert np.isclose(result.loc[2, "fwd_return_7d"], 0.0686274, rtol=1e-4)

        # Days 3-9: Should be NaN
        for i in range(3, 10):
            assert pd.isna(result.loc[i, "fwd_return_7d"])

    def test_multiple_horizons(self):
        """Test calculating multiple horizons at once."""
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=10).strftime("%Y-%m-%d").tolist(),
            "close": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0],
        })

        result = calculate_forward_returns(df, horizons=[1, 3, 7])

        # Check all columns exist
        assert "fwd_return_1d" in result.columns
        assert "fwd_return_3d" in result.columns
        assert "fwd_return_7d" in result.columns

        # Verify some values
        # Day 0, 1d return: 110/100 - 1 = 0.10
        assert np.isclose(result.loc[0, "fwd_return_1d"], 0.10)

        # Day 0, 3d return: 130/100 - 1 = 0.30
        assert np.isclose(result.loc[0, "fwd_return_3d"], 0.30)

        # Day 0, 7d return: 170/100 - 1 = 0.70
        assert np.isclose(result.loc[0, "fwd_return_7d"], 0.70)

    def test_negative_returns(self):
        """Test with declining prices (negative returns)."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "close": [100.0, 90.0, 80.0],
        })

        result = calculate_forward_returns(df, horizons=[1])

        # Day 0: 90/100 - 1 = -0.10
        assert np.isclose(result.loc[0, "fwd_return_1d"], -0.10)

        # Day 1: 80/90 - 1 = -0.111...
        assert np.isclose(result.loc[1, "fwd_return_1d"], -0.111111, rtol=1e-4)

    def test_preserves_original_columns(self):
        """Test that original columns are preserved."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "close": [100.0, 110.0, 120.0],
        })

        result = calculate_forward_returns(df, horizons=[1])

        assert "date" in result.columns
        assert "close" in result.columns
        assert len(result) == 3

    def test_empty_dataframe(self):
        """Test with empty dataframe raises error."""
        df = pd.DataFrame(columns=["date", "close"])

        with pytest.raises(ValueError):
            calculate_forward_returns(df, horizons=[1])

    def test_missing_columns(self):
        """Test with missing required columns raises error."""
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "price": [100.0],  # Wrong column name
        })

        with pytest.raises(ValueError):
            calculate_forward_returns(df, horizons=[1])
