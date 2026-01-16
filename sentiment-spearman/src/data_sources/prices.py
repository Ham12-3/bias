"""
Price data source module.

Supports CoinGecko for crypto assets and yfinance for stocks.
"""

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from src.config import PipelineConfig
from src.logging_utils import ProgressLogger, get_logger
from src.utils import (
    date_to_str,
    date_to_timestamp,
    retry_with_backoff,
    save_dataframe,
    timestamp_to_date,
    utc_now,
)

logger = get_logger(__name__)


class CoinGeckoClient:
    """
    Client for fetching cryptocurrency price data from CoinGecko.
    """

    BASE_URL = "https://api.coingecko.com/api/v3"

    def __init__(self, request_delay: float = 1.5):
        """
        Initialize CoinGecko client.

        Args:
            request_delay: Delay between API requests (seconds)
        """
        self.request_delay = request_delay
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "sentiment-spearman/1.0",
        })

    @retry_with_backoff(max_retries=3, base_delay=5.0, exceptions=(requests.RequestException,))
    def fetch_market_chart(
        self,
        coin_id: str,
        days: int,
        vs_currency: str = "usd",
    ) -> pd.DataFrame:
        """
        Fetch historical market chart data from CoinGecko.

        Args:
            coin_id: CoinGecko coin ID (e.g., "bitcoin")
            days: Number of days of data
            vs_currency: Currency for prices (default: usd)

        Returns:
            DataFrame with columns: date, close
        """
        url = f"{self.BASE_URL}/coins/{coin_id}/market_chart"
        params = {
            "vs_currency": vs_currency,
            "days": days,
            "interval": "daily",
        }

        logger.info(f"Fetching {days} days of price data for {coin_id} from CoinGecko")

        response = self.session.get(url, params=params, timeout=30)
        response.raise_for_status()

        data = response.json()

        if "prices" not in data:
            raise ValueError(f"No price data returned for {coin_id}")

        # Extract prices
        prices = data["prices"]  # List of [timestamp_ms, price]

        records = []
        for ts_ms, price in prices:
            dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            records.append({
                "date": date_to_str(dt),
                "close": price,
            })

        df = pd.DataFrame(records)

        # Remove duplicate dates (keep last value for each day)
        df = df.drop_duplicates(subset=["date"], keep="last")
        df = df.sort_values("date").reset_index(drop=True)

        time.sleep(self.request_delay)

        logger.info(f"Fetched {len(df)} daily price records")

        return df


class YFinanceClient:
    """
    Client for fetching stock price data from Yahoo Finance.

    Note: Uses requests directly to avoid yfinance dependency issues.
    Falls back to simple implementation.
    """

    def __init__(self, request_delay: float = 1.0):
        """
        Initialize Yahoo Finance client.

        Args:
            request_delay: Delay between API requests (seconds)
        """
        self.request_delay = request_delay

    def fetch_prices(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime,
    ) -> pd.DataFrame:
        """
        Fetch historical stock prices.

        Args:
            ticker: Stock ticker symbol
            start_date: Start date
            end_date: End date

        Returns:
            DataFrame with columns: date, close
        """
        try:
            import yfinance as yf

            logger.info(f"Fetching stock data for {ticker} from Yahoo Finance")

            stock = yf.Ticker(ticker)
            df = stock.history(start=start_date, end=end_date)

            if df.empty:
                raise ValueError(f"No price data returned for {ticker}")

            # Normalize to our schema
            df = df.reset_index()
            df["date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
            df = df.rename(columns={"Close": "close"})
            df = df[["date", "close"]]

            time.sleep(self.request_delay)

            logger.info(f"Fetched {len(df)} daily price records")

            return df

        except ImportError:
            logger.error("yfinance not installed. Please install with: pip install yfinance")
            raise


def fetch_prices(
    config: PipelineConfig,
    force: bool = False,
) -> pd.DataFrame:
    """
    Fetch price data for the configured asset.

    Args:
        config: Pipeline configuration
        force: Force refresh even if cached data exists

    Returns:
        DataFrame with columns: date, close
    """
    asset = config.asset.asset
    days = config.asset.days

    # Calculate date range
    end_date = utc_now()
    start_date = end_date - timedelta(days=days)
    start_str = date_to_str(start_date)
    end_str = date_to_str(end_date)

    # Check for cached data
    output_path = config.paths.raw_prices_dir / f"{asset}_{start_str}_{end_str}.csv"

    if output_path.exists() and not force:
        logger.info(f"Loading cached price data from {output_path}")
        df = pd.read_csv(output_path, encoding="utf-8")
        return df

    # Fetch fresh data based on asset type
    if config.asset.is_crypto():
        coin_id = config.asset.get_coingecko_id()
        if not coin_id:
            raise ValueError(f"Unknown crypto asset: {asset}")

        client = CoinGeckoClient(request_delay=config.coingecko_request_delay)
        df = client.fetch_market_chart(coin_id=coin_id, days=days)

    elif config.asset.is_stock():
        ticker = config.asset.get_yfinance_ticker()
        if not ticker:
            raise ValueError(f"Unknown stock asset: {asset}")

        client = YFinanceClient(request_delay=config.reddit_request_delay)
        df = client.fetch_prices(ticker=ticker, start_date=start_date, end_date=end_date)

    else:
        raise ValueError(
            f"Unknown asset: {asset}. "
            f"Supported crypto: {list(config.asset.COINGECKO_IDS.keys())}, "
            f"Supported stocks: {list(config.asset.YFINANCE_TICKERS.keys())}"
        )

    if df.empty:
        raise ValueError(f"No price data found for {asset}")

    # Save raw data
    save_dataframe(df, output_path)

    return df
