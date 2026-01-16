"""
Configuration management for sentiment-spearman pipeline.

Loads defaults and allows overrides via environment variables or CLI arguments.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


@dataclass
class RedditConfig:
    """Reddit API configuration."""

    client_id: str = field(default_factory=lambda: os.getenv("REDDIT_CLIENT_ID", ""))
    client_secret: str = field(default_factory=lambda: os.getenv("REDDIT_CLIENT_SECRET", ""))
    user_agent: str = field(
        default_factory=lambda: os.getenv("REDDIT_USER_AGENT", "sentiment-spearman/1.0")
    )

    def validate(self) -> bool:
        """Check if Reddit credentials are configured."""
        return bool(self.client_id and self.client_secret)


@dataclass
class AssetConfig:
    """Asset-specific configuration."""

    # Asset identifier
    asset: str = "BTC"

    # Data collection period (days)
    days: int = 180

    # Reddit subreddits to search
    subreddits: List[str] = field(default_factory=lambda: ["Bitcoin", "CryptoCurrency"])

    # Keywords to filter posts
    keywords: List[str] = field(default_factory=lambda: ["bitcoin", "btc"])

    # CoinGecko ID mapping for crypto
    COINGECKO_IDS: dict = field(default_factory=lambda: {
        "BTC": "bitcoin",
        "ETH": "ethereum",
        "SOL": "solana",
        "DOGE": "dogecoin",
        "XRP": "ripple",
        "ADA": "cardano",
    })

    # Yahoo Finance tickers for stocks
    YFINANCE_TICKERS: dict = field(default_factory=lambda: {
        "AAPL": "AAPL",
        "TSLA": "TSLA",
        "MSFT": "MSFT",
        "NVDA": "NVDA",
        "AMD": "AMD",
    })

    def get_coingecko_id(self) -> Optional[str]:
        """Get CoinGecko ID for the asset."""
        return self.COINGECKO_IDS.get(self.asset.upper())

    def get_yfinance_ticker(self) -> Optional[str]:
        """Get Yahoo Finance ticker for the asset."""
        return self.YFINANCE_TICKERS.get(self.asset.upper())

    def is_crypto(self) -> bool:
        """Check if asset is a cryptocurrency."""
        return self.asset.upper() in self.COINGECKO_IDS

    def is_stock(self) -> bool:
        """Check if asset is a stock."""
        return self.asset.upper() in self.YFINANCE_TICKERS


@dataclass
class PathConfig:
    """File path configuration."""

    project_root: Path = field(default_factory=get_project_root)

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def raw_reddit_dir(self) -> Path:
        return self.raw_dir / "reddit"

    @property
    def raw_prices_dir(self) -> Path:
        return self.raw_dir / "prices"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    def ensure_dirs(self) -> None:
        """Create all necessary directories if they don't exist."""
        for dir_path in [
            self.raw_reddit_dir,
            self.raw_prices_dir,
            self.processed_dir,
            self.reports_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class PipelineConfig:
    """Main pipeline configuration combining all configs."""

    reddit: RedditConfig = field(default_factory=RedditConfig)
    asset: AssetConfig = field(default_factory=AssetConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    # Pipeline options
    force_refresh: bool = False
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Rate limiting
    reddit_request_delay: float = 1.0  # seconds between Reddit requests
    coingecko_request_delay: float = 1.5  # CoinGecko has stricter rate limits

    # Retry configuration
    max_retries: int = 3
    retry_delay: float = 5.0

    def __post_init__(self):
        """Ensure directories exist after initialization."""
        self.paths.ensure_dirs()


# Default configuration instance
def get_default_config() -> PipelineConfig:
    """Get a default configuration instance."""
    return PipelineConfig()
