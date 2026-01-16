"""
General utility functions for the sentiment-spearman pipeline.
"""

import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Callable, Optional, TypeVar

import pandas as pd

from src.logging_utils import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


def utc_now() -> datetime:
    """Get current UTC datetime."""
    return datetime.now(timezone.utc)


def date_to_str(dt: datetime) -> str:
    """Convert datetime to YYYY-MM-DD string."""
    return dt.strftime("%Y-%m-%d")


def str_to_date(date_str: str) -> datetime:
    """Convert YYYY-MM-DD string to datetime."""
    return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def timestamp_to_date(ts: int) -> datetime:
    """Convert Unix timestamp to UTC datetime."""
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def date_to_timestamp(dt: datetime) -> int:
    """Convert datetime to Unix timestamp."""
    return int(dt.timestamp())


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential: bool = True,
    exceptions: tuple = (Exception,)
) -> Callable:
    """
    Decorator for retrying a function with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay between retries (seconds)
        max_delay: Maximum delay between retries (seconds)
        exponential: Use exponential backoff if True, linear if False
        exceptions: Tuple of exceptions to catch and retry

    Returns:
        Decorated function
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception: Optional[Exception] = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e

                    if attempt < max_retries:
                        if exponential:
                            delay = min(base_delay * (2 ** attempt), max_delay)
                        else:
                            delay = min(base_delay * (attempt + 1), max_delay)

                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries + 1} failed for {func.__name__}: "
                            f"{str(e)}. Retrying in {delay:.1f}s..."
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            f"All {max_retries + 1} attempts failed for {func.__name__}"
                        )

            raise last_exception

        return wrapper

    return decorator


def rate_limit(min_interval: float = 1.0) -> Callable:
    """
    Decorator to enforce minimum time between function calls.

    Args:
        min_interval: Minimum seconds between calls

    Returns:
        Decorated function
    """
    last_call: dict = {"time": 0.0}

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            elapsed = time.time() - last_call["time"]
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)

            result = func(*args, **kwargs)
            last_call["time"] = time.time()
            return result

        return wrapper

    return decorator


def file_exists_for_date_range(
    path: Path,
    pattern: str,
    start_date: str,
    end_date: str
) -> Optional[Path]:
    """
    Check if a file exists for the given date range.

    Args:
        path: Directory path
        pattern: File pattern with {asset}, {start}, {end} placeholders
        start_date: Start date string
        end_date: End date string

    Returns:
        Path to existing file if found, None otherwise
    """
    if not path.exists():
        return None

    # Look for exact match
    expected_name = pattern.format(start=start_date, end=end_date)
    expected_path = path / expected_name

    if expected_path.exists():
        return expected_path

    return None


def save_dataframe(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """
    Save DataFrame to CSV with consistent settings.

    Args:
        df: DataFrame to save
        path: Output path
        index: Whether to include index
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8")
    logger.info(f"Saved {len(df)} rows to {path}")


def load_dataframe(path: Path, parse_dates: Optional[list] = None) -> pd.DataFrame:
    """
    Load DataFrame from CSV with consistent settings.

    Args:
        path: Input path
        parse_dates: Columns to parse as dates

    Returns:
        Loaded DataFrame
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, encoding="utf-8", parse_dates=parse_dates)
    logger.info(f"Loaded {len(df)} rows from {path}")
    return df


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: list,
    name: str = "DataFrame"
) -> bool:
    """
    Validate that DataFrame has required columns.

    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        name: Name for error messages

    Returns:
        True if valid

    Raises:
        ValueError: If validation fails
    """
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")

    return True
