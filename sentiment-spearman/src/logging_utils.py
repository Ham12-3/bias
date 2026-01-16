"""
Logging utilities for the sentiment-spearman pipeline.

Provides consistent logging configuration across all modules.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    name: str = "sentiment-spearman"
) -> logging.Logger:
    """
    Set up logging configuration.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to write logs to file
        name: Logger name

    Returns:
        Configured logger instance
    """
    # Convert string level to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(numeric_level)

    # Clear existing handlers to avoid duplicates
    logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "sentiment-spearman") -> logging.Logger:
    """
    Get or create a logger with the given name.

    Args:
        name: Logger name (module name recommended)

    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class ProgressLogger:
    """
    Context manager for logging progress of long-running operations.
    """

    def __init__(self, logger: logging.Logger, operation: str, total: Optional[int] = None):
        """
        Initialize progress logger.

        Args:
            logger: Logger instance
            operation: Name of the operation being performed
            total: Total number of items (optional)
        """
        self.logger = logger
        self.operation = operation
        self.total = total
        self.current = 0
        self.start_time: Optional[datetime] = None

    def __enter__(self) -> "ProgressLogger":
        self.start_time = datetime.now()
        self.logger.info(f"Starting: {self.operation}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = datetime.now() - self.start_time
        if exc_type is None:
            self.logger.info(f"Completed: {self.operation} (took {elapsed.total_seconds():.2f}s)")
        else:
            self.logger.error(f"Failed: {self.operation} after {elapsed.total_seconds():.2f}s")
        return False

    def update(self, count: int = 1, message: str = ""):
        """Update progress counter."""
        self.current += count
        if self.total:
            pct = (self.current / self.total) * 100
            self.logger.debug(f"Progress: {self.current}/{self.total} ({pct:.1f}%) {message}")
        else:
            self.logger.debug(f"Progress: {self.current} items {message}")
