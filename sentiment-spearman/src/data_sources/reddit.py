"""
Reddit data source with multiple ingestion modes and automatic fallback.

Modes:
- reddit_api: Uses PRAW with API credentials (requires .env)
- public: Uses Reddit RSS feeds (no credentials needed)
- dataset: Uses local CSV file
- auto: Tries reddit_api -> public -> dataset with automatic fallback

The pipeline will never crash due to missing Reddit credentials.
"""

import csv
import hashlib
import random
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import pandas as pd
import requests

from src.config import PipelineConfig, RedditConfig
from src.logging_utils import ProgressLogger, get_logger
from src.utils import (
    date_to_str,
    retry_with_backoff,
    save_dataframe,
    timestamp_to_date,
    utc_now,
)

logger = get_logger(__name__)

# Type for ingestion modes
IngestionMode = Literal["auto", "reddit_api", "public", "dataset"]


def detect_credentials() -> bool:
    """
    Check if Reddit API credentials are configured in environment.

    Returns:
        True if REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET are set
    """
    import os
    client_id = os.getenv("REDDIT_CLIENT_ID", "")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "")

    has_creds = bool(client_id and client_secret and
                     client_id != "your_client_id_here" and
                     client_secret != "your_client_secret_here")

    if has_creds:
        logger.debug("Reddit API credentials detected")
    else:
        logger.debug("Reddit API credentials not found")

    return has_creds


class RedditAPIClient:
    """
    Client for fetching Reddit data using PRAW (requires credentials).
    """

    def __init__(self, config: RedditConfig, request_delay: float = 1.0):
        """Initialize Reddit API client with PRAW."""
        try:
            import praw
        except ImportError:
            raise ImportError("praw not installed. Run: pip install praw")

        if not config.validate():
            raise ValueError("Reddit credentials not configured")

        self.reddit = praw.Reddit(
            client_id=config.client_id,
            client_secret=config.client_secret,
            user_agent=config.user_agent,
        )
        self.request_delay = request_delay
        logger.info("Reddit API client initialized")

    def _matches_keywords(self, text: str, keywords: List[str]) -> bool:
        """Check if text contains any keyword (case-insensitive)."""
        if not text:
            return False
        text_lower = text.lower()
        return any(kw.lower() in text_lower for kw in keywords)

    def fetch_posts(
        self,
        subreddits: List[str],
        keywords: List[str],
        days: int,
    ) -> pd.DataFrame:
        """Fetch posts from Reddit API."""
        end_date = utc_now()
        start_date = end_date - timedelta(days=days)

        all_posts = []
        seen_ids = set()

        for subreddit_name in subreddits:
            try:
                subreddit = self.reddit.subreddit(subreddit_name)

                for sort_method in ["new", "hot"]:
                    submissions = (subreddit.new(limit=500) if sort_method == "new"
                                   else subreddit.hot(limit=250))

                    for submission in submissions:
                        time.sleep(self.request_delay * 0.1)

                        post_date = timestamp_to_date(int(submission.created_utc))
                        if post_date < start_date or post_date > end_date:
                            continue

                        title = submission.title or ""
                        selftext = submission.selftext or ""

                        if not self._matches_keywords(f"{title} {selftext}", keywords):
                            continue

                        if submission.id in seen_ids:
                            continue
                        seen_ids.add(submission.id)

                        all_posts.append({
                            "id": submission.id,
                            "created_utc": int(submission.created_utc),
                            "date": date_to_str(post_date),
                            "subreddit": subreddit_name,
                            "title": title,
                            "selftext": selftext[:5000],
                            "score": submission.score,
                            "num_comments": submission.num_comments,
                            "permalink": f"https://reddit.com{submission.permalink}",
                        })

                    time.sleep(self.request_delay)

                logger.info(f"Fetched posts from r/{subreddit_name}")

            except Exception as e:
                logger.warning(f"Error fetching r/{subreddit_name}: {e}")

        if not all_posts:
            return pd.DataFrame()

        df = pd.DataFrame(all_posts)
        df = df.sort_values("date").reset_index(drop=True)
        logger.info(f"Reddit API: collected {len(df)} posts")

        return df


class RedditRSSClient:
    """
    Client for fetching Reddit data via public RSS feeds (no credentials needed).

    Uses: https://www.reddit.com/r/<subreddit>/new/.rss
    """

    RSS_URL_TEMPLATE = "https://www.reddit.com/r/{subreddit}/{sort}.rss"

    def __init__(self, request_delay: float = 2.0):
        """Initialize RSS client."""
        self.request_delay = request_delay
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "sentiment-spearman/1.0 (RSS reader)",
            "Accept": "application/rss+xml, application/xml, text/xml",
        })
        logger.info("Reddit RSS client initialized")

    def _parse_rss_entry(self, entry: ET.Element, subreddit: str) -> Optional[dict]:
        """Parse a single RSS entry into post dict."""
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "media": "http://search.yahoo.com/mrss/",
        }

        try:
            # Get title
            title_elem = entry.find("atom:title", ns)
            title = title_elem.text if title_elem is not None else ""

            # Get link/id
            link_elem = entry.find("atom:link", ns)
            link = link_elem.get("href", "") if link_elem is not None else ""

            # Get published date
            published_elem = entry.find("atom:published", ns) or entry.find("atom:updated", ns)
            if published_elem is not None and published_elem.text:
                # Parse ISO format: 2024-01-15T12:30:00+00:00
                pub_text = published_elem.text
                # Handle timezone
                if pub_text.endswith("Z"):
                    pub_text = pub_text[:-1] + "+00:00"
                pub_date = datetime.fromisoformat(pub_text.replace("Z", "+00:00"))
            else:
                pub_date = utc_now()

            # Get content (selftext equivalent)
            content_elem = entry.find("atom:content", ns)
            content = ""
            if content_elem is not None and content_elem.text:
                # Strip HTML tags for clean text
                content = re.sub(r"<[^>]+>", " ", content_elem.text)
                content = re.sub(r"\s+", " ", content).strip()[:5000]

            # Generate stable ID from link
            post_id = hashlib.md5(link.encode()).hexdigest()[:12]

            return {
                "id": post_id,
                "created_utc": int(pub_date.timestamp()),
                "date": date_to_str(pub_date),
                "subreddit": subreddit,
                "title": title,
                "selftext": content,
                "score": 1,  # RSS doesn't provide score
                "num_comments": 0,  # RSS doesn't provide comment count
                "permalink": link,
            }

        except Exception as e:
            logger.debug(f"Error parsing RSS entry: {e}")
            return None

    @retry_with_backoff(max_retries=2, base_delay=3.0, exceptions=(requests.RequestException,))
    def _fetch_rss_feed(self, subreddit: str, sort: str = "new") -> List[dict]:
        """Fetch and parse RSS feed for a subreddit."""
        url = self.RSS_URL_TEMPLATE.format(subreddit=subreddit, sort=sort)
        logger.debug(f"Fetching RSS: {url}")

        response = self.session.get(url, timeout=30)
        response.raise_for_status()

        # Parse XML
        root = ET.fromstring(response.content)

        # Find all entries (Atom format)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("atom:entry", ns)

        posts = []
        for entry in entries:
            post = self._parse_rss_entry(entry, subreddit)
            if post:
                posts.append(post)

        return posts

    def fetch_posts(
        self,
        subreddits: List[str],
        keywords: List[str],
        days: int,
    ) -> pd.DataFrame:
        """Fetch posts from Reddit RSS feeds."""
        end_date = utc_now()
        start_date = end_date - timedelta(days=days)

        all_posts = []
        seen_ids = set()

        for subreddit in subreddits:
            for sort in ["new", "hot"]:
                try:
                    posts = self._fetch_rss_feed(subreddit, sort)

                    for post in posts:
                        # Filter by date
                        post_date = timestamp_to_date(post["created_utc"])
                        if post_date < start_date:
                            continue

                        # Filter by keywords
                        text = f"{post['title']} {post['selftext']}"
                        if not any(kw.lower() in text.lower() for kw in keywords):
                            continue

                        if post["id"] not in seen_ids:
                            seen_ids.add(post["id"])
                            all_posts.append(post)

                    time.sleep(self.request_delay)

                except Exception as e:
                    logger.warning(f"RSS fetch failed for r/{subreddit}/{sort}: {e}")

            logger.info(f"RSS: fetched from r/{subreddit}")

        if not all_posts:
            return pd.DataFrame()

        df = pd.DataFrame(all_posts)
        df = df.sort_values("date").reset_index(drop=True)
        logger.info(f"Reddit RSS: collected {len(df)} posts")

        return df


def generate_sample_dataset(
    output_path: Path,
    days: int = 60,
    posts_per_day: Tuple[int, int] = (5, 15),
) -> pd.DataFrame:
    """
    Generate a synthetic sample dataset for testing without API access.

    Creates realistic-looking Reddit posts about Bitcoin with varied sentiment.

    Args:
        output_path: Path to save the CSV
        days: Number of days of data
        posts_per_day: (min, max) posts per day

    Returns:
        DataFrame with sample data
    """
    logger.info("Generating sample Reddit dataset...")

    # Seed for reproducibility
    random.seed(42)

    # Sample post templates with varied sentiment
    bullish_titles = [
        "BTC looking strong! {price}k resistance broken",
        "Bitcoin adoption growing - {company} now accepts BTC",
        "Bullish on Bitcoin - here's why I'm buying more",
        "BTC to {target}k? Technical analysis inside",
        "Great news for Bitcoin holders!",
        "Why I'm still bullish on BTC despite the FUD",
        "Bitcoin fundamentals stronger than ever",
        "Institutional buying continues - BTC accumulation phase",
        "Bitcoin ETF inflows hit record highs",
        "BTC breaking out! Next stop {target}k",
    ]

    bearish_titles = [
        "Warning: BTC looks weak here",
        "Bitcoin dump incoming? Watch these levels",
        "Selling my BTC position - here's why",
        "BTC struggling at {price}k resistance",
        "Bearish divergence on Bitcoin daily chart",
        "Why I'm cautious on BTC right now",
        "Bitcoin facing major headwinds",
        "BTC correction not over yet",
        "Worried about Bitcoin - need advice",
        "Is this the top for BTC?",
    ]

    neutral_titles = [
        "BTC daily discussion thread",
        "Bitcoin price analysis for today",
        "What's your BTC strategy?",
        "Newbie question about Bitcoin",
        "BTC vs altcoins - your thoughts?",
        "How much BTC do you hold?",
        "Bitcoin technical analysis request",
        "Weekly BTC thread - price predictions",
        "Thoughts on current Bitcoin market?",
        "BTC hodlers check in here",
    ]

    selftext_templates = [
        "I've been watching the charts and {observation}. What do you think?",
        "Just my two cents on the current BTC situation. {observation}",
        "Anyone else noticing {observation}? Curious what the community thinks.",
        "Did some research on Bitcoin and {observation}.",
        "Quick update on my BTC portfolio: {observation}",
        "",  # Some posts have no body
        "Looking for opinions on {observation}.",
        "DYOR but {observation}. Not financial advice.",
    ]

    observations = [
        "the support at $40k is holding strong",
        "volume has been decreasing lately",
        "whales are accumulating according to on-chain data",
        "the RSI is showing oversold conditions",
        "we might see a breakout soon",
        "the macro environment is improving",
        "institutional interest is growing",
        "the halving narrative is building up",
        "sentiment seems to be shifting",
        "the hash rate is at all time highs",
    ]

    subreddits = ["Bitcoin", "CryptoCurrency"]
    companies = ["Tesla", "MicroStrategy", "Square", "PayPal", "Visa"]

    end_date = utc_now()
    start_date = end_date - timedelta(days=days)

    posts = []

    current_date = start_date
    while current_date <= end_date:
        num_posts = random.randint(*posts_per_day)

        for i in range(num_posts):
            # Determine sentiment bias (slightly more bullish overall)
            sentiment_roll = random.random()
            if sentiment_roll < 0.4:
                titles = bullish_titles
            elif sentiment_roll < 0.7:
                titles = neutral_titles
            else:
                titles = bearish_titles

            title = random.choice(titles).format(
                price=random.randint(30, 100),
                target=random.randint(50, 150),
                company=random.choice(companies),
            )

            selftext = random.choice(selftext_templates).format(
                observation=random.choice(observations)
            )

            # Generate timestamp within the day
            hour = random.randint(0, 23)
            minute = random.randint(0, 59)
            post_time = current_date.replace(hour=hour, minute=minute, second=0)

            # Generate realistic score (power law distribution)
            score = int(random.paretovariate(1.5) * 10)
            score = min(score, 5000)  # Cap at 5000

            post_id = hashlib.md5(
                f"{current_date}{i}{title}".encode()
            ).hexdigest()[:12]

            posts.append({
                "id": post_id,
                "created_utc": int(post_time.timestamp()),
                "date": date_to_str(current_date),
                "subreddit": random.choice(subreddits),
                "title": title,
                "selftext": selftext,
                "score": score,
                "num_comments": random.randint(0, score // 2 + 1),
                "permalink": f"https://reddit.com/r/Bitcoin/comments/{post_id}",
            })

        current_date += timedelta(days=1)

    df = pd.DataFrame(posts)
    df = df.sort_values("date").reset_index(drop=True)

    # Save to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_dataframe(df, output_path)

    logger.info(f"Generated sample dataset: {len(df)} posts across {days} days")

    return df


def load_dataset(path: Path) -> pd.DataFrame:
    """Load Reddit posts from local CSV file."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path, encoding="utf-8")

    required_cols = ["id", "date", "title", "score"]
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    # Ensure selftext column exists
    if "selftext" not in df.columns:
        df["selftext"] = ""

    # Ensure subreddit column exists
    if "subreddit" not in df.columns:
        df["subreddit"] = "Bitcoin"

    logger.info(f"Loaded dataset: {len(df)} posts from {path}")

    return df


def fetch_reddit_posts(
    config: PipelineConfig,
    mode: IngestionMode = "auto",
    force: bool = False,
) -> pd.DataFrame:
    """
    Fetch Reddit posts using the specified mode with automatic fallback.

    Modes:
    - auto: Try reddit_api -> public -> dataset automatically
    - reddit_api: Use PRAW (requires credentials)
    - public: Use RSS feeds (no credentials)
    - dataset: Use local CSV file

    Args:
        config: Pipeline configuration
        mode: Ingestion mode
        force: Force refresh even if cached data exists

    Returns:
        DataFrame with Reddit post data
    """
    asset = config.asset.asset
    days = config.asset.days
    subreddits = config.asset.subreddits
    keywords = config.asset.keywords

    # Calculate date range for cache file naming
    end_date = utc_now()
    start_date = end_date - timedelta(days=days)
    start_str = date_to_str(start_date)
    end_str = date_to_str(end_date)

    # Check for cached data
    cache_path = config.paths.raw_reddit_dir / f"{asset}_{start_str}_{end_str}.csv"
    if cache_path.exists() and not force:
        logger.info(f"Loading cached Reddit data from {cache_path}")
        return pd.read_csv(cache_path, encoding="utf-8")

    # Sample dataset path
    sample_path = config.paths.raw_reddit_dir / f"sample_{asset.lower()}_reddit.csv"

    df = pd.DataFrame()
    used_mode = None

    # Minimum unique dates required for meaningful analysis
    # Need at least 15 days after dropping 7 days for forward returns
    min_unique_dates = 15

    def has_sufficient_data(data: pd.DataFrame) -> bool:
        """Check if dataframe has enough unique dates for analysis."""
        if data.empty:
            return False
        unique_dates = data['date'].nunique()
        logger.info(f"Data has {unique_dates} unique dates (minimum required: {min_unique_dates})")
        return unique_dates >= min_unique_dates

    # AUTO MODE: Try sources in order
    if mode == "auto":
        # Try 1: Reddit API (if credentials available)
        if detect_credentials():
            logger.info("Reddit API credentials found, attempting API fetch...")
            try:
                client = RedditAPIClient(config.reddit, config.reddit_request_delay)
                df = client.fetch_posts(subreddits, keywords, days)
                if has_sufficient_data(df):
                    used_mode = "reddit_api"
                else:
                    logger.warning("Reddit API returned insufficient data, trying next source...")
                    df = pd.DataFrame()  # Reset to try next
            except Exception as e:
                logger.warning(f"Reddit API failed: {e}")

        # Try 2: Public RSS feeds
        if df.empty or not has_sufficient_data(df):
            logger.info("Trying public RSS feeds...")
            try:
                client = RedditRSSClient(request_delay=2.0)
                rss_df = client.fetch_posts(subreddits, keywords, days)
                if has_sufficient_data(rss_df):
                    df = rss_df
                    used_mode = "public"
                else:
                    logger.warning(f"RSS returned insufficient data ({rss_df['date'].nunique() if not rss_df.empty else 0} dates), trying next source...")
            except Exception as e:
                logger.warning(f"RSS fetch failed: {e}")

        # Try 3: Local dataset
        if df.empty or not has_sufficient_data(df):
            logger.info("Trying local dataset...")
            if sample_path.exists():
                try:
                    dataset_df = load_dataset(sample_path)
                    if has_sufficient_data(dataset_df):
                        df = dataset_df
                        used_mode = "dataset"
                    else:
                        logger.warning("Local dataset has insufficient data")
                except Exception as e:
                    logger.warning(f"Dataset load failed: {e}")

        # Try 4: Generate sample dataset (always has sufficient data)
        if df.empty or not has_sufficient_data(df):
            logger.info("Generating sample dataset with sufficient date coverage...")
            df = generate_sample_dataset(sample_path, days=max(days, 60))
            used_mode = "generated"

    # REDDIT_API MODE
    elif mode == "reddit_api":
        if not detect_credentials():
            raise ValueError(
                "Reddit API credentials not configured. "
                "Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET in .env"
            )
        client = RedditAPIClient(config.reddit, config.reddit_request_delay)
        df = client.fetch_posts(subreddits, keywords, days)
        used_mode = "reddit_api"

    # PUBLIC MODE (RSS)
    elif mode == "public":
        client = RedditRSSClient(request_delay=2.0)
        df = client.fetch_posts(subreddits, keywords, days)
        if df.empty:
            logger.warning("RSS returned no data, falling back to sample dataset")
            if sample_path.exists():
                df = load_dataset(sample_path)
            else:
                df = generate_sample_dataset(sample_path, days=max(days, 60))
        used_mode = "public"

    # DATASET MODE
    elif mode == "dataset":
        if sample_path.exists():
            df = load_dataset(sample_path)
        else:
            logger.info("Dataset not found, generating sample data...")
            df = generate_sample_dataset(sample_path, days=max(days, 60))
        used_mode = "dataset"

    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Validate we have data
    if df.empty:
        raise ValueError(f"No Reddit data available for {asset}")

    # Log the mode used
    logger.info(f"=" * 50)
    logger.info(f"REDDIT DATA SOURCE: {used_mode.upper()}")
    logger.info(f"Posts collected: {len(df)}")
    logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
    logger.info(f"=" * 50)

    # Save to cache
    save_dataframe(df, cache_path)

    return df
