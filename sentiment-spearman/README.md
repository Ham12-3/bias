# Sentiment-Spearman

**Reddit sentiment rank vs forward price movement rank using Spearman correlation**

A portfolio-ready data engineering project that analyzes the relationship between social media sentiment and future price movements using Spearman rank correlation.

## Key Features

- **No API credentials required** - Works out of the box with automatic fallback
- **Multiple data sources** - Reddit API, RSS feeds, or local datasets
- **End-to-end pipeline** - One command to run everything
- **Interactive dashboard** - Streamlit-based visualization

## Quick Start (No Setup Required)

```bash
cd sentiment-spearman

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -e .

# Run the pipeline (works without any API keys!)
python -m src.pipeline.run_pipeline --asset BTC --days 30 --mode auto

# View results
streamlit run src/dashboard/app.py
```

That's it! The pipeline will automatically use fallback data sources if you don't have Reddit API credentials.

## Data Ingestion Modes

The pipeline supports multiple data sources with automatic fallback:

| Mode | Description | Requires API? |
|------|-------------|---------------|
| `auto` | Tries API → RSS → Dataset (default) | No |
| `reddit_api` | Uses PRAW with Reddit API | Yes |
| `public` | Uses Reddit RSS feeds | No |
| `dataset` | Uses local CSV / generates sample | No |

### How Fallback Works

```
auto mode:
    1. Check for Reddit API credentials
       ├── Found → Use reddit_api
       └── Not found → Continue
    2. Try public RSS feeds
       ├── Success → Use RSS data
       └── Failed → Continue
    3. Check for local dataset
       ├── Found → Use dataset
       └── Not found → Generate sample
    4. Generate synthetic sample data
```

## CLI Usage

```bash
# Basic usage (auto mode, 30 days)
python -m src.pipeline.run_pipeline

# Specify days and asset
python -m src.pipeline.run_pipeline --asset BTC --days 180

# Force use of sample dataset (offline mode)
python -m src.pipeline.run_pipeline --mode dataset

# Force RSS only (no API needed)
python -m src.pipeline.run_pipeline --mode public

# Force refresh cached data
python -m src.pipeline.run_pipeline --force

# Full options
python -m src.pipeline.run_pipeline \
    --asset BTC \
    --days 90 \
    --mode auto \
    --subreddits Bitcoin,CryptoCurrency \
    --keywords bitcoin,btc \
    --log-level INFO
```

## Optional: Reddit API Setup

If you want to use the Reddit API for more data:

1. Go to https://www.reddit.com/prefs/apps
2. Create a "script" application
3. Create `.env` file:

```env
REDDIT_CLIENT_ID=your_client_id
REDDIT_CLIENT_SECRET=your_client_secret
REDDIT_USER_AGENT=sentiment-spearman/1.0 by /u/your_username
```

The pipeline will automatically detect and use these credentials.

## What is Spearman Correlation?

Spearman's rank correlation coefficient (ρ, "rho") measures the monotonic relationship between two variables using their **ranks** instead of raw values.

**Why Spearman for this analysis?**
- Captures monotonic relationships (not just linear)
- Robust to outliers in sentiment or returns
- No assumption of normal distribution
- Range: -1 (inverse) to +1 (positive correlation)

**Interpretation:**
- ρ > 0: Higher sentiment tends to precede higher returns
- ρ < 0: Higher sentiment tends to precede lower returns (contrarian)
- ρ ≈ 0: No monotonic relationship

## Project Structure

```
sentiment-spearman/
├── src/
│   ├── config.py              # Configuration
│   ├── data_sources/
│   │   ├── reddit.py          # Multi-mode Reddit client
│   │   └── prices.py          # CoinGecko price client
│   ├── features/
│   │   ├── sentiment.py       # VADER sentiment scoring
│   │   └── returns.py         # Forward returns calculation
│   ├── analysis/
│   │   ├── spearman.py        # Correlation analysis
│   │   └── plots.py           # Visualization
│   ├── pipeline/
│   │   └── run_pipeline.py    # CLI orchestrator
│   └── dashboard/
│       └── app.py             # Streamlit dashboard
├── data/
│   ├── raw/reddit/            # Raw Reddit posts
│   ├── raw/prices/            # Raw price data
│   ├── processed/             # Processed datasets
│   └── reports/               # Analysis outputs
├── tests/                     # Unit tests
├── pyproject.toml             # Dependencies
└── .env.example               # Environment template
```

## Output Files

After running the pipeline:

```
data/
├── raw/
│   ├── reddit/
│   │   ├── BTC_2024-01-01_2024-01-31.csv
│   │   └── sample_btc_reddit.csv  (if generated)
│   └── prices/
│       └── BTC_2024-01-01_2024-01-31.csv
├── processed/
│   ├── daily_sentiment_BTC.csv
│   ├── daily_returns_BTC.csv
│   └── joined_BTC.csv
└── reports/
    ├── REPORT_BTC.md           ← Main analysis report
    ├── spearman_BTC.json       ← Correlation data (JSON)
    ├── sentiment_timeseries.png
    ├── price_timeseries.png
    └── scatter_*.png           (6 scatter plots)
```

## Running Tests

```bash
pytest tests/ -v
```

## Dashboard

The Streamlit dashboard provides:
- Interactive scatter plots
- Time series visualization
- Correlation tables
- Data download

```bash
streamlit run src/dashboard/app.py
```

## Supported Assets

**Crypto (CoinGecko):** BTC, ETH, SOL, DOGE, XRP, ADA

To add more, edit `src/config.py`:
```python
COINGECKO_IDS = {
    "BTC": "bitcoin",
    "NEW": "new-coin-id",  # Find ID at coingecko.com
}
```

## Limitations

1. **Correlation ≠ Causation** - Statistical relationship doesn't imply causation
2. **Sample Period** - Results specific to analyzed time period
3. **Data Quality** - Social media data may include noise, bots, manipulation
4. **Fallback Data** - Sample/RSS data may be less comprehensive than API
5. **Not Trading Advice** - This is exploratory research only

## Tech Stack

- Python 3.11+
- pandas, numpy, scipy
- matplotlib (visualization)
- vaderSentiment (sentiment analysis)
- praw (Reddit API - optional)
- requests (HTTP client)
- streamlit (dashboard)
- pytest (testing)

## Example Output

```
============================================================
SENTIMENT-SPEARMAN PIPELINE
============================================================
Asset: BTC
Period: 30 days
Mode: auto
============================================================
NOTE: Reddit API credentials not found in environment.
      Will use fallback data sources (RSS or sample data).
============================================================
Fetching price data from CoinGecko... Done (1.2s)
Fetching Reddit data (mode=auto)... Done (3.5s)
Computing sentiment scores... Done (0.8s)
Calculating forward returns... Done (0.1s)
Running Spearman correlation analysis... Done (0.2s)
Generating visualizations... Done (1.5s)
============================================================
PIPELINE COMPLETED SUCCESSFULLY
============================================================
KEY CORRELATIONS:
  mean_sentiment vs fwd_return_1d: ρ=0.1234 (p=0.2341)
  mean_sentiment vs fwd_return_3d: ρ=0.0891 (p=0.3456)
  mean_sentiment vs fwd_return_7d: ρ=0.0567 (p=0.5678)
============================================================
```

## License

MIT

---

*Built as a portfolio project demonstrating data engineering, API integration, and quantitative analysis.*
