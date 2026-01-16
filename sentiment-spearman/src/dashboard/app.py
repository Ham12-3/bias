"""
Streamlit dashboard for sentiment-spearman analysis.

Provides interactive visualization of sentiment and price correlations.

Usage:
    streamlit run src/dashboard/app.py
"""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_default_config
from src.data_sources.reddit import detect_credentials


# Page configuration
st.set_page_config(
    page_title="Sentiment-Spearman Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_available_assets() -> list:
    """Get list of assets with processed data."""
    config = get_default_config()
    processed_dir = config.paths.processed_dir

    if not processed_dir.exists():
        return []

    # Look for joined_*.csv files
    assets = []
    for f in processed_dir.glob("joined_*.csv"):
        asset = f.stem.replace("joined_", "")
        assets.append(asset)

    return sorted(assets)


def load_joined_data(asset: str) -> pd.DataFrame:
    """Load joined dataset for an asset."""
    config = get_default_config()
    path = config.paths.processed_dir / f"joined_{asset}.csv"

    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path, parse_dates=["date"])
    return df


def load_correlations(asset: str) -> dict:
    """Load Spearman correlations from JSON report."""
    config = get_default_config()
    path = config.paths.reports_dir / f"spearman_{asset}.json"

    if not path.exists():
        return {}

    with open(path, "r") as f:
        return json.load(f)


def create_scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
) -> plt.Figure:
    """Create a scatter plot with trendline."""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Get clean data
    mask = ~(df[x_col].isna() | df[y_col].isna())
    x = df.loc[mask, x_col].values
    y = df.loc[mask, y_col].values

    if len(x) < 3:
        ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
        return fig

    # Scatter plot
    ax.scatter(x, y, alpha=0.6, color="#2196F3", edgecolors="white", linewidth=0.5, s=50)

    # Add trendline
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, color="#F44336", linewidth=2, linestyle="--")

    # Compute Spearman
    rho, pvalue = stats.spearmanr(x, y)

    # Add stats annotation
    stats_text = f"Spearman ρ = {rho:.3f}\np-value = {pvalue:.4f}\nn = {len(x)}"
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    # Add zero lines
    if x.min() < 0 < x.max():
        ax.axvline(x=0, color="gray", linestyle=":", alpha=0.5)
    if y.min() < 0 < y.max():
        ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)

    ax.set_xlabel(x_col.replace("_", " ").title())
    ax.set_ylabel(y_col.replace("_", " ").title())
    ax.set_title(title)

    plt.tight_layout()
    return fig


def create_timeseries_plot(df: pd.DataFrame, y_cols: list, title: str) -> plt.Figure:
    """Create a time series plot."""
    fig, ax = plt.subplots(figsize=(10, 5))

    colors = ["#2196F3", "#FF9800", "#4CAF50", "#F44336"]

    for i, col in enumerate(y_cols):
        if col in df.columns:
            ax.plot(df["date"], df[col], label=col.replace("_", " ").title(),
                    color=colors[i % len(colors)], linewidth=1.5)

    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.legend(loc="upper left")

    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


def run_pipeline_button(asset: str, days: int, mode: str) -> None:
    """Run the pipeline for the selected asset."""
    with st.spinner(f"Running pipeline for {asset} (mode={mode})..."):
        try:
            result = subprocess.run(
                [
                    sys.executable, "-m", "src.pipeline.run_pipeline",
                    "--asset", asset,
                    "--days", str(days),
                    "--mode", mode,
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=600,
            )

            if result.returncode == 0:
                st.success("Pipeline completed successfully!")
                st.code(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
                st.rerun()
            else:
                st.error("Pipeline failed!")
                st.code(result.stderr)

        except subprocess.TimeoutExpired:
            st.error("Pipeline timed out after 10 minutes")
        except Exception as e:
            st.error(f"Error running pipeline: {e}")


def main():
    """Main dashboard application."""
    # Title
    st.title("📊 Sentiment-Spearman Analysis Dashboard")
    st.markdown("*Analyze Reddit sentiment correlation with forward price movements*")

    # Sidebar
    st.sidebar.header("Configuration")

    # Asset selection
    available_assets = get_available_assets()
    supported_assets = ["BTC", "ETH", "SOL", "DOGE", "XRP", "ADA"]

    if available_assets:
        asset = st.sidebar.selectbox(
            "Select Asset",
            options=available_assets,
            index=0,
        )
    else:
        asset = st.sidebar.selectbox(
            "Select Asset",
            options=supported_assets,
            index=0,
        )
        st.sidebar.warning("No processed data found. Run the pipeline first.")

    # Days selection
    days = st.sidebar.slider("Days to analyze", 30, 365, 30)

    # Mode selection
    has_creds = detect_credentials()
    mode = st.sidebar.selectbox(
        "Data Source Mode",
        options=["auto", "public", "dataset", "reddit_api"],
        index=0,
        help="auto: tries API → RSS → dataset. public: RSS only. dataset: sample data only."
    )

    if mode == "reddit_api" and not has_creds:
        st.sidebar.warning("⚠️ Reddit API credentials not found. Mode will fail.")

    # Horizon selection
    horizon = st.sidebar.selectbox(
        "Return Horizon",
        options=["1d", "3d", "7d"],
        index=0,
    )

    # Sentiment type selection
    sentiment_type = st.sidebar.radio(
        "Sentiment Metric",
        options=["Mean Sentiment", "Weighted Sentiment"],
        index=0,
    )
    sentiment_col = "mean_sentiment" if sentiment_type == "Mean Sentiment" else "weighted_sentiment"

    # Run pipeline button
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Run Pipeline")
    if st.sidebar.button("🚀 Run Pipeline", use_container_width=True):
        run_pipeline_button(asset, days, mode)

    # Status indicators
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Status")
    if has_creds:
        st.sidebar.success("✅ Reddit API credentials found")
    else:
        st.sidebar.info("ℹ️ Using fallback data sources (no API credentials)")

    # Main content
    if asset not in available_assets:
        st.info(f"No data available for {asset}. Click 'Run Pipeline' to generate data.")

        # Show configuration
        st.subheader("Current Configuration")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Asset", asset)
            st.metric("Days", days)
        with col2:
            st.metric("Mode", mode)
            st.metric("Sentiment Metric", sentiment_type)

        st.markdown("""
        ### Getting Started

        1. Click **Run Pipeline** in the sidebar
        2. Wait for data collection and analysis to complete
        3. Explore the results in the tabs below

        **Note:** Without Reddit API credentials, the pipeline will use:
        - Public RSS feeds (limited to recent posts)
        - Or synthetic sample data for testing
        """)

        return

    # Load data
    df = load_joined_data(asset)
    correlations = load_correlations(asset)

    if df.empty:
        st.warning(f"Could not load data for {asset}")
        return

    # Display metrics
    st.subheader("📈 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)

    return_col = f"fwd_return_{horizon}"

    # Get correlation values
    rho = None
    pvalue = None
    if correlations and "correlations" in correlations:
        corr_data = correlations["correlations"].get(sentiment_col, {}).get(return_col, {})
        rho = corr_data.get("rho")
        pvalue = corr_data.get("pvalue")

    with col1:
        st.metric("Data Points", len(df))
    with col2:
        if rho is not None:
            st.metric("Spearman ρ", f"{rho:.4f}")
        else:
            st.metric("Spearman ρ", "N/A")
    with col3:
        if pvalue is not None:
            sig = "***" if pvalue < 0.01 else "**" if pvalue < 0.05 else "*" if pvalue < 0.1 else ""
            st.metric("p-value", f"{pvalue:.4f} {sig}")
        else:
            st.metric("p-value", "N/A")
    with col4:
        date_range = f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}"
        st.metric("Date Range", date_range)

    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Scatter Plot", "📈 Time Series", "📋 Correlation Table", "📝 Raw Data"])

    with tab1:
        st.subheader(f"{sentiment_type} vs {horizon} Forward Return")

        if return_col in df.columns:
            fig = create_scatter_plot(
                df,
                x_col=sentiment_col,
                y_col=return_col,
                title=f"{sentiment_type} vs {horizon} Forward Return for {asset}"
            )
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning(f"Return column {return_col} not found in data")

    with tab2:
        st.subheader("Time Series")

        # Sentiment time series
        st.markdown("#### Sentiment Over Time")
        fig1 = create_timeseries_plot(
            df,
            y_cols=["mean_sentiment", "weighted_sentiment"],
            title=f"Daily Sentiment for {asset}"
        )
        st.pyplot(fig1)
        plt.close(fig1)

        # Price time series
        st.markdown("#### Price Over Time")
        fig2 = create_timeseries_plot(
            df,
            y_cols=["close"],
            title=f"Daily Price for {asset}"
        )
        st.pyplot(fig2)
        plt.close(fig2)

    with tab3:
        st.subheader("Spearman Correlation Matrix")

        if correlations and "correlations" in correlations:
            # Build correlation table
            rows = []
            for sent_col_name, ret_dict in correlations["correlations"].items():
                for ret_col_name, values in ret_dict.items():
                    rho_val = values.get("rho")
                    pval = values.get("pvalue")
                    if rho_val is not None:
                        sig = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
                        rows.append({
                            "Sentiment Metric": sent_col_name.replace("_", " ").title(),
                            "Return Horizon": ret_col_name.replace("fwd_return_", "").replace("d", " day"),
                            "ρ (rho)": f"{rho_val:.4f}",
                            "p-value": f"{pval:.4f}",
                            "Significance": sig,
                        })

            if rows:
                corr_df = pd.DataFrame(rows)
                st.dataframe(corr_df, use_container_width=True, hide_index=True)
            else:
                st.info("No correlation data available")

            st.caption("Significance levels: *** p<0.01, ** p<0.05, * p<0.1")
        else:
            st.info("Run the pipeline to generate correlation data")

    with tab4:
        st.subheader("Dataset Preview")

        # Show summary statistics
        st.markdown("#### Summary Statistics")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            st.dataframe(df[numeric_cols].describe(), use_container_width=True)

        # Show raw data
        st.markdown("#### Raw Data")
        st.dataframe(df.head(100), use_container_width=True, hide_index=True)

        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name=f"joined_{asset}.csv",
            mime="text/csv",
        )

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: gray; font-size: 12px;">
        Sentiment-Spearman Analysis | Spearman correlation measures monotonic relationships between variables.
        <br>This is exploratory analysis, not trading advice.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
