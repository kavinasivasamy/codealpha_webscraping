"""
Automated test suite for DataLens AI modules.
Covers HTML parsing, data cleaning & quality audit, analytics calculations,
Plotly chart construction, report generation, and empty-state safety.
"""

from __future__ import annotations

import sys
from pathlib import Path

from bs4 import BeautifulSoup
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analytics import compute_analytics
from cleaning import clean_dataset, inspect_raw_quality
from report_generator import generate_html_report, generate_markdown_report
from scraper import parse_product_pod
from visualizations import (
    plot_availability_breakdown,
    plot_category_intelligence,
    plot_cleaning_comparison,
    plot_price_distribution,
    plot_price_tiers,
    plot_price_vs_rating,
    plot_rating_distribution,
)


SAMPLE_POD_HTML = """
<article class="product_pod">
  <div class="image_container">
    <a href="catalogue/sample-book_123/index.html">
      <img alt="Sample Book" class="thumbnail" src="media/cache/sample.jpg"/>
    </a>
  </div>
  <p class="star-rating Four"></p>
  <h3><a href="catalogue/sample-book_123/index.html" title="Sample Book Title">Sample Book ...</a></h3>
  <div class="product_price">
    <p class="price_color">£24.50</p>
    <p class="instock availability">In stock</p>
  </div>
</article>
"""


def test_parse_product_pod() -> None:
    soup = BeautifulSoup(SAMPLE_POD_HTML, "html.parser")
    pod = soup.select_one("article.product_pod")
    record = parse_product_pod(
        pod=pod,
        page_url="https://books.toscrape.com/catalogue/page-1.html",
        category="Science",
        scraped_at="2026-01-01T00:00:00+00:00",
    )
    assert record["title"] == "Sample Book Title"
    assert record["raw_price"] == "£24.50"
    assert record["raw_rating"] == "Four"
    assert record["raw_availability"] == "In stock"
    assert record["category"] == "Science"
    assert record["product_id"] == "sample-book_123"
    assert record["product_url"].startswith("https://books.toscrape.com/")


def test_empty_dataset_safety() -> None:
    empty_df = pd.DataFrame()
    clean_rep = clean_dataset(empty_df, save_to_disk=False)
    assert not clean_rep.has_data
    assert clean_rep.cleaned_df.empty

    summary = compute_analytics(empty_df)
    assert not summary.has_data

    md = generate_markdown_report(empty_df, summary)
    assert "No dataset available" in md


def test_cleaning_analytics_visuals_and_reports() -> None:
    raw = pd.DataFrame(
        [
            {
                "product_id": "b1",
                "title": "  Book Alpha  ",
                "category": "Travel",
                "raw_price": "£15.00",
                "raw_rating": "Five",
                "raw_availability": "In stock",
                "product_url": "https://books.toscrape.com/b1",
                "image_url": "https://books.toscrape.com/img1.jpg",
                "scraped_at": "2026-01-01T00:00:00Z",
            },
            {
                "product_id": "b1",
                "title": "Book Alpha",
                "category": "Travel",
                "raw_price": "£15.00",
                "raw_rating": "Five",
                "raw_availability": "In stock",
                "product_url": "https://books.toscrape.com/b1",
                "image_url": "https://books.toscrape.com/img1.jpg",
                "scraped_at": "2026-01-01T00:00:00Z",
            },
            {
                "product_id": "b2",
                "title": "Book Beta",
                "category": "",
                "raw_price": "Â£42.50",
                "raw_rating": "Three",
                "raw_availability": "Out of stock",
                "product_url": "https://books.toscrape.com/b2",
                "image_url": "https://books.toscrape.com/img2.jpg",
                "scraped_at": "2026-01-01T00:00:00Z",
            },
            {
                "product_id": "b3",
                "title": "Book Gamma",
                "category": "Mystery",
                "raw_price": "£55.00",
                "raw_rating": "Two",
                "raw_availability": "In stock",
                "product_url": "https://books.toscrape.com/b3",
                "image_url": "https://books.toscrape.com/img3.jpg",
                "scraped_at": "2026-01-01T00:00:00Z",
            },
        ]
    )

    diag = inspect_raw_quality(raw)
    assert diag["rows"] == 4
    assert diag["duplicates"] == 1
    assert diag["missing_cells"] >= 1

    rep = clean_dataset(raw, save_to_disk=False)
    assert rep.has_data
    assert rep.before_rows == 4
    assert rep.after_rows == 3
    assert rep.duplicates_removed == 1
    assert rep.after_missing_cells == 0
    assert rep.cleaned_df["price"].tolist() == [15.0, 42.5, 55.0]
    assert rep.cleaned_df["rating"].tolist() == [5, 3, 2]
    assert rep.cleaned_df["in_stock"].tolist() == [True, False, True]
    assert "Uncategorized" in rep.cleaned_df["category"].tolist()

    summary = compute_analytics(rep.cleaned_df)
    assert summary.has_data
    assert summary.kpis["total_products"] == 3
    assert summary.kpis["highest_price"] == 55.0
    assert summary.kpis["lowest_price"] == 15.0
    assert summary.kpis["in_stock_count"] == 2
    assert len(summary.insights) >= 5

    # Charts should construct cleanly for both themes
    for theme in ("dark", "light"):
        assert plot_rating_distribution(summary.rating_distribution, theme=theme).data
        assert plot_price_distribution(rep.cleaned_df, summary, theme=theme).data
        assert plot_price_vs_rating(rep.cleaned_df, summary, theme=theme).data
        assert plot_price_tiers(summary.price_tier_breakdown, theme=theme).data
        assert plot_availability_breakdown(summary.availability_breakdown, theme=theme).data
        assert plot_category_intelligence(summary.category_summary, theme=theme).data
        assert plot_cleaning_comparison(rep, theme=theme).data

    md = generate_markdown_report(rep.cleaned_df, summary, cleaning_report=rep)
    assert "Book Gamma" in md and "Book Alpha" in md
    html_out = generate_html_report(rep.cleaned_df, summary, theme="dark")
    assert "Executive Analytical Intelligence Report" in html_out


def test_streamlit_app_all_pages() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = str(PROJECT_ROOT / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception, f"Initial load exception: {at.exception}"

    nav_labels = [
        "◈  Intelligence Overview",
        "⚡  Web Extraction Studio",
        "✦  Data Cleaning Lab",
        "📊  Analytics Intelligence",
        "🔎  Data Explorer",
        "📄  Insights Report",
        "⚙  Application Settings",
    ]
    for label in nav_labels:
        at.radio(key="nav_radio").set_value(label).run()
        assert not at.exception, f"Exception on {label}: {at.exception}"

    # Verify empty-state safety when DataFrames are cleared in session state
    at.session_state["raw_df"] = pd.DataFrame()
    at.session_state["cleaned_df"] = pd.DataFrame()
    for label in [
        "◈  Intelligence Overview",
        "✦  Data Cleaning Lab",
        "📊  Analytics Intelligence",
        "🔎  Data Explorer",
        "📄  Insights Report",
    ]:
        at.radio(key="nav_radio").set_value(label).run()
        assert not at.exception, f"Empty-state exception on {label}: {at.exception}"


if __name__ == "__main__":
    test_parse_product_pod()
    test_empty_dataset_safety()
    test_cleaning_analytics_visuals_and_reports()
    test_streamlit_app_all_pages()
    print("All DataLens AI unit, integration, and Streamlit AppTest checks passed.")
