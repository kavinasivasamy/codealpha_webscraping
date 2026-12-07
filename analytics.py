"""
DataLens AI — Analytical Intelligence Engine (`analytics.py`)

Computes KPIs, statistical distributions, correlation metrics, category
intelligence, price tier breakdowns, and strictly data-derived insights.
Never uses fabricated values; handles empty datasets cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd

TIER_ORDER = ["Budget (<£20)", "Mid-Range (£20–£35)", "Premium (£35–£50)", "Luxury (>£50)"]


@dataclass
class AnalyticsSummary:
    """Complete computed analytics payload for a cleaned product dataset."""

    has_data: bool = False
    kpis: Dict[str, Any] = field(default_factory=dict)
    highest_product: Dict[str, Any] = field(default_factory=dict)
    lowest_product: Dict[str, Any] = field(default_factory=dict)
    price_stats: Dict[str, float] = field(default_factory=dict)
    rating_distribution: pd.DataFrame = field(default_factory=pd.DataFrame)
    price_tier_breakdown: pd.DataFrame = field(default_factory=pd.DataFrame)
    availability_breakdown: pd.DataFrame = field(default_factory=pd.DataFrame)
    category_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    correlation: Dict[str, Any] = field(default_factory=dict)
    top_value_products: pd.DataFrame = field(default_factory=pd.DataFrame)
    insights: List[Dict[str, str]] = field(default_factory=list)


def _safe_float(value: Any, decimals: int = 2) -> float:
    """Safely convert numpy/pandas scalars to native Python floats."""
    if value is None or pd.isna(value):
        return 0.0
    return round(float(value), decimals)


def compute_analytics(df: pd.DataFrame) -> AnalyticsSummary:
    """
    Compute full exploratory and statistical analytics from a cleaned dataset.

    All metrics and insights are strictly derived from the supplied DataFrame.
    """
    if df is None or df.empty:
        return AnalyticsSummary(has_data=False)

    work = df.copy()
    work["price"] = pd.to_numeric(work["price"], errors="coerce")
    work["rating"] = pd.to_numeric(work["rating"], errors="coerce")
    work = work.dropna(subset=["price", "rating"]).copy()

    if work.empty:
        return AnalyticsSummary(has_data=False)

    total_products = int(len(work))
    in_stock_count = int(work["in_stock"].sum()) if "in_stock" in work.columns else 0
    out_of_stock_count = total_products - in_stock_count
    availability_rate = round((in_stock_count / total_products) * 100, 1) if total_products else 0.0

    # Price statistics
    prices = work["price"]
    q1 = _safe_float(prices.quantile(0.25))
    median_price = _safe_float(prices.median())
    q3 = _safe_float(prices.quantile(0.75))
    iqr = round(q3 - q1, 2)
    mean_price = _safe_float(prices.mean())
    std_price = _safe_float(prices.std(ddof=1)) if total_products > 1 else 0.0
    var_price = _safe_float(prices.var(ddof=1)) if total_products > 1 else 0.0
    min_price = _safe_float(prices.min())
    max_price = _safe_float(prices.max())
    skewness = _safe_float(prices.skew(), 3) if total_products > 2 else 0.0
    cv_pct = round((std_price / mean_price) * 100, 1) if mean_price > 0 else 0.0

    price_stats = {
        "mean": mean_price,
        "median": median_price,
        "std": std_price,
        "variance": var_price,
        "min": min_price,
        "max": max_price,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "range": round(max_price - min_price, 2),
        "skewness": skewness,
        "cv_pct": cv_pct,
    }

    # Extreme records
    max_idx = work["price"].idxmax()
    min_idx = work["price"].idxmin()
    max_row = work.loc[max_idx]
    min_row = work.loc[min_idx]

    highest_product = {
        "title": str(max_row.get("title", "Unknown")),
        "price": _safe_float(max_row.get("price")),
        "rating": int(max_row.get("rating", 0)),
        "category": str(max_row.get("category", "General")),
        "availability": str(max_row.get("availability_status", "Unknown")),
        "product_url": str(max_row.get("product_url", "")),
    }
    lowest_product = {
        "title": str(min_row.get("title", "Unknown")),
        "price": _safe_float(min_row.get("price")),
        "rating": int(min_row.get("rating", 0)),
        "category": str(min_row.get("category", "General")),
        "availability": str(min_row.get("availability_status", "Unknown")),
        "product_url": str(min_row.get("product_url", "")),
    }

    avg_rating = _safe_float(work["rating"].mean(), 2)
    mode_series = work["rating"].mode()
    mode_rating = int(mode_series.iloc[0]) if not mode_series.empty else 0
    total_categories = int(work["category"].nunique()) if "category" in work.columns else 1

    kpis = {
        "total_products": total_products,
        "avg_price": mean_price,
        "median_price": median_price,
        "highest_price": max_price,
        "lowest_price": min_price,
        "in_stock_count": in_stock_count,
        "out_of_stock_count": out_of_stock_count,
        "availability_rate": availability_rate,
        "avg_rating": avg_rating,
        "mode_rating": mode_rating,
        "total_categories": total_categories,
        "currency": str(work["currency"].mode().iloc[0]) if "currency" in work.columns and not work["currency"].empty else "GBP",
    }

    # Rating distribution (1..5 guaranteed rows for clean charts)
    rating_rows = []
    for star in [1, 2, 3, 4, 5]:
        subset = work[work["rating"] == star]
        cnt = int(len(subset))
        pct = round((cnt / total_products) * 100, 1) if total_products else 0.0
        rating_rows.append(
            {
                "rating": star,
                "rating_label": f"{star} Star" if star == 1 else f"{star} Stars",
                "count": cnt,
                "share_pct": pct,
                "avg_price": _safe_float(subset["price"].mean()) if cnt > 0 else 0.0,
                "median_price": _safe_float(subset["price"].median()) if cnt > 0 else 0.0,
                "min_price": _safe_float(subset["price"].min()) if cnt > 0 else 0.0,
                "max_price": _safe_float(subset["price"].max()) if cnt > 0 else 0.0,
            }
        )
    rating_distribution = pd.DataFrame(rating_rows)

    # Price tier breakdown
    if "price_tier" in work.columns:
        tier_rows = []
        for tier in TIER_ORDER:
            subset = work[work["price_tier"] == tier]
            cnt = int(len(subset))
            tier_rows.append(
                {
                    "price_tier": tier,
                    "count": cnt,
                    "share_pct": round((cnt / total_products) * 100, 1) if total_products else 0.0,
                    "avg_price": _safe_float(subset["price"].mean()) if cnt > 0 else 0.0,
                    "avg_rating": _safe_float(subset["rating"].mean(), 2) if cnt > 0 else 0.0,
                }
            )
        price_tier_breakdown = pd.DataFrame(tier_rows)
    else:
        price_tier_breakdown = pd.DataFrame()

    # Availability breakdown
    if "availability_status" in work.columns:
        avail_grp = (
            work.groupby("availability_status", as_index=False)
            .agg(
                count=("price", "count"),
                avg_price=("price", "mean"),
                avg_rating=("rating", "mean"),
            )
        )
        avail_grp["share_pct"] = np.round((avail_grp["count"] / total_products) * 100, 1)
        avail_grp["avg_price"] = avail_grp["avg_price"].round(2)
        avail_grp["avg_rating"] = avail_grp["avg_rating"].round(2)
        availability_breakdown = avail_grp.sort_values("count", ascending=False).reset_index(drop=True)
    else:
        availability_breakdown = pd.DataFrame()

    # Category summary
    if "category" in work.columns:
        cat_grp = (
            work.groupby("category", as_index=False)
            .agg(
                product_count=("price", "count"),
                avg_price=("price", "mean"),
                median_price=("price", "median"),
                min_price=("price", "min"),
                max_price=("price", "max"),
                avg_rating=("rating", "mean"),
                in_stock_rate=("in_stock", "mean") if "in_stock" in work.columns else ("price", "count"),
            )
        )
        cat_grp["avg_price"] = cat_grp["avg_price"].round(2)
        cat_grp["median_price"] = cat_grp["median_price"].round(2)
        cat_grp["min_price"] = cat_grp["min_price"].round(2)
        cat_grp["max_price"] = cat_grp["max_price"].round(2)
        cat_grp["avg_rating"] = cat_grp["avg_rating"].round(2)
        if "in_stock" in work.columns:
            cat_grp["in_stock_rate"] = (cat_grp["in_stock_rate"] * 100).round(1)
        category_summary = cat_grp.sort_values(["product_count", "avg_price"], ascending=[False, False]).reset_index(drop=True)
    else:
        category_summary = pd.DataFrame()

    # Correlation: Price vs Rating
    if total_products > 2 and work["price"].std() > 0 and work["rating"].std() > 0:
        pearson_r = _safe_float(work["price"].corr(work["rating"], method="pearson"), 4)
        spearman_rho = _safe_float(work["price"].corr(work["rating"], method="spearman"), 4)
    else:
        pearson_r = 0.0
        spearman_rho = 0.0

    abs_r = abs(pearson_r)
    if abs_r < 0.1:
        strength = "negligible"
    elif abs_r < 0.3:
        strength = "weak"
    elif abs_r < 0.5:
        strength = "moderate"
    else:
        strength = "strong"
    direction = "positive" if pearson_r > 0 else ("negative" if pearson_r < 0 else "flat")

    correlation = {
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "strength": strength,
        "direction": direction,
        "interpretation": (
            f"There is a {strength} {direction} linear relationship between price and star rating "
            f"(Pearson r = {pearson_r:.4f}, Spearman ρ = {spearman_rho:.4f})."
        ),
    }

    # Top value products (high rating, competitive price)
    if "value_score" in work.columns:
        top_value_products = (
            work.sort_values(["rating", "value_score", "price"], ascending=[False, False, True])
            .head(10)
            .reset_index(drop=True)
        )
    else:
        top_value_products = work.head(10).reset_index(drop=True)

    # Generate automated insights strictly from computed metrics
    insights = _generate_data_insights(
        kpis=kpis,
        price_stats=price_stats,
        highest_product=highest_product,
        lowest_product=lowest_product,
        rating_distribution=rating_distribution,
        price_tier_breakdown=price_tier_breakdown,
        category_summary=category_summary,
        correlation=correlation,
    )

    return AnalyticsSummary(
        has_data=True,
        kpis=kpis,
        highest_product=highest_product,
        lowest_product=lowest_product,
        price_stats=price_stats,
        rating_distribution=rating_distribution,
        price_tier_breakdown=price_tier_breakdown,
        availability_breakdown=availability_breakdown,
        category_summary=category_summary,
        correlation=correlation,
        top_value_products=top_value_products,
        insights=insights,
    )


def _generate_data_insights(
    kpis: Dict[str, Any],
    price_stats: Dict[str, float],
    highest_product: Dict[str, Any],
    lowest_product: Dict[str, Any],
    rating_distribution: pd.DataFrame,
    price_tier_breakdown: pd.DataFrame,
    category_summary: pd.DataFrame,
    correlation: Dict[str, Any],
) -> List[Dict[str, str]]:
    """Generate structured, non-fabricated analytical insights from calculated numbers."""
    insights: List[Dict[str, str]] = []

    # 1. Pricing Spread & Central Tendency
    insights.append(
        {
            "category": "Pricing Dynamics",
            "title": "Central Tendency & Price Dispersion",
            "detail": (
                f"Across {kpis['total_products']:,} products, the mean price is £{price_stats['mean']:.2f} "
                f"(median £{price_stats['median']:.2f}), with an interquartile range (IQR) of £{price_stats['iqr']:.2f} "
                f"(£{price_stats['q1']:.2f}–£{price_stats['q3']:.2f}) and a standard deviation of £{price_stats['std']:.2f} "
                f"(CV {price_stats['cv_pct']}%)."
            ),
        }
    )

    # 2. Extreme Bounds
    spread_ratio = (
        round(highest_product["price"] / lowest_product["price"], 2)
        if lowest_product["price"] > 0
        else 0.0
    )
    insights.append(
        {
            "category": "Price Extremes",
            "title": f"{spread_ratio}× Price Range Between Extremes",
            "detail": (
                f"'{highest_product['title']}' commands the highest price at £{highest_product['price']:.2f} "
                f"({highest_product['rating']}★), compared to the lowest-priced title '{lowest_product['title']}' "
                f"at £{lowest_product['price']:.2f} ({lowest_product['rating']}★) — a £{price_stats['range']:.2f} spread."
            ),
        }
    )

    # 3. Dominant Price Tier
    if not price_tier_breakdown.empty:
        top_tier = price_tier_breakdown.sort_values("count", ascending=False).iloc[0]
        insights.append(
            {
                "category": "Market Segmentation",
                "title": f"Dominant Segment: {top_tier['price_tier']}",
                "detail": (
                    f"{top_tier['price_tier']} represents the largest catalogue segment with {int(top_tier['count']):,} "
                    f"products ({top_tier['share_pct']}% of total), averaging {top_tier['avg_rating']:.2f}★."
                ),
            }
        )

    # 4. Rating Concentration
    if not rating_distribution.empty:
        top_star = rating_distribution.sort_values("count", ascending=False).iloc[0]
        high_rated = rating_distribution[rating_distribution["rating"] >= 4]
        high_rated_count = int(high_rated["count"].sum())
        high_rated_pct = round((high_rated_count / kpis["total_products"]) * 100, 1)
        insights.append(
            {
                "category": "Customer Sentiment",
                "title": f"Most Frequent Rating: {top_star['rating_label']} ({top_star['share_pct']}%)",
                "detail": (
                    f"Catalogue-wide average rating is {kpis['avg_rating']:.2f}★. High-rated products (4★–5★) account "
                    f"for {high_rated_count:,} titles ({high_rated_pct}% of inventory), with {top_star['rating_label']} "
                    f"being the modal tier ({int(top_star['count']):,} items)."
                ),
            }
        )

    # 5. Price vs Rating Correlation
    insights.append(
        {
            "category": "Statistical Correlation",
            "title": f"Price-to-Rating Link is {correlation['strength'].title()} (r = {correlation['pearson_r']:.3f})",
            "detail": (
                f"{correlation['interpretation']} Higher-priced titles do not automatically guarantee higher star "
                f"ratings in this catalogue."
            ),
        }
    )

    # 6. Availability & Inventory Health
    insights.append(
        {
            "category": "Inventory Readiness",
            "title": f"{kpis['availability_rate']}% Stock Availability",
            "detail": (
                f"{kpis['in_stock_count']:,} of {kpis['total_products']:,} scraped products are currently in stock "
                f"({kpis['out_of_stock_count']:,} unavailable)."
            ),
        }
    )

    # 7. Category Spotlight (if > 1 category)
    if not category_summary.empty and len(category_summary) > 1:
        largest_cat = category_summary.sort_values("product_count", ascending=False).iloc[0]
        priciest_cat = category_summary.sort_values("avg_price", ascending=False).iloc[0]
        insights.append(
            {
                "category": "Category Intelligence",
                "title": f"{int(kpis['total_categories'])} Distinct Genres Analyzed",
                "detail": (
                    f"'{largest_cat['category']}' leads in volume with {int(largest_cat['product_count'])} titles "
                    f"(avg £{largest_cat['avg_price']:.2f}), while '{priciest_cat['category']}' commands the highest "
                    f"average price at £{priciest_cat['avg_price']:.2f}."
                ),
            }
        )

    return insights
