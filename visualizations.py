"""
DataLens AI — Interactive Plotly Visualizations (`visualizations.py`)

Creates cohesive, theme-aware (Dark Navy & Crisp Light) Plotly charts with
Electric Blue and Subtle Purple accents for every analytical module.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analytics import AnalyticsSummary
from cleaning import CleaningReport

THEME_PALETTES: Dict[str, Dict[str, str]] = {
    "dark": {
        "paper_bg": "rgba(0,0,0,0)",
        "plot_bg": "rgba(15, 23, 42, 0.35)",
        "text": "#E2E8F0",
        "muted": "#94A3B8",
        "grid": "rgba(148, 163, 184, 0.12)",
        "blue": "#38BDF8",
        "blue_deep": "#3B82F6",
        "purple": "#8B5CF6",
        "purple_soft": "#A78BFA",
        "emerald": "#10B981",
        "amber": "#F59E0B",
        "rose": "#F43F5E",
        "card_border": "rgba(139, 92, 246, 0.25)",
    },
    "light": {
        "paper_bg": "rgba(0,0,0,0)",
        "plot_bg": "rgba(248, 250, 252, 0.85)",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "rgba(15, 23, 42, 0.08)",
        "blue": "#0284C7",
        "blue_deep": "#2563EB",
        "purple": "#7C3AED",
        "purple_soft": "#8B5CF6",
        "emerald": "#059669",
        "amber": "#D97706",
        "rose": "#E11D48",
        "card_border": "rgba(124, 58, 237, 0.2)",
    },
}

STAR_COLORS = ["#F43F5E", "#F59E0B", "#38BDF8", "#8B5CF6", "#10B981"]
TIER_COLORS = ["#38BDF8", "#3B82F6", "#8B5CF6", "#A855F7"]


def _get_palette(theme: str = "dark") -> Dict[str, str]:
    return THEME_PALETTES.get(theme, THEME_PALETTES["dark"])


def _apply_layout(
    fig: go.Figure,
    title: str,
    theme: str = "dark",
    height: int = 380,
    xaxis_title: str = "",
    yaxis_title: str = "",
    show_legend: bool = False,
) -> go.Figure:
    p = _get_palette(theme)
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=p["text"], family="Plus Jakarta Sans, Inter, sans-serif"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=p["paper_bg"],
        plot_bgcolor=p["plot_bg"],
        font=dict(color=p["text"], family="Plus Jakarta Sans, Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=48, r=24, t=54, b=46),
        showlegend=show_legend,
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=p["muted"], size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hoverlabel=dict(
            bgcolor="#0F172A" if theme == "dark" else "#FFFFFF",
            bordercolor=p["purple"],
            font=dict(color="#F8FAFC" if theme == "dark" else "#0F172A", size=12),
        ),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=p["grid"],
            zerolinecolor=p["grid"],
            tickfont=dict(color=p["muted"]),
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=p["grid"],
            zerolinecolor=p["grid"],
            tickfont=dict(color=p["muted"]),
        ),
    )
    return fig


def plot_rating_distribution(rating_df: pd.DataFrame, theme: str = "dark") -> go.Figure:
    """Bar chart showing product count and share % across 1–5 star ratings."""
    p = _get_palette(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=rating_df["rating_label"].tolist(),
            y=rating_df["count"].tolist(),
            text=[f"{int(c):,} ({s:.1f}%)" for c, s in zip(rating_df["count"], rating_df["share_pct"])],
            textposition="outside",
            textfont=dict(color=p["text"], size=11),
            marker=dict(
                color=STAR_COLORS,
                line=dict(color="rgba(255,255,255,0.12)", width=1),
                cornerradius=6,
            ),
            customdata=list(zip(rating_df["share_pct"], rating_df["avg_price"])),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Products: %{y:,}<br>"
                "Catalog Share: %{customdata[0]:.1f}%<br>"
                "Avg Price: £%{customdata[1]:.2f}<extra></extra>"
            ),
        )
    )
    max_y = max(rating_df["count"].max() * 1.18, 5) if not rating_df.empty else 10
    _apply_layout(
        fig,
        title="Rating Distribution Across Catalogue",
        theme=theme,
        height=370,
        xaxis_title="Customer Star Rating",
        yaxis_title="Number of Products",
    )
    fig.update_yaxes(range=[0, max_y])
    return fig


def plot_price_distribution(df: pd.DataFrame, summary: AnalyticsSummary, theme: str = "dark") -> go.Figure:
    """Interactive price histogram with mean and median vertical markers."""
    p = _get_palette(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=df["price"].tolist(),
            nbinsx=25,
            marker=dict(
                color=p["blue_deep"],
                line=dict(color=p["blue"], width=1),
                opacity=0.82,
            ),
            name="Product Count",
            hovertemplate="Price Range: £%{x}<br>Count: %{y:,}<extra></extra>",
        )
    )

    mean_val = summary.price_stats.get("mean", 0.0)
    median_val = summary.price_stats.get("median", 0.0)

    fig.add_vline(
        x=mean_val,
        line_width=2,
        line_dash="dash",
        line_color=p["purple_soft"],
        annotation_text=f"Mean: £{mean_val:.2f}",
        annotation_position="top right",
        annotation_font=dict(color=p["purple_soft"], size=11),
    )
    fig.add_vline(
        x=median_val,
        line_width=2,
        line_dash="dot",
        line_color=p["emerald"],
        annotation_text=f"Median: £{median_val:.2f}",
        annotation_position="top left",
        annotation_font=dict(color=p["emerald"], size=11),
    )

    _apply_layout(
        fig,
        title="Product Price Distribution (£ GBP)",
        theme=theme,
        height=380,
        xaxis_title="Price (£)",
        yaxis_title="Product Frequency",
    )
    return fig


def plot_price_vs_rating(df: pd.DataFrame, summary: AnalyticsSummary, theme: str = "dark") -> go.Figure:
    """Box plot comparing price spread by star rating with mean price trendline."""
    p = _get_palette(theme)
    fig = go.Figure()

    for idx, star in enumerate([1, 2, 3, 4, 5]):
        subset = df[df["rating"] == star]
        if subset.empty:
            continue
        fig.add_trace(
            go.Box(
                y=subset["price"].tolist(),
                name=f"{star}★",
                marker_color=STAR_COLORS[idx],
                boxmean=True,
                jitter=0.35,
                pointpos=0,
                boxpoints="outliers",
                hovertemplate=(
                    f"<b>{star} Star Products</b><br>"
                    "Price: £%{y:.2f}<extra></extra>"
                ),
            )
        )

    rd = summary.rating_distribution
    if not rd.empty:
        valid_rd = rd[rd["count"] > 0]
        fig.add_trace(
            go.Scatter(
                x=[f"{int(r)}★" for r in valid_rd["rating"]],
                y=valid_rd["avg_price"].tolist(),
                mode="lines+markers",
                name="Mean Price Trend",
                line=dict(color=p["blue"], width=2.5, dash="solid"),
                marker=dict(size=8, color=p["text"], line=dict(width=2, color=p["blue"])),
                hovertemplate="<b>%{x} Mean</b><br>Avg Price: £%{y:.2f}<extra></extra>",
            )
        )

    _apply_layout(
        fig,
        title=f"Price vs. Star Rating Dispersion (Pearson r = {summary.correlation.get('pearson_r', 0.0):.3f})",
        theme=theme,
        height=390,
        xaxis_title="Star Rating",
        yaxis_title="Price (£)",
        show_legend=True,
    )
    return fig


def plot_price_tiers(tier_df: pd.DataFrame, theme: str = "dark") -> go.Figure:
    """Donut chart illustrating product share across price tiers."""
    p = _get_palette(theme)
    fig = go.Figure(
        data=[
            go.Pie(
                labels=tier_df["price_tier"].tolist(),
                values=tier_df["count"].tolist(),
                hole=0.58,
                marker=dict(colors=TIER_COLORS, line=dict(color=p["plot_bg"], width=2)),
                textinfo="percent",
                textfont=dict(color="#F8FAFC", size=12),
                customdata=list(zip(tier_df["avg_price"], tier_df["avg_rating"])),
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Products: %{value:,} (%{percent})<br>"
                    "Avg Price: £%{customdata[0]:.2f}<br>"
                    "Avg Rating: %{customdata[1]:.2f}★<extra></extra>"
                ),
            )
        ]
    )
    total = int(tier_df["count"].sum()) if not tier_df.empty else 0
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px'>Products</span>",
        x=0.5,
        y=0.5,
        font=dict(size=18, color=p["text"]),
        showarrow=False,
    )
    _apply_layout(
        fig,
        title="Product Price Tier Segmentation",
        theme=theme,
        height=370,
        show_legend=True,
    )
    fig.update_layout(
        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
        margin=dict(l=20, r=20, t=54, b=64),
    )
    return fig


def plot_availability_breakdown(avail_df: pd.DataFrame, theme: str = "dark") -> go.Figure:
    """Horizontal bar comparison of stock availability counts and average prices."""
    p = _get_palette(theme)
    colors = [
        p["emerald"] if "in stock" in str(s).lower() else p["rose"]
        for s in avail_df["availability_status"]
    ]
    fig = go.Figure(
        go.Bar(
            y=avail_df["availability_status"].tolist(),
            x=avail_df["count"].tolist(),
            orientation="h",
            marker=dict(color=colors, cornerradius=6),
            text=[f"{int(c):,} ({pct:.1f}%)" for c, pct in zip(avail_df["count"], avail_df["share_pct"])],
            textposition="auto",
            customdata=avail_df["avg_price"].tolist(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Count: %{x:,}<br>"
                "Avg Price: £%{customdata:.2f}<extra></extra>"
            ),
        )
    )
    _apply_layout(
        fig,
        title="Inventory Availability Analysis",
        theme=theme,
        height=300,
        xaxis_title="Product Count",
        yaxis_title="",
    )
    return fig


def plot_category_intelligence(cat_df: pd.DataFrame, theme: str = "dark", top_n: int = 12) -> go.Figure:
    """Bubble/bar overview of top categories by product volume and average price."""
    p = _get_palette(theme)
    top = cat_df.head(top_n).sort_values("avg_price", ascending=True)
    fig = go.Figure(
        go.Bar(
            y=top["category"].tolist(),
            x=top["avg_price"].tolist(),
            orientation="h",
            marker=dict(
                color=top["avg_rating"].tolist(),
                colorscale=[[0, p["blue"]], [0.5, p["purple"]], [1, p["emerald"]]],
                colorbar=dict(title="Avg ★", tickfont=dict(color=p["muted"])),
                cornerradius=5,
            ),
            text=[f"£{pr:.2f} ({int(cnt)})" for pr, cnt in zip(top["avg_price"], top["product_count"])],
            textposition="outside",
            textfont=dict(color=p["text"], size=11),
            customdata=list(zip(top["product_count"], top["avg_rating"])),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Avg Price: £%{x:.2f}<br>"
                "Products: %{customdata[0]:,}<br>"
                "Avg Rating: %{customdata[1]:.2f}★<extra></extra>"
            ),
        )
    )
    max_x = max(top["avg_price"].max() * 1.25, 10) if not top.empty else 50
    _apply_layout(
        fig,
        title=f"Top {min(top_n, len(cat_df))} Categories: Average Price & Volume",
        theme=theme,
        height=420,
        xaxis_title="Average Price (£)",
        yaxis_title="",
    )
    fig.update_xaxes(range=[0, max_x], tickprefix="£")
    fig.update_layout(margin=dict(l=140, r=30, t=54, b=46))
    return fig


def plot_cleaning_comparison(report: CleaningReport, theme: str = "dark") -> go.Figure:
    """Grouped bar chart comparing before vs after data quality metrics."""
    p = _get_palette(theme)
    categories = ["Total Records", "Missing Cells", "Duplicates", "Unparsed Prices", "Unparsed Ratings"]
    before_vals = [
        report.before_rows,
        report.before_missing_cells,
        report.duplicates_detected,
        report.invalid_prices_detected,
        report.invalid_ratings_detected,
    ]
    after_vals = [
        report.after_rows,
        report.after_missing_cells,
        0,
        0,
        0,
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Before Cleaning",
                x=categories,
                y=before_vals,
                marker=dict(color=p["purple"], cornerradius=5),
                text=[f"{v:,}" for v in before_vals],
                textposition="outside",
            ),
            go.Bar(
                name="After Cleaning",
                x=categories,
                y=after_vals,
                marker=dict(color=p["emerald"], cornerradius=5),
                text=[f"{v:,}" for v in after_vals],
                textposition="outside",
            ),
        ]
    )
    max_y = max(max(before_vals or [10]), max(after_vals or [10])) * 1.22
    _apply_layout(
        fig,
        title="Data Quality Audit: Before vs. After Pipeline",
        theme=theme,
        height=360,
        xaxis_title="Quality Dimension",
        yaxis_title="Count",
        show_legend=True,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, max(max_y, 5)])
    return fig
