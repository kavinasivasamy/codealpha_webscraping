"""
DataLens AI — Executive Insights Report Generator (`report_generator.py`)

Produces downloadable, publication-ready Markdown and self-contained HTML
analytical reports grounded strictly in computed dataset metrics.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from analytics import AnalyticsSummary
from cleaning import CleaningReport
from visualizations import (
    plot_price_distribution,
    plot_price_tiers,
    plot_price_vs_rating,
    plot_rating_distribution,
)


def generate_markdown_report(
    df: pd.DataFrame,
    summary: AnalyticsSummary,
    cleaning_report: Optional[CleaningReport] = None,
    source_url: str = "https://books.toscrape.com/",
) -> str:
    """Generate a structured Markdown analytical report from real computed metrics."""
    if not summary.has_data:
        return "# DataLens AI — Insights Report\n\nNo dataset available. Run extraction first.\n"

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    k = summary.kpis
    ps = summary.price_stats
    hi = summary.highest_product
    lo = summary.lowest_product
    corr = summary.correlation

    lines = [
        "# DataLens AI — Executive Intelligence Report",
        "",
        "> **Turn Web Data Into Decisions.**",
        "",
        f"- **Generated:** {generated_at}",
        f"- **Data Source:** {source_url}",
        f"- **Validated Records:** {k['total_products']:,}",
        f"- **Categories Covered:** {k['total_categories']:,}",
        "",
        "---",
        "",
        "## 1. Dataset Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Products Analyzed | {k['total_products']:,} |",
        f"| Average Price | £{k['avg_price']:.2f} |",
        f"| Median Price | £{k['median_price']:.2f} |",
        f"| Highest Price | £{k['highest_price']:.2f} |",
        f"| Lowest Price | £{k['lowest_price']:.2f} |",
        f"| In-Stock Products | {k['in_stock_count']:,} ({k['availability_rate']:.1f}%) |",
        f"| Out-of-Stock Products | {k['out_of_stock_count']:,} |",
        f"| Average Star Rating | {k['avg_rating']:.2f} / 5.00 |",
        f"| Modal Star Rating | {k['mode_rating']} Stars |",
        "",
    ]

    if cleaning_report and cleaning_report.has_data:
        lines.extend(
            [
                "### Data Preparation Quality Audit",
                f"- **Raw Records Ingested:** {cleaning_report.before_rows:,}",
                f"- **Validated Clean Records:** {cleaning_report.after_rows:,}",
                f"- **Duplicates Removed:** {cleaning_report.duplicates_removed:,}",
                f"- **Missing Cells Remediated:** {cleaning_report.before_missing_cells:,} → {cleaning_report.after_missing_cells:,}",
                f"- **Prices Normalized:** {cleaning_report.prices_normalized:,}",
                f"- **Ratings Standardized:** {cleaning_report.ratings_standardized:,}",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## 2. Statistical Price & Dispersion Findings",
            "",
            "| Statistic | Value |",
            "| :--- | ---: |",
            f"| Mean Price | £{ps['mean']:.2f} |",
            f"| Median Price | £{ps['median']:.2f} |",
            f"| Standard Deviation | £{ps['std']:.2f} |",
            f"| Variance | {ps['variance']:.2f} |",
            f"| 25th Percentile (Q1) | £{ps['q1']:.2f} |",
            f"| 75th Percentile (Q3) | £{ps['q3']:.2f} |",
            f"| Interquartile Range (IQR) | £{ps['iqr']:.2f} |",
            f"| Full Price Range | £{ps['range']:.2f} |",
            f"| Coefficient of Variation | {ps['cv_pct']:.1f}% |",
            f"| Skewness | {ps['skewness']:.3f} |",
            f"| Price–Rating Pearson Correlation (r) | {corr['pearson_r']:.4f} |",
            f"| Price–Rating Spearman Correlation (ρ) | {corr['spearman_rho']:.4f} |",
            "",
            f"**Correlation Observation:** {corr['interpretation']}",
            "",
            "---",
            "",
            "## 3. Extreme Price Records",
            "",
            "### Highest-Priced Product",
            f"- **Title:** {hi['title']}",
            f"- **Price:** £{hi['price']:.2f}",
            f"- **Rating:** {hi['rating']} / 5 Stars",
            f"- **Category:** {hi['category']}",
            f"- **Availability:** {hi['availability']}",
            "",
            "### Lowest-Priced Product",
            f"- **Title:** {lo['title']}",
            f"- **Price:** £{lo['price']:.2f}",
            f"- **Rating:** {lo['rating']} / 5 Stars",
            f"- **Category:** {lo['category']}",
            f"- **Availability:** {lo['availability']}",
            "",
            "---",
            "",
            "## 4. Rating Observations",
            "",
            "| Star Rating | Product Count | Catalogue Share | Average Price | Median Price |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )

    for _, row in summary.rating_distribution.iterrows():
        lines.append(
            f"| {row['rating_label']} | {int(row['count']):,} | {row['share_pct']:.1f}% | "
            f"£{row['avg_price']:.2f} | £{row['median_price']:.2f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Price Tier & Availability Observations",
            "",
        ]
    )

    if not summary.price_tier_breakdown.empty:
        lines.extend(
            [
                "| Price Tier | Count | Share | Average Price | Average Rating |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, row in summary.price_tier_breakdown.iterrows():
            lines.append(
                f"| {row['price_tier']} | {int(row['count']):,} | {row['share_pct']:.1f}% | "
                f"£{row['avg_price']:.2f} | {row['avg_rating']:.2f} ★ |"
            )
        lines.append("")

    if not summary.availability_breakdown.empty:
        lines.extend(
            [
                "| Availability Status | Count | Share | Average Price | Average Rating |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, row in summary.availability_breakdown.iterrows():
            lines.append(
                f"| {row['availability_status']} | {int(row['count']):,} | {row['share_pct']:.1f}% | "
                f"£{row['avg_price']:.2f} | {row['avg_rating']:.2f} ★ |"
            )
        lines.append("")

    lines.extend(["---", "", "## 6. Automated Key Findings", ""])
    for idx, item in enumerate(summary.insights, start=1):
        lines.append(f"{idx}. **[{item['category']}] {item['title']}:** {item['detail']}")

    lines.extend(["", "---", "*Report compiled automatically by DataLens AI Analytical Engine.*"])
    return "\n".join(lines)


def generate_html_report(
    df: pd.DataFrame,
    summary: AnalyticsSummary,
    theme: str = "dark",
    source_url: str = "https://books.toscrape.com/",
) -> str:
    """Generate a self-contained, interactive HTML analytical report with Plotly charts."""
    if not summary.has_data:
        return "<html><body><h1>DataLens AI Report</h1><p>No dataset available.</p></body></html>"

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    k = summary.kpis
    ps = summary.price_stats
    hi = summary.highest_product
    lo = summary.lowest_product

    fig_price = plot_price_distribution(df, summary, theme=theme)
    fig_rating = plot_rating_distribution(summary.rating_distribution, theme=theme)
    fig_tier = plot_price_tiers(summary.price_tier_breakdown, theme=theme)
    fig_corr = plot_price_vs_rating(df, summary, theme=theme)

    chart1_html = fig_price.to_html(full_html=False, include_plotlyjs="cdn")
    chart2_html = fig_rating.to_html(full_html=False, include_plotlyjs=False)
    chart3_html = fig_tier.to_html(full_html=False, include_plotlyjs=False)
    chart4_html = fig_corr.to_html(full_html=False, include_plotlyjs=False)

    bg = "#070B19" if theme == "dark" else "#F8FAFC"
    card_bg = "#0F172A" if theme == "dark" else "#FFFFFF"
    text_color = "#F1F5F9" if theme == "dark" else "#0F172A"
    muted = "#94A3B8" if theme == "dark" else "#475569"
    border = "rgba(139, 92, 246, 0.28)" if theme == "dark" else "#E2E8F0"

    insights_html = "".join(
        f"<div class='insight-item'><span class='badge'>{item['category']}</span>"
        f"<h4>{item['title']}</h4><p>{item['detail']}</p></div>"
        for item in summary.insights
    )

    rating_rows_html = "".join(
        f"<tr><td>{r['rating_label']}</td><td>{int(r['count']):,}</td>"
        f"<td>{r['share_pct']:.1f}%</td><td>£{r['avg_price']:.2f}</td><td>£{r['median_price']:.2f}</td></tr>"
        for _, r in summary.rating_distribution.iterrows()
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>DataLens AI — Executive Intelligence Report</title>
<style>
  body {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: {bg};
    color: {text_color};
    margin: 0;
    padding: 36px 24px;
    line-height: 1.6;
  }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  .header {{
    background: linear-gradient(135deg, rgba(59,130,246,0.16), rgba(139,92,246,0.18));
    border: 1px solid {border};
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
  }}
  .header h1 {{ margin: 0 0 6px 0; font-size: 28px; }}
  .tagline {{ color: #38BDF8; font-weight: 600; margin: 0 0 12px 0; }}
  .meta {{ color: {muted}; font-size: 13px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 16px;
    margin-bottom: 24px;
  }}
  .card {{
    background: {card_bg};
    border: 1px solid {border};
    border-radius: 14px;
    padding: 18px 20px;
  }}
  .kpi-label {{ color: {muted}; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }}
  .kpi-value {{ font-size: 26px; font-weight: 700; margin-top: 6px; }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 20px;
    margin-bottom: 24px;
  }}
  .insight-item {{
    padding: 12px 0;
    border-bottom: 1px solid {border};
  }}
  .insight-item:last-child {{ border-bottom: none; }}
  .insight-item h4 {{ margin: 6px 0 4px 0; font-size: 15px; }}
  .insight-item p {{ margin: 0; color: {muted}; font-size: 14px; }}
  .badge {{
    display: inline-block;
    background: rgba(139, 92, 246, 0.2);
    color: #A78BFA;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 10px;
    border-radius: 999px;
  }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid {border}; }}
  th {{ color: {muted}; font-weight: 600; font-size: 12px; text-transform: uppercase; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div class="tagline">DATALENS AI — TURN WEB DATA INTO DECISIONS.</div>
    <h1>Executive Analytical Intelligence Report</h1>
    <div class="meta">Source: {source_url} &bull; Generated: {generated_at} &bull; Records: {k['total_products']:,}</div>
  </div>

  <div class="kpi-grid">
    <div class="card"><div class="kpi-label">Total Products</div><div class="kpi-value">{k['total_products']:,}</div></div>
    <div class="card"><div class="kpi-label">Average Price</div><div class="kpi-value">£{k['avg_price']:.2f}</div></div>
    <div class="card"><div class="kpi-label">Median Price</div><div class="kpi-value">£{k['median_price']:.2f}</div></div>
    <div class="card"><div class="kpi-label">Highest Price</div><div class="kpi-value">£{k['highest_price']:.2f}</div></div>
    <div class="card"><div class="kpi-label">Lowest Price</div><div class="kpi-value">£{k['lowest_price']:.2f}</div></div>
    <div class="card"><div class="kpi-label">In-Stock Rate</div><div class="kpi-value">{k['availability_rate']:.1f}%</div></div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h3>Highest-Priced Record</h3>
      <p><strong>{hi['title']}</strong><br/>£{hi['price']:.2f} &bull; {hi['rating']}★ &bull; {hi['category']} &bull; {hi['availability']}</p>
    </div>
    <div class="card">
      <h3>Lowest-Priced Record</h3>
      <p><strong>{lo['title']}</strong><br/>£{lo['price']:.2f} &bull; {lo['rating']}★ &bull; {lo['category']} &bull; {lo['availability']}</p>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">{chart1_html}</div>
    <div class="card">{chart2_html}</div>
  </div>

  <div class="grid-2">
    <div class="card">{chart3_html}</div>
    <div class="card">{chart4_html}</div>
  </div>

  <div class="card" style="margin-bottom: 24px;">
    <h3>Statistical & Rating Summary</h3>
    <p style="color:{muted}; font-size:14px;">
      Mean: £{ps['mean']:.2f} &bull; Std Dev: £{ps['std']:.2f} &bull; IQR: £{ps['iqr']:.2f} &bull;
      Skewness: {ps['skewness']:.3f} &bull; Pearson r (Price vs Rating): {summary.correlation['pearson_r']:.4f}
    </p>
    <table>
      <thead><tr><th>Rating</th><th>Count</th><th>Share</th><th>Avg Price</th><th>Median Price</th></tr></thead>
      <tbody>{rating_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h3>Automated Intelligence Findings</h3>
    {insights_html}
  </div>
</div>
</body>
</html>"""
