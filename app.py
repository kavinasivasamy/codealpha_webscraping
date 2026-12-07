"""
DataLens AI — Turn Web Data Into Decisions.
Main Streamlit Application (`app.py`)
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from analytics import AnalyticsSummary, compute_analytics
from cleaning import (
    CLEANED_DATA_PATH,
    CleaningReport,
    clean_dataset,
    inspect_raw_quality,
    load_cleaned_dataset,
)
from report_generator import generate_html_report, generate_markdown_report
from scraper import (
    BASE_URL,
    HISTORY_PATH,
    RAW_DATA_PATH,
    ExtractionConfig,
    load_extraction_history,
    load_raw_dataset,
    run_extraction,
)
from visualizations import (
    plot_availability_breakdown,
    plot_category_intelligence,
    plot_cleaning_comparison,
    plot_price_distribution,
    plot_price_tiers,
    plot_price_vs_rating,
    plot_rating_distribution,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DataLens AI | Turn Web Data Into Decisions",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Intelligence Overview",
    "Web Extraction Studio",
    "Data Cleaning Lab",
    "Analytics Intelligence",
    "Data Explorer",
    "Insights Report",
    "Application Settings",
]

NAV_LABELS = {
    "Intelligence Overview": "◈  Intelligence Overview",
    "Web Extraction Studio": "⚡  Web Extraction Studio",
    "Data Cleaning Lab": "✦  Data Cleaning Lab",
    "Analytics Intelligence": "📊  Analytics Intelligence",
    "Data Explorer": "🔎  Data Explorer",
    "Insights Report": "📄  Insights Report",
    "Application Settings": "⚙  Application Settings",
}

ASSETS_CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"


# ---------------------------------------------------------------------------
# Session State & Theme Helpers
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    """Initialize application session state safely from persisted disk files if present."""
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = PAGES[0]
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = NAV_LABELS[PAGES[0]]
    if "theme" not in st.session_state:
        st.session_state["theme"] = "dark"
    if "export_encoding" not in st.session_state:
        st.session_state["export_encoding"] = "utf-8"
    if "export_sep" not in st.session_state:
        st.session_state["export_sep"] = ","
    if "export_include_derived" not in st.session_state:
        st.session_state["export_include_derived"] = True
    if "explorer_page" not in st.session_state:
        st.session_state["explorer_page"] = 1
    if "last_extraction" not in st.session_state:
        st.session_state["last_extraction"] = None

    if "raw_df" not in st.session_state:
        st.session_state["raw_df"] = load_raw_dataset()
    if "cleaned_df" not in st.session_state:
        cleaned = load_cleaned_dataset()
        if cleaned.empty and not st.session_state["raw_df"].empty:
            report = clean_dataset(st.session_state["raw_df"], save_to_disk=True)
            st.session_state["cleaned_df"] = report.cleaned_df
            st.session_state["cleaning_report"] = report
        else:
            st.session_state["cleaned_df"] = cleaned
    if "cleaning_report" not in st.session_state:
        if not st.session_state["raw_df"].empty:
            st.session_state["cleaning_report"] = clean_dataset(
                st.session_state["raw_df"], save_to_disk=False
            )
        else:
            st.session_state["cleaning_report"] = CleaningReport(has_data=False)


def navigate_to(page_name: str) -> None:
    """Callback-safe navigation helper."""
    if page_name in PAGES:
        st.session_state["nav_page"] = page_name
        st.session_state["nav_radio"] = NAV_LABELS[page_name]


def _on_nav_change() -> None:
    selected_label = st.session_state.get("nav_radio", NAV_LABELS[PAGES[0]])
    for page, label in NAV_LABELS.items():
        if label == selected_label:
            st.session_state["nav_page"] = page
            break


def _inject_styles() -> None:
    """Load custom CSS and apply light-theme variable overrides when selected."""
    css_text = ""
    if ASSETS_CSS_PATH.exists():
        css_text = ASSETS_CSS_PATH.read_text(encoding="utf-8")

    light_override = ""
    if st.session_state.get("theme") == "light":
        light_override = """
        :root {
          --dl-bg-primary: #F4F7FB;
          --dl-bg-secondary: #E8EEF7;
          --dl-surface: rgba(255, 255, 255, 0.94);
          --dl-surface-hover: #FFFFFF;
          --dl-sidebar-bg: #FFFFFF;
          --dl-border: rgba(124, 58, 237, 0.24);
          --dl-border-subtle: rgba(15, 23, 42, 0.1);
          --dl-text-primary: #0F172A;
          --dl-text-secondary: #334155;
          --dl-text-muted: #64748B;
          --dl-accent-blue: #0284C7;
          --dl-accent-blue-deep: #2563EB;
          --dl-accent-purple: #7C3AED;
          --dl-accent-purple-soft: #6D28D9;
          --dl-emerald: #059669;
          --dl-amber: #D97706;
          --dl-rose: #E11D48;
          --dl-shadow: 0 10px 26px -8px rgba(15, 23, 42, 0.12);
          --dl-glow: 0 0 20px rgba(124, 58, 237, 0.08);
        }
        .stApp {
          background:
            radial-gradient(900px circle at 12% 4%, rgba(56, 189, 248, 0.12), transparent 55%),
            radial-gradient(850px circle at 88% 12%, rgba(139, 92, 246, 0.1), transparent 52%),
            #F4F7FB !important;
          color: #0F172A !important;
        }
        .dl-hero {
          background: linear-gradient(135deg, #FFFFFF, #F1F5FF) !important;
        }
        .dl-empty-state {
          background: linear-gradient(145deg, #FFFFFF, #F8FAFC) !important;
        }
        section[data-testid="stSidebar"] {
          background: #FFFFFF !important;
        }
        """

    st.markdown(f"<style>{css_text}\n{light_override}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# UI Component Helpers
# ---------------------------------------------------------------------------
def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="dl-hero">
          <div class="dl-hero-eyebrow">{html.escape(eyebrow)}</div>
          <h1 class="dl-hero-title">{html.escape(title)}</h1>
          <p class="dl-hero-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards: List[Dict[str, str]]) -> None:
    items_html = []
    for c in cards:
        items_html.append(
            f"""
            <div class="dl-kpi-card">
              <div class="dl-kpi-top">
                <span class="dl-kpi-label">{html.escape(c['label'])}</span>
                <span class="dl-kpi-icon">{html.escape(c.get('icon', '◆'))}</span>
              </div>
              <div class="dl-kpi-value">{html.escape(c['value'])}</div>
              <div class="dl-kpi-sub" title="{html.escape(c.get('sub', ''))}">{html.escape(c.get('sub', ''))}</div>
            </div>
            """
        )
    st.markdown(f'<div class="dl-kpi-grid">{"".join(items_html)}</div>', unsafe_allow_html=True)


def render_empty_state(
    title: str,
    description: str,
    cta_label: str = "Launch Web Extraction Studio",
    target_page: str = "Web Extraction Studio",
    key_suffix: str = "default",
) -> None:
    st.markdown(
        f"""
        <div class="dl-empty-state">
          <div class="dl-empty-icon">🔭</div>
          <div class="dl-empty-title">{html.escape(title)}</div>
          <div class="dl-empty-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_l, col_c, col_r = st.columns([1.2, 1.4, 1.2])
    with col_c:
        st.button(
            cta_label,
            key=f"empty_cta_{key_suffix}",
            type="primary",
            width="stretch",
            on_click=navigate_to,
            args=(target_page,),
        )


def _format_df_for_export(df: pd.DataFrame) -> bytes:
    """Prepare CSV bytes honoring user export preferences."""
    export_df = df.copy()
    if not st.session_state.get("export_include_derived", True):
        derived = ["price_tier", "title_length", "value_score", "rating_label"]
        export_df = export_df.drop(columns=[c for c in derived if c in export_df.columns])
    sep = st.session_state.get("export_sep", ",")
    enc = st.session_state.get("export_encoding", "utf-8")
    return export_df.to_csv(index=False, sep=sep).encode(enc)


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
def render_sidebar(cleaned_df: pd.DataFrame) -> str:
    with st.sidebar:
        count = len(cleaned_df)
        pill_cls = "dl-status-pill" if count > 0 else "dl-status-pill empty"
        pill_text = f"{count:,} Clean Records" if count > 0 else "Awaiting Extraction"

        st.markdown(
            f"""
            <div class="dl-brand-box">
              <div class="dl-brand-row">
                <svg width="32" height="32" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                  <rect width="36" height="36" rx="10" fill="url(#dlGrad)"/>
                  <circle cx="17" cy="17" r="7.5" stroke="#F8FAFC" stroke-width="2.3"/>
                  <path d="M22.5 22.5L27.5 27.5" stroke="#38BDF8" stroke-width="2.6" stroke-linecap="round"/>
                  <circle cx="17" cy="17" r="2.6" fill="#A78BFA"/>
                  <defs>
                    <linearGradient id="dlGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
                      <stop stop-color="#1E3A8A"/>
                      <stop offset="1" stop-color="#6D28D9"/>
                    </linearGradient>
                  </defs>
                </svg>
                <div>
                  <div class="dl-brand-title">DataLens AI</div>
                  <div class="dl-brand-tagline">Turn Web Data Into Decisions.</div>
                </div>
              </div>
              <div class="{pill_cls}">
                <span class="dl-dot"></span>
                <span>{pill_text}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.radio(
            "Workspace Modules",
            options=[NAV_LABELS[p] for p in PAGES],
            key="nav_radio",
            on_change=_on_nav_change,
            label_visibility="collapsed",
        )

        st.markdown("---")
        history = load_extraction_history()
        last_run = history[0]["timestamp"][:16].replace("T", " ") + " UTC" if history else "Never"
        theme_label = "Deep Navy (Dark)" if st.session_state["theme"] == "dark" else "Crisp Slate (Light)"
        st.caption(f"**Source:** `books.toscrape.com`")
        st.caption(f"**Last Sync:** `{last_run}`")
        st.caption(f"**Theme:** {theme_label}")

    return st.session_state["nav_page"]


# ---------------------------------------------------------------------------
# Module 1: Intelligence Overview
# ---------------------------------------------------------------------------
def render_overview(cleaned_df: pd.DataFrame, summary: AnalyticsSummary) -> None:
    render_hero(
        "Executive Command Center",
        "Intelligence Overview",
        "Real-time operational metrics, catalogue valuation bounds, rating health, and recent web extraction telemetry.",
    )

    if not summary.has_data:
        render_empty_state(
            "No Intelligence Dataset Loaded Yet",
            "DataLens AI computes every metric from real extracted web records. Launch the Web Extraction Studio to collect live product data from Books to Scrape.",
            cta_label="⚡ Open Web Extraction Studio",
            target_page="Web Extraction Studio",
            key_suffix="overview",
        )
        return

    k = summary.kpis
    hi = summary.highest_product
    lo = summary.lowest_product

    render_kpi_grid(
        [
            {
                "label": "Total Products",
                "value": f"{k['total_products']:,}",
                "sub": f"{k['total_categories']} categories indexed",
                "icon": "📦",
            },
            {
                "label": "Average Price",
                "value": f"£{k['avg_price']:.2f}",
                "sub": f"Median £{k['median_price']:.2f}",
                "icon": "💷",
            },
            {
                "label": "Highest Price",
                "value": f"£{k['highest_price']:.2f}",
                "sub": hi["title"],
                "icon": "▲",
            },
            {
                "label": "Lowest Price",
                "value": f"£{k['lowest_price']:.2f}",
                "sub": lo["title"],
                "icon": "▼",
            },
            {
                "label": "Available Stock",
                "value": f"{k['in_stock_count']:,}",
                "sub": f"{k['availability_rate']:.1f}% in-stock rate",
                "icon": "✓",
            },
            {
                "label": "Average Rating",
                "value": f"{k['avg_rating']:.2f} ★",
                "sub": f"Most common: {k['mode_rating']} Stars",
                "icon": "★",
            },
        ]
    )

    theme = st.session_state["theme"]
    col1, col2 = st.columns([1.35, 1.0], gap="medium")
    with col1:
        with st.container(border=True):
            fig_rating = plot_rating_distribution(summary.rating_distribution, theme=theme)
            st.plotly_chart(fig_rating, width="stretch", theme=None)

    with col2:
        with st.container(border=True):
            if not summary.price_tier_breakdown.empty:
                fig_tier = plot_price_tiers(summary.price_tier_breakdown, theme=theme)
                st.plotly_chart(fig_tier, width="stretch", theme=None)

    # Spotlight High / Low Records
    sp1, sp2 = st.columns(2, gap="medium")
    with sp1:
        st.markdown(
            f"""
            <div class="dl-spotlight high">
              <div class="dl-spotlight-badge">Highest-Priced Product</div>
              <div class="dl-spotlight-title">{html.escape(hi['title'])}</div>
              <div class="dl-spotlight-meta">
                <strong>£{hi['price']:.2f}</strong> &bull; {hi['rating']}★ &bull;
                {html.escape(hi['category'])} &bull; {html.escape(hi['availability'])}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sp2:
        st.markdown(
            f"""
            <div class="dl-spotlight low">
              <div class="dl-spotlight-badge">Lowest-Priced Product</div>
              <div class="dl-spotlight-title">{html.escape(lo['title'])}</div>
              <div class="dl-spotlight-meta">
                <strong>£{lo['price']:.2f}</strong> &bull; {lo['rating']}★ &bull;
                {html.escape(lo['category'])} &bull; {html.escape(lo['availability'])}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Recent Scraping Activity
    with st.container(border=True):
        st.subheader("Recent Scraping Activity")
        history = load_extraction_history()
        if not history:
            st.info("No extraction log entries recorded yet. Run an extraction in the Studio to log activity.")
        else:
            hist_df = pd.DataFrame(history[:8])
            display_cols = [
                c
                for c in [
                    "run_id",
                    "timestamp",
                    "mode",
                    "status",
                    "pages_processed",
                    "records_extracted",
                    "duplicates_skipped",
                    "duration_sec",
                ]
                if c in hist_df.columns
            ]
            hist_view = hist_df[display_cols].copy()
            if "timestamp" in hist_view.columns:
                hist_view["timestamp"] = hist_view["timestamp"].astype(str).str.slice(0, 19).str.replace("T", " ")
            st.dataframe(hist_view, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Module 2: Web Extraction Studio
# ---------------------------------------------------------------------------
def render_extraction_studio() -> None:
    render_hero(
        "Live Ingestion Pipeline",
        "Web Extraction Studio",
        "Collect live structured product records from Books to Scrape with automated pagination, duplicate prevention, polite rate limiting, and fault-tolerant retries.",
    )

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px;">
              <div>
                <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; color:var(--dl-text-muted); font-weight:700;">
                  Target Data Source
                </div>
                <div class="dl-mono" style="font-size:0.98rem; margin-top:2px;">{BASE_URL}</div>
              </div>
              <div class="dl-status-pill"><span class="dl-dot"></span><span>HTTPS &bull; Retry &amp; Timeout Protected</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    cfg_col, action_col = st.columns([1.4, 1.0], gap="large")
    with cfg_col:
        with st.container(border=True):
            st.markdown("#### Extraction Parameters")
            mode = st.selectbox(
                "Extraction Strategy",
                options=["Category-Enriched", "Catalogue Pages"],
                index=0,
                help="Category-Enriched traverses category listings so each product includes its genre. Catalogue Pages traverses main paginated pages 1–50.",
            )
            c1, c2 = st.columns(2)
            with c1:
                max_pages = st.slider(
                    "Max Pages to Scrape",
                    min_value=1,
                    max_value=85 if mode == "Category-Enriched" else 50,
                    value=50 if mode == "Catalogue Pages" else 25,
                    help="Full Category-Enriched catalogue spans ~80 category pages; full Catalogue mode spans 50 pages (1,000 books).",
                )
            with c2:
                request_delay = st.slider(
                    "Polite Request Delay (sec)",
                    min_value=0.05,
                    max_value=1.50,
                    value=0.15,
                    step=0.05,
                )

            c3, c4 = st.columns(2)
            with c3:
                timeout = st.slider("HTTP Timeout (sec)", min_value=10, max_value=35, value=20)
            with c4:
                prevent_duplicates = st.checkbox("Duplicate Prevention", value=True)
                auto_clean = st.checkbox("Auto-run Data Cleaning Lab after scrape", value=True)

    with action_col:
        with st.container(border=True):
            st.markdown("#### Live Telemetry")
            progress_bar = st.progress(0.0, text="Ready to initiate extraction.")
            m1, m2 = st.columns(2)
            pages_ph = m1.empty()
            records_ph = m2.empty()
            m3, m4 = st.columns(2)
            dupes_ph = m3.empty()
            status_ph = m4.empty()
            log_ph = st.empty()

            last = st.session_state.get("last_extraction")
            if last:
                pages_ph.metric("Pages Processed", last.pages_processed)
                records_ph.metric("Records Extracted", last.records_extracted)
                dupes_ph.metric("Duplicates Skipped", last.duplicates_skipped)
                status_ph.metric("Extraction Status", last.status)
            else:
                pages_ph.metric("Pages Processed", 0)
                records_ph.metric("Records Extracted", 0)
                dupes_ph.metric("Duplicates Skipped", 0)
                status_ph.metric("Extraction Status", "Idle")

            start_clicked = st.button("⚡ Start Extraction", type="primary", width="stretch")

    if start_clicked:
        config = ExtractionConfig(
            base_url=BASE_URL,
            mode=mode,
            max_pages=max_pages,
            request_delay=request_delay,
            timeout=timeout,
            prevent_duplicates=prevent_duplicates,
        )

        def _on_progress(event: Dict[str, Any]) -> None:
            est = max(int(event.get("estimated_total_pages", 1)), 1)
            done = int(event.get("pages_processed", 0))
            frac = min(done / est, 1.0)
            progress_bar.progress(frac, text=f"{event['status']}: Page {done} / ~{est}")
            pages_ph.metric("Pages Processed", done)
            records_ph.metric("Records Extracted", event.get("records_extracted", 0))
            dupes_ph.metric("Duplicates Skipped", event.get("duplicates_skipped", 0))
            status_ph.metric("Extraction Status", event.get("status", "Running"))
            log_ph.caption(f"Latest: `{event.get('message', '')}`")

        with st.spinner("Connecting to target website and extracting records..."):
            result = run_extraction(config=config, progress_callback=_on_progress, save_to_disk=True)

        progress_bar.progress(1.0, text=f"{result.status} — {result.records_extracted:,} records collected in {result.duration_sec}s.")
        st.session_state["last_extraction"] = result

        if not result.dataframe.empty:
            st.session_state["raw_df"] = result.dataframe
            if auto_clean:
                report = clean_dataset(result.dataframe, save_to_disk=True)
                st.session_state["cleaning_report"] = report
                st.session_state["cleaned_df"] = report.cleaned_df
                st.success(
                    f"Extraction {result.status}: {result.records_extracted:,} raw records scraped across "
                    f"{result.pages_processed} pages and automatically cleaned ({len(report.cleaned_df):,} validated rows)."
                )
            else:
                st.success(
                    f"Extraction {result.status}: {result.records_extracted:,} raw records saved. "
                    "Open Data Cleaning Lab to normalize the dataset."
                )
        else:
            st.error("Extraction finished with 0 records. Review error diagnostics below.")

        if result.errors:
            with st.expander(f"Extraction Warnings & Errors ({len(result.errors)})", expanded=True):
                for err in result.errors:
                    st.warning(err)

    elif st.session_state.get("last_extraction") and st.session_state["last_extraction"].errors:
        errs = st.session_state["last_extraction"].errors
        with st.expander(f"Last Run Warnings ({len(errs)})"):
            for err in errs:
                st.warning(err)

    # Extraction History
    with st.container(border=True):
        st.subheader("Extraction History Log")
        history = load_extraction_history()
        if not history:
            st.info("No extraction runs logged yet. Click **Start Extraction** above to execute your first scrape.")
        else:
            hist_df = pd.DataFrame(history)
            cols = [
                c
                for c in [
                    "run_id",
                    "timestamp",
                    "mode",
                    "status",
                    "pages_processed",
                    "records_extracted",
                    "duplicates_skipped",
                    "errors_count",
                    "duration_sec",
                ]
                if c in hist_df.columns
            ]
            view = hist_df[cols].copy()
            if "timestamp" in view.columns:
                view["timestamp"] = view["timestamp"].astype(str).str.slice(0, 19).str.replace("T", " ")
            st.dataframe(view, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Module 3: Data Cleaning Lab
# ---------------------------------------------------------------------------
def render_cleaning_lab() -> None:
    render_hero(
        "Data Preparation & Quality Engineering",
        "Data Cleaning Lab",
        "Detect missing values and duplicates, validate data types, normalize raw currency strings, standardize star ratings, and audit before-vs-after pipeline metrics.",
    )

    raw_df: pd.DataFrame = st.session_state.get("raw_df", pd.DataFrame())
    if raw_df.empty:
        render_empty_state(
            "No Raw Dataset Available for Cleaning",
            "Run a web scraping job in the Web Extraction Studio first so Data Cleaning Lab can inspect and transform raw HTML records.",
            cta_label="⚡ Go to Web Extraction Studio",
            target_page="Web Extraction Studio",
            key_suffix="cleaning",
        )
        return

    raw_diag = inspect_raw_quality(raw_df)

    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.0, 1.0], gap="medium")
    with ctrl1:
        st.info(
            f"Raw source loaded: **{raw_diag['rows']:,} rows × {raw_diag['columns']} columns** "
            f"({raw_diag['missing_cells']} missing cells, {raw_diag['duplicates']} duplicates detected)."
        )
    with ctrl2:
        if st.button("✦ Run Cleaning Pipeline", type="primary", width="stretch"):
            with st.spinner("Running 7-stage validation and normalization pipeline..."):
                report = clean_dataset(raw_df, save_to_disk=True)
                st.session_state["cleaning_report"] = report
                st.session_state["cleaned_df"] = report.cleaned_df
            st.success("Dataset cleaned, enriched, and persisted to `data/cleaned_products.csv`.")

    report: CleaningReport = st.session_state.get("cleaning_report", CleaningReport(has_data=False))
    if not report.has_data:
        report = clean_dataset(raw_df, save_to_disk=True)
        st.session_state["cleaning_report"] = report
        st.session_state["cleaned_df"] = report.cleaned_df

    with ctrl3:
        st.download_button(
            "⬇ Download Cleaned CSV",
            data=_format_df_for_export(report.cleaned_df),
            file_name="datalens_cleaned_products.csv",
            mime="text/csv",
            width="stretch",
        )

    render_kpi_grid(
        [
            {
                "label": "Record Retention",
                "value": f"{report.before_rows:,} → {report.after_rows:,}",
                "sub": f"{report.duplicates_removed:,} duplicates removed",
                "icon": "⇄",
            },
            {
                "label": "Missing Cells",
                "value": f"{report.before_missing_cells:,} → {report.after_missing_cells:,}",
                "sub": "Critical & metadata fields validated",
                "icon": "🩹",
            },
            {
                "label": "Prices Normalized",
                "value": f"{report.prices_normalized:,}",
                "sub": f"Cast to float64 ({report.invalid_prices_detected} invalid)",
                "icon": "£",
            },
            {
                "label": "Ratings Standardized",
                "value": f"{report.ratings_standardized:,}",
                "sub": f"Mapped to int64 1–5 ({report.invalid_ratings_detected} invalid)",
                "icon": "★",
            },
            {
                "label": "Enriched Schema",
                "value": f"{report.before_columns} → {report.after_columns} cols",
                "sub": "Added tiers, value_score & stock flags",
                "icon": "◫",
            },
        ]
    )

    col_chart, col_audit = st.columns([1.0, 1.3], gap="medium")
    with col_chart:
        with st.container(border=True):
            fig_clean = plot_cleaning_comparison(report, theme=st.session_state["theme"])
            st.plotly_chart(fig_clean, width="stretch", theme=None)

    with col_audit:
        with st.container(border=True):
            st.subheader("Pipeline Audit Trail")
            audit_rows = [
                {
                    "Pipeline Step": s.step,
                    "Issue Detected": s.issue_detected,
                    "Transformation": s.action_taken,
                    "Affected": s.records_affected,
                    "Status": s.status,
                }
                for s in report.audit_steps
            ]
            st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

    # Tabs for Schema Dtypes & Before/After Preview
    t1, t2, t3 = st.tabs(["Cleaned Dataset Preview", "Raw Pre-Cleaned Preview", "Data Type & Null Audit"])
    with t1:
        st.dataframe(report.cleaned_df.head(50), width="stretch", hide_index=True)
    with t2:
        st.dataframe(raw_df.head(50), width="stretch", hide_index=True)
    with t3:
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Raw Schema & Nulls (Before)**")
            before_tbl = pd.DataFrame(
                [
                    {
                        "Column": col,
                        "Raw Dtype": report.dtype_summary_before.get(col, "object"),
                        "Missing Cells": report.missing_by_column_before.get(col, 0),
                    }
                    for col in report.dtype_summary_before.keys()
                ]
            )
            st.dataframe(before_tbl, width="stretch", hide_index=True)
        with d2:
            st.markdown("**Validated Schema & Nulls (After)**")
            after_tbl = pd.DataFrame(
                [
                    {
                        "Column": col,
                        "Validated Dtype": report.dtype_summary_after.get(col, "object"),
                        "Missing Cells": report.missing_by_column_after.get(col, 0),
                    }
                    for col in report.dtype_summary_after.keys()
                ]
            )
            st.dataframe(after_tbl, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Module 4: Analytics Intelligence
# ---------------------------------------------------------------------------
def render_analytics_intelligence(cleaned_df: pd.DataFrame, summary: AnalyticsSummary) -> None:
    render_hero(
        "Exploratory Statistical Engine",
        "Analytics Intelligence",
        "Deep distribution modeling, price-to-rating correlation, tier segmentation, availability diagnostics, and automated insights derived strictly from live data.",
    )

    if not summary.has_data:
        render_empty_state(
            "Analytics Engine Requires Clean Data",
            "Collect records in Web Extraction Studio and validate them in Data Cleaning Lab to unlock statistical visualizations and automated insights.",
            cta_label="⚡ Open Web Extraction Studio",
            target_page="Web Extraction Studio",
            key_suffix="analytics",
        )
        return

    theme = st.session_state["theme"]
    ps = summary.price_stats
    corr = summary.correlation

    # Statistical Summary Strip
    render_kpi_grid(
        [
            {"label": "Mean / Median", "value": f"£{ps['mean']:.2f} / £{ps['median']:.2f}", "sub": f"Skewness: {ps['skewness']:.3f}", "icon": "μ"},
            {"label": "Std Deviation", "value": f"£{ps['std']:.2f}", "sub": f"Variance: {ps['variance']:.2f} | CV: {ps['cv_pct']}%", "icon": "σ"},
            {"label": "IQR (Q1–Q3)", "value": f"£{ps['iqr']:.2f}", "sub": f"Q1 £{ps['q1']:.2f} → Q3 £{ps['q3']:.2f}", "icon": "⊞"},
            {"label": "Price–Rating r", "value": f"{corr['pearson_r']:.4f}", "sub": f"Spearman ρ: {corr['spearman_rho']:.4f} ({corr['strength']})", "icon": "ρ"},
        ]
    )

    # Automated Insights Cards
    with st.expander("Automated Intelligence Insights (Computed Live)", expanded=True):
        cols = st.columns(2, gap="medium")
        for idx, ins in enumerate(summary.insights):
            with cols[idx % 2]:
                st.markdown(
                    f"""
                    <div class="dl-insight-card">
                      <div class="dl-insight-tag">{html.escape(ins['category'])}</div>
                      <div class="dl-insight-heading">{html.escape(ins['title'])}</div>
                      <div class="dl-insight-body">{html.escape(ins['detail'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    tab_dist, tab_rel, tab_avail, tab_cat = st.tabs(
        [
            "Price & Tier Distributions",
            "Rating & Correlation Analysis",
            "Availability & Statistical Table",
            "Category & Value Intelligence",
        ]
    )

    with tab_dist:
        c1, c2 = st.columns([1.3, 1.0], gap="medium")
        with c1:
            with st.container(border=True):
                st.plotly_chart(
                    plot_price_distribution(cleaned_df, summary, theme=theme),
                    width="stretch",
                    theme=None,
                )
        with c2:
            with st.container(border=True):
                st.plotly_chart(
                    plot_price_tiers(summary.price_tier_breakdown, theme=theme),
                    width="stretch",
                    theme=None,
                )
        with st.container(border=True):
            st.markdown("#### Price Tier Breakdown")
            st.dataframe(summary.price_tier_breakdown, width="stretch", hide_index=True)

    with tab_rel:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.plotly_chart(
                    plot_rating_distribution(summary.rating_distribution, theme=theme),
                    width="stretch",
                    theme=None,
                )
        with c2:
            with st.container(border=True):
                st.plotly_chart(
                    plot_price_vs_rating(cleaned_df, summary, theme=theme),
                    width="stretch",
                    theme=None,
                )
        st.info(corr["interpretation"])
        with st.container(border=True):
            st.markdown("#### Rating Tier Pricing Summary")
            st.dataframe(summary.rating_distribution, width="stretch", hide_index=True)

    with tab_avail:
        c1, c2 = st.columns([1.1, 1.0], gap="medium")
        with c1:
            with st.container(border=True):
                st.plotly_chart(
                    plot_availability_breakdown(summary.availability_breakdown, theme=theme),
                    width="stretch",
                    theme=None,
                )
                st.dataframe(summary.availability_breakdown, width="stretch", hide_index=True)
        with c2:
            with st.container(border=True):
                st.markdown("#### Descriptive Statistical Summary")
                stat_rows = [
                    {"Metric": "Mean Price (£)", "Value": f"{ps['mean']:.2f}"},
                    {"Metric": "Median Price (£)", "Value": f"{ps['median']:.2f}"},
                    {"Metric": "Standard Deviation (£)", "Value": f"{ps['std']:.2f}"},
                    {"Metric": "Sample Variance", "Value": f"{ps['variance']:.2f}"},
                    {"Metric": "Minimum Price (£)", "Value": f"{ps['min']:.2f}"},
                    {"Metric": "25th Percentile Q1 (£)", "Value": f"{ps['q1']:.2f}"},
                    {"Metric": "75th Percentile Q3 (£)", "Value": f"{ps['q3']:.2f}"},
                    {"Metric": "Maximum Price (£)", "Value": f"{ps['max']:.2f}"},
                    {"Metric": "Interquartile Range (£)", "Value": f"{ps['iqr']:.2f}"},
                    {"Metric": "Coefficient of Variation (%)", "Value": f"{ps['cv_pct']:.1f}%"},
                    {"Metric": "Distribution Skewness", "Value": f"{ps['skewness']:.3f}"},
                ]
                st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)

    with tab_cat:
        if not summary.category_summary.empty and len(summary.category_summary) > 1:
            with st.container(border=True):
                st.plotly_chart(
                    plot_category_intelligence(summary.category_summary, theme=theme),
                    width="stretch",
                    theme=None,
                )
            with st.container(border=True):
                st.markdown("#### Full Category Benchmark Table")
                st.dataframe(summary.category_summary, width="stretch", hide_index=True)
        else:
            st.info(
                "Current dataset was scraped in **Catalogue Pages** mode (`General Catalogue`). "
                "Run **Category-Enriched** mode in Web Extraction Studio to unlock multi-genre benchmarking."
            )

        with st.container(border=True):
            st.markdown("#### Top 10 Value-Score Products (High Rating Relative to Price)")
            val_cols = [
                c
                for c in ["title", "category", "price", "rating_label", "value_score", "availability_status"]
                if c in summary.top_value_products.columns
            ]
            st.dataframe(summary.top_value_products[val_cols], width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Module 5: Data Explorer
# ---------------------------------------------------------------------------
def render_data_explorer(cleaned_df: pd.DataFrame) -> None:
    render_hero(
        "Interactive Dataset Browser",
        "Data Explorer",
        "Search across titles and genres, apply multi-dimensional price, rating, and availability filters, sort columns, paginate cleanly, and export filtered slices.",
    )

    if cleaned_df.empty:
        render_empty_state(
            "Dataset Explorer is Empty",
            "No cleaned records are available to browse yet. Collect live records via Web Extraction Studio.",
            cta_label="⚡ Start Scraping",
            target_page="Web Extraction Studio",
            key_suffix="explorer",
        )
        return

    df = cleaned_df.copy()
    min_p = float(df["price"].min())
    max_p = float(df["price"].max())
    if min_p == max_p:
        max_p = min_p + 1.0

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.4, 1.3, 1.0, 0.9], gap="medium")
        with f1:
            search_query = st.text_input(
                "Search Products",
                placeholder="Search by book title, category, or ID...",
            ).strip()
        with f2:
            price_range = st.slider(
                "Price Range (£)",
                min_value=float(round(min_p, 2)),
                max_value=float(round(max_p, 2)),
                value=(float(round(min_p, 2)), float(round(max_p, 2))),
            )
        with f3:
            avail_filter = st.selectbox(
                "Availability",
                options=["All", "In Stock", "Out of Stock"],
            )
        with f4:
            rating_options = sorted([int(r) for r in df["rating"].dropna().unique()])
            selected_ratings = st.multiselect(
                "Star Rating",
                options=rating_options,
                default=rating_options,
                format_func=lambda r: f"{r} ★",
            )

        s1, s2, s3, s4 = st.columns([1.4, 1.0, 0.8, 0.8], gap="medium")
        with s1:
            all_cats = sorted(df["category"].dropna().astype(str).unique().tolist())
            selected_cats = st.multiselect(
                "Categories",
                options=all_cats,
                default=[],
                placeholder="All categories (optional filter)",
            )
        with s2:
            sort_col_map = {
                "Price": "price",
                "Star Rating": "rating",
                "Title": "title",
                "Category": "category",
                "Value Score": "value_score",
            }
            avail_sort_labels = [k for k, v in sort_col_map.items() if v in df.columns]
            sort_label = st.selectbox("Sort By", options=avail_sort_labels, index=0)
        with s3:
            sort_dir = st.selectbox("Order", options=["Ascending", "Descending"], index=0)
        with s4:
            page_size = st.selectbox("Rows / Page", options=[10, 25, 50, 100], index=1)

    # Apply Filters
    filtered = df[
        (df["price"] >= price_range[0])
        & (df["price"] <= price_range[1])
    ]
    if selected_ratings:
        filtered = filtered[filtered["rating"].isin(selected_ratings)]
    else:
        filtered = filtered.iloc[0:0]

    if avail_filter == "In Stock":
        filtered = filtered[filtered["in_stock"] == True]  # noqa: E712
    elif avail_filter == "Out of Stock":
        filtered = filtered[filtered["in_stock"] == False]  # noqa: E712

    if selected_cats:
        filtered = filtered[filtered["category"].isin(selected_cats)]

    if search_query:
        q = search_query.lower()
        mask = (
            filtered["title"].astype(str).str.lower().str.contains(q, regex=False, na=False)
            | filtered["category"].astype(str).str.lower().str.contains(q, regex=False, na=False)
            | filtered["product_id"].astype(str).str.lower().str.contains(q, regex=False, na=False)
        )
        filtered = filtered[mask]

    sort_col = sort_col_map[sort_label]
    filtered = filtered.sort_values(sort_col, ascending=(sort_dir == "Ascending")).reset_index(drop=True)

    # Pagination
    total_filtered = len(filtered)
    total_pages = max((total_filtered - 1) // page_size + 1, 1) if total_filtered > 0 else 1
    current_page = min(max(int(st.session_state.get("explorer_page", 1)), 1), total_pages)
    st.session_state["explorer_page"] = current_page

    start_idx = (current_page - 1) * page_size
    end_idx = start_idx + page_size
    page_df = filtered.iloc[start_idx:end_idx]

    info_col, dl_col = st.columns([2.2, 1.0])
    with info_col:
        st.markdown(
            f"Showing **{len(page_df):,}** of **{total_filtered:,}** matching products "
            f"(out of {len(df):,} total) — Page **{current_page} / {total_pages}**"
        )
    with dl_col:
        st.download_button(
            f"⬇ Download Filtered CSV ({total_filtered:,})",
            data=_format_df_for_export(filtered),
            file_name="datalens_filtered_products.csv",
            mime="text/csv",
            width="stretch",
            disabled=(total_filtered == 0),
        )

    display_cols = [
        c
        for c in [
            "title",
            "category",
            "price",
            "price_tier",
            "rating",
            "availability_status",
            "value_score",
            "product_url",
        ]
        if c in page_df.columns
    ]

    st.dataframe(
        page_df[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "title": st.column_config.TextColumn("Product Title", width="large"),
            "category": st.column_config.TextColumn("Category", width="medium"),
            "price": st.column_config.NumberColumn("Price", format="£%.2f"),
            "price_tier": st.column_config.TextColumn("Tier"),
            "rating": st.column_config.NumberColumn("Rating", format="%d ★"),
            "availability_status": st.column_config.TextColumn("Stock Status"),
            "value_score": st.column_config.NumberColumn("Value Score", format="%.1f"),
            "product_url": st.column_config.LinkColumn("Source Link", display_text="View Page"),
        },
    )

    # Pagination Bar
    p_prev, p_info, p_next = st.columns([1, 2, 1])
    with p_prev:
        if st.button("← Previous Page", disabled=(current_page <= 1), width="stretch"):
            st.session_state["explorer_page"] = current_page - 1
            st.rerun()
    with p_info:
        st.markdown(
            f"<div style='text-align:center; padding-top:6px; color:var(--dl-text-muted); font-size:0.88rem;'>"
            f"Page <strong>{current_page}</strong> of <strong>{total_pages}</strong></div>",
            unsafe_allow_html=True,
        )
    with p_next:
        if st.button("Next Page →", disabled=(current_page >= total_pages), width="stretch"):
            st.session_state["explorer_page"] = current_page + 1
            st.rerun()


# ---------------------------------------------------------------------------
# Module 6: Insights Report
# ---------------------------------------------------------------------------
def render_insights_report(cleaned_df: pd.DataFrame, summary: AnalyticsSummary) -> None:
    render_hero(
        "Executive Analytical Brief",
        "Insights Report",
        "Comprehensive, data-backed intelligence report synthesizing dataset summaries, statistical dispersion, extreme records, rating and availability observations, and interactive charts.",
    )

    if not summary.has_data:
        render_empty_state(
            "No Report Available Without Data",
            "Extract and clean product records first to generate your executive Markdown and interactive HTML analytical reports.",
            cta_label="⚡ Collect Data Now",
            target_page="Web Extraction Studio",
            key_suffix="report",
        )
        return

    cleaning_report: CleaningReport = st.session_state.get("cleaning_report", CleaningReport(has_data=False))
    theme = st.session_state["theme"]

    md_report = generate_markdown_report(cleaned_df, summary, cleaning_report=cleaning_report)
    html_report = generate_html_report(cleaned_df, summary, theme=theme)

    dl1, dl2, _ = st.columns([1.1, 1.1, 1.4], gap="medium")
    with dl1:
        st.download_button(
            "⬇ Download Report (.md)",
            data=md_report.encode("utf-8"),
            file_name="datalens_insights_report.md",
            mime="text/markdown",
            type="primary",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "⬇ Download Interactive Report (.html)",
            data=html_report.encode("utf-8"),
            file_name="datalens_insights_report.html",
            mime="text/html",
            width="stretch",
        )

    k = summary.kpis
    ps = summary.price_stats
    hi = summary.highest_product
    lo = summary.lowest_product

    # Report Sections Preview
    with st.container(border=True):
        st.subheader("1. Dataset Summary & Statistical Findings")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(
                f"""
                - **Products Analyzed:** {k['total_products']:,} across **{k['total_categories']}** categories
                - **Mean Price:** £{ps['mean']:.2f} &nbsp;|&nbsp; **Median Price:** £{ps['median']:.2f}
                - **Dispersion:** Std Dev £{ps['std']:.2f}, IQR £{ps['iqr']:.2f} (£{ps['q1']:.2f}–£{ps['q3']:.2f})
                - **Skewness:** {ps['skewness']:.3f} &nbsp;|&nbsp; **CV:** {ps['cv_pct']:.1f}%
                """
            )
        with c2:
            st.markdown(
                f"""
                - **Highest-Priced Record:** *{hi['title']}* — **£{hi['price']:.2f}** ({hi['rating']}★, {hi['category']})
                - **Lowest-Priced Record:** *{lo['title']}* — **£{lo['price']:.2f}** ({lo['rating']}★, {lo['category']})
                - **In-Stock Availability:** {k['in_stock_count']:,} / {k['total_products']:,} ({k['availability_rate']:.1f}%)
                - **Price–Rating Correlation:** Pearson r = {summary.correlation['pearson_r']:.4f} ({summary.correlation['strength']})
                """
            )

    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        with st.container(border=True):
            st.plotly_chart(
                plot_price_distribution(cleaned_df, summary, theme=theme),
                width="stretch",
                theme=None,
            )
    with ch2:
        with st.container(border=True):
            st.plotly_chart(
                plot_rating_distribution(summary.rating_distribution, theme=theme),
                width="stretch",
                theme=None,
            )

    with st.container(border=True):
        st.subheader("2. Rating & Availability Observations")
        r_col, a_col = st.columns(2, gap="medium")
        with r_col:
            st.markdown("**Rating Distribution Breakdown**")
            st.dataframe(summary.rating_distribution, width="stretch", hide_index=True)
        with a_col:
            st.markdown("**Inventory Availability Breakdown**")
            st.dataframe(summary.availability_breakdown, width="stretch", hide_index=True)

    with st.container(border=True):
        st.subheader("3. Executive Findings")
        for ins in summary.insights:
            st.markdown(f"- **[{ins['category']}] {ins['title']}:** {ins['detail']}")


# ---------------------------------------------------------------------------
# Module 7: Application Settings
# ---------------------------------------------------------------------------
def render_settings() -> None:
    render_hero(
        "Workspace Configuration",
        "Application Settings",
        "Customize visual theme, manage dataset cache and live refresh operations, configure CSV export formatting, and inspect platform architecture.",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.subheader("Appearance & Theme")
            theme_choice = st.radio(
                "Workspace Color Theme",
                options=["dark", "light"],
                index=0 if st.session_state["theme"] == "dark" else 1,
                format_func=lambda t: "Deep Navy Dark (Signature)" if t == "dark" else "Crisp Slate Light",
                horizontal=True,
            )
            if theme_choice != st.session_state["theme"]:
                st.session_state["theme"] = theme_choice
                st.rerun()

        with st.container(border=True):
            st.subheader("Export Preferences")
            enc = st.selectbox(
                "CSV Character Encoding",
                options=["utf-8", "utf-8-sig"],
                index=0 if st.session_state["export_encoding"] == "utf-8" else 1,
                help="Use `utf-8-sig` (UTF-8 with BOM) for seamless opening of £ symbols in Microsoft Excel.",
            )
            sep = st.selectbox(
                "CSV Delimiter",
                options=[",", ";"],
                index=0 if st.session_state["export_sep"] == "," else 1,
            )
            inc_derived = st.checkbox(
                "Include derived analytical columns (`price_tier`, `value_score`, `title_length`)",
                value=st.session_state["export_include_derived"],
            )
            st.session_state["export_encoding"] = enc
            st.session_state["export_sep"] = sep
            st.session_state["export_include_derived"] = inc_derived

    with c2:
        with st.container(border=True):
            st.subheader("Dataset Refresh & Cache Management")
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                if st.button("↻ Reload Saved Datasets", width="stretch"):
                    raw = load_raw_dataset()
                    cleaned = load_cleaned_dataset()
                    st.session_state["raw_df"] = raw
                    st.session_state["cleaned_df"] = cleaned
                    if not raw.empty:
                        st.session_state["cleaning_report"] = clean_dataset(raw, save_to_disk=False)
                    st.success(f"Reloaded {len(cleaned):,} cleaned records from disk.")

            with r_col2:
                if st.button("⚡ Quick Refresh (10 Pages)", type="primary", width="stretch"):
                    with st.spinner("Refreshing sample from Books to Scrape..."):
                        res = run_extraction(
                            ExtractionConfig(mode="Catalogue Pages", max_pages=10, request_delay=0.1),
                            save_to_disk=True,
                        )
                        if not res.dataframe.empty:
                            rep = clean_dataset(res.dataframe, save_to_disk=True)
                            st.session_state["raw_df"] = res.dataframe
                            st.session_state["cleaning_report"] = rep
                            st.session_state["cleaned_df"] = rep.cleaned_df
                            st.success(f"Refreshed {len(rep.cleaned_df):,} live records.")
                        else:
                            st.error("Refresh failed. Check network connectivity.")

            st.markdown("---")
            confirm_reset = st.checkbox("Confirm clearing cached datasets from memory & disk")
            if st.button("🗑 Reset Workspace Data", disabled=not confirm_reset, width="stretch"):
                for p in [RAW_DATA_PATH, CLEANED_DATA_PATH, HISTORY_PATH]:
                    if p.exists():
                        p.unlink()
                st.session_state["raw_df"] = pd.DataFrame()
                st.session_state["cleaned_df"] = pd.DataFrame()
                st.session_state["cleaning_report"] = CleaningReport(has_data=False)
                st.session_state["last_extraction"] = None
                st.success("Workspace datasets cleared. Empty states are now active.")
                st.rerun()

        with st.container(border=True):
            st.subheader("Project Information")
            st.markdown(
                """
                **DataLens AI** — *Turn Web Data Into Decisions.*

                - **Architecture:** Modular separation across `scraper.py`, `cleaning.py`, `analytics.py`, `visualizations.py`, `report_generator.py`, and `app.py`
                - **Core Stack:** Python, BeautifulSoup4, Requests, Pandas, NumPy, Plotly, Streamlit
                - **Target Source:** `https://books.toscrape.com/` (Public Web Scraping Sandbox)
                - **Data Integrity Guarantee:** Zero fabricated records; 100% of KPIs, charts, and report findings are calculated dynamically from collected data.
                """
            )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    _init_session_state()
    _inject_styles()

    cleaned_df: pd.DataFrame = st.session_state.get("cleaned_df", pd.DataFrame())
    current_page = render_sidebar(cleaned_df)
    summary = compute_analytics(cleaned_df)

    if current_page == "Intelligence Overview":
        render_overview(cleaned_df, summary)
    elif current_page == "Web Extraction Studio":
        render_extraction_studio()
    elif current_page == "Data Cleaning Lab":
        render_cleaning_lab()
    elif current_page == "Analytics Intelligence":
        render_analytics_intelligence(cleaned_df, summary)
    elif current_page == "Data Explorer":
        render_data_explorer(cleaned_df)
    elif current_page == "Insights Report":
        render_insights_report(cleaned_df, summary)
    elif current_page == "Application Settings":
        render_settings()


if __name__ == "__main__":
    main()
