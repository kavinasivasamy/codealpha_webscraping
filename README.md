# DataLens AI

> **Turn Web Data Into Decisions.**

DataLens AI is an end-to-end web scraping and data intelligence platform built with Python, BeautifulSoup, Requests, Pandas, NumPy, Plotly, and Streamlit. It transforms publicly accessible product data from [Books to Scrape](https://books.toscrape.com/) into validated datasets, exploratory statistical insights, interactive visualizations, and downloadable executive reports.

---

## Key Capabilities

1. **Intelligence Overview**
   - Executive KPI cards: Total Products, Average Price, Highest & Lowest Price Records, Stock Availability Rate, and Average Star Rating.
   - Overall rating distribution and price tier segmentation snapshots.
   - Live scraping activity timeline backed by `data/extraction_history.json`.

2. **Web Extraction Studio**
   - Live scraping against `https://books.toscrape.com/` with selectable **Category-Enriched** or **Catalogue Pages** modes.
   - Pagination traversal, URL/record duplicate prevention, polite request delays, HTTP timeout & retry backoff, and live progress telemetry.
   - Persistent extraction run history and diagnostic error reporting.

3. **Data Cleaning Lab**
   - Automated 7-stage preparation pipeline: schema & whitespace validation, missing value remediation, duplicate removal, currency/price normalization (`float64`), textual star rating standardization (`1–5`), availability flag extraction, and derived analytical feature enrichment (`price_tier`, `value_score`, `title_length`).
   - Before-and-after quality audit metrics, interactive comparison chart, schema/dtype inspection, and one-click cleaned CSV export.

4. **Analytics Intelligence**
   - Descriptive statistics (Mean, Median, Std Dev, Variance, Q1/Q3, IQR, Skewness, Coefficient of Variation).
   - Price distribution histogram, rating distribution, availability breakdown, price vs. star rating dispersion, price tier segmentation, and category benchmarking.
   - Automated natural-language insights computed strictly from live dataset calculations (zero fabricated records).

5. **Data Explorer**
   - Real-time keyword search across titles, categories, and product IDs.
   - Multi-dimensional filters (price range slider, star rating, stock availability, categories), column sorting, paginated browsing, and filtered CSV download.

6. **Insights Report**
   - In-app executive intelligence brief with statistical summaries, extreme records, rating & availability observations, and embedded Plotly visualizations.
   - Downloadable **Markdown (`.md`)** and self-contained interactive **HTML (`.html`)** reports.

7. **Application Settings**
   - **Deep Navy Dark** and **Crisp Slate Light** theme switcher.
   - Dataset reload, quick live refresh, workspace reset controls, and CSV export formatting preferences (`utf-8` / `utf-8-sig`, delimiter, derived columns).

---

## Project Architecture

```text
codealpha_webscraping/
├── app.py                     # Main Streamlit workspace & 7-module UI orchestration
├── scraper.py                 # Resilient BeautifulSoup/Requests extraction engine
├── cleaning.py                # 7-stage data cleaning & before/after auditing pipeline
├── analytics.py               # Statistical engine & automated insight generator
├── visualizations.py          # Theme-aware Plotly interactive chart builders
├── report_generator.py        # Markdown & standalone HTML report builder
├── requirements.txt           # Streamlit Community Cloud compatible dependencies
├── README.md                  # Documentation & deployment guide
├── .streamlit/
│   └── config.toml            # Streamlit server & base theme configuration
├── assets/
│   └── styles.css             # Custom SaaS styling, cards, typography & responsive grid
└── data/
    ├── raw_products.csv       # Raw extracted product dataset
    ├── cleaned_products.csv   # Validated & enriched dataset
    └── extraction_history.json# Persistent scraping run telemetry
```

---

## Local Installation & Running

1. **Clone the repository and navigate to the project directory:**
   ```bash
   git clone <your-repo-url>
   cd codealpha_webscraping
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch DataLens AI:**
   ```bash
   streamlit run app.py
   ```

> **Note:** DataLens AI works cleanly even before any data is scraped, displaying guided empty states across analytical modules until you run your first extraction in **Web Extraction Studio**.

---

## Deploying to Streamlit Community Cloud

1. Push this repository (including `app.py`, all `.py` modules, `assets/`, `.streamlit/config.toml`, and `requirements.txt`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Community Cloud automatically installs packages from `requirements.txt` and starts the workspace.

---

## Responsible Scraping & Data Integrity

- Targets `https://books.toscrape.com/`, a dedicated public web-scraping practice sandbox.
- Checks `robots.txt`, sends an identifiable `User-Agent`, enforces configurable request delays, and applies bounded HTTP timeouts with exponential retry backoff.
- **Zero Hardcoded Data:** Every KPI, chart, table, and report insight is computed dynamically from actual scraped records.
