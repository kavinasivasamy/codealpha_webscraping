"""
DataLens AI — Web Extraction Engine (`scraper.py`)

Responsible, resilient web scraping module targeting https://books.toscrape.com/.
Supports pagination, category-enriched extraction, polite rate limiting,
timeout/retry handling, duplicate prevention, live progress callbacks, and
persistent extraction history logging.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://books.toscrape.com/"
DEFAULT_USER_AGENT = "DataLensAI-AnalyticsBot/1.0 (+https://books.toscrape.com/)"
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_DATA_PATH = DATA_DIR / "raw_products.csv"
HISTORY_PATH = DATA_DIR / "extraction_history.json"


@dataclass
class ExtractionConfig:
    """Configuration options for a web extraction run."""

    base_url: str = BASE_URL
    mode: str = "Category-Enriched"  # "Catalogue Pages" or "Category-Enriched"
    max_pages: int = 50
    request_delay: float = 0.15
    timeout: int = 20
    max_retries: int = 3
    prevent_duplicates: bool = True
    respect_robots: bool = True


@dataclass
class ExtractionResult:
    """Structured outcome of an extraction run."""

    run_id: str
    status: str  # "Completed", "Completed with Warnings", "Failed", "Stopped"
    mode: str
    target_url: str
    pages_processed: int
    records_extracted: int
    duplicates_skipped: int
    errors_count: int
    duration_sec: float
    timestamp: str
    dataframe: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)
    errors: List[str] = field(default_factory=list)


def _ensure_data_dir(data_dir: Path = DATA_DIR) -> None:
    """Ensure the local data directory exists."""
    data_dir.mkdir(parents=True, exist_ok=True)


def create_http_session(max_retries: int = 3) -> requests.Session:
    """Create a configured requests Session with retry/backoff policy."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    retry_strategy = Retry(
        total=max_retries,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def check_robots_policy(
    session: requests.Session,
    base_url: str = BASE_URL,
    timeout: int = 10,
) -> Tuple[bool, str]:
    """
    Check robots.txt for scraping permissions.

    Returns (allowed, message). A 404 on robots.txt indicates no explicit
    restrictions on this practice site.
    """
    robots_url = urljoin(base_url, "robots.txt")
    try:
        resp = session.get(robots_url, timeout=timeout)
        if resp.status_code == 404:
            return True, "No robots.txt restrictions found (HTTP 404)."
        if resp.status_code == 200:
            lines = [line.strip().lower() for line in resp.text.splitlines()]
            if "disallow: /" in lines:
                return False, "robots.txt disallows crawling root path (Disallow: /)."
            return True, "robots.txt permits automated collection."
        return True, f"robots.txt returned HTTP {resp.status_code}; proceeding politely."
    except requests.RequestException as exc:
        return True, f"Could not verify robots.txt ({exc}); proceeding with polite delay."


def _extract_product_id(product_url: str) -> str:
    """Extract a stable product identifier slug from the product detail URL."""
    match = re.search(r"/catalogue/([^/]+)/index\.html", product_url)
    if match:
        return match.group(1)
    return product_url.rstrip("/").split("/")[-1]


def parse_product_pod(
    pod: BeautifulSoup,
    page_url: str,
    category: str,
    scraped_at: str,
) -> Dict[str, Any]:
    """
    Parse a single `<article class="product_pod">` element into a raw record.

    Intentionally preserves raw string formatting (`raw_price`, `raw_rating`,
    `raw_availability`) so the Data Cleaning Lab can audit and normalize them.
    """
    title_el = pod.select_one("h3 a")
    title = ""
    relative_href = ""
    if title_el:
        title = (title_el.get("title") or title_el.get_text(strip=True)).strip()
        relative_href = title_el.get("href", "").strip()

    product_url = urljoin(page_url, relative_href) if relative_href else ""

    img_el = pod.select_one("div.image_container img")
    image_src = img_el.get("src", "").strip() if img_el else ""
    image_url = urljoin(page_url, image_src) if image_src else ""

    price_el = pod.select_one("div.product_price p.price_color")
    raw_price = price_el.get_text(strip=True) if price_el else ""

    avail_el = pod.select_one("div.product_price p.instock.availability")
    raw_availability = avail_el.get_text(" ", strip=True) if avail_el else ""

    rating_el = pod.select_one("p.star-rating")
    raw_rating = ""
    if rating_el:
        classes = rating_el.get("class", [])
        rating_words = [c for c in classes if c != "star-rating"]
        raw_rating = rating_words[0] if rating_words else ""

    return {
        "product_id": _extract_product_id(product_url),
        "title": title,
        "category": category,
        "raw_price": raw_price,
        "raw_rating": raw_rating,
        "raw_availability": raw_availability,
        "product_url": product_url,
        "image_url": image_url,
        "source_page": page_url,
        "scraped_at": scraped_at,
    }


def _fetch_soup(
    session: requests.Session,
    url: str,
    timeout: int,
) -> BeautifulSoup:
    """Fetch a URL and return a UTF-8 parsed BeautifulSoup object."""
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    response.encoding = "utf-8"
    return BeautifulSoup(response.text, "html.parser")


def _discover_categories(
    session: requests.Session,
    base_url: str,
    timeout: int,
) -> List[Tuple[str, str]]:
    """Discover all (category_name, category_url) pairs from the homepage sidebar."""
    soup = _fetch_soup(session, base_url, timeout=timeout)
    categories: List[Tuple[str, str]] = []
    for link in soup.select(".side_categories ul li ul li a"):
        name = link.get_text(strip=True)
        href = link.get("href", "").strip()
        if name and href:
            categories.append((name, urljoin(base_url, href)))
    return categories


def run_extraction(
    config: Optional[ExtractionConfig] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    save_to_disk: bool = True,
    data_dir: Path = DATA_DIR,
) -> ExtractionResult:
    """
    Execute a live web scraping job against https://books.toscrape.com/.

    Supports two modes:
    - "Catalogue Pages": traverses paginated catalogue pages (`page-1`..`page-50`).
    - "Category-Enriched": traverses category pages to capture accurate genres
      alongside product records, up to `config.max_pages` total pages.
    """
    cfg = config or ExtractionConfig()
    run_id = f"RUN-{uuid.uuid4().hex[:8].upper()}"
    started_at = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()

    records: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    errors: List[str] = []
    pages_processed = 0
    duplicates_skipped = 0

    def _emit(status: str, current_url: str, est_total: int, message: str = "") -> None:
        if progress_callback:
            progress_callback(
                {
                    "run_id": run_id,
                    "status": status,
                    "pages_processed": pages_processed,
                    "estimated_total_pages": est_total,
                    "records_extracted": len(records),
                    "duplicates_skipped": duplicates_skipped,
                    "errors_count": len(errors),
                    "current_url": current_url,
                    "message": message,
                }
            )

    session = create_http_session(max_retries=cfg.max_retries)

    try:
        if cfg.respect_robots:
            allowed, policy_msg = check_robots_policy(session, cfg.base_url, timeout=cfg.timeout)
            _emit("Checking Policy", cfg.base_url, cfg.max_pages, policy_msg)
            if not allowed:
                raise PermissionError(policy_msg)

        if cfg.mode == "Category-Enriched":
            _emit("Discovering Categories", cfg.base_url, cfg.max_pages, "Loading category index...")
            categories = _discover_categories(session, cfg.base_url, timeout=cfg.timeout)
            if not categories:
                raise RuntimeError("No categories discovered on target homepage.")

            for cat_name, cat_start_url in categories:
                if pages_processed >= cfg.max_pages:
                    break

                next_url: Optional[str] = cat_start_url
                while next_url and pages_processed < cfg.max_pages:
                    current_url = next_url
                    try:
                        soup = _fetch_soup(session, current_url, timeout=cfg.timeout)
                        pages_processed += 1
                        pods = soup.select("article.product_pod")
                        now_iso = datetime.now(timezone.utc).isoformat()

                        for pod in pods:
                            item = parse_product_pod(pod, current_url, cat_name, now_iso)
                            dedupe_key = item["product_url"] or f"{item['title']}::{cat_name}"
                            if cfg.prevent_duplicates and dedupe_key in seen_keys:
                                duplicates_skipped += 1
                                continue
                            seen_keys.add(dedupe_key)
                            records.append(item)

                        _emit(
                            "Extracting",
                            current_url,
                            cfg.max_pages,
                            f"Processed {cat_name} ({len(pods)} items)",
                        )

                        next_link = soup.select_one("li.next a")
                        next_url = (
                            urljoin(current_url, next_link.get("href", "").strip())
                            if next_link and next_link.get("href")
                            else None
                        )
                    except requests.Timeout:
                        errors.append(f"Timeout after {cfg.timeout}s on {current_url}")
                        next_url = None
                    except requests.HTTPError as exc:
                        errors.append(f"HTTP error on {current_url}: {exc}")
                        next_url = None
                    except requests.RequestException as exc:
                        errors.append(f"Network error on {current_url}: {exc}")
                        next_url = None
                    except Exception as exc:
                        errors.append(f"Parse error on {current_url}: {exc}")
                        next_url = None

                    if cfg.request_delay > 0 and pages_processed < cfg.max_pages:
                        time.sleep(cfg.request_delay)

        else:
            # Catalogue Pages mode
            next_url = urljoin(cfg.base_url, "catalogue/page-1.html")
            while next_url and pages_processed < cfg.max_pages:
                current_url = next_url
                try:
                    soup = _fetch_soup(session, current_url, timeout=cfg.timeout)
                    pages_processed += 1
                    pods = soup.select("article.product_pod")
                    now_iso = datetime.now(timezone.utc).isoformat()

                    for pod in pods:
                        item = parse_product_pod(pod, current_url, "General Catalogue", now_iso)
                        dedupe_key = item["product_url"] or item["title"]
                        if cfg.prevent_duplicates and dedupe_key in seen_keys:
                            duplicates_skipped += 1
                            continue
                        seen_keys.add(dedupe_key)
                        records.append(item)

                    _emit(
                        "Extracting",
                        current_url,
                        cfg.max_pages,
                        f"Extracted {len(pods)} products from page {pages_processed}",
                    )

                    next_link = soup.select_one("li.next a")
                    next_url = (
                        urljoin(current_url, next_link.get("href", "").strip())
                        if next_link and next_link.get("href")
                        else None
                    )
                except requests.Timeout:
                    errors.append(f"Timeout after {cfg.timeout}s on {current_url}")
                    break
                except requests.HTTPError as exc:
                    errors.append(f"HTTP error on {current_url}: {exc}")
                    break
                except requests.RequestException as exc:
                    errors.append(f"Network error on {current_url}: {exc}")
                    break
                except Exception as exc:
                    errors.append(f"Parse error on {current_url}: {exc}")
                    break

                if cfg.request_delay > 0 and next_url and pages_processed < cfg.max_pages:
                    time.sleep(cfg.request_delay)

    except Exception as exc:
        errors.append(f"Fatal extraction error: {exc}")
    finally:
        session.close()

    duration_sec = round(time.perf_counter() - started_at, 2)
    df = pd.DataFrame(records)

    if len(records) == 0:
        final_status = "Failed"
    elif errors:
        final_status = "Completed with Warnings"
    else:
        final_status = "Completed"

    _emit(final_status, cfg.base_url, pages_processed, f"Finished with {len(records)} records.")

    result = ExtractionResult(
        run_id=run_id,
        status=final_status,
        mode=cfg.mode,
        target_url=cfg.base_url,
        pages_processed=pages_processed,
        records_extracted=len(records),
        duplicates_skipped=duplicates_skipped,
        errors_count=len(errors),
        duration_sec=duration_sec,
        timestamp=timestamp,
        dataframe=df,
        errors=errors,
    )

    if save_to_disk:
        _ensure_data_dir(data_dir)
        if not df.empty:
            df.to_csv(data_dir / "raw_products.csv", index=False, encoding="utf-8")
        append_extraction_history(result, history_path=data_dir / "extraction_history.json")

    return result


def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the persisted raw scraped dataset if available."""
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8")
    except Exception:
        return pd.DataFrame()


def load_extraction_history(history_path: Path = HISTORY_PATH) -> List[Dict[str, Any]]:
    """Load the persisted extraction run history list (newest first)."""
    if not history_path.exists():
        return []
    try:
        with history_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return list(reversed(data))
        return []
    except Exception:
        return []


def append_extraction_history(
    result: ExtractionResult,
    history_path: Path = HISTORY_PATH,
) -> None:
    """Append a completed ExtractionResult summary to the JSON history log."""
    _ensure_data_dir(history_path.parent)
    existing: List[Dict[str, Any]] = []
    if history_path.exists():
        try:
            with history_path.open("r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, list):
                existing = loaded
        except Exception:
            existing = []

    entry = asdict(result)
    entry.pop("dataframe", None)
    existing.append(entry)

    # Keep the most recent 50 runs
    existing = existing[-50:]
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(existing, fh, indent=2)
