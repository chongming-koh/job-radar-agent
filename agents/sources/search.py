"""
search.py -- Search-engine sources: Serper.dev (Google search, needs
SERPER_API_KEY) and JobSpy (Indeed by default; LinkedIn excluded).
"""

import os
from urllib.parse import urlparse

import requests

from agents.settings import load_google_queries
from agents.utils import random_delay
from agents.sources.common import discovery_setting, report_fetch


# A Serper result URL is treated as a job posting only if it contains one of
# these fragments. Filters out news, company homepages, etc.
JOB_URL_PATTERNS = ("career", "job", "vacanc", "opening", "apply", "requisition", "posting")

# A page that lists many jobs (a job board's search or category page) is not one
# posting, so it is skipped. Its URL has "-jobs", as in sg.jobstreet.com/engineering-manager-jobs,
# sg.indeed.com/q-engineering-manager-jobs.html or
# glassdoor.sg/Job/engineering-manager-jobs-SRCH_KO0,19.htm, or its title has one of these,
# as in "Engineering Manager jobs at Grab (85)" or "Jobs in Singapore at Shopee".
LIST_TITLE_PATTERNS = ("jobs in", "jobs at", "search jobs")

# JobSpy's search terms are the user's own, in config/discovery_settings.json
# ("jobspy_search_terms"), also on the UI's Search settings tab. JobSpy works best
# with simple phrases, NOT the quoted Google-operator queries in search_keywords.json.
# There is no fallback list in the code: without terms, JobSpy is skipped.

# Which job sites JobSpy queries. Live list from config/discovery_settings.json
# ("jobspy_sites"); this is the fallback. Indeed only: on 2026-12-01 Glassdoor
# answered HTTP 403 to every search and Google Jobs returned no results, so both
# only added time and log noise. Add "glassdoor" / "google" back in config to
# retry them. LinkedIn is never queried, even if listed.
DEFAULT_JOBSPY_SITES = ["indeed"]


# ---------------------------------------------------------------------------
# Stream 1: Serper.dev (Google search)
# ---------------------------------------------------------------------------

def run_serper(logger):
    """Query Serper.dev for every keyword in config/search_keywords.json.

    Returns a list of role dicts seeded from the search snippets. Full job
    descriptions are filled in later by the shared enrichment step.
    """
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key or api_key == "your_serper_api_key_here":
        logger.warning("SERPER_API_KEY not set in .env -- skipping Serper stream.")
        return []

    queries = load_google_queries()

    roles = []
    for done, query in enumerate(queries):
        report_fetch("serper", done / len(queries), f"Google queries {done}/{len(queries)}")
        try:
            resp = requests.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                json={"q": query, "gl": "sg", "num": 10},
                timeout=20,
            )
            resp.raise_for_status()
            for item in resp.json().get("organic", []):
                if not _is_job_posting(item):
                    continue
                roles.append({
                    "title": item.get("title", ""),
                    "company": "",  # not reliably present; Group 2 infers it from the JD
                    "location": "",
                    "date_posted": "Unknown",
                    "source": "Serper",
                    "url": item.get("link", ""),
                    "description": item.get("snippet", ""),
                })
        except Exception as e:
            logger.warning(f"Serper query failed: {query!r} -- {e}")
        random_delay(2, 3)

    logger.info(f"Serper: collected {len(roles)} candidate roles.")
    return roles


def _is_job_posting(item):
    """Return True if a Google result looks like one job posting.

    Skipped: LinkedIn links (LinkedIn is never scraped, and the enrichment step
    would open them) and pages that list many jobs (see LIST_TITLE_PATTERNS).
    Kept: any other link whose URL has a job word (JOB_URL_PATTERNS).
    """
    url = (item.get("link") or "").lower()
    title = (item.get("title") or "").lower()
    if "linkedin.com" in urlparse(url).netloc:
        return False
    if "-jobs" in url or any(words in title for words in LIST_TITLE_PATTERNS):
        return False
    return any(pattern in url for pattern in JOB_URL_PATTERNS)


# ---------------------------------------------------------------------------
# Stream 2: JobSpy (Indeed by default -- LinkedIn excluded)
# ---------------------------------------------------------------------------

def run_jobspy(logger):
    """Scrape the configured JobSpy sites (Indeed by default) for each JobSpy term."""
    from jobspy import scrape_jobs  # lazy import -- pulls in pandas

    terms = discovery_setting("jobspy_search_terms", [])
    if not terms:
        logger.warning("No jobspy_search_terms in config/discovery_settings.json -- skipping JobSpy.")
        return []
    # LinkedIn is deliberately excluded project-wide (CLAUDE.md), whatever the config says.
    sites = [s for s in discovery_setting("jobspy_sites", DEFAULT_JOBSPY_SITES) if s != "linkedin"]
    site_names = ", ".join(sites).title()  # e.g. "Indeed"
    roles = []
    for done, term in enumerate(terms):
        report_fetch("jobspy", done / len(terms), f"{site_names} searches {done}/{len(terms)}")
        try:
            df = scrape_jobs(
                site_name=sites,
                search_term=term,
                location="Singapore",
                results_wanted=20,
                hours_old=72,
                country_indeed="singapore",
            )
            if df is not None:
                for _, row in df.iterrows():
                    roles.append(_jobspy_row_to_role(row))
        except Exception as e:
            logger.warning(f"JobSpy term failed: {term!r} -- {e}")
        random_delay(3, 5)  # JobSpy is a scraper -- be conservative

    logger.info(f"JobSpy: collected {len(roles)} roles.")
    return roles


def _jobspy_row_to_role(row):
    """Convert one JobSpy DataFrame row into our unified role dict."""
    return {
        "title": _clean(row.get("title")),
        "company": _clean(row.get("company")),
        "location": _clean(row.get("location")),
        "date_posted": _clean(row.get("date_posted")) or "Unknown",
        "source": "JobSpy",
        "url": _clean(row.get("job_url")),
        "description": _clean(row.get("description")),
    }


def _clean(value):
    """Turn a possibly-None / possibly-NaN cell value into a clean string."""
    if value is None:
        return ""
    # NaN is the only float that is not equal to itself -- this avoids importing pandas.
    if isinstance(value, float) and value != value:
        return ""
    return str(value).strip()
