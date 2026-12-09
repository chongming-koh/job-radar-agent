"""
mycareersfuture.py -- MyCareersFuture, the Singapore government job portal,
read through its public REST API (no browser).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from bs4 import BeautifulSoup

from agents.sources.common import (
    BROWSER_UA,
    MAX_DESC_CHARS,
    discovery_int,
    discovery_setting,
    is_relevant,
    relevance_keywords,
    report_fetch,
)


# The search terms are the user's own, in config/discovery_settings.json
# ("mycareersfuture_search_terms"), also on the UI's Search settings tab. There is
# no fallback list in the code: without terms, this source is skipped.

# How many results pages to pull per MyCareersFuture search term. Live value
# comes from config/discovery_settings.json ("mycareersfuture_pages"); this is
# the fallback if that file is missing or invalid. More pages = older postings
# too (results are sorted newest-first). One page is MCF_PAGE_SIZE roles, and a
# term stops early once its results run out, so most terms need only one request.
DEFAULT_MCF_PAGES = 3

# MyCareersFuture public REST API. The site is a JavaScript front end over this
# unauthenticated government API, so no browser is needed: /v2/search returns a
# page of hits (uuid, title, company, salary, posting date, public URL) and
# /v2/jobs/{uuid} returns the full description for one role. Both answer in
# ~0.2-1s, which is why this source no longer uses Playwright.
MCF_SEARCH_API = "https://api.mycareersfuture.gov.sg/v2/search"
MCF_JOB_API = "https://api.mycareersfuture.gov.sg/v2/jobs/{uuid}"

# Roles requested per search call. The website itself uses 20; the API accepts
# 100, so one request usually covers a whole search term.
MCF_PAGE_SIZE = 100

# Safety cap on how many descriptions are fetched per run, and how many of those
# fetches run at once. Live values come from config/discovery_settings.json
# ("mycareersfuture_max_details", "mycareersfuture_workers"); these are the
# fallbacks. Concurrency is a deliberate, documented exception to the
# sequential-with-delays rule: this source calls a public JSON API rather than
# scraping a website, so there is no browsing pattern to imitate. Set
# mycareersfuture_workers to 1 for strict one-at-a-time fetching.
DEFAULT_MCF_MAX_DETAILS = 1000
DEFAULT_MCF_WORKERS = 6

# For the progress bar: the share of this source's time spent on the searches (the
# rest is fetching descriptions). Measured on 2026-12-04: about 19 s of 58 s.
SEARCH_SHARE = 0.3


# ---------------------------------------------------------------------------
# Stream 4a: MyCareersFuture (public REST API)
# ---------------------------------------------------------------------------

def run_mycareersfuture(logger):
    """Search MyCareersFuture for each term and fetch the full job descriptions.

    The website is a JavaScript front end over a public government API, so no
    browser is needed here. Two passes, the same shape as the old browser
    version: first collect the hits for every search term (one request per page
    of MCF_PAGE_SIZE roles), then fetch each unique role's description. Because
    the description is filled in here, these roles skip the later enrichment step.

    Descriptions are fetched only for titles that can survive the relevance
    filter. Roles that cannot are still returned, with an empty description, so
    the filtered-out report stays complete -- they are dropped by that filter
    before the enrichment step would ever look at them.
    """
    terms = discovery_setting("mycareersfuture_search_terms", [])
    if not terms:
        logger.warning("No mycareersfuture_search_terms in config/discovery_settings.json "
                       "-- skipping MyCareersFuture.")
        return []
    pages_to_pull = discovery_int("mycareersfuture_pages", DEFAULT_MCF_PAGES)
    max_details = discovery_int("mycareersfuture_max_details", DEFAULT_MCF_MAX_DETAILS)
    workers = max(1, discovery_int("mycareersfuture_workers", DEFAULT_MCF_WORKERS))

    # Pass 1: collect one role per uuid across every search term. The same role
    # often appears under several terms, so the first copy wins.
    roles_by_uuid = {}
    for done, term in enumerate(terms):
        report_fetch("mycareersfuture", SEARCH_SHARE * done / len(terms),
                     f"MyCareersFuture searches {done}/{len(terms)}")
        for page in range(pages_to_pull):
            try:
                hits = _mcf_search(term, page)
            except Exception as e:
                logger.warning(f"MyCareersFuture search failed: {term!r} page {page} -- {e}")
                break
            for hit in hits:
                uuid = hit.get("uuid")
                if not uuid or uuid in roles_by_uuid:
                    continue
                role = _mcf_role_from_hit(hit)
                if role:
                    roles_by_uuid[uuid] = role
            # A short page means this term has no more results -- stop early
            # instead of asking for pages that do not exist.
            if len(hits) < MCF_PAGE_SIZE:
                break

    # Pass 2: fetch descriptions, skipping the ones the pipeline would discard.
    keywords = relevance_keywords()
    wanted = [
        (uuid, role) for uuid, role in roles_by_uuid.items()
        if not keywords or is_relevant(role["title"], keywords)
    ][:max_details]

    if wanted:
        logger.info(
            f"MyCareersFuture: {len(roles_by_uuid)} role(s) found; "
            f"fetching {len(wanted)} description(s) with {workers} worker(s)."
        )
        report_fetch("mycareersfuture", SEARCH_SHARE, f"MyCareersFuture descriptions 0/{len(wanted)}")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_fetch_mcf_detail, uuid): role for uuid, role in wanted}
            for done, future in enumerate(as_completed(futures), start=1):
                role = futures[future]
                try:
                    role["description"] = future.result()
                except Exception as e:
                    logger.warning(f"MyCareersFuture detail failed: {role['url']} -- {e}")
                if done % 5 == 0:  # every 5th, so the chat is not flooded with updates
                    report_fetch("mycareersfuture", SEARCH_SHARE + (1 - SEARCH_SHARE) * done / len(wanted),
                                 f"MyCareersFuture descriptions {done}/{len(wanted)}")

    roles = list(roles_by_uuid.values())
    logger.info(f"MyCareersFuture: collected {len(roles)} roles.")
    return roles


def _mcf_search(term, page):
    """Return one page of raw search hits for a term, newest postings first."""
    resp = requests.post(
        MCF_SEARCH_API,
        params={"limit": MCF_PAGE_SIZE, "page": page},
        json={"search": term, "sessionId": "", "sortBy": ["new_posting_date"]},
        headers={"Content-Type": "application/json", "User-Agent": BROWSER_UA},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("results", [])


def _mcf_role_from_hit(hit):
    """Convert one search hit into a role dict, or None if it is unusable.

    The description is left empty: the search API does not return it, so it is
    filled in by the second pass.
    """
    metadata = hit.get("metadata") or {}
    title = (hit.get("title") or "").strip()
    url = metadata.get("jobDetailsUrl") or ""
    if not title or not url:
        return None

    # When an agency posts on behalf of an employer, hiringCompany is the real
    # employer and postedCompany is the agency, so prefer hiringCompany.
    hiring = hit.get("hiringCompany") or {}
    posted = hit.get("postedCompany") or {}

    return {
        "title": title,
        "company": (hiring.get("name") or posted.get("name") or "").strip(),
        "location": "Singapore",
        "date_posted": metadata.get("newPostingDate") or "Unknown",
        "source": "MyCareersFuture",
        "url": url,
        "salary": _format_mcf_salary(hit),
        "description": "",
    }


def _format_mcf_salary(hit):
    """Render a hit's salary as "$13,000 to $18,000 Monthly", or "" if withheld.

    Matches the string the old browser version read off the page, so the raw
    file format is unchanged. Many senior roles hide salary -- that is fine.
    """
    if (hit.get("metadata") or {}).get("isHideSalary"):
        return ""
    salary = hit.get("salary") or {}
    low, high = salary.get("minimum"), salary.get("maximum")
    if low is None or high is None:
        return ""
    period = ((salary.get("type") or {}).get("salaryType") or "").strip()
    return f"${low:,} to ${high:,} {period}".strip()


def _fetch_mcf_detail(uuid):
    """Return the plain-text job description for one role, or "" if it has none.

    The API returns the description as an HTML fragment, so the tags are
    stripped here. Network and HTTP errors are raised so the caller can log
    which role failed and keep going with the rest.
    """
    resp = requests.get(
        MCF_JOB_API.format(uuid=uuid),
        headers={"User-Agent": BROWSER_UA},
        timeout=30,
    )
    resp.raise_for_status()
    description = resp.json().get("description") or ""
    if not description:
        return ""
    text = BeautifulSoup(description, "lxml").get_text(separator="\n", strip=True)
    return text[:MAX_DESC_CHARS]
