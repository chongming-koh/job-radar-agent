"""
browser.py -- Playwright (headless Chromium) helpers used by the full-text
enrichment step in agents/discovery.py.
"""

from contextlib import contextmanager

from bs4 import BeautifulSoup

from agents.sources.common import BROWSER_UA


# ---------------------------------------------------------------------------
# Playwright helpers
# ---------------------------------------------------------------------------

@contextmanager
def playwright_page():
    """Open one headless Chromium page and yield it, closing the browser after.

    Reusing a single browser for all URLs is faster and lighter than launching
    one per page. Playwright is imported lazily so that a run without
    enrichment works even if the Chromium binary is not installed.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(user_agent=BROWSER_UA)
        page = context.new_page()
        try:
            yield page
        finally:
            browser.close()


def fetch_rendered_text(page, url):
    """Load a URL in the given Playwright page and return its clean text.

    Returns "" on any failure (timeout, blocked, bad URL) so callers can simply
    fall back to whatever description they already had.
    """
    try:
        # Hash-based SPAs: navigating to a new hash on the same page fires a
        # hashchange event only -- the SPA may not re-render.
        # Navigating to about:blank first forces a full reload on the next goto.
        if "#" in url:
            page.goto("about:blank", wait_until="domcontentloaded")
        page.goto(url, timeout=25000, wait_until="domcontentloaded")
        page.wait_for_timeout(5000 if "#" in url else 3000)
        soup = BeautifulSoup(page.content(), "lxml")
        # Strip non-content elements so the stored text is the actual JD.
        for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)
    except Exception:
        return ""
