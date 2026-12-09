"""
common.py -- Settings and constants shared by the discovery sources and the
discovery pipeline (agents/discovery.py).

Nothing here imports from the sources or the pipeline, so every other discovery
module can import from it without circular imports.
"""

import re

from agents.utils import load_config


# A realistic desktop browser User-Agent. Some sites reject the default
# library User-Agent, so we present a browser-like one everywhere we fetch.
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# Job descriptions are truncated to this many characters when stored.
MAX_DESC_CHARS = 8000


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def discovery_setting(key, default):
    """Return one value from config/discovery_settings.json, or default if missing.

    Centralises reading the discovery settings file so all tunables behave the
    same way: the config file wins, but a missing/invalid file falls back to the
    in-code default and never crashes a run.
    """
    try:
        value = load_config("discovery_settings.json").get(key, default)
        return default if value is None else value
    except Exception:
        return default


def discovery_int(key, default):
    """Return a whole-number setting from config/discovery_settings.json.

    A missing setting, or one that is not a number (for example text), gives default.
    """
    try:
        return int(discovery_setting(key, default))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Relevance keywords (used by the relevance filter and by MyCareersFuture)
# ---------------------------------------------------------------------------

def relevance_keywords():
    """Return the relevance keyword list (lowercased) from config, or [] if unset.

    Keywords live in config/discovery_settings.json -> relevance_keywords so the
    user can extend the list without editing code.
    """
    keywords = discovery_setting("relevance_keywords", [])
    return [k.lower() for k in keywords if k]


def is_relevant(title, keywords):
    """True if the title contains any keyword as a whole word (case-insensitive)."""
    text = (title or "").lower()
    return any(re.search(rf"\b{re.escape(kw)}\b", text) for kw in keywords)


# ---------------------------------------------------------------------------
# Fetch progress
# ---------------------------------------------------------------------------

# Where the sources send their progress. None means nowhere (a source called on
# its own, e.g. by the smoke test). discovery.collect sets it while it fetches.
_fetch_listener = None


def set_fetch_listener(listener):
    """Set the function that receives source progress reports, or None to stop."""
    global _fetch_listener
    _fetch_listener = listener


def report_fetch(source, fraction, note):
    """Tell the pipeline how far one source is through its work.

    source is the name in SOURCES ("jobspy"), fraction runs from 0.0 to 1.0 over the
    whole source, and note is a short phrase for the progress bar, such as
    "Indeed searches 7/25". A source reports before each step, so the bar moves
    while it works instead of jumping only when the whole source is done.
    """
    if _fetch_listener is not None:
        _fetch_listener(source, fraction, note)
