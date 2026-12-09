"""
discovery.py -- Discovery pipeline for the agent-based build.

Ported from the original standalone discovery script (removed 2026-12-04; see git
history) and adapted to expose ONE callable entry point, run_discovery(), that the
orchestrator and agents use instead of a CLI. The pipeline: find roles from
every source, hard-filter, relevance-filter, dedup (within the run and against
jobs/seen.json), optionally enrich, and write ONE raw markdown file per run to
jobs/raw/ -- in the format utils.read_raw_file parses.

The job sources themselves live in agents/sources/ (one module per kind of
site; the SOURCES registry is in agents/sources/__init__.py):
  search.py           Serper.dev (Google search), JobSpy (Indeed)
  mycareersfuture.py  Singapore government job portal (public REST API)

Design rules from CLAUDE.md:
  - If one source fails, log it and keep going. Never let one bad source
    abort the whole run.
  - Within a source, fetch sequentially with human-paced delays to avoid bot
    detection. Different sources run side by side (fetch_workers in
    config/discovery_settings.json), so no single site sees a higher rate.
  - LinkedIn is never scraped.

Programmatic use (the primary entry point):
  from agents.discovery import run_discovery
  path = run_discovery()                       # all sources, with enrichment
  path = run_discovery(["jobspy"])             # one source only
  path = run_discovery(["jobspy"], enrich=False)

CLI use (kept for standalone testing):
  python agents/discovery.py                   # all sources
  python agents/discovery.py --source jobspy   # one source only
  python agents/discovery.py --source jobspy --no-enrich
"""

import argparse
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

# Make `from agents.utils import ...` work no matter how this file is started
# (python agents/discovery.py OR python -m agents.discovery). When run as a
# plain script, only the agents/ folder is on the import path, so we add the
# project root explicitly.
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.utils import (  # noqa: E402  (import after sys.path tweak, intentional)
    ROOT,
    get_logger,
    load_env,
    next_file_number,
    now_sgt,
    random_delay,
    role_key,
    slugify,
    today_str,
)
from agents.progress import Progress  # noqa: E402
from agents.sources import SOURCES  # noqa: E402
from agents.sources.browser import fetch_rendered_text, playwright_page  # noqa: E402
from agents.sources.common import (  # noqa: E402
    MAX_DESC_CHARS,
    discovery_int,
    discovery_setting,
    is_relevant,
    relevance_keywords,
    set_fetch_listener,
)


# ---------------------------------------------------------------------------
# Pipeline constants (kept here so they are easy to find and adjust)
# ---------------------------------------------------------------------------

# The title filter's word lists are not here: they are the user's settings, in
# config/discovery_settings.json (see TITLE_FILTER_KEYS) and on the UI's Search
# settings tab.

# Full-text enrichment: roles with a description shorter than this are re-fetched
# with Playwright to get the complete JD. MAX_ENRICH_FETCHES is the in-code default;
# the live value comes from config/discovery_settings.json ("max_enrich_fetches").
# This applies mainly to Serper and JobSpy results, which often carry only a short
# snippet -- Playwright loads the full JD from the job page.
MIN_FULL_DESC_LEN = 400
MAX_ENRICH_FETCHES = 54  # fallback if config is missing; live value read at runtime

# How many days a role stays "already seen" in jobs/seen.json before it can
# resurface as new. Read from config/discovery_settings.json; this is the
# fallback used only if that file is missing or invalid.
DEFAULT_DEDUP_WINDOW_DAYS = 14


# ---------------------------------------------------------------------------
# Hard filters
# ---------------------------------------------------------------------------

def apply_hard_filters(roles, logger):
    """Drop roles that obviously do not match the candidate's hard criteria.

    Conservative by design: when in doubt we keep the role and let Group 2's
    scoring make the nuanced call. Returns (kept, dropped); each dropped role
    carries a "filter_reason" key so the filtered-out report can explain why.
    """
    lists = title_filter_lists()
    kept, dropped = [], []
    for role in roles:
        reason = _hard_filter_reason(role, lists)
        if reason:
            role["filter_reason"] = reason
            dropped.append(role)
        else:
            kept.append(role)
    logger.info(f"Hard filters: kept {len(kept)} of {len(roles)} roles.")
    return kept, dropped


# The title filter's three lists in config/discovery_settings.json:
#   exclude_title_terms              -- a title with any of these is dropped;
#   conditional_exclude_title_terms  -- a title with any of these is dropped...
#   conditional_exclude_unless       -- ...unless it also has one of these.
TITLE_FILTER_KEYS = ["exclude_title_terms", "conditional_exclude_title_terms", "conditional_exclude_unless"]


def title_filter_lists():
    """Return the title filter's three lists from config ({key: list}); a missing list is empty."""
    return {key: discovery_setting(key, []) for key in TITLE_FILTER_KEYS}


def _hard_filter_reason(role, lists):
    """Return a short reason string if the role fails a hard filter, else None.

    lists is title_filter_lists(). Terms are matched as whole words, ignoring capital
    letters. An empty list switches its part off (an empty "unless" list means no
    exceptions).
    """
    title = (role.get("title") or "").lower()
    if not title:
        return "no title"

    term = _first_term_in(title, lists["exclude_title_terms"])
    if term:
        return f"excluded term in title: '{term}'"

    term = _first_term_in(title, lists["conditional_exclude_title_terms"])
    unless = lists["conditional_exclude_unless"]
    if term and not _first_term_in(title, unless):
        return f"excluded term in title: '{term}'" + (f" (and none of: {', '.join(unless)})" if unless else "")

    # Geography: drop only when the location is known and clearly elsewhere.
    if not _location_ok(role.get("location", "")):
        return f"location outside Singapore: '{role.get('location', '')}'"

    return None


def _first_term_in(title, terms):
    """Return the first term found in the title as a whole word, or None."""
    for term in terms:
        if term and re.search(rf"\b{re.escape(term.lower())}\b", title):
            return term
    return None


def _location_ok(location):
    """True if the location is Singapore or unknown (keep when unsure).

    Sources tag location inconsistently. Some give "Singapore"; Indeed/JobSpy
    often give a district plus country code such as "Downtown Core, S00, SG",
    "Remote, SG", or just "SG". We accept either:
      - the word "singapore" anywhere in the string, or
      - a comma/slash-separated "sg" country-code token (so a district name
        without the word "Singapore" is still recognised as Singapore).
    """
    loc = (location or "").strip().lower()
    if loc in ("", "unknown"):
        return True
    if "singapore" in loc:
        return True
    tokens = [t.strip() for t in loc.replace("/", ",").split(",")]
    return "sg" in tokens


# ---------------------------------------------------------------------------
# Relevance filter (positive allowlist -- complements the hard filters)
# ---------------------------------------------------------------------------

def apply_relevance_filter(roles, logger):
    """Keep only roles whose title mentions at least one domain keyword.

    Search engines (Indeed, Google Jobs) pad results with loosely-related roles
    -- hotel, retail, etc. -- to fill the requested count. The hard filters are a
    denylist and cannot catch these (their titles contain no banned words). This
    positive allowlist removes them: a role is kept only if its title contains a
    configured domain keyword. If the keyword list is empty or missing, the filter
    is skipped and all roles pass (so behaviour is opt-in via config).

    Returns (kept, dropped); each dropped role carries a "filter_reason" key for
    the filtered-out report.
    """
    keywords = relevance_keywords()
    if not keywords:
        return roles, []
    kept, dropped = [], []
    for role in roles:
        if is_relevant(role.get("title", ""), keywords):
            kept.append(role)
        else:
            role["filter_reason"] = "title matched no relevance keyword"
            dropped.append(role)
    logger.info(f"Relevance filter: kept {len(kept)} of {len(roles)} roles.")
    return kept, dropped


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate(roles):
    """Remove duplicate roles within this run.

    Two roles are the same if their normalized title + company match. When a
    duplicate is found we keep whichever copy has the longer description.
    """
    best = {}
    for role in roles:
        key = role_key(role.get("title", ""), role.get("company", ""))
        existing = best.get(key)
        if existing is None or len(role.get("description", "")) > len(existing.get("description", "")):
            best[key] = role
    return list(best.values())


def filter_against_seen(roles, logger):
    """Drop roles seen within the configured window; record the rest in seen.json.

    The window length comes from config/discovery_settings.json
    ("dedup_window_days"). A role re-appearing after the window has passed is kept
    (treated as a possible repost). The registry maps a normalized role key to the
    date last seen.
    """
    window = discovery_int("dedup_window_days", DEFAULT_DEDUP_WINDOW_DAYS)
    seen_path = ROOT / "jobs" / "seen.json"
    try:
        seen = json.loads(seen_path.read_text(encoding="utf-8")) if seen_path.exists() else {}
    except Exception:
        seen = {}

    today = today_str()
    today_date = datetime.strptime(today, "%Y-%m-%d").date()

    new_roles = []
    for role in roles:
        key = role_key(role.get("title", ""), role.get("company", ""))
        previous = seen.get(key)
        if previous:
            try:
                days_ago = (today_date - datetime.strptime(previous, "%Y-%m-%d").date()).days
                if days_ago < window:
                    continue  # seen recently -- not a new opportunity
            except ValueError:
                pass  # malformed date in registry -- treat as new
        new_roles.append(role)
        seen[key] = today

    seen_path.parent.mkdir(parents=True, exist_ok=True)  # jobs/ is absent on a fresh clone
    seen_path.write_text(json.dumps(seen, indent=2), encoding="utf-8")
    logger.info(
        f"Dedup vs history ({window}-day window): {len(new_roles)} new of {len(roles)} "
        f"(seen.json updated)."
    )
    return new_roles


# ---------------------------------------------------------------------------
# Full-text enrichment
# ---------------------------------------------------------------------------

def enrich_descriptions(roles, logger):
    """Fetch the full job description for roles that only have a short snippet.

    Bounded by MAX_ENRICH_FETCHES so a run stays quick. Best-effort: if Chromium
    is missing or a page fails, the existing snippet is kept.
    """
    limit = discovery_int("max_enrich_fetches", MAX_ENRICH_FETCHES)
    targets = [
        r for r in roles
        if r.get("url") and len(r.get("description") or "") < MIN_FULL_DESC_LEN
    ][:limit]

    if not targets:
        return roles

    logger.info(f"Enriching {len(targets)} roles with full job text via Playwright.")
    try:
        with playwright_page() as page:
            for role in targets:
                text = fetch_rendered_text(page, role["url"])
                if text and len(text) > len(role.get("description") or ""):
                    role["description"] = text[:MAX_DESC_CHARS]
                random_delay(2, 4)
    except Exception as e:
        logger.warning(f"Enrichment skipped (Chromium installed?): {e}")

    return roles


# ---------------------------------------------------------------------------
# Raw file output
# ---------------------------------------------------------------------------

def write_raw_file(roles, source_names, logger):
    """Write all roles to a single raw markdown file in jobs/raw/.

    File name: search_{YYYY-MM-DD}_{slug}_{NNN}.md, where NNN auto-increments
    per day. Format matches the Raw Search File spec in CLAUDE.md so that
    utils.read_raw_file can parse it back.
    """
    raw_dir = ROOT / "jobs" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    today = today_str()
    run_num = f"{next_file_number(raw_dir, f'search_{today}_'):03d}"
    slug = slugify("all" if len(source_names) >= len(SOURCES) else "-".join(sorted(source_names)))
    path = raw_dir / f"search_{today}_{slug}_{run_num}.md"

    out = [
        f"# Raw Search -- {today} -- Run {run_num}",
        "",
        "## Search Metadata",
        f"- Run ID: {today}_{run_num}",
        f"- Timestamp: {now_sgt().strftime('%Y-%m-%d %H:%M')} SGT",
        "- Keywords Used: config/search_keywords.json",
        f"- Sources Queried: {', '.join(sorted(source_names))}",
        f"- Total Roles Found: {len(roles)}",
        "",
        "---",
        "",
    ]
    for i, role in enumerate(roles, 1):
        block = [
            f"## Role {i:03d}",
            f"- Title: {role.get('title', '')}",
            f"- Company: {role.get('company', '')}",
            f"- Location: {role.get('location', '')}",
            f"- Date Posted: {role.get('date_posted', 'Unknown')}",
            f"- Source: {role.get('source', '')}",
            f"- URL: {role.get('url', '')}",
        ]
        # Salary is only published by some sources (e.g. MyCareersFuture), so the
        # line is written only when present rather than padding every role.
        if role.get("salary"):
            block.append(f"- Salary: {role['salary']}")
        block += [
            "",
            "### Raw Job Description",
            (role.get("description", "") or "").strip() or "(no description captured)",
            "",
            "---",
            "",
        ]
        out += block

    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    logger.info(f"Wrote {len(roles)} roles to {path}")
    return path


def write_filtered_report(raw_path, hard_dropped, relevance_dropped, logger):
    """Write a companion report of every role removed by the two title filters.

    Lists each dropped role with its reason, split into a Hard Filter section and
    a Relevance Filter section. The file is named after the raw file with a
    _filtered suffix and lives in jobs/filtered/ so the two are easy to pair up.
    Full job descriptions are not included -- these roles were rejected, so the
    report stays a quick scannable list of what was dropped and why.
    """
    filtered_dir = ROOT / "jobs" / "filtered"
    filtered_dir.mkdir(parents=True, exist_ok=True)
    path = filtered_dir / f"{raw_path.stem}_filtered.md"

    def section(heading, roles):
        lines = [f"## {heading} ({len(roles)})", ""]
        if not roles:
            return lines + ["(none)", ""]
        for i, role in enumerate(roles, 1):
            lines += [
                f"### {i}. {role.get('title', '')}",
                f"- Company: {role.get('company', '')}",
                f"- Location: {role.get('location', '')}",
                f"- Source: {role.get('source', '')}",
                f"- URL: {role.get('url', '')}",
                f"- Reason: {role.get('filter_reason', '')}",
                "",
            ]
        return lines

    out = [
        f"# Filtered-Out Roles -- {today_str()}",
        "",
        f"Companion to {raw_path.name}. Roles removed before the raw file was",
        "written, with the reason for each. Hard filter = denylist on the title",
        "plus a geography check; relevance filter = title matched none of the",
        "relevance_keywords. Both look at the title only, not the description.",
        "",
        f"- Removed by hard filter: {len(hard_dropped)}",
        f"- Removed by relevance filter: {len(relevance_dropped)}",
        "",
        "---",
        "",
    ]
    out += section("Removed by Hard Filter", hard_dropped)
    out += ["---", ""]
    out += section("Removed by Relevance Filter", relevance_dropped)

    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    logger.info(
        f"Wrote filtered-out report ({len(hard_dropped)} hard, "
        f"{len(relevance_dropped)} relevance) to {path}"
    )
    return path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

class _TqdmLoggingHandler(logging.Handler):
    """Console log handler that prints via tqdm.write so log lines never corrupt
    an active progress bar. When tqdm is disabled (e.g. output redirected to a
    file) tqdm.write simply prints to stderr as usual."""

    def emit(self, record):
        try:
            tqdm.write(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


def _route_console_logs_through_tqdm(logger):
    """Swap the logger's console handler for a tqdm-aware one so progress bars
    stay intact. The file handler (logs/<date>.log) is left untouched, so the
    log file keeps every line exactly as before."""
    for handler in list(logger.handlers):
        # FileHandler subclasses StreamHandler, so exclude it explicitly --
        # we only want to replace the stdout/stderr console handler.
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            console = _TqdmLoggingHandler()
            console.setLevel(handler.level)
            console.setFormatter(handler.formatter)
            logger.removeHandler(handler)
            logger.addHandler(console)


def _run_source(name, logger):
    """Fetch ONE source. Runs inside a pool worker; returns its list of roles.

    The start is logged here (not at submit time) so the log line marks when the
    source actually begins fetching in a free lane, not when it was queued.
    """
    logger.info(f"=== Running source: {name} ===")
    return SOURCES[name](logger)


class _FetchProgress:
    """The progress bar of the fetch stage: the average of how far each source is.

    Each source reports its own fraction (0.0 to 1.0) as it works, see
    agents/sources/common.py report_fetch. A source that has finished counts as 1.0.
    Every source weighs the same, so with one source the bar is that source's own
    progress. The bar's note lists what each running source is doing, e.g.
    "Indeed searches 7/25 | MyCareersFuture descriptions 300/607".
    """

    def __init__(self, source_names):
        self.bar = Progress(total=100, desc="Fetching job portals", unit="")
        self.fractions = {name: 0.0 for name in source_names}
        self.notes = {}
        # Sources report from different threads at once; Progress is not thread-safe.
        self.lock = threading.Lock()

    def report(self, source, fraction, note):
        with self.lock:
            self.fractions[source] = max(self.fractions.get(source, 0.0), min(fraction, 1.0))
            self.notes[source] = note
            self._show()

    def finish(self, source):
        with self.lock:
            self.fractions[source] = 1.0
            self.notes.pop(source, None)
            self._show()

    def _show(self):
        percent = int(100 * sum(self.fractions.values()) / len(self.fractions))
        self.bar.update(max(0, percent - self.bar.done), note=" | ".join(self.notes.values()))

    def close(self):
        self.bar.close()


def collect(source_names, logger):
    """Run the requested sources across a worker pool, collecting all roles.

    Sources run concurrently in a fixed-size pool (`fetch_workers`, default 3):
    each worker fetches one source at a time and picks up the next the moment it
    frees, until every source is done. Fetching stays sequential WITHIN each
    source (its own 2-5s human-paced delays are untouched); only DIFFERENT
    sources overlap, and since they are different sites no single site sees a
    higher request rate. One source failing never aborts the others. Set
    `fetch_workers` to 1 in config/discovery_settings.json for the old
    one-at-a-time behaviour.

    The progress bar moves as the sources work, not only when one finishes: each
    source reports its own steps (see _FetchProgress). It shows in the terminal and in
    the chat (see agents/progress.py).
    """
    workers = discovery_int("fetch_workers", 3)
    workers = max(1, min(workers, len(source_names)))

    roles = []
    bar = _FetchProgress(source_names)
    set_fetch_listener(bar.report)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run_source, name, logger): name for name in source_names}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    roles.extend(future.result())
                except Exception as e:
                    logger.warning(f"Source {name!r} failed entirely: {e}")
                bar.finish(name)
    finally:
        set_fetch_listener(None)
        bar.close()
    return roles


def finalize_and_write(roles, source_names, logger, enrich=True):
    """Apply filters, dedup, optional enrichment, then write the raw file.

    Also writes a companion filtered-out report listing the roles removed by the
    hard and relevance filters, with the reason for each.
    """
    total_steps = 6 if enrich else 5
    bar = Progress(total=total_steps, desc="Processing roles", unit="step")

    bar.set_postfix_str("hard filter")
    roles, hard_dropped = apply_hard_filters(roles, logger)
    bar.update(1)

    bar.set_postfix_str("relevance filter")
    roles, relevance_dropped = apply_relevance_filter(roles, logger)
    bar.update(1)

    bar.set_postfix_str("deduplicate")
    roles = deduplicate(roles)
    bar.update(1)

    bar.set_postfix_str("filter vs history")
    roles = filter_against_seen(roles, logger)
    bar.update(1)

    if enrich:
        bar.set_postfix_str("enrich descriptions")
        roles = enrich_descriptions(roles, logger)
        bar.update(1)

    bar.set_postfix_str("write files")
    path = write_raw_file(roles, source_names, logger)
    write_filtered_report(path, hard_dropped, relevance_dropped, logger)
    bar.update(1)

    bar.close()
    return path


def run_discovery(sources=None, enrich=True):
    """Run the full discovery pipeline and return the path to the raw file written.

    This is the single entry point the agent system calls. It runs the pipeline
    (gather -> hard filter -> relevance filter -> dedup -> filter vs seen ->
    enrich -> write) and returns the raw file Path so the orchestrator can hand it
    on to evaluation.

    Args:
        sources: list of source keys to run (e.g. ["jobspy", "mycareersfuture"]). When None
            or empty, every source in SOURCES is run.
        enrich: when True, run Playwright full-text enrichment; when False, skip
            it (faster, no browser needed).

    Sources run side by side in a small worker pool (see collect); fetching
    within each source stays sequential with human-paced delays.
    """
    # Load .env but do not require any keys here -- each source checks its own.
    load_env([])
    logger = get_logger("discovery")
    _route_console_logs_through_tqdm(logger)

    if sources:
        # Explicit request (CLI --source, or a programmatic call): run exactly
        # what was asked for, ignoring the config on/off switches.
        source_names = list(sources)
    else:
        # Default run: every source, minus any switched off in
        # config/discovery_settings.json under "sources" ({name: true/false}).
        # A source is ON unless explicitly set to false, so a newly added source
        # still runs without needing a config entry.
        flags = discovery_setting("sources", {})
        source_names = [name for name in SOURCES if flags.get(name, True)]
        skipped = [name for name in SOURCES if not flags.get(name, True)]
        if skipped:
            logger.info(f"Sources disabled in config: {', '.join(skipped)}")
    unknown = [name for name in source_names if name not in SOURCES]
    if unknown:
        raise ValueError(
            f"Unknown source(s): {', '.join(unknown)}. "
            f"Valid sources: {', '.join(SOURCES.keys())}"
        )

    logger.info(f"Discovery run starting. Sources: {', '.join(source_names)}")
    roles = collect(source_names, logger)
    path = finalize_and_write(roles, source_names, logger, enrich=enrich)
    logger.info(f"Discovery run complete. Output: {path}")
    return path


def main():
    """CLI wrapper so discovery can still be run standalone for testing.

    Flags: --source runs one source only; --no-enrich skips full-text enrichment.
    Delegates to run_discovery().
    """
    parser = argparse.ArgumentParser(description="Discovery agent (callable build)")
    parser.add_argument(
        "--source",
        choices=list(SOURCES.keys()),
        help="Run a single source only (default: all sources)",
    )
    parser.add_argument(
        "--no-enrich",
        action="store_true",
        help="Skip Playwright full-text enrichment (faster; no browser needed)",
    )
    args = parser.parse_args()
    sources = [args.source] if args.source else None
    run_discovery(sources=sources, enrich=not args.no_enrich)


if __name__ == "__main__":
    main()
