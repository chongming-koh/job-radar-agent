"""
smoke_test_discovery.py -- regression smoke test for the discovery sources.

Runs each discovery source function (agents/sources/, via SOURCES) in isolation and
reports, per source:
  - the keywords / config / location facets it uses,
  - whether it ran without raising (connection + scrape mechanism works),
  - how many roles it returned,
  - the full traceback if it raised.

IMPORTANT: a source returning 0 roles is NOT necessarily a defect -- the portal
may simply have no matching jobs right now. Zero is reported as ZERO (review),
distinct from ERROR (raised an exception). Only ERROR means the handler is
broken. Investigate a ZERO case-by-case (e.g. check the portal's own total
count in the logged output) before calling it a defect.

Usage:
  python tools/smoke_test_discovery.py                 # all sources
  python tools/smoke_test_discovery.py jobspy          # only these sources
"""

import sys
import time
import traceback
from pathlib import Path

# Make `from agents... import ...` work when run as a plain script.
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.discovery import SOURCES
from agents.settings import load_google_queries
from agents.utils import get_logger, load_config, load_env


def keywords_summary():
    """Return {source: human-readable description of what it queries}.

    Read live from config + the discovery module constants so the report always
    reflects what the code actually uses, not a stale hardcoded copy.
    """
    try:
        ds = load_config("discovery_settings.json")
    except Exception:
        ds = {}

    def cfg(key, default=None):
        value = ds.get(key, default)
        return default if value is None else value

    try:
        serper_q = load_google_queries()
    except Exception:
        serper_q = []

    return {
        "serper": f"{len(serper_q)} Google queries from search_keywords.json "
                  f"(needs SERPER_API_KEY); e.g. {serper_q[:2]}",
        "jobspy": f"{len(cfg('jobspy_search_terms', []))} terms -> "
                  f"{cfg('jobspy_sites', ['indeed'])}, location=Singapore; "
                  f"e.g. {cfg('jobspy_search_terms', [])[:3]}",
        "mycareersfuture": f"{len(cfg('mycareersfuture_search_terms', []))} terms x "
                  f"{cfg('mycareersfuture_pages')} page(s); "
                  f"e.g. {cfg('mycareersfuture_search_terms', [])[:3]}",
    }


def run_one(name, logger):
    """Run a single source function and return a result dict."""
    start = time.time()
    try:
        roles = SOURCES[name](logger)
        elapsed = time.time() - start
        count = len(roles)
        return {
            "name": name,
            "status": "OK" if count > 0 else "ZERO",
            "count": count,
            "elapsed": elapsed,
            "error": "",
            "sample": [r.get("title", "") for r in roles[:3]],
        }
    except Exception:
        return {
            "name": name,
            "status": "ERROR",
            "count": 0,
            "elapsed": time.time() - start,
            "error": traceback.format_exc(),
            "sample": [],
        }


def main():
    # Windows consoles default to cp1252; force UTF-8 so non-ASCII job titles
    # (en-dashes etc.) print faithfully and are not mistaken for data corruption.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    requested = sys.argv[1:] or list(SOURCES.keys())
    unknown = [s for s in requested if s not in SOURCES]
    if unknown:
        print(f"Unknown source(s): {unknown}. Valid: {list(SOURCES.keys())}")
        sys.exit(1)

    load_env([])  # each source checks its own keys; none are required here
    logger = get_logger("smoke_test")
    summaries = keywords_summary()

    results = []
    for name in requested:
        print("\n" + "=" * 78, flush=True)
        print(f"SOURCE: {name}", flush=True)
        print(f"  keywords/config: {summaries.get(name, '(n/a)')}", flush=True)
        print("=" * 78, flush=True)
        res = run_one(name, logger)
        results.append(res)
        print(f"  -> {res['status']} | roles={res['count']} | {res['elapsed']:.1f}s", flush=True)
        for title in res["sample"]:
            print(f"       sample: {title}", flush=True)
        if res["error"]:
            print(res["error"], flush=True)

    print("\n" + "#" * 78)
    print("SMOKE TEST SUMMARY")
    print("#" * 78)
    print(f"{'SOURCE':<16}{'STATUS':<8}{'ROLES':>6}{'TIME(s)':>10}")
    for r in results:
        print(f"{r['name']:<16}{r['status']:<8}{r['count']:>6}{r['elapsed']:>10.1f}")
    ok = [r for r in results if r["status"] == "OK"]
    zeros = [r for r in results if r["status"] == "ZERO"]
    errs = [r for r in results if r["status"] == "ERROR"]
    print(f"\nOK: {len(ok)}  ZERO(review): {len(zeros)}  ERROR(defect): {len(errs)}")
    if errs:
        print("ERROR sources (defects to fix):", [r["name"] for r in errs])
    if zeros:
        print("ZERO sources (verify the portal truly has no jobs):", [r["name"] for r in zeros])


if __name__ == "__main__":
    main()
