"""
agents/sources -- one module per kind of job site, used by agents/discovery.py.

SOURCES maps each source name (as used by `--source` and by the "sources"
switches in config/discovery_settings.json) to its fetch function. Every fetch
function takes a logger and returns a list of role dicts. One source failing is
logged by the pipeline and never stops the others.

To add a source: write a run_<name>(logger) function in the fitting module (or
a new one) and add it here.
"""

from agents.sources.mycareersfuture import run_mycareersfuture
from agents.sources.search import run_jobspy, run_serper

SOURCES = {
    "serper": run_serper,
    "jobspy": run_jobspy,
    "mycareersfuture": run_mycareersfuture,
}
