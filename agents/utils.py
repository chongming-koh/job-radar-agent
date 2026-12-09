"""
utils.py -- Shared helper functions used by all agent groups.

Handles environment loading, logging, text normalisation for deduplication,
filename generation, and parsing of raw and evaluated markdown files.
"""

import json
import logging
import os
import random
import re
import shutil
import string
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

# Absolute path to the project root, derived from this file's location.
# This works regardless of where Python is invoked from.
ROOT = Path(__file__).parent.parent

# Singapore time (UTC+8). A fixed offset avoids needing the tzdata package on Windows.
SGT = timezone(timedelta(hours=8))


# ---------------------------------------------------------------------------
# Environment and configuration
# ---------------------------------------------------------------------------

def load_env(required_keys: list[str]) -> None:
    """Load .env and verify that the given API keys are present.

    Raises EnvironmentError with a clear message if any key is missing. Each caller
    names the keys it needs; [] only loads .env.
    """
    load_dotenv(ROOT / ".env")

    missing = [key for key in required_keys if not os.getenv(key)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            f"Add them to your .env file. See .env.example for the list of keys."
        )


# The config files that hold the user's own search terms. They are kept out of git. The
# repo ships a worked example of each (config/<name>_example.json, for a made-up
# engineering manager), copied to the real name the first time the file is needed, so a
# fresh copy of the app runs without any setup of these files.
USER_CONFIG_FILES = ("discovery_settings.json", "search_keywords.json")


def ensure_config(path: Path) -> Path:
    """Return path. If it is one of USER_CONFIG_FILES and does not exist yet, copy its example first."""
    if path.name in USER_CONFIG_FILES and not path.exists():
        shutil.copyfile(path.with_name(path.stem + "_example.json"), path)
    return path


def load_config(filename: str) -> dict:
    """Load and return a JSON config file from the /config/ directory.

    Example: load_config("score_weights.json")
    """
    path = ensure_config(ROOT / "config" / filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_profile(filename: str) -> str:
    """Return the text of a file in /profile/ (e.g. "master_cv.md").

    Read fresh on every call, so edits to the profile or CV take effect
    without restarting the app.
    """
    return (ROOT / "profile" / filename).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Run state
# ---------------------------------------------------------------------------

@dataclass
class RunState:
    """What the app knows about the current run, shared by the orchestrator and the agents.

    The orchestrator holds one. Each agent reads what the earlier agents stored here
    and adds its own output, so the chat model never passes jobs or file paths around.
    """
    raw_file: Path | None = None        # the latest fetched (or loaded) raw file
    jobs: list[dict] = field(default_factory=list)  # Agent 1's load tool: every role in raw_file
    job_batches: list[list[int]] = field(default_factory=list)  # its batches: positions in jobs
    evaluated_file: Path | None = None  # Agent 1's evaluated file for it
    evaluated_roles: list[dict] = field(default_factory=list)  # Agent 1's roles; role id = position + 1
    ranking: list[dict] = field(default_factory=list)    # Agent 2's ranking table rows, best first
    top_roles: list[dict] = field(default_factory=list)  # Agent 2's top N roles, for Agent 3
    report_file: str | None = None      # Agent 2's report, root-relative


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes to stdout and a daily log file.

    Log files are created in logs/YYYY-MM-DD.log at the project root.
    Calling this function multiple times with the same name is safe --
    handlers are not duplicated.
    """
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)

    logger = logging.getLogger(name)

    # Guard against duplicate handlers when the function is called more than once.
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Write to stdout so the user can see progress in the terminal.
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # Write to a daily log file for debugging and audit purposes.
    log_file = logs_dir / f"{today_str()}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------------------
# Timing and delays
# ---------------------------------------------------------------------------

def random_delay(min_s: float = 2.0, max_s: float = 5.0) -> None:
    """Sleep for a random interval between requests.

    This mimics human browsing pace and reduces the chance of triggering
    bot detection on career sites. Always call this between page fetches.
    """
    time.sleep(random.uniform(min_s, max_s))


# ---------------------------------------------------------------------------
# Text normalisation (used for deduplication)
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Return a lowercase, punctuation-free, whitespace-collapsed version of a job title
    or a company name, for the deduplication key (role_key)."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()


def role_key(title: str, company: str) -> str:
    """Return the key that identifies "the same job" across sources and runs.

    Normalised title + " | " + normalised company. This exact format is also the
    key stored in jobs/seen.json, so it must not change -- otherwise every role
    already seen would come back as new.
    """
    return normalize_text(title or "") + " | " + normalize_text(company or "")


# ---------------------------------------------------------------------------
# Scoring labels
# ---------------------------------------------------------------------------

def priority_rank(composite: float, thresholds: dict) -> str:
    """Return the priority label for a composite score (thresholds.json)."""
    if composite >= thresholds["must_apply"]:
        return "Must Apply"
    elif composite >= thresholds["strong_fit"]:
        return "Strong Fit"
    elif composite >= thresholds["worth_considering"]:
        return "Worth Considering"
    elif composite >= thresholds["low_priority"]:
        return "Low Priority"
    return "Skip"


def priority_bands(thresholds: dict) -> dict:
    """Return each priority label's score range as text, e.g. "6.5-7.9".

    Used in report headers so the ranges always match thresholds.json.
    """
    t = thresholds
    return {
        "Must Apply": f"{t['must_apply']}+",
        "Strong Fit": f"{t['strong_fit']}-{t['must_apply'] - 0.1:.1f}",
        "Worth Considering": f"{t['worth_considering']}-{t['strong_fit'] - 0.1:.1f}",
        "Low Priority": f"{t['low_priority']}-{t['worth_considering'] - 0.1:.1f}",
        "Skip": f"below {t['low_priority']}",
    }


# ---------------------------------------------------------------------------
# Dates and file naming helpers
# ---------------------------------------------------------------------------

def now_sgt() -> datetime:
    """The current date and time in Singapore, whatever time zone the computer is set to.

    Every date and time the app writes (file names, timestamps, prompts, usage rows)
    comes from here, so they all agree (docs/debug.md #52).
    """
    return datetime.now(SGT)


def today_str() -> str:
    """Return today's date in Singapore as YYYY-MM-DD."""
    return now_sgt().strftime("%Y-%m-%d")


def next_file_number(folder: Path, prefix: str) -> int:
    """The next number for a file named prefix...NNN.md in folder: the highest so far, plus 1.

    Used for the raw files (prefix "search_YYYY-MM-DD_") and the reports
    ("report_YYYY-MM-DD_"). Counting the files instead would reuse a number once a file
    was deleted, and the new file would overwrite another (docs/debug.md #50). A file whose
    name does not end in a number (for example an uploaded file) is ignored.
    """
    numbers = []
    for path in folder.glob(f"{prefix}*.md"):
        match = re.search(r"_(\d+)$", path.stem)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def rel_path(path: str | Path) -> str:
    """Project-root-relative POSIX path, so the UI never sees an absolute path.

    A path outside the project root is returned unchanged (as POSIX).
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def slugify(text: str) -> str:
    """Convert a keyword string into a safe, short filename slug (max 40 chars).

    Examples:
      '"Head of Engineering" Singapore'  ->  'head-of-engineering-singapore'
      'Acme Tech Singapore product'       -> 'acme-tech-singapore-product'
    """
    text = text.lower()
    text = re.sub(r"[\"']", "", text)       # remove quotation marks
    text = re.sub(r"[^\w\s-]", "", text)    # keep alphanumeric, spaces, hyphens
    text = re.sub(r"[\s_]+", "-", text)     # spaces and underscores become hyphens
    text = re.sub(r"-+", "-", text)         # collapse consecutive hyphens
    text = text.strip("-")
    return text[:40]


# ---------------------------------------------------------------------------
# Markdown file parsers
# ---------------------------------------------------------------------------

def read_raw_file(path: str | Path) -> list[dict]:
    """Parse a raw search markdown file into a list of role dicts.

    Each dict contains:
      title, company, location, date_posted, source, url, salary, description

    Raises FileNotFoundError if the file does not exist.
    Returns an empty list if no roles are found.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw file not found: {path}")

    content = path.read_text(encoding="utf-8")

    # Each role section begins with "## Role NNN".
    # Splitting on that pattern gives us one block per role,
    # with the first block being the file header (which we skip).
    role_blocks = re.split(r"\n## Role \d+\n", content)

    roles = []
    for block in role_blocks[1:]:
        role = _parse_raw_role_block(block)
        if role:
            roles.append(role)

    return roles


def _parse_raw_role_block(block: str) -> dict | None:
    """Parse a single role section from a raw search file.

    Returns None if the block does not contain a job title (malformed block).
    """
    # Extract "- Key: Value" style metadata lines.
    field_pattern = re.compile(r"^- ([\w][\w ]*): (.+)$", re.MULTILINE)
    fields = {
        m.group(1).strip().lower().replace(" ", "_"): m.group(2).strip()
        for m in field_pattern.finditer(block)
    }

    if not fields.get("title"):
        return None

    return {
        "title": fields.get("title", ""),
        "company": fields.get("company", ""),
        "location": fields.get("location", ""),
        "date_posted": fields.get("date_posted", "Unknown"),
        "source": fields.get("source", ""),
        "url": fields.get("url", ""),
        "salary": fields.get("salary", ""),
        "description": _read_description(block),
    }


def _read_description(block: str) -> str:
    """Return the job description from one role block (raw or evaluated file).

    The description is the LAST section of a role block, so it runs from the
    "### Raw Job Description" heading to the end of the block, minus the single
    closing "---" line the writers add. It must not stop at any other "---" line:
    some job texts contain their own line of dashes (a markdown heading
    underline), which would otherwise cut the description short.
    """
    marker = "### Raw Job Description\n"
    start = block.find(marker)
    if start == -1:
        return ""
    return re.sub(r"\n---\s*\Z", "", block[start + len(marker):]).strip()


def read_evaluated_file(path: str | Path) -> list[dict]:
    """Parse an evaluated markdown file into a list of role dicts.

    Each dict contains:
      title, company, employer_tier, location, date_posted, source, url,
      composite_score, priority_rank, block_scores (dict keyed A-F),
      block_g_status, block_g_signals, assessment_summary,
      why_apply, concerns, description

    Raises FileNotFoundError if the file does not exist.
    Returns an empty list if no roles are found.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluated file not found: {path}")

    content = path.read_text(encoding="utf-8")

    role_blocks = re.split(r"\n## Role \d+\n", content)

    roles = []
    for block in role_blocks[1:]:
        role = _parse_evaluated_role_block(block)
        if role:
            roles.append(role)

    return roles


def _parse_evaluated_role_block(block: str) -> dict | None:
    """Parse a single role section from an evaluated file.

    Returns None if the block does not contain a job title.
    """
    # Extract "- Key: Value" metadata lines (Identity section and Block G).
    field_pattern = re.compile(r"^- ([\w][\w ]*): (.+)$", re.MULTILINE)
    fields = {
        m.group(1).strip().lower().replace(" ", "_"): m.group(2).strip()
        for m in field_pattern.finditer(block)
    }

    if not fields.get("title"):
        return None

    # Composite score and priority rank from "### Composite Score: X.X -- Label".
    # Also accepts a long/medium dash in place of "--" (some models write one).
    score_match = re.search(r"### Composite Score: ([\d.]+)\s*(?:--|—|–)\s*(.+)", block)
    composite_score = float(score_match.group(1)) if score_match else None
    priority_rank = score_match.group(2).strip() if score_match else None

    # Block A-F scores from the markdown table.
    block_scores = _parse_block_scores_table(block)

    # Text sections between headings.
    assessment_summary = _extract_section(block, "Assessment Summary")
    why_apply = _extract_section(block, "Why You Should Apply")
    concerns = _extract_section(block, "Concerns or Watch Points")
    description = _read_description(block)

    return {
        "title": fields.get("title", ""),
        "company": fields.get("company", ""),
        # "Employer Tier"; evaluated files written before 2026-12-06 say "Institution Tier".
        "employer_tier": fields.get("employer_tier") or fields.get("institution_tier", ""),
        "location": fields.get("location", ""),
        "date_posted": fields.get("date_posted", "Unknown"),
        "source": fields.get("source", ""),
        "url": fields.get("url", ""),
        "composite_score": composite_score,
        "priority_rank": priority_rank,
        "block_scores": block_scores,
        "block_g_status": fields.get("status", ""),
        "block_g_signals": fields.get("signals", ""),
        "assessment_summary": assessment_summary,
        "why_apply": why_apply,
        "concerns": concerns,
        "description": description,
    }


def _parse_block_scores_table(block: str) -> dict:
    """Extract Block A-F scores from the markdown scoring table.

    Returns a dict mapping block letter to its raw score, e.g.:
      {"A": 9.0, "B": 7.0, "C": 10.0, "D": 7.0, "E": 8.0, "F": 8.0}
    """
    scores = {}
    # Matches table data rows: | A | Role Fit | 9.0 | 0.30 | 2.70 |
    row_pattern = re.compile(
        r"^\| ([A-F]) \| .+? \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|",
        re.MULTILINE,
    )
    for m in row_pattern.finditer(block):
        scores[m.group(1)] = float(m.group(2))
    return scores


def _extract_section(block: str, heading: str) -> str:
    """Return the text content under a given ### heading.

    Extracts everything between this heading and the next ### heading,
    a --- separator, or the end of the block.
    """
    pattern = re.compile(
        rf"### {re.escape(heading)}\n(.*?)(?=\n###|\n---|\Z)",
        re.DOTALL,
    )
    match = pattern.search(block)
    return match.group(1).strip() if match else ""
