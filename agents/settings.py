"""
settings.py -- Read and save the settings the user edits in the UI.

No UI code lives here, so any UI can use it. The files the UI edits:

  config/discovery_settings.json -- six lists: the Indeed searches, the MyCareersFuture
                                    searches, the job-title keywords and the three
                                    title filter lists (words that remove a job).
  config/search_keywords.json    -- the Google (Serper) queries; saving them on the tab
                                    puts them all in one group.
                                    These two are kept out of git and created from their
                                    *_example.json files the first time they are read.
  config/agent_models.json       -- which AI model each agent uses.
  config/career_setup.json       -- who the user is and what they look for (target
                                    industry, roles, seniority, pay). Kept out of git.
  profile/master_cv.md           -- the user's CV in markdown (a Word CV is converted).
  profile/candidate_profile.md   -- the user's profile, the reference for scoring.

Saving the JSON files changes only the entries given; every other entry stays exactly
as it was. Every file is read fresh each time an agent uses it, so a saved change
applies to the next fetch or the next agent run without a restart.
"""

import io
import json
import re
from pathlib import Path

import mammoth
from markdownify import markdownify

from agents.utils import ROOT, ensure_config

SETTINGS_FILE = ROOT / "config" / "discovery_settings.json"
GOOGLE_QUERIES_FILE = ROOT / "config" / "search_keywords.json"
MODELS_FILE = ROOT / "config" / "agent_models.json"
SETUP_FILE = ROOT / "config" / "career_setup.json"
PROFILE_DIR = ROOT / "profile"
CV_FILE = PROFILE_DIR / "master_cv.md"
PROFILE_FILE = PROFILE_DIR / "candidate_profile.md"


def _read(path):
    # ensure_config: the user's search settings and Google queries are created from their
    # examples the first time they are read (see utils.USER_CONFIG_FILES).
    return json.loads(ensure_config(path).read_text(encoding="utf-8"))


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Search terms (discovery_settings.json)
# ---------------------------------------------------------------------------

def load_terms(key):
    """Return one list from the settings file, e.g. load_terms("jobspy_search_terms")."""
    return _read(SETTINGS_FILE).get(key, [])


def clean_terms(text, commas=True):
    """Turn what the user typed into a tidy list of phrases.

    Phrases are separated by new lines or commas; with commas=False by new lines only,
    for Google queries, which may contain a comma ("Manager, Platform Engineering"). Extra spaces and blank
    entries are dropped, and a phrase that repeats an earlier one (ignoring capital letters)
    is removed. Returns (terms, duplicates): the clean list and the phrases removed as repeats.
    """
    terms, duplicates, seen = [], [], set()
    for part in re.split(r"[\n,]" if commas else r"\n", text):
        term = " ".join(part.split())
        if not term:
            continue
        if term.lower() in seen:
            duplicates.append(term)
            continue
        seen.add(term.lower())
        terms.append(term)
    return terms, duplicates


def save_terms(lists):
    """Save the given lists ({config key: list of phrases}); all other settings are kept."""
    data = _read(SETTINGS_FILE)
    data.update(lists)
    _write(SETTINGS_FILE, data)


def load_google_queries():
    """Return every Google (Serper) query in search_keywords.json as one list.

    The one place the queries are read: the Serper source, the Search settings tab and
    the smoke test all use it. The file's "_note" text is skipped (docs/debug.md #34).
    """
    return [query for group in _read(GOOGLE_QUERIES_FILE).values() if isinstance(group, dict)
            for query in group.get("queries", [])]


def save_google_queries(queries):
    """Replace every Google query with the given list, in one group; the file's note is kept."""
    data = {key: value for key, value in _read(GOOGLE_QUERIES_FILE).items() if not isinstance(value, dict)}
    data["queries"] = {"description": "Accepted on the Search settings tab.", "queries": queries}
    _write(GOOGLE_QUERIES_FILE, data)


# ---------------------------------------------------------------------------
# Agent models (agent_models.json)
# ---------------------------------------------------------------------------

def load_models():
    """Return {agent key: model name}, e.g. {"orchestrator": "openai/gpt-6-luna", ...}."""
    return {key: value for key, value in _read(MODELS_FILE).items() if not key.startswith("_")}


def save_models(models):
    """Save {agent key: model name}. Raises ValueError if a name is not provider/model."""
    for name in models.values():
        if not re.fullmatch(r"\S+/\S+", name):
            raise ValueError(f"'{name}' is not a model name. It looks like provider/model, "
                             "for example openai/gpt-6-luna.")
    data = _read(MODELS_FILE)
    data.update(models)
    _write(MODELS_FILE, data)


# ---------------------------------------------------------------------------
# Career setup (career_setup.json)
# ---------------------------------------------------------------------------

# The setup fields. target_roles is a list of titles; every other field is free text.
# current_industry is filled in only by a user who is changing career.
SETUP_FIELDS = ["target_industry", "current_industry", "target_roles",
                "target_seniority", "current_pay", "expected_pay"]

SETUP_NOTE = ("Your career setup, edited on the app's Career setup tab. Kept out of git. "
              "Leave current_industry empty unless you are changing career.")


def load_setup():
    """Return the career setup as {field: value}. A missing file or field comes back empty."""
    data = _read(SETUP_FILE) if SETUP_FILE.exists() else {}
    return {key: data.get(key, [] if key == "target_roles" else "") for key in SETUP_FIELDS}


def save_setup(setup):
    """Save the setup fields given; anything else in the file is kept."""
    data = _read(SETUP_FILE) if SETUP_FILE.exists() else {"_note": SETUP_NOTE}
    data.update(setup)
    _write(SETUP_FILE, data)


def target_phrase(setup):
    """What the candidate is looking for, e.g. "Engineering Manager roles in software
    engineering", or "" when the setup has neither roles nor industry. Agents 1 and 3
    describe the candidate with it, so no industry is written in their code."""
    roles = ", ".join(setup["target_roles"])
    industry = setup["target_industry"]
    if roles and industry:
        return f"{roles} roles in {industry}"
    if roles:
        return f"{roles} roles"
    return f"roles in {industry}" if industry else ""


def setup_text(setup):
    """The setup as a short markdown section, the way the agents' prompts show it."""
    def shown(value):
        return value or "(not given)"
    lines = ["## Career Setup", f"- Target industry: {shown(setup['target_industry'])}"]
    if setup["current_industry"]:
        lines.append(f"- Current industry (changing career from): {setup['current_industry']}")
    lines += [
        f"- Target roles: {shown(', '.join(setup['target_roles']))}",
        f"- Target seniority: {shown(setup['target_seniority'])}",
    ]
    if setup["current_pay"] or setup["expected_pay"]:
        lines += [f"- Current pay: {shown(setup['current_pay'])}",
                  f"- Expected pay: {shown(setup['expected_pay'])}"]
    else:
        # Not "(not given)": that made Agent 1 treat the pay as unknown and score pay
        # (Block D) about 0.4 higher, even with pay facts in the profile (docs/debug.md #32).
        lines.append("- Current and expected pay: not given here; use the pay section of the candidate profile")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CV and profile (profile/)
# ---------------------------------------------------------------------------

def read_text(path):
    """Return a file's text, or "" if the file does not exist yet."""
    return path.read_text(encoding="utf-8") if path.exists() else ""


def save_text(path, text):
    """Write a CV or profile file (the UI asks the user before replacing one)."""
    path.write_text(text.strip() + "\n", encoding="utf-8")


def docx_to_markdown(data):
    """Convert a Word (.docx) file's bytes to markdown.

    mammoth reads the Word file into simple HTML (headings, lists, bold, tables) and
    markdownify turns that into markdown. Layouts such as two columns or text boxes can
    come out in the wrong order, so the UI shows the result for the user to check.
    """
    html = mammoth.convert_to_html(io.BytesIO(data)).value
    text = markdownify(html, heading_style="ATX", bullets="-", escape_misc=False)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def save_word_cv(name, data):
    """Keep the uploaded Word file in profile/ (Word files there are kept out of git)."""
    path = PROFILE_DIR / Path(name).name  # the file name only, never a folder
    path.write_bytes(data)
    return path
