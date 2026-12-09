"""
search_suggester.py -- Suggests starter search terms from the Career setup and profile.

One LLM call, no tools, run from the UI's Search settings tab. It suggests three
lists: plain search phrases (for Indeed and MyCareersFuture), job title keywords
(the relevance filter) and Google queries (Serper). Nothing is saved here: the UI
shows the lists for the user to edit and saves only the ones they accept.

The suggestions come from the target industry and target roles, never from the past
roles in the CV, so a career changer searches for the new field. The CV is not sent.

The model is set in config/agent_models.json ("search_suggester"), also on the UI's
Agent models tab.
"""

import json
import re

from agents.llm_client import LLMClient
from agents.settings import setup_text
from agents.utils import load_config

# The three lists, as the JSON keys the model must return.
LIST_KEYS = ["search_phrases", "title_keywords", "google_queries"]

RULES = """You suggest starter search terms for a job seeker's job search agent. The agent
searches job sites in Singapore, then keeps only jobs whose title matches a keyword.

Base every term on the TARGET in the Career Setup (target industry, target roles,
target seniority) and on what the candidate profile says they want (target roles,
domain skills, topics that raise a score). Never base a term on past roles in the
work history: a candidate changing career searches for the new field, not the old one.

Return three lists:
- search_phrases: 12 to 20 plain phrases typed into the search box of Indeed and
  MyCareersFuture. Short (one to four words), no quotes, no OR. Mix target role
  titles with domain terms of the target field.
- title_keywords: 15 to 40 single words or two-word terms. A job is kept only if its
  title contains one of them as a whole word, and titles put words in any order, so
  give the words that titles in the target field contain (the field's role nouns and
  domain nouns), NOT full job titles: the full title "Head of Sales" misses
  "Sales Director" and "Manager, Sales", while the word "sales" keeps all three. Add a
  plural only where titles use it. No words so common that unrelated jobs pass
  ("manager", "senior", "lead", "executive" on their own). Losing a relevant job is
  worse than keeping an unrelated one: a later agent scores every kept job.
- google_queries: 10 to 20 Google search queries that find job postings: quoted role
  titles or domain phrases, each ending with Singapore, for example
  "Engineering Manager" Singapore.

Output only a JSON object with exactly these keys: "search_phrases", "title_keywords",
"google_queries", each a list of strings. No comments, no code block, no emojis.
"""


def suggest_terms(setup, profile_text, client=None):
    """Return {list key: list of strings} for the user to check. Saves nothing.

    Raises ValueError if the model's answer is not the expected JSON.
    """
    client = client or LLMClient()
    model = load_config("agent_models.json")["search_suggester"]
    parts = [setup_text(setup)]
    if profile_text:
        parts.append("## Candidate Profile\n\n" + profile_text)
    response = client.chat(
        model=model,
        messages=[{"role": "system", "content": RULES},
                  {"role": "user", "content": "\n\n---\n\n".join(parts)}],
        agent="Search suggester",
    )
    return parse_suggestions(response.choices[0].message.content or "")


def parse_suggestions(text):
    """Read the model's JSON answer (a code block around it is tolerated) into the three lists."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(text)
        lists = {key: [str(term).strip() for term in data[key] if str(term).strip()] for key in LIST_KEYS}
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"the model's answer was not the expected lists ({error}). Try again.") from error
    return lists
