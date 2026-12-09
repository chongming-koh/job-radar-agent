"""
profile_drafter.py -- Drafts the candidate profile from the CV and the Career setup.

One LLM call, no tools, run from the UI's Career setup tab. The draft is only
returned, never saved here: the UI shows it for the user to edit and saves it only
when they accept it. So nothing is scored from an unreviewed draft, and an existing
profile is never replaced without the user confirming.

Two uses:
  - draft_profile(cv, setup): a first profile, in the sections of the profile
    template (profile/candidate_profile_dummy.md);
  - draft_profile(cv, setup, current_profile): after a new CV is uploaded, the current
    profile updated from it, keeping the user's own choices.

The model is set in config/agent_models.json ("profile_drafter"), also on the UI's
Agent models tab.
"""

from agents.llm_client import LLMClient
from agents.settings import setup_text
from agents.utils import load_config, read_profile

# Rules for both uses.
BASE_RULES = """You write a job seeker's candidate profile. Another agent scores job postings
against it, and the candidate's CV is sent alongside it as evidence, so the profile must
be accurate and short.

Rules:
- Use only facts found in the CV and the Career Setup below. Never invent employers,
  titles, dates, numbers, skills or certifications.
- The direction (target industry, target roles, level) comes from the Career Setup,
  never from the past roles in the CV.
- Where the CV and the Career Setup do not give the answer (for example deal-breakers,
  growth interests, preferred employers), write "[TO FILL: <what the candidate should add>]".
- Do not repeat the target seniority or the pay from the Career Setup; they are kept there.
- Output only the profile in markdown, starting with "# Candidate Profile". Do not wrap
  it in a code block. No comments before or after it. No emojis.
"""

# A first draft: fill in the template.
DRAFT_RULES = """
Fill in the profile template's sections in order and keep its headings and its "Used for"
lines. Drop its other instructions (the "How to fill it in" paragraph and the examples).

Career Change section: fill it in only when the Career Setup gives a current industry
(the candidate is changing career): from what to what, the transferable skills the CV
shows, bridging steps already taken (courses, certifications, side projects), and
whether a step down in level or pay is acceptable (from the target seniority; if it does
not say, [TO FILL]). Otherwise leave the section out.
"""

# An update after a new CV: keep the candidate's own choices.
UPDATE_RULES = """
This is an update. The candidate's current profile is below; it was written from an
earlier CV. Update it from the new CV:
- Update the facts that come from the CV (work history, scope, achievements, skills,
  certifications) so they match the new CV.
- Keep word for word everything the candidate chose that a CV cannot tell (direction,
  topics that raise or lower a score, preferred employers, growth interests,
  deal-breakers, notes), unless it contradicts the new CV about the same fact.
- Keep the current profile's own structure and headings.
"""


def draft_profile(cv_text, setup, current_profile="", client=None):
    """Return a profile draft (markdown) for the user to check. Saves nothing.

    With current_profile, the draft is that profile updated from cv_text (a new CV);
    without it, a first profile in the template's sections.
    """
    client = client or LLMClient()
    model = load_config("agent_models.json")["profile_drafter"]
    if current_profile:
        system = BASE_RULES + UPDATE_RULES
        parts = [setup_text(setup), "## Current Profile\n\n" + current_profile, "## New CV\n\n" + cv_text]
    else:
        system = BASE_RULES + DRAFT_RULES
        parts = [setup_text(setup), "## Profile Template\n\n" + read_profile("candidate_profile_dummy.md"),
                 "## CV\n\n" + cv_text]
    response = client.chat(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": "\n\n---\n\n".join(parts)}],
        agent="Profile drafter",
    )
    return (response.choices[0].message.content or "").strip()
