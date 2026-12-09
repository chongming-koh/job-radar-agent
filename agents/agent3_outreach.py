"""
agent3_outreach.py -- Agent 3: outreach and CV drafting.

Agent 3 is an agent of its own. The orchestrator's chat model starts it by calling
run_agent_3 with only what the user asked for: a role's number in the ranking table (none
means the top N roles), which drafts, and the LinkedIn contact type. Agent 3 has its own
system prompt, its own message history and three tools:

  _draft_linkedin_tool      a LinkedIn connection-request message (300 chars max, exactly
                            3 sentences, by contact type: recruiter / hiring-manager /
                            peer / interviewer)
  _draft_cover_letter_tool  a cover letter tailored to the JD and the candidate's credentials
  _draft_cv_tool            a tailored CV in markdown

Each tool takes the role's ranking number, reads the role from the run state, drafts it
with one LLM call (draft_linkedin, draft_cover_letter and draft_cv below), saves the file
and returns only its path. Agent 3's model sees role numbers, titles, companies and file
paths, never a job description or a draft. Python checks that every requested draft was
made. After ranking, the orchestrator runs Agent 3 for a LinkedIn message for each top-N
role; on demand, for any role in the ranking.

The LinkedIn and cover-letter prompt logic was ported from the original
standalone outreach script (removed 2026-12-04; see git history). CV tailoring
is new: it reads profile/master_cv.md (the master CV converted to markdown) and asks
the model to SELECT and REORDER the existing content for the role -- preserving
the master's section structure exactly and never inventing facts.

The prompts hold no industry or personal text: the candidate is described from the
Career setup (config/career_setup.json), and every draft reads the profile and the
master CV. A career changer (current industry filled in) gets extra rules: explain
the move, lead with transferable evidence, invent nothing.

Hard rule: drafting only. Nothing is ever sent, submitted, or posted. Every
artifact is written to jobs/outreach/ for the user to review.

Standalone usage (for testing; runs the drafting functions directly, no agent call):
    python agents/agent3_outreach.py --file jobs/evaluated/..._evaluated.md --role 1 --artifact cv
    python agents/agent3_outreach.py --file ... --role 2 --artifact linkedin --contact-type hiring-manager
    python agents/agent3_outreach.py --file ... --role 1 --artifact all
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path so `from agents.utils import ...` works when this
# script is invoked directly (python agents/agent3_outreach.py).
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.agent2_ranking import rank_roles  # noqa: E402  (the command line's --role N)
from agents.agent_runtime import run_sub_agent  # noqa: E402
from agents.utils import (  # noqa: E402
    ROOT,
    RunState,
    get_logger,
    load_config,
    now_sgt,
    read_evaluated_file,
    read_profile,
    rel_path,
    slugify,
    today_str,
)
from agents.llm_client import LLMClient  # noqa: E402
from agents.progress import Progress  # noqa: E402
from agents.settings import load_setup, target_phrase  # noqa: E402

OUTREACH_DIR = ROOT / "jobs" / "outreach"

AGENT_NAME = "Agent 3 - Outreach"  # the name its LLM calls (its own turns and drafts) are recorded under

# LinkedIn connection-request hard limit.
LINKEDIN_CHAR_LIMIT = 300

# The Career setup, the candidate profile and the markdown master CV are read
# fresh for every draft, so edits to them apply without restarting the app.

# Accepted LinkedIn contact types: key -> display label.
CONTACT_TYPES = {
    "recruiter": "Recruiter",
    "hiring-manager": "Hiring Manager",
    "peer": "Peer (referral)",
    "interviewer": "Interviewer (pre-interview)",
}


# ---------------------------------------------------------------------------
# System-prompt building blocks
# ---------------------------------------------------------------------------

def _role_block(role: dict) -> str:
    """The selected role's context, embedded in every outreach system prompt.

    Gives the model the role's evaluation reasoning plus the full JD.
    """
    return (
        "## Selected Role\n"
        f"- Title: {role['title']}\n"
        f"- Company: {role['company']}\n"
        f"- Employer Tier: {role.get('employer_tier', '')}\n"
        f"- Location: {role.get('location', '')}\n"
        f"- Date Posted: {role.get('date_posted', '')}\n"
        f"- Source: {role.get('source', '')}\n"
        f"- URL: {role.get('url', '')}\n"
        f"- Composite Score: {role.get('composite_score')} ({role.get('priority_rank', '')})\n"
        "\n### Why This Role Fits (from evaluation)\n"
        f"{role.get('why_apply', '') or '(none)'}\n"
        "\n### Concerns or Watch Points (from evaluation)\n"
        f"{role.get('concerns', '') or '(none)'}\n"
        "\n### Full Job Description\n"
        f"{role.get('description', '') or '(none)'}\n"
    )


# LinkedIn rules (ported unchanged from the original standalone outreach script).
_LINKEDIN_RULES = """
## LinkedIn Connection-Request Message (primary artifact)

When asked for a LinkedIn message, obey these hard rules:
- MAXIMUM 300 characters total (the LinkedIn connection-request limit). Count
  characters, not words. Stay under 300.
- EXACTLY three sentences.
- Output ONLY the message text -- no preamble, no labels, no quotation marks, no
  character count, no commentary. Just the three sentences.

The three-sentence skeleton is fixed; only the emphasis changes by contact type:

Recruiter:
  1. Fit -- direct match on role, relevant experience, availability, or location.
  2. Proof -- data that answers their screening questions before they ask
     (concrete numbers from the profile).
  3. CTA -- offer to share the CV if it aligns with what they are looking for.

Hiring Manager:
  1. Hook -- a specific challenge their team faces, drawn from the JD (or company
     blog / news if the user provides it).
  2. Proof -- the candidate's greatest quantifiable achievement solving a similar
     problem.
  3. CTA -- ask how their team is approaching that specific challenge.

Peer (referral):
  1. Interest -- a genuine reference to their work (post, talk, project, paper).
  2. Connection -- something the candidate is doing in the same space. This is NOT
     a job pitch.
  3. CTA -- invite their take on a shared topic.
  Do NOT ask for a job or a referral. The referral happens naturally if the
  conversation flows.

Interviewer (pre-interview):
  1. Research -- reference something specific from their work or trajectory.
  2. Context -- a light connection to the candidate's experience in that area.
  3. CTA -- look forward to the scheduled conversation (use the date if given).
  Light tone, not desperate. The goal is to show preparation.
"""

# Cover-letter rules (ported from the original standalone outreach script).
_COVER_RULES = """
## Cover Letter (free-form artifact)

Tailor the cover letter to this specific JD and the candidate's real credentials.
Reference specific JD language and map it to specific achievements in the
candidate profile and the master CV. Be concrete, not generic. No fixed length or
format -- follow the user's instructions. Never fabricate facts, employers,
metrics, or credentials that are not in the profile or the master CV.
"""

# CV rules -- new. The instruction set that makes the tailored CV keep the
# master's format intact while selecting and reordering content for the role.
# No headings are named here: every candidate's CV has its own.
_CV_RULES = """
## Tailored CV (markdown)

You are given the candidate's MASTER CV above (the "Master CV" section). Produce
a tailored version of it for THIS specific role.

Hard rules:
- Keep the master CV's sections and headings EXACTLY as they are, in the same order,
  whatever they are called. Do not add, rename, merge or drop a section.
- Tailor by SELECTING and REORDERING the existing content to match this job
  description: put the summary points most relevant to this role first, order the
  skills so the JD's priorities come first, and pick the achievements that best
  evidence the JD's requirements. If the master CV holds several phrasings of the
  same point, keep the single best fit for this role and drop the others so each
  point appears once.
- Keep EVERY work-history entry (do not drop a job) with its real employer, title,
  and dates exactly as written; you may trim its bullet list to the most relevant
  items for this role.
- Do NOT invent employers, roles, dates, metrics, certifications, or skills.
  Every fact in the output must already exist in the master CV. You may lightly
  rephrase a bullet to mirror the JD's wording, but never add an unsupported claim.
- Output ONLY the finished CV in markdown -- no preamble, no commentary, and no
  notes about what you changed.
"""


def _candidate(setup: dict) -> str:
    """Who the drafts are for, from the Career setup (no industry is written in the code)."""
    target = target_phrase(setup)
    return f"a candidate looking for {target}" if target else "the candidate described below"


def _career_change_rules(setup: dict) -> str:
    """Extra rules for a candidate changing career (Career setup's current industry is filled in)."""
    if not setup["current_industry"]:
        return ""
    target = setup["target_industry"] or "the target roles"
    return f"""
## Career Change
The candidate is moving from {setup['current_industry']} to {target}.
- Cover letter: say briefly why the candidate is making the move (use the reason the
  profile gives; do not make one up), then lead with the transferable evidence in the
  master CV: the skills, domain knowledge and results that carry over to this role.
- LinkedIn message: name the move in a few words within the three sentences and lead
  with one piece of transferable evidence. The 300-character limit still holds.
- Tailored CV: put the transferable experience first: open the summary with it, list
  the transferable skills first, and pick the achievements that show it.
- Never claim experience in {target}, or in this role, that the master CV does not
  show. Present the move as a move, not as experience the candidate already has.
"""


def _prompt(header: str, role: dict, rules: str, setup: dict) -> str:
    """One draft's system prompt: the header, the candidate's CV and profile, the role,
    the career-change rules (only for a career changer) and the artifact's rules."""
    return (
        header + "\n---\n\n## Master CV\n\n" + read_profile("master_cv.md") + "\n\n---\n\n"
        + read_profile("candidate_profile.md") + "\n\n---\n\n" + _role_block(role) + "\n---\n"
        + _career_change_rules(setup) + rules
    )


def _linkedin_prompt(role: dict, contact_label: str) -> str:
    setup = load_setup()
    header = (
        f"You are an expert outreach writer helping {_candidate(setup)} pursue a "
        "specific role. You draft a LinkedIn connection-request message. Every output is a "
        "DRAFT for the user to review -- you never send anything. Ground everything in the "
        "candidate profile, the master CV and the job below; never invent facts, employers, "
        f"metrics, or credentials that are not in them. Today's date: {today_str()}.\n\n"
        f"The contact type for this message is: {contact_label}.\n"
    )
    return _prompt(header, role, _LINKEDIN_RULES, setup)


def _cover_prompt(role: dict) -> str:
    setup = load_setup()
    header = (
        f"You are an expert cover-letter writer helping {_candidate(setup)} pursue a "
        "specific role. Every output is a DRAFT for the user to review -- you never send "
        "anything. Ground everything in the candidate profile, the master CV and the job "
        "below; never invent facts, employers, metrics, or credentials that are not in them. "
        f"Today's date: {today_str()}.\n"
    )
    return _prompt(header, role, _COVER_RULES, setup)


def _cv_prompt(role: dict) -> str:
    setup = load_setup()
    header = (
        f"You are an expert CV writer tailoring the CV of {_candidate(setup)} to a "
        "specific role. You never invent facts; you only select, reorder, and lightly "
        f"rephrase content that already exists in the master CV. Today's date: {today_str()}.\n"
    )
    return _prompt(header, role, _CV_RULES, setup)


# ---------------------------------------------------------------------------
# LLM call and draft saving
# ---------------------------------------------------------------------------

def _generate(client: LLMClient, system_prompt: str, instruction: str, max_tokens: int, logger) -> str:
    """One single-shot generation. Returns the reply text (raises on API error).

    The model is read from config/agent_models.json on every call, so a model
    change applies without restarting the app.

    max_tokens covers the model's hidden reasoning as well as the text: a reasoning
    model counts both, so each caller's limit leaves room for the reasoning
    (docs/debug.md #37).
    """
    response = client.chat(
        model=load_config("agent_models.json")["agent3_outreach"],
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
        ],
        agent=AGENT_NAME,
    )
    choice = response.choices[0]
    text = (choice.message.content or "").strip()
    if not text:
        # Say so rather than save an empty draft (docs/debug.md #37).
        raise RuntimeError(f"The model returned no text (finish reason: {choice.finish_reason}). "
                           "Try again, or choose another model on the Agent models tab.")
    return text


def _save_draft(role: dict, artifact: str, content: str, logger) -> Path:
    """Write a draft to jobs/outreach/ and return its path.

    Filename: {date}_{company}_{title}_{artifact}_draft.md. Re-drafting the same
    artifact for the same role overwrites the file (latest draft is the keeper).
    """
    OUTREACH_DIR.mkdir(parents=True, exist_ok=True)
    company_slug = slugify(role["company"]) or "company"
    title_slug = slugify(role["title"]) or "role"
    out_path = OUTREACH_DIR / f"{today_str()}_{company_slug}_{title_slug}_{artifact}_draft.md"

    drafted = now_sgt().strftime("%Y-%m-%d %H:%M")
    header = "\n".join([
        f"# Outreach Draft -- {role['title']} -- {role['company']}",
        "",
        f"- Artifact: {artifact}",
        f"- Role URL: {role.get('url', '')}",
        f"- Drafted: {drafted} SGT (DRAFT ONLY -- review before sending)",
        "",
        "---",
        "",
    ])
    out_path.write_text(header + content + "\n", encoding="utf-8")
    logger.info(f"Saved: {out_path.name}")
    return out_path


# ---------------------------------------------------------------------------
# Drafting one role (used by Agent 3's tools and the command line)
# ---------------------------------------------------------------------------

def draft_linkedin(role: dict, contact_type: str = "recruiter", client: LLMClient | None = None) -> Path:
    """Draft a LinkedIn connection-request message for one role and save it.

    contact_type is one of: recruiter, hiring-manager, peer, interviewer. The
    output is held to the 300-char / 3-sentence rule by the prompt; if the model
    overshoots, it is asked once to shorten the message, and if it is still over,
    the overage is logged (the draft is still saved for review).
    """
    logger = get_logger("agent3_outreach")
    if contact_type not in CONTACT_TYPES:
        raise ValueError(
            f"Unknown contact_type '{contact_type}'. Choose one of: {', '.join(CONTACT_TYPES)}."
        )
    if client is None:
        client = LLMClient()

    label = CONTACT_TYPES[contact_type]
    logger.info(f"LinkedIn ({label}): {role['title']} at {role['company']}")
    instruction = (
        f"Draft a LinkedIn connection-request message to a {label} for this role. "
        f"Follow the LinkedIn rules exactly: 300 characters max, exactly three "
        f"sentences, output only the message text."
    )
    # The 300-character limit is held by the prompt; max_tokens only has to leave room
    # for the model's reasoning plus the message (400 left none, docs/debug.md #37).
    system_prompt = _linkedin_prompt(role, label)
    reply = _generate(client, system_prompt, instruction, max_tokens=2000, logger=logger)

    n = len(reply)
    if n > LINKEDIN_CHAR_LIMIT:
        # Models count characters poorly and aim right at the limit, so drafts often
        # land just over it. One request that says how much to cut, aiming well below
        # the limit, fixes most (docs/debug.md #38).
        logger.info(f"  LinkedIn draft is {n} chars -- asking the model to shorten it.")
        target = LINKEDIN_CHAR_LIMIT - 50
        shorten = (
            f"This LinkedIn message is {n} characters, {n - LINKEDIN_CHAR_LIMIT} over the "
            f"{LINKEDIN_CHAR_LIMIT}-character limit. Rewrite it at about {target} characters: cut at "
            f"least {n - target} characters by dropping the least important details. Keep exactly "
            f"three sentences and add nothing new. Output only the message text.\n\n{reply}"
        )
        reply = _generate(client, system_prompt, shorten, max_tokens=2000, logger=logger)
        n = len(reply)
    if n > LINKEDIN_CHAR_LIMIT:
        logger.warning(f"  LinkedIn draft is {n} chars -- over the {LINKEDIN_CHAR_LIMIT} limit by {n - LINKEDIN_CHAR_LIMIT}.")
    return _save_draft(role, f"linkedin-{contact_type}", reply, logger)


def draft_cover_letter(role: dict, instruction: str | None = None, client: LLMClient | None = None) -> Path:
    """Draft a cover letter for one role and save it.

    instruction is an optional free-form steer (e.g. "keep it to half a page,
    lead with the most relevant project"); a sensible default is used if None.
    """
    logger = get_logger("agent3_outreach")
    if client is None:
        client = LLMClient()

    logger.info(f"Cover letter: {role['title']} at {role['company']}")
    user_instruction = instruction or (
        "Draft a cover letter tailored to this role and the candidate's credentials."
    )
    reply = _generate(client, _cover_prompt(role), user_instruction, max_tokens=4000, logger=logger)
    return _save_draft(role, "cover-letter", reply, logger)


def draft_cv(role: dict, client: LLMClient | None = None) -> Path:
    """Draft a role-tailored CV (markdown) for one role and save it.

    Tailors the markdown master CV (profile/master_cv.md) to the role by selecting
    and reordering existing content, preserving the master's section structure and
    never fabricating facts.
    """
    logger = get_logger("agent3_outreach")
    if client is None:
        client = LLMClient()

    logger.info(f"CV: {role['title']} at {role['company']}")
    instruction = (
        "Produce a tailored CV for this role. Follow the Tailored CV rules: keep "
        "the master CV's section structure and headings exactly, select and reorder "
        "the most relevant existing content for this job, never invent new facts, "
        "and output the full CV in markdown only."
    )
    # A full CV is long, and the reasoning comes on top; allow generous output so it
    # is never truncated mid-section (one CV already used 2,580 of 4,096).
    reply = _generate(client, _cv_prompt(role), instruction, max_tokens=8000, logger=logger)
    return _save_draft(role, "cv", reply, logger)


def draft_all(role: dict, contact_type: str = "recruiter", client: LLMClient | None = None) -> list[Path]:
    """Draft all three artifacts (LinkedIn, cover letter, CV) for one role.

    Used by the standalone CLI (--artifact all); returns the saved draft paths.
    A single shared client is reused across the three calls.
    """
    if client is None:
        client = LLMClient()
    return [
        draft_linkedin(role, contact_type=contact_type, client=client),
        draft_cover_letter(role, client=client),
        draft_cv(role, client=client),
    ]


# ---------------------------------------------------------------------------
# Agent 3's tools (plain Python around the drafting functions above)
# ---------------------------------------------------------------------------

LINKEDIN_TOOL = "_draft_linkedin_tool"
COVER_TOOL = "_draft_cover_letter_tool"
CV_TOOL = "_draft_cv_tool"

# The drafts the orchestrator can ask for (its names for them) -> how Agent 3's messages
# and reports name them, and the tool that makes each.
DRAFT_NAMES = {"linkedin": "LinkedIn message", "cover": "cover letter", "cv": "CV"}
DRAFT_TOOLS = {"linkedin": LINKEDIN_TOOL, "cover": COVER_TOOL, "cv": CV_TOOL}


def _role_for_rank(state: RunState, rank) -> dict:
    """The full evaluated role (job description included) for a number in the ranking table.

    Raises ValueError if there is no ranking yet or no role with that number.
    """
    if not state.ranking:
        raise ValueError("No ranking yet. Evaluate the fetched jobs first.")
    try:
        rank = int(rank)
    except (TypeError, ValueError):
        raise ValueError(f"Pick a role by its number in the ranking table. Got: {rank!r}")
    row = next((r for r in state.ranking if r["rank"] == rank), None)
    if row is None:
        raise ValueError(f"There is no role number {rank}. The ranking has {len(state.ranking)} roles.")
    return state.evaluated_roles[row["id"] - 1]  # id = the role's position in the evaluated file


def _draft_linkedin_tool(state: RunState, client, role: int, contact_type: str) -> dict:
    """Draft a LinkedIn message for role number `role` in the ranking; return only its file."""
    path = draft_linkedin(_role_for_rank(state, role), contact_type=contact_type, client=client)
    return {"status": "ok", "file": rel_path(path)}


def _draft_cover_letter_tool(state: RunState, client, role: int) -> dict:
    """Draft a cover letter for role number `role` in the ranking; return only its file."""
    path = draft_cover_letter(_role_for_rank(state, role), client=client)
    return {"status": "ok", "file": rel_path(path)}


def _draft_cv_tool(state: RunState, client, role: int) -> dict:
    """Draft a tailored CV for role number `role` in the ranking; return only its file."""
    path = draft_cv(_role_for_rank(state, role), client=client)
    return {"status": "ok", "file": rel_path(path)}


def _requested_drafts(state: RunState, selection, artifacts, contact_type: str) -> list[tuple[int, str]]:
    """The drafts asked for, as (role number, draft) pairs, e.g. [(4, "cover"), (4, "cv")].

    No role number: the top N roles (the first rows of the ranking), a LinkedIn message
    each unless other drafts are named. A role number: that role, all three drafts unless
    some are named. Raises ValueError, before any LLM call, if there is nothing to draft
    for, or a draft or contact type is unknown.
    """
    if selection is None:
        if not state.ranking:
            raise ValueError("No ranking yet. Evaluate the fetched jobs first.")
        if not state.top_roles:
            raise ValueError("There are no top roles to draft for: no role got a score.")
        ranks = list(range(1, len(state.top_roles) + 1))
        artifacts = artifacts or ["linkedin"]
    else:
        _role_for_rank(state, selection)  # raises if there is no such role
        ranks = [int(selection)]
        artifacts = artifacts or list(DRAFT_NAMES)
    unknown = [a for a in artifacts if a not in DRAFT_NAMES]
    if unknown:
        raise ValueError(f"Unknown draft '{unknown[0]}'. Use linkedin, cover or cv.")
    if contact_type not in CONTACT_TYPES:
        raise ValueError(f"Unknown contact type '{contact_type}'. Choose one of: {', '.join(CONTACT_TYPES)}.")
    # dict.fromkeys drops a draft named twice and keeps the order.
    return list(dict.fromkeys((rank, artifact) for rank in ranks for artifact in artifacts))


# ---------------------------------------------------------------------------
# Agent 3 (its own model, prompt, history and tool registry)
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT = f"""You are the outreach agent. You draft by calling your three \
tools; each takes the role's number in the ranking table:
- {LINKEDIN_TOOL}(role, contact_type): a LinkedIn connection-request message.
- {COVER_TOOL}(role): a cover letter.
- {CV_TOOL}(role): a CV tailored to the role.
Each tool writes its draft to a file and returns only the file's path. You never see the \
job descriptions or the drafts. Never write a draft yourself.

Call one tool for each item in the request, and only for those items. You may call \
several tools in one turn. If a tool returns an error, do not call it again for that item.

When every item has been tried, report in exactly this form:
Drafted <number drafted> of <number requested>.
Then one line for each item that failed: #<role> <draft>: <the error>.
Do not add facts not in the tool results. No emojis."""

_ROLE_PARAM = {"type": "integer", "description": "The role's number in the ranking table."}
AGENT_TOOLS = [
    {"type": "function", "function": {
        "name": LINKEDIN_TOOL,
        "description": "Draft a LinkedIn connection-request message for one role and save it. Returns the file path.",
        "parameters": {"type": "object", "properties": {
            "role": _ROLE_PARAM,
            "contact_type": {"type": "string", "enum": list(CONTACT_TYPES),
                             "description": "Who the message is to, as given in the request."},
        }, "required": ["role", "contact_type"]},
    }},
    {"type": "function", "function": {
        "name": COVER_TOOL,
        "description": "Draft a cover letter for one role and save it. Returns the file path.",
        "parameters": {"type": "object", "properties": {"role": _ROLE_PARAM}, "required": ["role"]},
    }},
    {"type": "function", "function": {
        "name": CV_TOOL,
        "description": "Draft a CV tailored to one role and save it. Returns the file path.",
        "parameters": {"type": "object", "properties": {"role": _ROLE_PARAM}, "required": ["role"]},
    }},
]


def run_agent_3(state: RunState, client, selection=None, artifacts=None, contact_type=None) -> dict:
    """Run Agent 3 for one request and return its report for the orchestrator.

    The request is only what the user asked for, never job data: a role number in the
    ranking table (None: the top N roles), the drafts (linkedin, cover, cv) and the
    LinkedIn contact type (default recruiter). It is checked first, so no ranking yet or
    a role number that does not exist costs no LLM call.

    Then Agent 3's model takes turns (agent_runtime.run_sub_agent), at most one per
    requested draft plus two: turn 1 must call a tool; once every requested draft has been
    tried, or on the last turn, it may not call a tool, so it writes its report and no
    draft is made twice.
    A tool runs only for a requested draft not tried yet; any other call is refused with no
    LLM call. Python, not the model, checks that every requested draft was made. The model
    is read from config/agent_models.json on every run.

    Returns {"status": "ok" or "error", "requested": the number of drafts asked for,
    "drafts": the files made, "report": Agent 3's text}. On "error" there is also an
    "error" message naming each draft not made and why.
    """
    logger = get_logger("agent3_outreach")
    contact_type = contact_type or "recruiter"
    try:
        requested = _requested_drafts(state, selection, artifacts, contact_type)
    except ValueError as exc:
        return {"status": "error", "error": str(exc), "requested": 0, "drafts": [], "report": ""}

    model = load_config("agent_models.json")["agent3_outreach"]
    to_do = set(requested)  # requested drafts not tried yet
    results = {}            # (role, draft) -> its tool's result, for each draft tried
    bar = Progress(total=len(requested), desc="Drafting outreach", unit="draft")

    def draft(name, role, contact=None):
        """Run one draft tool, if that draft was requested and not tried yet."""
        if (role, name) not in to_do:
            return {"status": "error", "error": f"#{role} {DRAFT_NAMES[name]} is not in the request, or was already tried."}
        if name == "linkedin" and contact != contact_type:
            return {"status": "error", "error": f"Use contact_type {contact_type}, as in the request."}
        to_do.remove((role, name))
        try:
            if name == "linkedin":
                result = _draft_linkedin_tool(state, client, role, contact)
            elif name == "cover":
                result = _draft_cover_letter_tool(state, client, role)
            else:
                result = _draft_cv_tool(state, client, role)
        except Exception as exc:  # for example the model returned no text: named in the result
            result = {"status": "error", "error": str(exc)}
        results[(role, name)] = result
        bar.update(1)
        return result

    # The model's arguments are passed on to draft(); any others are ignored.
    registry = {
        LINKEDIN_TOOL: {"function": lambda **args: draft("linkedin", args.get("role"), args.get("contact_type")),
                        "label": "Drafting a LinkedIn message"},
        COVER_TOOL: {"function": lambda **args: draft("cover", args.get("role")), "label": "Drafting a cover letter"},
        CV_TOOL: {"function": lambda **args: draft("cv", args.get("role")), "label": "Drafting a CV"},
    }

    # The request, as Agent 3's first message: role numbers, titles and companies only.
    rows = {row["rank"]: row for row in state.ranking}
    lines = [f"Draft these {len(requested)} item(s), one tool call each:"]
    for role, name in requested:
        call = f"{DRAFT_TOOLS[name]}, role {role}" + (f", contact_type {contact_type}" if name == "linkedin" else "")
        lines.append(f"- #{role} {rows[role]['title']} -- {rows[role]['company']}: {DRAFT_NAMES[name]} ({call})")

    max_turns = len(requested) + 2  # one draft per turn at worst, one spare turn, the report
    report, _ = run_sub_agent(
        client, model, AGENT_SYSTEM_PROMPT, AGENT_TOOLS, registry, "\n".join(lines),
        agent=AGENT_NAME, max_turns=max_turns,
        done=lambda _: not to_do,  # every requested draft has been tried
        logger=logger)
    bar.close()

    # Python checks every requested draft, in the order asked.
    drafts, not_made = [], []
    for role, name in requested:
        result = results.get((role, name), {"error": "Agent 3 did not draft it"})
        if result.get("status") == "ok":
            drafts.append(result["file"])
        else:
            not_made.append(f"#{role} {DRAFT_NAMES[name]} ({result['error']})")
    logger.info(f"Agent 3: {len(drafts)} of {len(requested)} draft(s) made")
    summary = {"requested": len(requested), "drafts": drafts, "report": report}
    if not_made:
        return {**summary, "status": "error",
                "error": f"{len(drafts)} of {len(requested)} drafts made. Not made: " + "; ".join(not_made)}
    return {**summary, "status": "ok"}


# ---------------------------------------------------------------------------
# Standalone CLI (for testing only -- in the app, the orchestrator drives these)
# ---------------------------------------------------------------------------

def _load_ranked_roles(path: Path) -> list[dict]:
    """Parse an evaluated file and return its scored roles in Agent 2's ranking order.

    The order of the app's ranking table (agent2_ranking.rank_roles, which breaks score
    ties too), so --role N is the role numbered N there. Roles with no composite score
    (evaluation error stubs) are dropped -- there is nothing to draft against; they are
    ranked last, so the numbers before them still match.
    """
    roles = read_evaluated_file(path)
    ranked = [roles[role_id - 1] for role_id in rank_roles(roles)]
    return [role for role in ranked if role.get("composite_score") is not None]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agent 3: draft outreach / CV for a role in an evaluated file"
    )
    parser.add_argument("--file", required=True, help="Path to an evaluated file in jobs/evaluated/")
    parser.add_argument("--role", type=int, default=1,
                        help="Role number in the ranking table (1 = best)")
    parser.add_argument("--artifact", choices=["linkedin", "cover", "cv", "all"], default="all")
    parser.add_argument(
        "--contact-type",
        choices=list(CONTACT_TYPES),
        default="recruiter",
        help="LinkedIn contact type (used by linkedin / all)",
    )
    args = parser.parse_args()

    roles = _load_ranked_roles(Path(args.file))
    if not roles:
        print(f"No scored roles in {args.file}.")
        return
    if not (1 <= args.role <= len(roles)):
        print(f"--role must be between 1 and {len(roles)}.")
        return

    role = roles[args.role - 1]
    print(f"Drafting for: {role['title']} -- {role['company']} "
          f"(score {role['composite_score']:.2f})")

    if args.artifact == "linkedin":
        paths = [draft_linkedin(role, contact_type=args.contact_type)]
    elif args.artifact == "cover":
        paths = [draft_cover_letter(role)]
    elif args.artifact == "cv":
        paths = [draft_cv(role)]
    else:
        paths = draft_all(role, contact_type=args.contact_type)

    print("Saved:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
