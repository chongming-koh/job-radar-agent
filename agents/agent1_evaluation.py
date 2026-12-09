"""
agent1_evaluation.py -- Agent 1: evaluation / scoring.

Reads one raw search markdown file, scores every role A-G against the candidate's
Career setup (config/career_setup.json), profile, CV and employer tiers via an LLM
on OpenRouter, and writes the evaluated markdown file to jobs/evaluated/. Roles are
sent in configurable batches (config/score_weights.json -> evaluation_batch_size).

Agent 1 is an agent of its own. The orchestrator's chat model starts it by calling
run_agent_1 and passes no job data. Agent 1 has its own system prompt, its own message
history and two tools (plain Python, which keep the jobs in the run state):

  _load_jobs_tool      Reads the latest raw file, sets repeated roles aside and puts
                       the rest into batches. Returns only the counts.
  _evaluate_jobs_tool  Sends the batches to the LLM (batch 1 alone, then the rest in
                       parallel), writes the evaluated file and stores its roles in
                       the run state for Agent 2. Returns the counts, or an error.

Agent 1's model never sees a job: it calls the tools and reports their counts.

Each batch is a short tool loop. The LLM writes the evaluation text, then gives each
role's six block scores to the calculate tool (_calculate_score_tool, plain Python),
which returns the composite score and priority label. The score lines in the
evaluated file are written by Python from the tool's result, never by the LLM.
(Scores asked for before the text came out lower and less considered: docs/debug.md #44.)
Every batch starts with the same system prompt, which OpenRouter caches
automatically for OpenAI models. Batch 1 is sent alone and writes the cache; once
it returns, the rest are sent together (up to evaluation_max_concurrency at once)
and read the prompt at the cheaper cached price. Each batch's log line shows how
many tokens came from the cache.

The scoring machinery was ported from the original standalone evaluation script
(removed 2026-12-04; see git history). The model is read from
config/agent_models.json (per-agent selection); it is used for Agent 1's own turns
and for the batch calls.

evaluate_jobs(raw_file_path) runs the same two steps without the agent's turns, for
the command line and scripts.

Standalone usage (for testing):
    python agents/agent1_evaluation.py --file jobs/raw/search_2026-05-29_all_005.md
"""

import argparse
import asyncio
import re
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI

# Add project root to sys.path so `from agents.utils import ...` works when this
# script is invoked directly (python agents/agent1_evaluation.py).
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents import usage_tracker  # noqa: E402
from agents.agent_runtime import assistant_message, handle_tool_calls, run_sub_agent  # noqa: E402
from agents.llm_client import async_client  # noqa: E402
from agents.progress import Progress  # noqa: E402
from agents.settings import load_setup, setup_text, target_phrase  # noqa: E402
from agents.utils import (  # noqa: E402
    ROOT,
    RunState,
    get_logger,
    load_config,
    now_sgt,
    priority_bands,
    priority_rank,
    read_evaluated_file,
    read_profile,
    read_raw_file,
    rel_path,
    role_key,
    today_str,
)

# Fallbacks only; the live values come from config/score_weights.json
# (evaluation_batch_size, evaluation_max_concurrency).
DEFAULT_BATCH_SIZE = 5       # roles per API call
DEFAULT_MAX_CONCURRENCY = 10  # batch API calls in flight at once

# The six weighted blocks: (letter, dimension, key in config/score_weights.json).
BLOCKS = [
    ("A", "Role Fit", "block_a_role_fit"),
    ("B", "Seniority and Scope", "block_b_seniority_scope"),
    ("C", "Employer Quality", "block_c_employer_quality"),
    ("D", "Compensation Signal", "block_d_compensation"),
    ("E", "Growth Potential", "block_e_growth_potential"),
    ("F", "Urgency", "block_f_urgency"),
]

WEIGHT_TOLERANCE = 0.001  # how far the weights' sum may be from 1.0

# The calculate tool's name as the LLM sees it (the Python function is _calculate_score_tool).
CALCULATE_TOOL = "calculate_score"

# LLM calls per batch at most (the loop cap): 1. the evaluation text; 2. the block
# scores go to the tool; 3. a second tool call, only to correct rejected scores.
MAX_BATCH_CALLS = 3


def weight_total(score_weights: dict) -> float:
    """Sum of the six block weights in config/score_weights.json."""
    return sum(score_weights[key] for _, _, key in BLOCKS)


def check_weights(score_weights: dict) -> None:
    """Stop with a clear message if the block weights do not add up to 1.0.

    Runs before any LLM call, so a wrong weights file costs nothing. The message
    goes to the terminal log and, through the orchestrator's tool result, to the chat.
    """
    total = weight_total(score_weights)
    if abs(total - 1.0) > WEIGHT_TOLERANCE:
        listed = ", ".join(f"{key} {score_weights[key]}" for _, _, key in BLOCKS)
        raise ValueError(
            f"The score weights in config/score_weights.json add up to {total:.3f}, not 1.0. "
            f"Fix them and evaluate again. Current weights: {listed}."
        )


# Every raw LLM batch response is saved here verbatim for later analysis. Lets us
# inspect exactly what the model returned when parsing or scoring looks wrong
# (e.g. malformed get_evaluated_role markers). Purely diagnostic.
LLM_RAW_DIR = ROOT / "logs" / "llm_raw"


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

# The candidate's files Agent 1 reads from profile/, and how to add one that is missing.
INPUT_FILES = {
    "candidate_profile.md": "draft it on the Career setup tab, or copy profile/candidate_profile_dummy.md",
    "master_cv.md": "add your CV on the Career setup tab",
    "employer_tiers.md": "copy profile/employer_tiers_dummy.md and list your employers, "
                         "as profile/employer_tiers_example.md does",
}


def check_inputs() -> None:
    """Stop with a clear message if a file Agent 1 reads does not exist yet (before any LLM call)."""
    missing = [f"profile/{name} ({fix})" for name, fix in INPUT_FILES.items()
               if not (ROOT / "profile" / name).exists()]
    if missing:
        raise ValueError("Cannot evaluate yet. Missing: " + "; ".join(missing) + ".")


def _role_line(setup: dict) -> str:
    """The prompt's opening line: what the candidate is looking for, from the Career setup."""
    target = target_phrase(setup)
    if not target:
        return "You are an expert job evaluator for the candidate described below."
    line = f"You are an expert job evaluator for a candidate looking for {target}."
    if setup["current_industry"]:
        line += (f" The candidate is changing career, from {setup['current_industry']} "
                 f"to {setup['target_industry'] or 'these roles'}.")
    return line


# How the profile and the CV work together. Plain string: the same for every candidate.
SOURCES_GUIDE = """
## How to Use the Profile and the CV
The candidate profile gives direction: target roles, level, growth interests,
deal-breakers, pay, and which parts of the experience matter most. The CV gives
evidence: roles held, achievements, skills, certifications. Use both for every role:
judge fit against the profile's targets, then back it with evidence from the CV.

A profile that targets a different field from the CV's experience is normal (for
example a career change) and is not a mismatch. Only a contradiction about the same
fact is a mismatch: for example the profile and the CV give a different number of
years of experience, or a different current title. Do not pick one silently: name it
under Concerns or Watch Points so the candidate can fix the file.
"""


def _career_change_guide(setup: dict) -> str:
    """Extra rules for a candidate changing career (Career setup's current industry is filled in)."""
    if not setup["current_industry"]:
        return ""
    target = setup["target_industry"] or "the target field"
    return f"""
## Career Change
The candidate is moving from {setup['current_industry']} to {target}. For every role:
- Block A: judge the role against the target in the profile, and give credit for
  transferable skills the CV shows (for example stakeholder management, a domain the
  new role serves, related certifications), not only for direct experience in the role.
- State the experience gap honestly under Concerns or Watch Points (for example "the JD
  asks for 5 years of product management; the CV shows none directly, but shows X and
  Y"). This is information for the candidate, not a reason to score the role down further.
- Block B: use the target seniority, which may accept a step down in level.
- Why You Should Apply: name the transferable evidence from the CV.
"""


def _scoring_guide(setup: dict, thresholds: dict) -> str:
    """The block scoring criteria. The same for every candidate: the specifics come from their files."""
    below_max = thresholds["below_level_block_b_max"]
    if setup["target_seniority"]:
        seniority_source = "the candidate's target seniority (Career Setup)"
    else:
        seniority_source = ("the level of the candidate's recent roles (no target seniority was given, "
                            "so judge it from the profile and CV)")
    return f"""
## Block Scoring Criteria

### Block A -- Role Fit
Match to the candidate's target roles and domain skills (Career Setup and profile),
counting transferable skills the CV shows.
9-10: Exact match to a target role and its domain, with explicit ownership of the work
      (for example roadmap, P&L, team or client mandate)
7-8: Strong alignment with minor gaps
5-6: Partial or adjacent domain
3-4: Weak alignment, clear stretch
1-2: Wrong domain or function
Raise or lower Block A for the topics the profile lists.

### Block B -- Seniority and Scope
Match to {seniority_source}. Assess actual scope and mandate, not title alone, and use
any title comparisons the candidate gives.
9-10: At or above the target level, with the scope the candidate wants (for example
      team, budget, regional or global remit)
7-8: Strong seniority signals with minor scope ambiguity
5-6: Possibly at the target level, scope unclear
3-4: Likely below the lowest level the candidate accepts
1-2: Clearly below the lowest level the candidate accepts
Hard rule: a role clearly below the lowest level the candidate accepts scores no more
than {below_max} on Block B, under any circumstances.

### Block C -- Employer Quality
Look up the employer in the Employer Tiers document to find its tier; an employer not
listed there is Unknown. Each tier's ceiling in that document is the most Block C can
score, not the score itself: apply it strictly, then score within it on the points the
document lists under the ceilings.

### Block D -- Compensation Signal
Reference: the candidate's current and expected pay (Career Setup) and the pay section
of the profile.
8-10: Tier 1/2 senior scope, at or above current level
6-7.9: Comparable to current
4-5.9: Likely below current
1-3.9: Clearly below current
Always state confidence: High (explicit range in JD) / Medium (clear seniority+tier) / Estimated.

### Block E -- Growth Potential
Score on: regional or wider scope, P&L or budget ownership, team build mandate, new
build vs maintenance, the employer's investment trajectory, and the growth interests
in the profile.
Score generously for the growth topics the profile names.
Score lower for: BAU/maintenance roles with no expansion mandate.

### Block F -- Urgency
Days since posting relative to today:
9-10: within 7 days | 7-8: within 14 days | 5-6: within 30 days
3-4: 30-60 days ago | 1-2: over 60 days ago

### Block G -- Ghost Job Detection (not scored -- flag only)
"Likely Ghost" if 2+ signals:
  posted 60+ days ago with no update, highly generic JD with no specific team/product/tech context,
  no reporting line or team size, JD too template-like, known hiring freeze, repeated reposting.
"Uncertain" if exactly 1 signal.
"Verified" if no signals present.
"""


def _build_system_prompt(score_weights: dict, thresholds: dict, setup: dict) -> str:
    """Assemble the full system prompt for role evaluation API calls.

    A large prompt: the Career setup, the candidate profile, the CV, the employer
    tiers, the block scoring criteria and the exact output format. It is built once
    per run and reused across every batch call. The candidate's files are read here,
    at run time, so edits apply without a restart. Nothing in it is specific to one
    industry or one person: that all comes from the candidate's own files.
    """
    today = today_str()
    w = score_weights
    t = thresholds

    header = (
        f"{_role_line(setup)}\n"
        f"Evaluate each job description against the candidate's Career Setup, profile and CV,\n"
        f"and produce a precise, structured assessment. Today's date: {today}.\n\n"
        + setup_text(setup)
    )

    weights_and_thresholds = (
        "\n## Score Weights\n"
        + "".join(f"- Block {letter} ({name}): {w[key]}\n" for letter, name, key in BLOCKS)
        + "\n"
        f"Composite = sum(raw_score * weight) for blocks A-F. Range 0.00-10.00.\n"
        f"The {CALCULATE_TOOL} tool works out the composite score and the priority label.\n"
        f"Never calculate them yourself.\n"
        f"\n"
        f"## Priority Labels\n"
        f"- {t['must_apply']}+: Must Apply\n"
        f"- {t['strong_fit']} to {t['must_apply'] - 0.1:.1f}: Strong Fit\n"
        f"- {t['worth_considering']} to {t['strong_fit'] - 0.1:.1f}: Worth Considering\n"
        f"- {t['low_priority']} to {t['worth_considering'] - 0.1:.1f}: Low Priority\n"
        f"- below {t['low_priority']}: Skip\n"
    )

    # How the block scores reach the calculate tool.
    tool_steps = f"""
## Scoring Steps: the {CALCULATE_TOOL} Tool
1. First write one evaluation block per role in the Required Output Format below. Do
   not write the composite score, the block scores or a block scores table in it: the
   score lines are added from the tool's result.
2. Then call the {CALCULATE_TOOL} tool once, with every role in the request: job_id is
   the N of the role's --- ROLE N --- line, and A-F are the six block scores (each a
   number from 0 to 10) that your evaluation of that role supports, judged by the Block
   Scoring Criteria. The tool multiplies each score by its weight, adds them up and
   returns each role's composite score and priority label. Do not calculate the
   composite score, the weighted scores or the label yourself.
3. If the tool's result lists errors or roles not scored, call it again for those roles
   only, with corrected scores.
"""

    # Output format template -- literal {placeholders} for the model to fill.
    # These are plain strings, not f-strings, so braces are literal.
    output_format = """
## Required Output Format

Each evaluation block starts EXACTLY with "### Identity" (immediately after its
get_evaluated_role marker -- see the Multi-Role Output Protocol below).
No "## Role NNN" heading, no commentary, no extra prose. Output only the block.
Replace every {placeholder} with the actual evaluated value.

Score EVERY role -- never mark a role as filtered or not scored. This overrides any
deal-breakers or decline criteria in the candidate profile (for example a
"Deal-breakers" or "Hard Decline Criteria" section): if a role meets one, still give
all six block scores to the tool and fill in the whole block below. Such a role
scores low on its own (for example Block B for a role below the accepted level). Name
the deal-breaker it meets under Concerns or Watch Points.

### Identity
- Title: {job title exactly as given}
- Company: {company name}
- Employer Tier: {Tier 1 / Tier 2 / Tier 3 / Tier 4 / Unknown}
- Location: {city, country}
- Date Posted: {YYYY-MM-DD}
- Source: {source as given}
- URL: {URL as given}

### Block G -- Legitimacy Assessment
- Status: {Verified / Uncertain / Likely Ghost}
- Signals: {explain which signals are present or absent}

### Assessment Summary
{3-4 sentences explaining the score rationale, referencing specific JD language and how it aligns with or departs from the candidate profile and CV}

### Why You Should Apply
{Specific reasons citing both sources: what the JD asks for, the profile's matching target, and the CV's evidence (for example "the JD asks for X; the profile targets X; the CV shows X at employer Y"). Cover domain fit, seniority, employer tier and growth potential. Reference specific JD language.}

### Concerns or Watch Points
{Red flags, gaps, or things to verify. Be direct. Do not soften genuine concerns. Name any deal-breaker the role meets, and any contradiction between the profile and the CV about the same fact.}

## Multi-Role Output Protocol

You may be given several job roles in one request. In the INPUT, roles are separated
by lines of the form `--- ROLE N ---`. Your RESPONSE must separate each evaluation with
a marker token, and an automated splitter parses it -- so follow this exactly:

- Before every evaluation block, output this exact marker on its own line:
  get_evaluated_role
- Use that literal token verbatim: all lowercase, with underscores, no numbers, no
  dashes or equals signs, no backticks, no bold. Just get_evaluated_role on its own line.
- Output get_evaluated_role before the FIRST block as well. No text before it.
- Put nothing between blocks except the next get_evaluated_role marker.
- Output exactly one get_evaluated_role marker per role, in the same order as the input.
- Immediately after each marker, the block begins with `### Identity` as specified above.
"""

    return (
        header
        + "\n---\n\nCANDIDATE PROFILE (direction: what the candidate wants)\n\n"
        + read_profile("candidate_profile.md")
        + "\n\n---\n\nCANDIDATE CV (evidence: what the candidate has done)\n\n"
        + read_profile("master_cv.md")
        + "\n\n---\n\nEMPLOYER TIERS (for Block C)\n\n"
        + read_profile("employer_tiers.md")
        + "\n\n---\n"
        + weights_and_thresholds
        + SOURCES_GUIDE
        + _career_change_guide(setup)
        + _scoring_guide(setup, thresholds)
        + tool_steps
        + output_format
    )


# ---------------------------------------------------------------------------
# The calculate tool (plain Python) and the score lines it fills in
# ---------------------------------------------------------------------------

# The tool's JSON schema, sent with every batch call. The same list every time, so
# the prompt cache holds it with the system prompt.
CALCULATE_TOOLS = [{
    "type": "function",
    "function": {
        "name": CALCULATE_TOOL,
        "description": (
            "Calculate each role's composite score and priority label from its six block "
            "scores, using the configured weights. Call it once with every role in the "
            "request. Returns each role's composite score and label, and any errors."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "jobs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "job_id": {"type": "integer",
                                       "description": "The N of the role's --- ROLE N --- line."},
                            **{letter: {"type": "number", "description": f"Block {letter} ({name}) score, 0 to 10."}
                               for letter, name, _ in BLOCKS},
                        },
                        "required": ["job_id", *(letter for letter, _, _ in BLOCKS)],
                    },
                },
            },
            "required": ["jobs"],
        },
    },
}]


def _is_score(value) -> bool:
    """True if value is a number from 0 to 10 (true/false and text do not count)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 10


def _calculate_score_tool(jobs: list, scored: dict, job_count: int,
                          score_weights: dict, thresholds: dict) -> dict:
    """The calculate tool: each role's composite score and priority label, in plain Python.

    jobs is what the LLM sends: per role its job_id (the N of its --- ROLE N --- line,
    1 to job_count) and its six block scores A-F. The weights come from
    config/score_weights.json and the label from config/thresholds.json, never from the
    LLM. Each accepted role's result goes into scored (job_id -> result), which collects
    the results of every call in the batch; a later call for the same role replaces the
    earlier result. A role with an unknown job_id or a score that is not a number from
    0 to 10 is rejected and named under "errors".

    Returns what goes back to the LLM: the results of this call, the errors, and the
    roles still without a score.
    """
    accepted, errors = [], []
    for job in jobs:
        job_id = job.get("job_id")
        if job_id not in range(1, job_count + 1):
            errors.append(f"job_id {job_id!r} is not a role in this request (1 to {job_count}).")
            continue
        bad = [letter for letter, _, _ in BLOCKS if not _is_score(job.get(letter))]
        if bad:
            errors.append(f"job_id {job_id}: block {', '.join(bad)} must be a number from 0 to 10.")
            continue
        weighted = {letter: job[letter] * score_weights[key] for letter, _, key in BLOCKS}
        composite = round(sum(weighted.values()), 2)
        scored[job_id] = {
            "job_id": job_id,
            "scores": {letter: job[letter] for letter, _, _ in BLOCKS},
            "weighted": {letter: round(value, 2) for letter, value in weighted.items()},
            "composite": composite,
            "label": priority_rank(composite, thresholds),
        }
        accepted.append(scored[job_id])
    return {
        "scored": accepted,
        "errors": errors,
        "not_scored": [i for i in range(1, job_count + 1) if i not in scored],
    }


def _score_lines(score: dict, score_weights: dict) -> str:
    """The Composite Score line and Block Scores table, written from the tool's result."""
    rows = "".join(
        f"| {letter} | {name} | {float(score['scores'][letter])} | {score_weights[key]} "
        f"| {score['weighted'][letter]:.2f} |\n"
        for letter, name, key in BLOCKS
    )
    return (
        f"### Composite Score: {score['composite']:.2f} -- {score['label']}\n\n"
        "### Block Scores\n"
        "| Block | Dimension | Score | Weight | Weighted |\n"
        "|-------|-----------|-------|--------|---------|\n"
        + rows
        + f"| **Total** | | | **{weight_total(score_weights):.2f}** | **{score['composite']:.2f}** |"
    )


def _add_score_lines(text: str, score: dict, score_weights: dict) -> str:
    """Put the score lines into the LLM's evaluation text, after the Identity section.

    The text starts with "### Identity"; the score lines go before the next ### heading
    (Block G), where the evaluated file has always had them.
    """
    cut = text.find("\n### ", 1)
    if cut == -1:
        return f"{text.rstrip()}\n\n{_score_lines(score, score_weights)}"
    return f"{text[:cut].rstrip()}\n\n{_score_lines(score, score_weights)}\n\n{text[cut:].lstrip()}"


# ---------------------------------------------------------------------------
# Async evaluation
# ---------------------------------------------------------------------------

def _capture_raw_response(
    raw_stem: str,
    batch: list[tuple[int, dict]],
    raw: str,
    parsed_count: int,
    model: str,
    logger,
) -> None:
    """Save a batch's verbatim LLM response to logs/llm_raw/ for later analysis.

    Writes one text file per batch: a metadata header (model, timestamp, the role
    numbers in the batch, expected vs parsed block counts) followed by the raw model
    output. When the parsed block count does not match the batch size, the header is
    flagged and a warning is logged -- this is exactly the signal that the
    get_evaluated_role markers were malformed or missing. A capture failure is
    swallowed so it can never interrupt an evaluation run.
    """
    try:
        LLM_RAW_DIR.mkdir(parents=True, exist_ok=True)
        role_nums = [orig_idx + 1 for orig_idx, _ in batch]
        first, last = role_nums[0], role_nums[-1]
        out_path = LLM_RAW_DIR / f"{raw_stem}_role{first:03d}-{last:03d}.txt"
        captured = now_sgt().strftime("%Y-%m-%d %H:%M:%S")
        ok = parsed_count == len(batch)
        header = "\n".join([
            "# LLM raw response capture",
            f"# Raw file: {raw_stem}",
            f"# Model: {model}",
            f"# Captured: {captured} SGT",
            f"# Roles in batch: {role_nums}",
            f"# Expected blocks: {len(batch)} | Parsed blocks: {parsed_count}",
            "# " + ("PARSE OK" if ok else "PARSE MISMATCH -- inspect the ROLE markers below"),
            "-" * 70,
            "",
            "",
        ])
        out_path.write_text(header + raw, encoding="utf-8")
        if not ok:
            logger.warning(f"  Raw response captured (parse mismatch): {out_path}")
    except Exception as exc:
        logger.warning(f"  Could not capture raw LLM response: {exc}")


def _cache_note(usage) -> str:
    """Describe a response's prompt-cache use for the log, from OpenRouter's usage numbers."""
    if usage is None:
        return "no usage reported"
    details = usage.prompt_tokens_details
    read = (details and details.cached_tokens) or 0
    written = (details and getattr(details, "cache_write_tokens", None)) or 0
    return f"input {usage.prompt_tokens:,} tokens: {read:,} read from cache, {written:,} written to cache"


def _batch_request(batch: list[tuple[int, dict]]) -> str:
    """A batch's request: the instructions, then each role's details under its
    --- ROLE N --- line (N runs from 1 to the batch size and is the role's job_id)."""
    role_sections = []
    for i, (_, role) in enumerate(batch, 1):
        parts = [
            f"--- ROLE {i} ---",
            f"Title: {role['title']}",
            f"Company: {role['company']}",
            f"Location: {role['location']}",
            f"Date Posted: {role['date_posted']}",
            f"Source: {role['source']}",
            f"URL: {role['url']}",
        ]
        if role.get("salary"):
            parts.append(f"Salary: {role['salary']}")
        parts.append(f"\n### Job Description\n{role['description']}")
        role_sections.append("\n".join(parts))

    return (
        f"Evaluate the following {len(batch)} job role(s).\n\n"
        f"First write the evaluations. Then call the {CALCULATE_TOOL} tool once with "
        f"the six block scores of every role (job_id = the N of its --- ROLE N --- "
        f"line). Do not calculate the composite score yourself.\n\n"
        f"Follow the Required Output Format and Multi-Role Output Protocol from the "
        f"system prompt EXACTLY. Begin each evaluation with the exact marker token "
        f"get_evaluated_role on its own line (all lowercase, underscores, no numbers "
        f"or symbols), including before the first block. Each block must begin with "
        f"### Identity. Put no text before the first get_evaluated_role and nothing "
        f"between blocks except the marker. Score every role, including any that "
        f"meet a deal-breaker (name it under Concerns).\n\n"
        + "\n\n".join(role_sections)
    )


async def _batch_calls(
    request: str,
    n: int,
    batch_num: int,
    client: AsyncOpenAI,
    settings: dict,
    run: dict,
    logger,
) -> tuple[str, dict[int, dict]]:
    """A batch's short tool loop. Returns (text, scored): the evaluation text of call 1
    and the calculate tool's results (job_id -> score) for the batch's n roles.

    At most MAX_BATCH_CALLS LLM calls. Call 1 writes the text and may not call the tool
    ("none"). Call 2 must call it with every role's block scores ("required"); call 3 is
    made only if the tool rejected or missed a role, for those. The tools list is sent
    every time, so it stays cached.
    """
    model = settings["model"]
    messages = [
        {"role": "system", "content": run["system_prompt"]},
        {"role": "user", "content": request},
    ]
    # The calculate tool's results for this batch: job_id -> score. Filled by the tool.
    scored: dict[int, dict] = {}
    registry = {CALCULATE_TOOL: {
        "function": lambda jobs: _calculate_score_tool(
            jobs, scored, n, settings["score_weights"], settings["thresholds"]),
        "label": "Calculating scores",
    }}

    raw = ""
    for call in range(1, MAX_BATCH_CALLS + 1):
        t1 = time.perf_counter()
        response = await client.chat.completions.create(
            model=model,
            max_tokens=2048 * n,
            messages=messages,
            tools=CALCULATE_TOOLS,
            tool_choice="none" if call == 1 else "required",
            extra_body={"session_id": run["session_id"]},
        )
        usage_tracker.record("Agent 1 - Evaluation", model, response.usage, time.perf_counter() - t1)
        logger.info(
            f"  <- Received batch {batch_num}/{run['total_batches']} call {call} from LLM "
            f"in {time.perf_counter() - t1:.1f}s ({_cache_note(response.usage)})"
        )
        message = response.choices[0].message
        messages.append(assistant_message(message))
        if call == 1:
            raw = (message.content or "").strip()
            messages.append({"role": "user", "content": (
                f"Now call the {CALCULATE_TOOL} tool once with the six block scores of "
                f"every role you evaluated, as your evaluations support them.")})
            continue
        tool_messages, tool_results = handle_tool_calls(message.tool_calls or [], registry)
        messages.extend(tool_messages)
        logger.info(f"  Batch {batch_num}/{run['total_batches']}: {CALCULATE_TOOL} has scored {len(scored)} of {n} roles")
        for _, data in tool_results:
            # The tool's own rejections, or {"error": ...} when the call itself failed.
            for problem in data.get("errors", [data.get("error")]):
                logger.warning(f"  Batch {batch_num}/{run['total_batches']}: {CALCULATE_TOOL}: {problem}")
        if len(scored) == n:
            break
    return raw, scored


def _batch_results(
    batch: list[tuple[int, dict]],
    raw: str,
    scored: dict[int, dict],
    settings: dict,
    run: dict,
    logger,
) -> list[dict]:
    """Each role's result from the batch's text and scores, in batch order.

    The text is split on the get_evaluated_role marker: role i of the batch has job_id i
    and the i-th block, to which Python adds the score lines from the tool's result. A
    role without a block or without a score gets an error instead (ranked last).
    """
    n = len(batch)
    # Split on the get_evaluated_role marker; blocks[0] is any preamble
    # (discarded). The surrounding [`*#\s]* tolerates stray backticks, bold
    # asterisks, heading hashes, or whitespace the model may add around it.
    blocks = re.split(r"[`*#\s]*get_evaluated_role[`*:\s]*", raw)
    evaluation_blocks = [b.strip() for b in blocks[1:] if b.strip()]

    # Save the verbatim response so it can be inspected if anything looks
    # wrong. Flags a mismatch when fewer blocks parsed than roles sent.
    _capture_raw_response(run["raw_stem"], batch, raw, len(evaluation_blocks), settings["model"], logger)

    results = []
    for job_id, (orig_idx, role) in enumerate(batch, 1):
        score = scored.get(job_id)
        if job_id > len(evaluation_blocks):
            error = f"Missing from batch response (got {len(evaluation_blocks)} of {n} blocks)"
        elif score is None:
            error = f"No valid score from the {CALCULATE_TOOL} tool"
        else:
            block = _add_score_lines(evaluation_blocks[job_id - 1], score, settings["score_weights"])
            results.append({**role, "role_num": orig_idx + 1, "evaluation_block": block,
                            "score": score, "error": None})
            continue
        logger.error(f"  Role {orig_idx+1:03d}: {error}")
        results.append({**role, "role_num": orig_idx + 1, "evaluation_block": None,
                        "score": None, "error": error})
    return results


async def _evaluate_batch_async(
    batch: list[tuple[int, dict]],
    batch_num: int,
    client: AsyncOpenAI,
    settings: dict,
    run: dict,
    logger,
) -> list[dict]:
    """Evaluate one batch of roles and return each role's result, in batch order.

    The roles are sent together, so the system prompt is sent once per batch instead of
    once per role. Three steps:
      1. _batch_request: the request, with every role's details;
      2. _batch_calls: the short tool loop (the evaluation text, then the scores);
      3. _batch_results: each role's evaluation with its score lines, or its error.
    If a call fails, every role in the batch gets that error (ranked last).

    settings is Agent 1's settings (from _read_settings: model, weights, thresholds).
    run is what every batch of the run shares (from _evaluate_batches_async: the raw
    file's stem, the session id, the system prompt and the number of batches).
    """
    n = len(batch)
    first, last = batch[0][0] + 1, batch[-1][0] + 1
    logger.info(
        f"  -> Sending batch {batch_num}/{run['total_batches']} to LLM: "
        f"{n} role(s) {first:03d}-{last:03d}"
    )
    for orig_idx, role in batch:
        logger.info(f"  Evaluating {orig_idx+1:03d}: {role['title']} at {role['company']}")

    request = _batch_request(batch)
    t0 = time.perf_counter()
    try:
        raw, scored = await _batch_calls(request, n, batch_num, client, settings, run, logger)
        return _batch_results(batch, raw, scored, settings, run, logger)
    except Exception as exc:
        logger.error(
            f"  xx Batch {batch_num}/{run['total_batches']} ({n} roles) failed "
            f"after {time.perf_counter() - t0:.1f}s: {exc}"
        )
        return [
            {**role, "role_num": orig_idx + 1, "evaluation_block": None, "score": None, "error": str(exc)}
            for orig_idx, role in batch
        ]


def _load_jobs(raw_path: Path, batch_size: int, logger) -> tuple[list[dict], list[list[int]]]:
    """Read every role in a raw file and put the unique ones into batches.

    Returns (jobs, batches): jobs is every role in file order; each batch lists the
    positions in jobs of up to batch_size unique roles. A role repeated in the file
    (same title and company) is in no batch: it gets a copy of the first one's result.
    """
    jobs = read_raw_file(raw_path)
    seen, unique = set(), []
    for i, role in enumerate(jobs):
        key = role_key(role["title"], role["company"])
        if key in seen:
            logger.info(f"  Within-file duplicate skipped {i+1:03d}: {role['title']} at {role['company']}")
        else:
            seen.add(key)
            unique.append(i)
    batches = [unique[j:j + batch_size] for j in range(0, len(unique), batch_size)]
    logger.info(f"  {raw_path.name}: {len(jobs)} roles, {len(jobs) - len(unique)} duplicate(s), "
                f"{len(batches)} batch(es) of up to {batch_size}")
    return jobs, batches


async def _evaluate_batches_async(
    raw_path: Path,
    jobs: list[dict],
    batches: list[list[int]],
    client: AsyncOpenAI,
    system_prompt: str,
    settings: dict,
    logger,
) -> list[dict]:
    """Evaluate the batches and return every role's result, in file order.

    Each batch is evaluated in its own short tool loop, up to evaluation_max_concurrency
    at once. Batch 1 is sent alone first: when it returns, the system prompt is in
    OpenRouter's prompt cache, so the remaining batches -- sent together after it --
    all read it at the cheaper cached price. Sending every batch at once let several of
    them pay to write the cache (docs/debug.md #13). A repeated role (in no batch) gets
    a copy of the first one's result.
    """
    semaphore = asyncio.Semaphore(settings["max_concurrency"])  # batches in flight at once
    results_map: dict[int, dict] = {}

    # One progress bar per file, measured in roles. Repeated roles need no API call,
    # so the bar starts past them, then advances in chunks as each batch returns.
    # Shows in the terminal and in the chat (see agents/progress.py); the terminal
    # bar switches itself off when output is not a terminal, so redirected logs stay clean.
    bar = Progress(total=len(jobs), desc=f"Evaluating {raw_path.name}", unit="role")
    bar.update(len(jobs) - sum(len(batch) for batch in batches), note=f"0/{len(batches)} batches")

    # What every batch of this run shares. The session id keeps every call of the run on
    # the same OpenRouter provider, so the system prompt cached by batch 1 is there to be read.
    run = {
        "raw_stem": raw_path.stem,
        "session_id": f"agent1_{raw_path.stem}",
        "system_prompt": system_prompt,
        "total_batches": len(batches),
    }
    logger.info(
        f"  Dispatching {len(batches)} batch(es) to the LLM: batch 1 first, then the "
        f"rest together (up to {settings['max_concurrency']} at once)"
    )

    async def send(k, batch):
        """Evaluate batch k (numbered from 1) once a place under the limit is free."""
        async with semaphore:
            return await _evaluate_batch_async(
                [(i, jobs[i]) for i in batch], k, client, settings, run, logger)

    done = 0

    def collect(batch_result_list):
        """Store one finished batch's results and advance the progress bar."""
        nonlocal done
        for result in batch_result_list:
            results_map[result["role_num"] - 1] = result
        done += 1
        bar.update(len(batch_result_list), note=f"{done}/{len(batches)} batches")

    # as_completed lets the bar advance as each batch finishes.
    collect(await send(1, batches[0]))
    for future in asyncio.as_completed([send(k, batch) for k, batch in enumerate(batches[1:], 2)]):
        collect(await future)
    bar.close()

    # Each repeated role copies the result of the first role with the same title and company.
    first_of: dict[str, int] = {}
    for i, role in enumerate(jobs):
        first = first_of.setdefault(role_key(role["title"], role["company"]), i)
        if i not in results_map:
            source = results_map[first]
            results_map[i] = {**role, "role_num": i + 1, "evaluation_block": source["evaluation_block"],
                              "score": source["score"], "error": source["error"]}

    return [results_map[i] for i in range(len(jobs))]


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def _parse_raw_filename(stem: str) -> tuple[str, str]:
    """Extract (date, run_number) from a raw filename stem.

    'search_2026-05-26_all_002' -> ('2026-05-26', '002')
    Falls back to today + '001' if the format is unexpected.
    """
    parts = stem.split("_")
    if len(parts) >= 4:
        return parts[1], parts[-1]
    return today_str(), "001"


def _write_evaluated_file(
    raw_path: Path,
    results: list[dict],
    thresholds: dict,
    logger,
) -> Path:
    """Write the full evaluated markdown file to jobs/evaluated/.

    Each role section is the evaluation block from the LLM followed by the
    original Raw Job Description from the raw file.
    """
    evaluated_dir = ROOT / "jobs" / "evaluated"
    evaluated_dir.mkdir(parents=True, exist_ok=True)

    out_path = evaluated_dir / (raw_path.stem + "_evaluated.md")
    raw_date, run_num = _parse_raw_filename(raw_path.stem)
    evaluated_at = now_sgt().strftime("%Y-%m-%d %H:%M")

    # Count evaluated roles by the calculate tool's label for the run metadata header
    ranks = [r["score"]["label"] if r["evaluation_block"] else "Error" for r in results]

    count_must    = ranks.count("Must Apply")
    count_strong  = ranks.count("Strong Fit")
    count_worth   = ranks.count("Worth Considering")
    count_low     = ranks.count("Low Priority")
    count_skip    = ranks.count("Skip")
    count_error   = ranks.count("Error")

    # Count Block G flags (Likely Ghost or Uncertain)
    ghost_re = re.compile(r"- Status: (?:Likely Ghost|Uncertain)", re.MULTILINE)
    count_ghost = sum(
        1 for r in results
        if r["evaluation_block"] and ghost_re.search(r["evaluation_block"])
    )

    bands = priority_bands(thresholds)
    lines = [
        f"# Evaluated Search -- {raw_date} -- Run {run_num}",
        "",
        "## Run Metadata",
        f"- Raw File: {raw_path.name}",
        f"- Evaluated: {evaluated_at} SGT",
        f"- Total Roles Evaluated: {len(results)}",
        f"- Must Apply ({bands['Must Apply']}): {count_must}",
        f"- Strong Fit ({bands['Strong Fit']}): {count_strong}",
        f"- Worth Considering ({bands['Worth Considering']}): {count_worth}",
        f"- Low Priority ({bands['Low Priority']}): {count_low}",
        f"- Skip ({bands['Skip']}): {count_skip}",
        f"- Ghost Job Flags: {count_ghost}",
    ]
    if count_error:
        lines.append(f"- Evaluation Errors: {count_error}")
    lines += ["", "---", ""]

    for r in results:
        role_num = r["role_num"]
        lines.append(f"## Role {role_num:03d}")
        lines.append("")

        if r["evaluation_block"]:
            lines.append(r["evaluation_block"])
            lines.append("")
            lines.append("### Raw Job Description")
            lines.append(r.get("description", ""))
        else:
            # Evaluation API call failed -- write a stub so the file is complete
            lines += [
                "### Identity",
                f"- Title: {r['title']}",
                f"- Company: {r['company']}",
                f"- Location: {r['location']}",
                f"- Date Posted: {r['date_posted']}",
                f"- Source: {r['source']}",
                f"- URL: {r['url']}",
                "",
                "### Evaluation Error",
                f"Evaluation failed: {r['error']}",
                "",
                "### Raw Job Description",
                r.get("description", ""),
            ]

        lines += ["", "---", ""]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"  Written: {out_path.name}")
    return out_path


# ---------------------------------------------------------------------------
# Settings and the evaluation steps (used by the agent's tools and the command line)
# ---------------------------------------------------------------------------

def _read_settings(logger) -> dict:
    """Agent 1's settings for one run, read now so config and profile edits apply
    without restarting the app.

    Raises ValueError, before any LLM call, if the block weights do not add up to 1.0
    or a profile file Agent 1 reads is missing.
    """
    score_weights = load_config("score_weights.json")
    try:
        check_weights(score_weights)
        check_inputs()
    except ValueError as exc:
        logger.error(str(exc))
        raise
    return {
        "model": load_config("agent_models.json")["agent1_evaluation"],
        "score_weights": score_weights,
        "thresholds": load_config("thresholds.json"),
        "batch_size": int(score_weights.get("evaluation_batch_size", DEFAULT_BATCH_SIZE)),
        "max_concurrency": int(score_weights.get("evaluation_max_concurrency", DEFAULT_MAX_CONCURRENCY)),
    }


def _evaluate(raw_path: Path, jobs: list[dict], batches: list[list[int]], settings: dict, logger) -> list[dict]:
    """Build the system prompt, open one OpenRouter client and evaluate the batches."""
    system_prompt = _build_system_prompt(settings["score_weights"], settings["thresholds"], load_setup())
    logger.info(f"Evaluating: {raw_path.name} (model {settings['model']}, batch size {settings['batch_size']})")

    async def run():
        async with async_client() as client:
            return await _evaluate_batches_async(raw_path, jobs, batches, client, system_prompt, settings, logger)

    return asyncio.run(run())


def evaluate_jobs(raw_file_path: str | Path) -> Path | None:
    """Evaluate every role in a raw search file and write the evaluated file, without the agent.

    The same two steps as Agent 1's tools, run directly with no turns of Agent 1's own
    model: for the command line and scripts. Writes jobs/evaluated/{stem}_evaluated.md
    (the format utils.read_evaluated_file parses) and returns its Path. Returns None if
    the raw file has no roles.
    """
    raw_path = Path(raw_file_path)
    logger = get_logger("agent1_evaluation")
    settings = _read_settings(logger)
    jobs, batches = _load_jobs(raw_path, settings["batch_size"], logger)
    if not jobs:
        return None
    results = _evaluate(raw_path, jobs, batches, settings, logger)
    return _write_evaluated_file(raw_path, results, settings["thresholds"], logger)


# ---------------------------------------------------------------------------
# Agent 1's tools (plain Python; the job text stays in the run state)
# ---------------------------------------------------------------------------

LOAD_TOOL = "_load_jobs_tool"
EVALUATE_TOOL = "_evaluate_jobs_tool"


def _load_jobs_tool(state: RunState, settings: dict) -> dict:
    """Read the latest raw file, set repeated roles aside and put the rest into batches.

    Keeps every role and the batches in the run state (state.jobs, state.job_batches)
    for _evaluate_jobs_tool. Returns only the counts, never the job text:
      {"status": "ok", "jobs", "duplicates", "to_evaluate", "batches", "batch_size"}
    or {"status": "error", "error": ...} if no jobs were fetched or the file has none.
    """
    if state.raw_file is None:
        return {"status": "error", "error": "No jobs have been fetched yet. Fetch jobs first."}
    jobs, batches = _load_jobs(Path(state.raw_file), settings["batch_size"], get_logger("agent1_evaluation"))
    if not jobs:
        return {"status": "error", "error": "The fetched file had no roles to evaluate."}
    state.jobs, state.job_batches = jobs, batches
    to_evaluate = sum(len(batch) for batch in batches)
    return {"status": "ok", "jobs": len(jobs), "duplicates": len(jobs) - to_evaluate,
            "to_evaluate": to_evaluate, "batches": len(batches), "batch_size": settings["batch_size"]}


def _evaluate_jobs_tool(state: RunState, settings: dict) -> dict:
    """Evaluate the loaded batches, write the evaluated file and store its roles.

    Batch 1 is sent alone, then the rest in parallel (_evaluate_batches_async). Stores
    the evaluated file and its roles in the run state for Agent 2, and clears the
    earlier ranking until Agent 2 runs again. Returns the counts:
      {"status": "ok", "evaluated_file", "total", "scored", "not_scored"}
    The status is "error" (with an "error" message) if no jobs are loaded, or if no
    role got a score.
    """
    if not state.job_batches:
        return {"status": "error", "error": f"No jobs are loaded. Call {LOAD_TOOL} first."}
    logger = get_logger("agent1_evaluation")
    raw_path = Path(state.raw_file)
    results = _evaluate(raw_path, state.jobs, state.job_batches, settings, logger)
    # The batches are used up: a second call cannot send them to the LLM again.
    state.jobs, state.job_batches = [], []
    evaluated = _write_evaluated_file(raw_path, results, settings["thresholds"], logger)

    state.evaluated_file = evaluated
    state.evaluated_roles = read_evaluated_file(evaluated)
    state.ranking, state.top_roles, state.report_file = [], [], None
    total = len(state.evaluated_roles)
    scored = sum(1 for role in state.evaluated_roles if role.get("composite_score") is not None)
    logger.info(f"Evaluated {scored}/{total} -> {rel_path(evaluated)}")
    counts = {"status": "ok", "evaluated_file": rel_path(evaluated), "total": total,
              "scored": scored, "not_scored": total - scored}
    if not scored:
        first_error = next(r["error"] for r in results if r["error"])
        return {**counts, "status": "error", "error": f"No role got a score. The first error: {first_error}"}
    return counts


# ---------------------------------------------------------------------------
# Agent 1 (its own model, prompt, history and tool registry)
# ---------------------------------------------------------------------------

AGENT_NAME = "Agent 1 - Evaluation"  # the name its LLM calls are recorded under

# Agent 1's own turns at most (the loop cap): load, evaluate, report, and one spare
# turn, for example when a tool was called in the wrong order.
MAX_AGENT_TURNS = 4

AGENT_SYSTEM_PROMPT = f"""You are the evaluation agent. You evaluate the latest fetched \
jobs by calling your two tools, one at a time, in this order:
1. {LOAD_TOOL}: reads the raw jobs file, sets repeated roles aside and puts the jobs \
into batches. Returns only the counts.
2. {EVALUATE_TOOL}: scores every loaded job against the candidate's profile and CV and \
writes the evaluated file. Returns the counts. Call it only after {LOAD_TOOL} returned \
status "ok".
You never see the jobs. Do not score, rank or describe them yourself.

After {EVALUATE_TOOL} returns, report its result in exactly this form:
Evaluated <total> roles: <scored> scored, <not_scored> without a score. File: <evaluated_file>

If a tool returns an error, say what went wrong in one line instead. Do not add facts \
not in the tool results. No emojis."""

AGENT_TOOLS = [
    {"type": "function", "function": {
        "name": LOAD_TOOL,
        "description": ("Read the latest raw jobs file, set repeated roles aside and put the jobs "
                        "into batches. Returns the counts. Takes no arguments."),
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": EVALUATE_TOOL,
        "description": ("Score every loaded job against the candidate's profile and CV, write the "
                        "evaluated file, and return the counts. Call it after the load tool. "
                        "Takes no arguments."),
        "parameters": {"type": "object", "properties": {}},
    }},
]


def run_agent_1(state: RunState, client) -> dict:
    """Run Agent 1 on the latest raw file and return its report for the orchestrator.

    The settings are checked first, so a wrong weights file or a missing profile file
    costs no LLM call. Then Agent 1's model takes turns (agent_runtime.run_sub_agent, at
    most MAX_AGENT_TURNS): turn 1 must call a tool; once the jobs have been evaluated, or
    on the last turn, it may not call a tool, so it writes its report and the batches are
    never sent twice. Python, not the model, decides the status: "ok" only if _evaluate_jobs_tool returned
    "ok". The model is read from config/agent_models.json on every run, so a change on
    the Agent models tab applies without a restart.

    Returns the evaluate tool's counts plus {"status": "ok" or "error", "report": Agent
    1's text}. On "error" there is also an "error" message, and the orchestrator must
    not call Agent 2.
    """
    logger = get_logger("agent1_evaluation")
    try:
        settings = _read_settings(logger)
    except ValueError as exc:
        return {"status": "error", "error": str(exc), "report": ""}

    state.jobs, state.job_batches = [], []  # this run loads its own jobs
    # The tools take no arguments; any the model sends are ignored.
    registry = {
        LOAD_TOOL: {"function": lambda **_: _load_jobs_tool(state, settings), "label": "Loading the jobs"},
        EVALUATE_TOOL: {"function": lambda **_: _evaluate_jobs_tool(state, settings), "label": "Evaluating the jobs"},
    }
    report, results = run_sub_agent(
        client, settings["model"], AGENT_SYSTEM_PROMPT, AGENT_TOOLS, registry,
        "Evaluate the jobs in the latest raw file.", agent=AGENT_NAME, max_turns=MAX_AGENT_TURNS,
        done=lambda results: "evaluated_file" in results.get(EVALUATE_TOOL, {}), logger=logger)

    evaluation = results.get(EVALUATE_TOOL, {})
    if evaluation.get("status") == "ok":
        return {**evaluation, "report": report}
    error = (results.get(LOAD_TOOL, {}).get("error") or evaluation.get("error")
             or "Agent 1 did not evaluate the jobs. Please try again.")
    return {**evaluation, "status": "error", "error": error, "report": report}


def main() -> None:
    """CLI wrapper so Agent 1 can be run standalone for testing."""
    parser = argparse.ArgumentParser(
        description="Agent 1: evaluate a raw job file against the candidate's setup, profile and CV"
    )
    parser.add_argument("--file", required=True, help="Path to a raw file in jobs/raw/")
    args = parser.parse_args()
    out = evaluate_jobs(args.file)
    print(f"Evaluated file: {out}" if out else "No roles to evaluate.")


if __name__ == "__main__":
    main()
