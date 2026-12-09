"""
agent2_ranking.py -- Agent 2: ranking + report.

Agent 2 is an agent of its own. The orchestrator's chat model starts it by calling
run_agent_2 and passes no job data. Agent 2 has its own system prompt, its own message
history and exactly one tool:

  _rank_and_report_tool  Plain Python, no LLM call. Reads the roles Agent 1 scored from
                         the run state, ranks them with rank_roles(), writes the daily
                         report to jobs/reports/, and stores the full ranking and the
                         top N in the run state for Agent 3.

Agent 2's model must call that tool on its first turn (tool_choice "required"). On its
second turn it reads the tool's short summary and writes a report of a few lines. It
never sees the job list and never ranks or scores anything itself: the order comes
only from rank_roles(), so the same file always gives the same order.

Design notes:
- rank_roles() sorts by Agent 1's composite score, highest first, and settles exact
  score ties by ghost flag, employer tier, then posting date.
- Scores are only read, never changed. Roles without a score are ranked last, listed
  under "Low Priority and Skip" in the report, and never in the top N.
- Until 2026-12-01 the order came from an LLM call; it was replaced because it took
  1-3 minutes and barely changed the score order (docs/PLAN.md, Step 4).

The report format follows the daily report of the original standalone evaluation
script (removed 2026-12-04; see git history).

Standalone usage (for testing; runs the tool only, no LLM call):
    python agents/agent2_ranking.py --file jobs/evaluated/search_2026-06-01_..._evaluated.md
"""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

# Add project root to sys.path so `from agents.utils import ...` works when this
# script is invoked directly (python agents/agent2_ranking.py).
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.agent_runtime import run_sub_agent  # noqa: E402
from agents.utils import (  # noqa: E402
    ROOT,
    RunState,
    get_logger,
    load_config,
    next_file_number,
    priority_bands,
    priority_rank,
    read_evaluated_file,
    rel_path,
    today_str,
)

REPORTS_DIR = ROOT / "jobs" / "reports"


# ---------------------------------------------------------------------------
# Ranking (plain Python)
# ---------------------------------------------------------------------------

# Block G statuses that push a role below an equally scored verified role.
GHOST_FLAGS = ("Likely Ghost", "Uncertain")


def _tier_number(tier: str) -> int:
    """'Tier 1' -> 1, 'Tier 2 (Cloud/Infrastructure Tech)' -> 2; Unknown/blank -> 9."""
    match = re.match(r"Tier\s*(\d)", tier or "")
    return int(match.group(1)) if match else 9


def _posted_day(date_posted: str) -> int:
    """Posting date as a sortable day number; 0 if missing or not YYYY-MM-DD."""
    try:
        return date.fromisoformat(str(date_posted)[:10]).toordinal()
    except ValueError:
        return 0


def rank_roles(roles: list[dict]) -> list[int]:
    """Return the role ids (1-based positions in the evaluated file), best first.

    Sort order:
      1. composite score, highest first; unscored roles go last
      2. on an exact score tie: verified before ghost-flagged (Uncertain / Likely Ghost)
      3. then employer tier: Tier 1 first, Unknown last
      4. then posting date: newest first, Unknown last
    Roles equal on all four keep their order in the file.
    """
    def sort_key(role_id: int) -> tuple:
        role = roles[role_id - 1]
        score = role.get("composite_score")
        return (
            score is None,
            -round(score or 0, 2),  # 2 decimals, as shown in the report
            role.get("block_g_status") in GHOST_FLAGS,
            _tier_number(role.get("employer_tier")),
            -_posted_day(role.get("date_posted")),
        )

    return sorted(range(1, len(roles) + 1), key=sort_key)


def _top_roles(ranked_roles: list[dict], n: int) -> list[dict]:
    """The first n ranked roles that have a score. An unscored role is never in the top N."""
    return [role for role in ranked_roles if role.get("composite_score") is not None][:n]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _first_sentence(summary: str) -> str:
    """The summary's first sentence, or "" if there is no summary.

    The sentence ends at the first full stop followed by a space or the end of the text,
    so a decimal point such as "2.85" does not cut it short (docs/debug.md #51). A summary
    with no full stop is used whole, with one added.
    """
    summary = summary.strip()
    if not summary:
        return ""
    match = re.search(r"\.(?=\s|$)", summary)
    return summary[:match.end()] if match else summary + "."


def _role_entry(rank_num: int, role: dict) -> list[str]:
    """One role's lines in the report. First sentence of the summary is the hook."""
    score = role.get("composite_score") or 0
    first_sentence = _first_sentence(role.get("assessment_summary", ""))
    role_no = role.get("role_number")
    origin = f"  (Role {role_no:03d})" if role_no else ""
    return [
        f"### {rank_num}. {role.get('title', '')} -- {role.get('company', '')}{origin}",
        f"- Score: {score:.2f} | Posted: {role.get('date_posted', 'Unknown')} | Source: {role.get('source', '')}",
        f"- {first_sentence}",
        f"- URL: {role.get('url', '')}",
        "",
    ]


def _write_report(ranked_roles: list[dict], thresholds: dict, logger) -> Path:
    """Write the ranked report to jobs/reports/report_YYYY-MM-DD_NNN.md.

    NNN is the day's next number, so a second evaluation on the same day never replaces
    the first one's report (docs/debug.md #56).

    ranked_roles is already in rank order; bucketing into priority bands
    preserves that order within each band.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    today = today_str()
    number = next_file_number(REPORTS_DIR, f"report_{today}_")
    report_path = REPORTS_DIR / f"report_{today}_{number:03d}.md"

    def score_of(role: dict) -> float:
        return role.get("composite_score") or 0

    must_apply = [r for r in ranked_roles if score_of(r) >= thresholds["must_apply"]]
    strong_fit = [r for r in ranked_roles if thresholds["strong_fit"] <= score_of(r) < thresholds["must_apply"]]
    worth = [r for r in ranked_roles if thresholds["worth_considering"] <= score_of(r) < thresholds["strong_fit"]]
    low_and_skip = [r for r in ranked_roles if score_of(r) < thresholds["worth_considering"]]
    ghost_flags = [r for r in ranked_roles if r.get("block_g_status") in GHOST_FLAGS]

    bands = priority_bands(thresholds)
    lines = [
        f"# Job Search Report -- {today}",
        "",
        "## Executive Summary",
        f"- Roles ranked: {len(ranked_roles)}",
        f"- Must Apply ({bands['Must Apply']}): {len(must_apply)}",
        f"- Strong Fit ({bands['Strong Fit']}): {len(strong_fit)}",
        f"- Worth Considering ({bands['Worth Considering']}): {len(worth)}",
        f"- Low Priority / Skip: {len(low_and_skip)}",
        f"- Ghost Job Flags: {len(ghost_flags)}",
        "",
        "---",
        "",
    ]

    sections = [
        ("Must Apply -- Act Today", must_apply),
        ("Strong Fit", strong_fit),
        ("Worth Considering", worth),
        ("Low Priority and Skip", low_and_skip),
    ]
    for heading, roles in sections:
        if not roles:
            continue
        lines.append(f"## {heading}")
        lines.append("")
        for i, role in enumerate(roles, 1):
            lines.extend(_role_entry(i, role))
        lines += ["---", ""]

    if ghost_flags:
        lines.append("## Ghost Job Flags")
        lines.append("")
        for role in ghost_flags:
            role_no = role.get("role_number")
            origin = f"(Role {role_no:03d}) " if role_no else ""
            lines.append(
                f"- {origin}{role.get('title', '')} -- {role.get('company', '')} "
                f"| {role.get('block_g_status', '')} "
                f"| {role.get('block_g_signals', '')} "
                f"| {role.get('url', '')}"
            )
        lines += ["", "---", ""]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Report written: {report_path.name}")
    return report_path


# ---------------------------------------------------------------------------
# Agent 2's tool (plain Python, no LLM call)
# ---------------------------------------------------------------------------

def _rank_and_report_tool(state: RunState) -> dict:
    """Rank Agent 1's roles, write the report, and store the ranking in the run state.

    Reads the roles from state.evaluated_roles, never from LLM text. Stores:
      state.ranking      every role, best first: {"rank", "id", "company", "title",
                         "score", "action"}; id = the role's position in the evaluated file
      state.top_roles    the full role dicts of the top N, for Agent 3
      state.report_file  the report's path

    Returns a short summary for Agent 2's model, never the full job list:
      {"status": "ok", "report_file", "total", "ranked", "excluded",
       "top_n": [{"rank", "id", "title", "company", "score"}, ...]}
    where ranked counts the roles with a score and excluded the roles without one
    (ranked last, never in the top N). With no evaluated jobs it returns
    {"status": "error", "error": ...} and changes nothing.
    """
    roles = state.evaluated_roles
    if not roles:
        return {"status": "error", "error": "There are no evaluated jobs to rank. Evaluate the fetched jobs first."}

    logger = get_logger("agent2_ranking")
    thresholds = load_config("thresholds.json")
    top_n = int(thresholds.get("top_n", 3))

    order = rank_roles(roles)
    # Every ranked id must be one of Agent 1's roles, each exactly once.
    if sorted(order) != list(range(1, len(roles) + 1)):
        raise ValueError("The ranking does not match Agent 1's roles: a role is missing, repeated or unknown.")

    # Copies, so Agent 1's roles stay exactly as they were. role_number is the role's
    # position in the evaluated file ("## Role NNN"), shown in the report headings.
    ranked_roles = [{**roles[role_id - 1], "role_number": role_id} for role_id in order]
    report_path = _write_report(ranked_roles, thresholds, logger)

    ranking = []
    for rank_num, role in enumerate(ranked_roles, 1):
        score = role.get("composite_score")
        ranking.append({
            "rank": rank_num,
            "id": role["role_number"],
            "company": role.get("company", ""),
            "title": role.get("title", ""),
            "score": round(score, 2) if score is not None else None,
            "action": role.get("priority_rank") or priority_rank(score or 0, thresholds),
        })

    top_roles = _top_roles(ranked_roles, top_n)
    state.ranking = ranking
    state.top_roles = top_roles
    state.report_file = rel_path(report_path)

    excluded = sum(1 for role in roles if role.get("composite_score") is None)
    logger.info(f"Ranked {len(roles)} role(s) by score ({excluded} without a score, ranked last)")
    return {
        "status": "ok",
        "report_file": state.report_file,
        "total": len(roles),
        "ranked": len(roles) - excluded,
        "excluded": excluded,
        # The top roles are the first rows of the ranking (unscored roles are last).
        "top_n": [
            {key: row[key] for key in ("rank", "id", "title", "company", "score")}
            for row in ranking[:len(top_roles)]
        ],
    }


# ---------------------------------------------------------------------------
# Agent 2 (its own model, prompt, history and tool registry)
# ---------------------------------------------------------------------------

AGENT_NAME = "Agent 2 - Ranking"  # the name its LLM calls are recorded under
TOOL_NAME = "_rank_and_report_tool"

# Agent 2's own turns at most (the loop cap): call the tool, then report its result.
MAX_AGENT_TURNS = 2

SYSTEM_PROMPT = """You are the ranking agent. When asked to rank, call \
_rank_and_report_tool exactly once. Do not rank, reorder or change scores yourself. \
After the tool returns, report its result in exactly this form, one line per top role:

Ranked <total> roles (<excluded> without a score). Report: <report_file>
Top <number of top roles>:
<rank>. <title> -- <company> (<score>)

If the tool returns an error, say what went wrong in one line instead. Do not add \
facts not in the tool result. No emojis."""

TOOLS = [{
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Rank the roles Agent 1 scored, highest score first, write the daily report, "
            "and return a short summary: the counts, the report file and the top N roles. "
            "Takes no arguments."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}]


def run_agent_2(state: RunState, client) -> dict:
    """Run Agent 2 and return its report for the orchestrator.

    At most two turns (agent_runtime.run_sub_agent, MAX_AGENT_TURNS):
      1. Agent 2's model must call _rank_and_report_tool (tool_choice "required").
         The tool runs in Python; its summary is added to Agent 2's history.
      2. The model reads that summary and writes a short report (tool_choice "none",
         so it cannot call the tool again).

    The model is read from config/agent_models.json on every run, so a change on the
    Agent models tab applies without a restart.

    Returns the tool's summary plus {"status": "ok" or "error", "report": Agent 2's
    text}. On "error" there is also an "error" message, and the orchestrator must not
    call Agent 3.
    """
    model = load_config("agent_models.json")["agent2_ranking"]
    # The tool takes no arguments; any the model sends are ignored.
    registry = {TOOL_NAME: {"function": lambda **_: _rank_and_report_tool(state), "label": "Ranking"}}
    report, results = run_sub_agent(
        client, model, SYSTEM_PROMPT, TOOLS, registry,
        "Rank the evaluated roles and write the report.", agent=AGENT_NAME,
        max_turns=MAX_AGENT_TURNS, done=lambda results: TOOL_NAME in results,
        logger=get_logger("agent2_ranking"))

    summary = results.get(TOOL_NAME)  # a tool that raised gives {"error": ...}
    if summary is None:
        return {"status": "error", "error": "Agent 2 did not run the ranking tool. Please try again.",
                "report": report}
    status = "ok" if summary.get("status") == "ok" else "error"
    return {**summary, "status": status, "report": report}


def main() -> None:
    """CLI wrapper so the ranking can be run standalone for testing (no LLM call)."""
    parser = argparse.ArgumentParser(
        description="Agent 2's ranking tool: rank an evaluated job file and write the daily report"
    )
    parser.add_argument("--file", required=True, help="Path to an evaluated file in jobs/evaluated/")
    args = parser.parse_args()

    state = RunState(evaluated_file=Path(args.file), evaluated_roles=read_evaluated_file(args.file))
    result = _rank_and_report_tool(state)
    if result["status"] != "ok":
        print(result["error"])
        return
    print(f"Report: {result['report_file']}")
    print(f"Ranked {result['total']} roles ({result['excluded']} without a score). Top {len(result['top_n'])}:")
    for row in result["top_n"]:
        print(f"  {row['rank']}. {row['company']} -- {row['title']} ({row['score']})")


if __name__ == "__main__":
    main()
