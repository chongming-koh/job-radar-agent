"""
orchestrator.py -- The core surface the UI talks to.

This is the object a UI (ui_streamlit.py or any future ui_*.py) talks to for the
chat and the pipeline. (The UI's settings screens also call settings.py,
profile_drafter.py and search_suggester.py directly.) It owns the conversation
history, the tool registry, the system prompt and the pipeline state, and exposes
these methods:

  send_message(text)  -> yields framework-neutral events (status/message/result, plus
                         progress events while a tool runs, then one usage event with
                         the message's total LLM time and cost)
  run_discovery(sources=None) -> {"raw_file": str, "role_count": int}   (direct, no LLM)
  load_raw_file(path) -> {"raw_file", "role_count"} or {"error"}       (direct, no LLM)
  get_ranking()       -> list[dict]  (Agent 2's ranking table rows, best first)
  get_artifact(path)  -> str   (full text of a report/draft for the UI to render)

It never imports any UI library: dependency arrows point UI -> core only. All
file I/O and parsing live here (and in utils/discovery/the agents), never in the UI.

Pipeline (Step 6). The agents are wired as tools the orchestrator LLM calls:
  - run_discovery        (you trigger: "fetch jobs")        -> Group 1
  - run_agent_1          (you trigger: "evaluate them")     -> Agent 1 (its own LLM and tools)
  - run_agent_2          (AUTO, after an ok evaluation)     -> Agent 2 (its own LLM and tool)
  - run_agent_3          (AUTO after ranking: top-N LinkedIn; on demand: any role and
                          draft)                            -> Agent 3 (its own LLM and tools)

The orchestrator keeps the latest raw file, evaluated roles, ranking and top N in a
RunState, so each tool defaults to "the latest" and the LLM never shuttles file
paths or job data. The
on-demand outreach loop is just the ongoing chat: the user names a role by its
number in the ranking table and asks for a cover letter, CV, or LinkedIn message.
"""

import shutil
from pathlib import Path

from agents.utils import (
    ROOT,
    RunState,
    get_logger,
    load_config,
    read_raw_file,
    rel_path,
)
from agents import usage_tracker
from agents.llm_client import LLMClient
from agents.agent_runtime import run_agent
from agents.discovery import SOURCES, run_discovery as _discovery_run
from agents.agent1_evaluation import run_agent_1 as _run_agent_1
from agents.agent2_ranking import run_agent_2 as _run_agent_2
from agents.agent3_outreach import CONTACT_TYPES, DRAFT_NAMES, run_agent_3 as _run_agent_3

# The system prompt is the main control surface in a no-framework design, so it
# states the agent's role, lists its tools, and spells out the flow -- including
# the steps that run automatically. The tools are also described as JSON schemas
# below; repeating them here raises the chance the model calls them correctly.
SYSTEM_PROMPT = """You are CareerBuddy, an assistant that helps a job seeker run a \
job search. You do the work by calling tools, never by inventing results yourself.

Your tools, in pipeline order:
- run_discovery: fetch fresh job postings, filter and de-duplicate them, and save \
them to a raw markdown file. Call it when the user asks to fetch, find, search for, or \
refresh jobs. Optional argument: sources, a list naming which job sites to use. Leave \
it out to use every configured source (the default for a plain "fetch jobs"). When the \
user names a site, pass it: "MyCareersFuture" or "careerfuture" -> mycareersfuture; \
"Indeed" or "JobSpy" -> jobspy; "Google" or "Serper" -> serper. If they name two, \
pass both in ONE call so there is a single raw file.
- run_agent_1: start Agent 1, the evaluation agent. It scores every role in the most \
recently fetched jobs against the candidate profile, saves an evaluated file, and \
returns its short report with a status ("ok" or "error"). Call it when the user asks to \
evaluate or score the jobs. Takes no arguments: Agent 1 reads the jobs itself, so never \
pass job data.
- run_agent_2: start Agent 2, the ranking agent. It ranks the scored roles, writes \
the daily report, and returns its short report with a status ("ok" or "error"). Takes \
no arguments: Agent 2 reads the scores itself, so never pass job data.
- run_agent_3: start Agent 3, the outreach agent. It drafts LinkedIn messages, cover \
letters and CVs, saves them, and returns its short report, the file paths and a status \
("ok" or "error"; an error names each draft not made). Pass only what the user asked \
for, never job data: selection (the role's number in the ranking table), artifacts (any \
of "linkedin", "cover", "cv") and contact_type for LinkedIn ("recruiter", \
"hiring-manager", "peer", "interviewer"). With no selection it drafts a LinkedIn \
message for each of the top-N roles (N comes from config).

How to run the pipeline:
1. When the user asks to fetch jobs, call run_discovery (with sources only if they \
named a site), then tell them how many roles were saved.
2. When the user asks to evaluate, call run_agent_1. If its status is "error", do NOT \
call run_agent_2; tell the user what went wrong. If its status is "ok", you MUST \
continue automatically WITHOUT waiting for the user: call run_agent_2. If run_agent_2's \
status is "ok", call run_agent_3 with no arguments. If its status is "error", do NOT \
call run_agent_3; tell the user what went wrong. After those finish, give a short \
summary of the top roles (from Agent 2's report) and say which LinkedIn messages were \
drafted (from Agent 3's result), then ask whether they want a cover letter or CV for \
any of those, or outreach for another role.
3. On request, call run_agent_3 with the chosen role number as selection. If the user \
does not say which drafts, leave artifacts out (Agent 3 then drafts all three). Pass \
the contact type they name for the LinkedIn message; otherwise leave it out \
(recruiter). If its status is "error", tell the user which drafts were not made.

Rules: never invent jobs, scores, counts, or file paths -- only report what the tools \
return. If a tool returns an error (for example, evaluating before any jobs were \
fetched), tell the user plainly what to do next. Keep replies short and plain. No emojis."""


def _schema(name, description, properties=None, required=None):
    """Build one OpenAI-compatible function tool schema."""
    params = {"type": "object", "properties": properties or {}}
    if required:
        params["required"] = required
    return {"type": "function", "function": {"name": name, "description": description, "parameters": params}}


TOOL_SCHEMAS = [
    _schema(
        "run_discovery",
        "Fetch fresh job postings, filter, de-duplicate, and save them to a raw "
        "markdown file. Returns the saved file path and the number of roles found. "
        "Uses every configured source unless `sources` is given.",
        properties={
            "sources": {
                "type": "array",
                "items": {"type": "string", "enum": list(SOURCES)},
                "description": (
                    "Only fetch from these sources: mycareersfuture = MyCareersFuture "
                    "(Singapore government job portal), jobspy = Indeed, serper = Google "
                    "search (needs an API key). Omit to use every configured source."
                ),
            },
        },
    ),
    _schema(
        "run_agent_1",
        "Start Agent 1, the evaluation agent. It scores every role in the most recently "
        "fetched raw file against the candidate profile, saves an evaluated file, and "
        "returns its short report (counts, evaluated file) with a status: ok or error. On "
        "error, do not run Agent 2. Takes no arguments; never pass job data.",
    ),
    _schema(
        "run_agent_2",
        "Start Agent 2, the ranking agent. It ranks the scored roles from the latest "
        "evaluation, writes the daily report, and returns its short report (counts, report "
        "file, top roles) with a status: ok or error. On error, do not draft outreach. "
        "Takes no arguments; never pass job data.",
    ),
    _schema(
        "run_agent_3",
        "Start Agent 3, the outreach agent. It drafts LinkedIn messages, cover letters and "
        "CVs, saves them, and returns its short report, the file paths and a status: ok or "
        "error (naming each draft not made). Pass only what the user asked for, never job "
        "data. With no selection: a LinkedIn message for each top-N role.",
        properties={
            "selection": {
                "type": "integer",
                "description": "The role's number as shown in the ranking table. Omit for the top-N roles.",
            },
            "artifacts": {
                "type": "array",
                "items": {"type": "string", "enum": list(DRAFT_NAMES)},
                "description": "Which drafts to make. Omit for the default: all three for a chosen "
                               "role, a LinkedIn message for the top-N roles.",
            },
            "contact_type": {
                "type": "string",
                "enum": list(CONTACT_TYPES),
                "description": "Contact type for the LinkedIn message (default recruiter).",
            },
        },
    ),
]


class Orchestrator:
    """Framework-neutral core the UI drives. One instance per running app."""

    def __init__(self):
        self.logger = get_logger("orchestrator")
        self.client = LLMClient()
        self.history = []  # rolling conversation; system prompt is not stored here

        # Pipeline state -- the "latest" each tool defaults to, so the LLM never
        # has to pass file paths or job data between stages.
        self.state = RunState()

        # name -> {function, label}; the LLM-callable tools for this agent.
        self.registry = {
            "run_discovery": {"function": self._run_discovery_tool, "label": "Fetching jobs"},
            "run_agent_1": {"function": self._run_agent_1_tool, "label": "Agent 1 is evaluating the roles"},
            "run_agent_2": {"function": self._run_agent_2_tool, "label": "Agent 2 is ranking and writing the report"},
            "run_agent_3": {"function": self._run_agent_3_tool, "label": "Agent 3 is drafting"},
        }
        self.tools = TOOL_SCHEMAS

    # -- Tool implementations -------------------------------------------------

    def _run_discovery_tool(self, sources=None):
        """Run the discovery pipeline and return a small summary dict.

        sources: optional list of source names (see SOURCES). None runs every
        source switched on in config/discovery_settings.json; naming sources runs
        exactly those, whatever their switch says. An unknown name raises.
        """
        path = _discovery_run(sources=sources)
        self.state.raw_file = path
        role_count = len(read_raw_file(path))
        self.logger.info(f"Discovery: {role_count} roles -> {rel_path(path)}")
        return {"raw_file": rel_path(path), "role_count": role_count}

    def _run_agent_1_tool(self):
        """Start Agent 1 (evaluation). It loads the latest raw file from the run state,
        evaluates it and stores the evaluated roles there; only its short report comes back."""
        return _run_agent_1(self.state, self.client)

    def _run_agent_2_tool(self):
        """Start Agent 2 (ranking). It reads Agent 1's roles from the run state and
        stores the ranking and the top N there; only its short report comes back."""
        return _run_agent_2(self.state, self.client)

    def _run_agent_3_tool(self, selection=None, artifacts=None, contact_type=None):
        """Start Agent 3 (outreach) with what the user asked for. It reads the roles from
        the run state; only its short report and the draft file paths come back."""
        return _run_agent_3(self.state, self.client, selection, artifacts, contact_type)

    # -- Orchestrator surface (what the UI calls) -----------------------------

    def send_message(self, text):
        """User typed something. Run the agent loop, yielding events.

        Every LLM call made while handling this message (by any agent) is one
        usage run; a final {"type": "usage", "data": ...} event carries its total
        LLM time and cost (see usage_tracker.current_run) for the UI to show.
        """
        usage_tracker.start_run()
        self.history.append({"role": "user", "content": text})
        # Read per message (not once at startup) so a model change applies
        # without restarting the app.
        model = load_config("agent_models.json")["orchestrator"]
        yield from run_agent(
            self.client, model, SYSTEM_PROMPT, self.history, self.tools, self.registry,
            agent="Orchestrator",
        )
        yield {"type": "usage", "data": usage_tracker.current_run()}

    def run_discovery(self, sources=None):
        """Direct (no-LLM) fetch. Kept on the surface per the UI/core contract.

        Records the outcome in history so a later chat turn ("evaluate them")
        has context, then returns the summary for the UI to render.
        """
        result = self._run_discovery_tool(sources)
        self.history.append(
            {
                "role": "assistant",
                "content": (
                    f"Ran discovery: {result['role_count']} roles saved to "
                    f"{result['raw_file']}."
                ),
            }
        )
        return result

    def load_raw_file(self, uploaded_path):
        """Load an existing raw .md the user uploaded, instead of fetching.

        A UI action (the path comes from a file picker, not chat), so it is
        direct and never goes through the LLM -- it mirrors run_discovery(). It
        validates the file is a parseable raw search file with at least one role,
        refuses an evaluated file uploaded by mistake, copies it into jobs/raw/
        under its original name (so the evaluated file's name/date derive
        consistently), sets it as the latest raw file, and records the outcome in
        history so a later "evaluate" turn has context.

        Returns {"raw_file", "role_count"} on success, or {"error"} on rejection
        (the UI renders either as a single chat line). Discovery is skipped.
        """
        src = Path(uploaded_path)
        if not src.exists():
            return {"error": f"Upload not found: {uploaded_path}"}
        if src.suffix.lower() != ".md":
            return {"error": "Please upload a .md raw search file."}

        try:
            text = src.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            return {"error": f"Could not read the uploaded file: {exc}"}

        # An evaluated file also has "## Role NNN" blocks, so read_raw_file would
        # happily parse it -- but re-scoring it is not intended. Reject it.
        if "### Composite Score" in text:
            return {
                "error": "That looks like an evaluated file, not a raw search file. "
                "Upload a raw file (one from jobs/raw/)."
            }

        # Validate: must parse into at least one role.
        try:
            roles = read_raw_file(src)
        except Exception as exc:
            return {"error": f"Could not read that file as a raw search file: {exc}"}
        if not roles:
            return {"error": "No job roles found in that file. Is it a raw search file?"}

        # Copy into jobs/raw/ under the original name so it is a first-class,
        # traceable raw artifact. If a same-named file already exists, reuse it --
        # raw is the immutable source of truth.
        raw_dir = ROOT / "jobs" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        dest = raw_dir / src.name
        reused = dest.exists()
        if not reused:
            shutil.copyfile(src, dest)
        else:
            # Reusing the existing file -- report the count of what will actually
            # be evaluated (dest), which may differ from the upload.
            roles = read_raw_file(dest)

        self.state.raw_file = dest
        role_count = len(roles)
        note = " (reused the existing file in jobs/raw)" if reused else ""
        self.logger.info(
            f"Loaded raw file: {role_count} roles -> {rel_path(dest)}{note}"
        )
        self.history.append(
            {
                "role": "assistant",
                "content": (
                    f"Loaded raw file {rel_path(dest)} with {role_count} roles. "
                    f"The user can ask to evaluate them next."
                ),
            }
        )
        return {"raw_file": rel_path(dest), "role_count": role_count}

    def get_ranking(self):
        """Agent 2's latest ranking table rows, best first, for the UI to show.

        The rows stay out of the chat model's messages (it only gets Agent 2's short
        report), so the UI reads the full table here.
        """
        return self.state.ranking

    def get_artifact(self, path):
        """Return the full text of a file under the project root, for display.

        The only way the UI obtains file contents. Resolves the path under ROOT
        and refuses anything outside it.
        """
        full = (ROOT / path).resolve()
        # is_relative_to compares whole path parts; a plain text-prefix check
        # would wrongly accept a sibling folder such as "<project>-old".
        if not full.is_relative_to(ROOT.resolve()):
            raise ValueError(f"Refusing to read outside project root: {path}")
        return full.read_text(encoding="utf-8")
