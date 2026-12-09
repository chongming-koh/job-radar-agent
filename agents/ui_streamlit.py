"""
ui_streamlit.py -- Streamlit chat UI. Streamlit is imported only here and in
ui_streamlit_settings.py.

A chat window plus an "agent board" in the sidebar: one cute character per
agent (Scout, Analyst, Ranker, Writer) and Buddy, the orchestrator. The active
agent is animated and highlighted, finished agents show Done, so the user can
see at a glance where the work is while a long step runs. Three more views, switched
at the top of the page, edit the career setup (with the CV and the profile), the search
terms and the agent models; they live in ui_streamlit_settings.py.

This file holds no agent or tool logic. It constructs one Orchestrator, forwards
typed messages to it, and renders the framework-neutral events it yields
(status / message / result / usage). Swapping the UI = write a new
ui_<framework>.py against the Orchestrator surface and point main.py at it.

How it runs: main.py calls launch(), which starts `streamlit run` on THIS file.
Streamlit then re-runs this script from the top on every user action, so all
state (the orchestrator, the chat transcript, the agent board) lives in one
process-wide dict from get_session() and survives those re-runs and page reloads.
"""

import base64
import html
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

from agents.orchestrator import Orchestrator
from agents.ui_streamlit_settings import render_models, render_settings, render_setup
from agents.utils import ROOT

ASSETS = ROOT / "assets" / "agents"

# Brand palette (also set in .streamlit/config.toml for Streamlit's own widgets).
TEAL, AQUA, PEACH, DARK = "#386E72", "#95C5C8", "#F0C0AA", "#1F3A3D"

# The pipeline, in order. Each stage is one agent character; "tools" are the
# orchestrator tool names that mean "this agent is working".
STAGES = [
    {"key": "discovery", "image": "scout", "name": "Scout", "role": "Discovery",
     "tools": ["run_discovery"]},
    {"key": "evaluation", "image": "analyst", "name": "Analyst", "role": "Agent 1 - Evaluation",
     "tools": ["run_agent_1"]},
    {"key": "ranking", "image": "ranker", "name": "Ranker", "role": "Agent 2 - Ranking",
     "tools": ["run_agent_2"]},
    {"key": "outreach", "image": "writer", "name": "Writer", "role": "Agent 3 - Outreach",
     "tools": ["run_agent_3"]},
]
STAGE_OF_TOOL = {tool: s["key"] for s in STAGES for tool in s["tools"]}
STAGE_KEYS = [s["key"] for s in STAGES]

PILL_TEXT = {"idle": "Waiting", "working": "Working", "done": "Done", "error": "Problem"}

# What the user can type, shown in the "What can I type?" panel. Display text only:
# what each instruction does is decided by the orchestrator, not by this file.
SUGGESTIONS = """
**1. Get jobs**
- `fetch jobs` -- every source that is switched on (MyCareersFuture and Indeed; Google via Serper too, if you added a key)
- `fetch jobs from MyCareersFuture` -- the Singapore government job portal only
- `fetch jobs from Indeed` -- Indeed only
- `fetch jobs from Google` (or `from Serper`) -- Google search via Serper only; needs a Serper key in `.env`, and each search on the Search settings tab uses one Serper credit
- `fetch jobs from MyCareersFuture and Indeed` -- both, saved as one file
- Already have a raw jobs file? Load it from the sidebar, then type `evaluate`.

**2. Score and rank**
- `evaluate` -- scores every fetched role, then ranks them and drafts LinkedIn messages for the top roles automatically.

**3. Outreach** (use the # number from the ranking table)
- `cover letter for #4`
- `CV for #2`
- `LinkedIn message to the hiring manager for #7` (contact: recruiter, hiring manager, peer or interviewer)
- `everything for #3` -- LinkedIn message, cover letter and CV
"""

# The views, switched at the top of the page.
VIEW_CHAT, VIEW_SETUP, VIEW_SETTINGS, VIEW_MODELS = "Chat", "Career setup", "Search settings", "Agent models"

CSS = f"""
<style>
.block-container {{ max-width: 980px; padding-top: 2rem; }}
footer {{ visibility: hidden; }}

/* ---- Header ---- */
.cb-header {{ border-bottom: 3px solid {PEACH}; padding-bottom: .6rem; margin-bottom: 1rem; }}
.cb-header h1 {{ color: {TEAL}; font-size: 1.9rem; margin: 0; padding: 0; }}
.cb-header p {{ color: {DARK}; opacity: .75; margin: .15rem 0 0 0; }}

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {{ background: {TEAL}; }}
[data-testid="stSidebar"] * {{ color: #FFFFFF; }}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{ background: rgba(255,255,255,.12); }}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{ color: {DARK}; background: {PEACH}; border: 0; }}
.cb-brand {{ font-size: 1.25rem; font-weight: 700; letter-spacing: .02em; }}
.cb-sub {{ font-size: .85rem; opacity: .8; margin-bottom: .6rem; }}
.cb-section {{ font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
    opacity: .75; margin: .9rem 0 .4rem 0; }}

/* ---- Agent cards ---- */
.cb-card {{ display: flex; align-items: center; gap: .6rem; background: #F4FAFA; color: {DARK};
    border: 2px solid {AQUA}; border-radius: 14px; padding: .35rem .6rem .35rem .3rem; margin-bottom: .45rem; }}
.cb-card * {{ color: {DARK} !important; }}
.cb-card img {{ width: 64px; height: 64px; flex: none; }}
.cb-text {{ flex: 1; min-width: 0; line-height: 1.25; }}
.cb-name {{ font-weight: 700; font-size: .95rem; }}
.cb-role {{ font-size: .72rem; opacity: .7; }}
.cb-note {{ font-size: .78rem; margin-top: .15rem; overflow: hidden; text-overflow: ellipsis; }}
.cb-pill {{ flex: none; font-size: .68rem; font-weight: 700; padding: .12rem .5rem; border-radius: 999px;
    background: {AQUA}; }}
.cb-idle {{ opacity: .86; }}
.cb-idle img {{ filter: grayscale(.35); }}
.cb-working {{ background: {PEACH}; border-color: #FFFFFF; animation: cbglow 1.4s ease-in-out infinite; }}
.cb-working .cb-pill {{ background: {TEAL}; }}
.cb-working .cb-pill, .cb-working .cb-pill * {{ color: #FFFFFF !important; }}
.cb-done {{ border-color: {AQUA}; }}
.cb-done .cb-pill {{ background: {TEAL}; }}
.cb-done .cb-pill, .cb-done .cb-pill * {{ color: #FFFFFF !important; }}
.cb-error {{ border: 2px dashed #B5483A; }}
.cb-error .cb-pill {{ background: #B5483A; }}
.cb-error .cb-pill, .cb-error .cb-pill * {{ color: #FFFFFF !important; }}
@keyframes cbglow {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(240,192,170,.0); }}
    50% {{ box-shadow: 0 0 0 6px rgba(240,192,170,.55); }}
}}

/* ---- Suggestions panel ---- */
[data-testid="stExpander"] {{ border: 2px solid {AQUA}; border-radius: 14px; background: #F4FAFA; }}
[data-testid="stExpander"] summary {{ color: {TEAL}; font-weight: 700; }}

/* ---- Progress bar: a visible track against the chat bubble ---- */
[data-testid="stProgress"] [role="progressbar"] > div {{ background: #FFFFFF; box-shadow: inset 0 0 0 1px {AQUA}; }}

/* ---- Chat ---- */
[data-testid="stChatMessage"] {{ border-radius: 14px; padding: .8rem 1rem; margin-bottom: .6rem;
    background: rgba(149,197,200,.22); }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ background: rgba(240,192,170,.35); }}
[data-testid="stChatMessageAvatarUser"] {{ background: {TEAL}; }}
[data-testid="stChatMessage"] table {{ border-collapse: collapse; width: 100%; font-size: .88rem; }}
[data-testid="stChatMessage"] th {{ background: {TEAL}; color: #FFFFFF; padding: .35rem .6rem; }}
[data-testid="stChatMessage"] td {{ padding: .3rem .6rem; border-bottom: 1px solid {AQUA}; }}
</style>
"""


# ---------------------------------------------------------------------------
# Rendering helpers (copied from the former Gradio UI; they only build markdown)
# ---------------------------------------------------------------------------

def _render_ranking(data, rows):
    """Render Agent 2's result: its short report, then the full ranking table.

    rows comes from the orchestrator (get_ranking), because the chat model only
    receives Agent 2's report, not the table.
    """
    # Keep the report's line breaks (markdown joins plain lines into one paragraph).
    report = "  \n".join(data.get("report", "").strip().splitlines())
    lines = [f"**Ranker:**  \n{report}", ""] if report else []
    lines += [
        f"Full ranking: **{len(rows)}** roles. Report saved to `{data.get('report_file')}`.",
        "",
        "| # | Company | Title | Score | Action |",
        "|---|---------|-------|-------|--------|",
    ]
    for r in rows:
        # Pipes in free text would break the table; replace them.
        company = str(r.get("company", "")).replace("|", "/")
        title = str(r.get("title", "")).replace("|", "/")
        if len(title) > 50:
            title = title[:47] + "..."
        score = r.get("score")
        score_str = f"{score:.2f}" if isinstance(score, (int, float)) else "n/a"
        lines.append(f"| {r.get('rank')} | {company} | {title} | {score_str} | {r.get('action', '')} |")
    return "\n".join(lines)


def _render_drafts(data):
    """Render Agent 3's result: its short report, the saved drafts, and any draft not made."""
    # Keep the report's line breaks (markdown joins plain lines into one paragraph).
    report = "  \n".join(data.get("report", "").strip().splitlines())
    head = f"**Writer:**  \n{report}" if report else f"Drafted {len(data['drafts'])} of {data['requested']}:"
    text = "\n".join([head] + [f"- `{d}`" for d in data["drafts"]])
    if "error" in data:
        text += f"\n\n_{data['error']}_"  # a blank line first, so it is not part of the list
    return text


def _progress_text(event):
    """The label shown on the chat progress bar, e.g. 'Evaluating x.md: 30 of 86 roles (34%) - 1/3 batches'."""
    if event["unit"]:
        text = f"{event['label']}: {event['done']} of {event['total']} {event['unit']}s ({event['percent']}%)"
    else:  # a bar without counts, e.g. the fetch stage
        text = f"{event['label']} ({event['percent']}%)"
    return f"{text} - {event['note']}" if event["note"] else text


def _render_usage(data):
    """Render a message's total LLM time and cost as one short line."""
    return f"_LLM calls: total time {data['llm_seconds']:.1f}s, total cost ${data['cost']:.6f}_"


def _render_result(name, data, orchestrator):
    """Turn a structured tool result into a short markdown chat line."""
    if "error" in data and not data.get("drafts"):  # Agent 3 may have saved some drafts
        return f"_{data['error']}_"
    if name == "run_discovery":
        return f"Found **{data['role_count']}** roles. Saved to `{data['raw_file']}`."
    if name == "run_agent_1":
        return f"Scored **{data['scored']}** of {data['total']} roles. Saved to `{data['evaluated_file']}`."
    if name == "run_agent_2":
        return _render_ranking(data, orchestrator.get_ranking())
    if name == "run_agent_3":
        return _render_drafts(data)
    # Fallback for any tool with no bespoke rendering.
    return f"`{name}` returned: {data}"


def _done_note(name, data):
    """One short line for an agent card once its tool has finished."""
    if name == "run_agent_3" and data.get("drafts"):  # some or all drafts saved
        return f"{len(data['drafts'])} of {data['requested']} draft(s) saved"
    if "error" in data:
        return data["error"][:70]
    if name == "run_discovery":
        return f"{data['role_count']} roles found"
    if name == "run_agent_1":
        return f"{data['scored']} of {data['total']} scored"
    if name == "run_agent_2":
        return f"{data['total']} roles ranked"
    return "Done"


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

@st.cache_resource
def get_session():
    """One process-wide session. This is a local, single-user tool (see CLAUDE.md),
    so a single orchestrator, transcript and agent board is enough, and it keeps
    the conversation intact when the browser page is reloaded."""
    return {
        "orchestrator": Orchestrator(),
        "messages": [],       # chat transcript: {"role": "user"|"assistant", "content": markdown}
        "pending": None,      # the user's message currently being processed (None = idle)
        "handled_uploads": set(),
        "stages": {k: {"state": "idle", "note": ""} for k in STAGE_KEYS},
    }


# ---------------------------------------------------------------------------
# The agent board
# ---------------------------------------------------------------------------

@st.cache_data
def _image_uri(image, working):
    """Return an agent's SVG as a data URI. The animation is switched on by adding
    class="working" to the SVG root; the same file serves both looks."""
    svg = (ASSETS / f"{image}.svg").read_text(encoding="utf-8")
    if working:
        svg = svg.replace("<svg ", '<svg class="working" ', 1)
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _card(image, name, role, note, state, pill=None):
    """HTML for one agent card. pill overrides the default status label."""
    return (
        f'<div class="cb-card cb-{state}">'
        f'<img src="{_image_uri(image, state == "working")}" alt="{html.escape(name)}">'
        f'<div class="cb-text"><div class="cb-name">{html.escape(name)}</div>'
        f'<div class="cb-role">{html.escape(role)}</div>'
        f'<div class="cb-note">{html.escape(note)}</div></div>'
        f'<div class="cb-pill">{pill or PILL_TEXT[state]}</div></div>'
    )


def render_board(slot, session, busy):
    """Redraw the agent board into the given sidebar placeholder.

    Buddy (the orchestrator) is shown as working whenever a message is being
    processed but no pipeline agent is -- i.e. while the chat model is planning
    the next step.
    """
    stages = session["stages"]
    any_working = any(s["state"] == "working" for s in stages.values())
    buddy_working = busy and not any_working
    parts = [
        _card("buddy", "Buddy", "Orchestrator",
              "Planning the next step" if buddy_working else "Ready for your instruction",
              "working" if buddy_working else "idle", pill=None if buddy_working else "Ready"),
        '<div class="cb-section">Pipeline</div>',
    ]
    for s in STAGES:
        st_ = stages[s["key"]]
        note = st_["note"] or ("Waiting for its turn" if st_["state"] == "idle" else "")
        parts.append(_card(s["image"], s["name"], s["role"], note, st_["state"]))
    slot.markdown("".join(parts), unsafe_allow_html=True)


def apply_event(session, event):
    """Update the agent board state from one orchestrator event."""
    stages = session["stages"]
    if event["type"] == "status" and event.get("name") in STAGE_OF_TOOL:
        key = STAGE_OF_TOOL[event["name"]]
        stages[key] = {"state": "working", "note": event["text"]}
        # Starting an agent means everything downstream of it is stale.
        for later in STAGE_KEYS[STAGE_KEYS.index(key) + 1:]:
            stages[later] = {"state": "idle", "note": ""}
    elif event["type"] == "result" and event["name"] in STAGE_OF_TOOL:
        key = STAGE_OF_TOOL[event["name"]]
        state = "error" if "error" in event["data"] else "done"
        stages[key] = {"state": state, "note": _done_note(event["name"], event["data"])}


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def handle_upload(session, uploaded):
    """Load an existing raw .md file via the core (no LLM), once per upload."""
    if uploaded is None or uploaded.file_id in session["handled_uploads"]:
        return
    session["handled_uploads"].add(uploaded.file_id)
    # load_raw_file copies by the file's own name, so keep the original name.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / uploaded.name
        path.write_bytes(uploaded.getvalue())
        result = session["orchestrator"].load_raw_file(str(path))
    if "error" in result:
        line = f"_{result['error']}_"
    else:
        line = (f"Loaded **{result['role_count']}** roles from `{result['raw_file']}`. "
                f"Type **evaluate** to score them.")
        session["stages"] = {k: {"state": "idle", "note": ""} for k in STAGE_KEYS}
        session["stages"]["discovery"] = {"state": "done", "note": f"{result['role_count']} roles loaded"}
    session["messages"].append({"role": "assistant", "content": line})


def process_message(session, board_slot, avatar):
    """Run the pending message through the orchestrator, streaming into the chat."""
    text = session["pending"]
    lines = []
    with st.chat_message("assistant", avatar=avatar):
        holder = st.empty()
        bar_slot = st.empty()  # the progress bar of the tool that is running, below the text
        try:
            for event in session["orchestrator"].send_message(text):
                if event["type"] == "progress":
                    bar_slot.progress(event["percent"] / 100, text=_progress_text(event))
                    continue  # nothing else on the page changes
                bar_slot.empty()  # a tool starting or finishing replaces its bar
                if event["type"] == "status":
                    lines.append(f"_{event['text']}_")
                elif event["type"] == "message":
                    lines.append(event["text"])
                elif event["type"] == "result":
                    lines.append(_render_result(event["name"], event["data"], session["orchestrator"]))
                elif event["type"] == "usage":
                    lines.append(_render_usage(event["data"]))
                apply_event(session, event)
                holder.markdown("\n\n".join(lines))
                render_board(board_slot, session, busy=True)
        except Exception as exc:  # show the failure in the chat instead of a stack trace
            lines.append(f"_Something went wrong: {exc}_")
            holder.markdown("\n\n".join(lines))
        finally:
            bar_slot.empty()
            # Any agent still marked working did not finish: show it as a problem.
            for s in session["stages"].values():
                if s["state"] == "working":
                    s["state"] = "error"
            session["messages"].append({"role": "assistant", "content": "\n\n".join(lines)})
            session["pending"] = None


def main():
    st.set_page_config(page_title="CareerBuddy", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    session = get_session()
    busy = session["pending"] is not None
    avatar = str(ASSETS / "buddy.svg")

    # Sidebar: brand, agent board, optional raw-file upload.
    with st.sidebar:
        st.markdown('<div class="cb-brand">CareerBuddy</div><div class="cb-sub">Your job search agent team</div>',
                    unsafe_allow_html=True)
        board_slot = st.empty()
        st.markdown('<div class="cb-section">Skip discovery</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Load an existing raw jobs file (.md)", type=["md"], disabled=busy)
    handle_upload(session, uploaded)
    render_board(board_slot, session, busy)

    st.markdown(
        '<div class="cb-header"><h1>CareerBuddy</h1>'
        "<p>Type an instruction, for example <b>fetch jobs</b>, then <b>evaluate</b>.</p></div>",
        unsafe_allow_html=True,
    )

    # The views. Locked while a task runs: a click would re-run the page and cut the task short.
    view = st.segmented_control("View", [VIEW_CHAT, VIEW_SETUP, VIEW_SETTINGS, VIEW_MODELS], default=VIEW_CHAT,
                                key="view", disabled=busy, label_visibility="collapsed")
    if view == VIEW_SETUP:
        render_setup()
        return
    if view == VIEW_SETTINGS:
        render_settings()
        return
    if view == VIEW_MODELS:
        render_models()
        return

    # Open while the chat is empty so a new user sees their options; collapsed after.
    with st.expander("What can I type?", expanded=not session["messages"]):
        st.markdown(SUGGESTIONS)

    for message in session["messages"]:
        shown_avatar = avatar if message["role"] == "assistant" else None
        with st.chat_message(message["role"], avatar=shown_avatar):
            st.markdown(message["content"])

    # While a message is being processed the input is disabled, so a click cannot
    # interrupt the run; the page re-runs once at the end to re-enable it.
    prompt = st.chat_input("Try: fetch jobs from MyCareersFuture  (Enter to send, Shift+Enter for a new line)",
                           disabled=busy)
    if prompt:
        session["messages"].append({"role": "user", "content": prompt})
        session["pending"] = prompt
        st.rerun()
    if busy:
        process_message(session, board_slot, avatar)
        st.rerun()


def _stop_process_tree(process):
    """Stop a process and everything it started. On Windows, Streamlit's launcher
    starts a second process, and killing only the first would leave that one running."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        process.kill()


def _run_until_stopped(command):
    """Run the command until it exits or the user presses Ctrl+C, then make sure it is gone.

    Ctrl+C reaches Streamlit too, which normally shuts down by itself. But it has been
    seen to stay alive (docs/debug.md #24), and on Windows a plain wait for a child
    process does not react to Ctrl+C at all. So the wait here is a loop of short sleeps,
    which does. A few seconds after Ctrl+C, anything still running is stopped; pressing
    Ctrl+C again means "stop now".
    """
    process = subprocess.Popen(command, cwd=ROOT)
    try:
        while process.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        try:
            deadline = time.time() + 5
            while process.poll() is None and time.time() < deadline:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        if process.poll() is None:
            print("  The app did not stop by itself; stopping it now.")
            _stop_process_tree(process)


def launch():
    """Entry point used by main.py: start the Streamlit server on this file.

    Run from the project root so the `agents` package and `.streamlit/config.toml`
    (the colour theme) are found.
    """
    _run_until_stopped([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())])


# Streamlit executes this file as the script (__name__ == "__main__"); importing
# it from main.py (to call launch) does not draw the page.
if __name__ == "__main__":
    main()
