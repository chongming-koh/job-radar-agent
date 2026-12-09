"""
usage_tracker.py -- Records the time, tokens and cost of every LLM call.

Every call to OpenRouter (the orchestrator, Agents 1, 2 and 3, the profile drafter and
the search suggester) reports its usage here through record(): LLMClient.chat() does it
for each call, and Agent 1's parallel batch calls do it themselves. Each call becomes one row in the Excel workbook
logs/llm_usage.xlsx, and the rows of the current chat message are kept in memory
so the UI can show the message's total LLM time and cost when it finishes.

A "run" is one chat message: the orchestrator calls start_run() when a message
arrives, so every LLM call made while handling it shares one Run ID.
"""

import time

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from agents.utils import ROOT, get_logger, now_sgt

XLSX_PATH = ROOT / "logs" / "llm_usage.xlsx"
SHEET_NAME = "LLM usage"

COLUMNS = [
    "Run ID",
    "Date",
    "Time",
    "Agent",
    "Model",
    "Input Tokens",
    "Cache Write Tokens",
    "Cache Read Tokens",
    "Output Tokens",
    "Total Tokens",
    "Cost (USD)",
    "Duration (s)",
]

_logger = get_logger("llm_usage")

# The current run: its ID and the rows recorded so far. Each row also keeps the
# start/end clock readings of its call (not saved to the workbook) so the total
# LLM wait time can be worked out even when calls overlap (Agent 1 runs in parallel).
_run_id = None
_rows = []

# Rows that could not be written yet (the workbook was open in Excel, which locks
# it on Windows). They are written on the next successful save.
_unsaved = []


def start_run():
    """Begin a new run: give it a fresh Run ID and forget the previous run's rows."""
    global _run_id
    _run_id = now_sgt().strftime("%Y-%m-%d_%H%M%S")
    _rows.clear()


def record(agent, model, usage, seconds):
    """Record one finished LLM call: add it to the current run and append it to the workbook.

    agent is the caller's display name ("Orchestrator", "Agent 1 - Evaluation", ...),
    model the OpenRouter model name, usage the response's usage object, and seconds
    how long the call took. Call it right after the response arrives.
    """
    if _run_id is None:  # an agent run on its own from the command line
        start_run()

    end = time.perf_counter()
    now = now_sgt()
    # Providers that do not report cache use leave these details out.
    prompt_details = usage.prompt_tokens_details
    row = {
        "Run ID": _run_id,
        "Date": now.strftime("%Y-%m-%d"),
        "Time": now.strftime("%H:%M:%S"),
        "Agent": agent,
        "Model": model,
        "Input Tokens": usage.prompt_tokens,
        "Cache Write Tokens": (prompt_details and getattr(prompt_details, "cache_write_tokens", None)) or 0,
        "Cache Read Tokens": (prompt_details and prompt_details.cached_tokens) or 0,
        "Output Tokens": usage.completion_tokens,
        "Total Tokens": usage.total_tokens,
        "Cost (USD)": getattr(usage, "cost", None),  # OpenRouter's own field
        "Duration (s)": round(seconds, 1),
    }
    _rows.append({**row, "_start": end - seconds, "_end": end})
    _save(row)


def _new_workbook():
    """Create the workbook with a bold header row that stays visible when scrolling."""
    wb = Workbook()
    ws = wb.active
    ws.title = SHEET_NAME
    ws.append(COLUMNS)
    for i, cell in enumerate(ws[1], 1):
        cell.font = Font(bold=True)
        ws.column_dimensions[get_column_letter(i)].width = 20
    ws.freeze_panes = "A2"
    return wb


def _save(row):
    """Append the row (plus any earlier unsaved rows) to the workbook, creating it if needed."""
    _unsaved.append(row)
    cost_column = COLUMNS.index("Cost (USD)") + 1
    try:
        XLSX_PATH.parent.mkdir(parents=True, exist_ok=True)
        wb = load_workbook(XLSX_PATH) if XLSX_PATH.exists() else _new_workbook()
        ws = wb[SHEET_NAME]
        for r in _unsaved:
            ws.append([r[c] for c in COLUMNS])
            # Show the cost as a plain decimal; Excel would display 0.0000998 as 9.98E-05.
            ws.cell(ws.max_row, cost_column).number_format = "0.00000000"
        wb.save(XLSX_PATH)
        _unsaved.clear()
    except PermissionError:
        _logger.warning(
            f"Could not write to {XLSX_PATH.name} (is it open in Excel?). "
            f"{len(_unsaved)} row(s) will be saved after the next LLM call."
        )


def current_run():
    """Return this run's totals for the UI: {"llm_seconds", "cost"}.

    llm_seconds is the real time spent waiting on the LLM. Overlapping calls
    (Agent 1's parallel batches) are counted once, so it is less than the sum of
    the rows' durations whenever calls ran at the same time. cost is the sum of
    the calls' costs in USD.
    """
    # Walk the calls in start order, counting only the time not already covered
    # by an earlier call.
    llm_seconds = 0.0
    covered_until = float("-inf")
    for r in sorted(_rows, key=lambda r: r["_start"]):
        start = max(r["_start"], covered_until)
        if r["_end"] > start:
            llm_seconds += r["_end"] - start
            covered_until = r["_end"]

    cost = sum(r["Cost (USD)"] or 0 for r in _rows)
    return {"llm_seconds": round(llm_seconds, 1), "cost": cost}
