"""
agent_runtime.py -- No-framework agent primitives shared by every agent.

Implements the tool-calling control loop described in CLAUDE.md directly
against the OpenAI-compatible Chat Completions response shape -- no agentic
framework. run_agent() is a generator: it yields framework-neutral event dicts
so any UI can render progress without the core knowing anything about the UI.
run_sub_agent() is the shorter loop Agents 1, 2 and 3 each run for their own turns.

Event shapes (the only things that cross the core -> UI boundary here):
  {"type": "status",  "text": str, "name": str}    -- a tool is starting (name = tool name)
  {"type": "message", "text": str}                 -- final assistant reply text
  {"type": "result",  "name": str, "data": dict}   -- structured output of a tool
  {"type": "progress", "label": str, "done": int, "total": int, "percent": int,
   "unit": str, "note": str}                       -- a running tool's progress (see progress.py)

A tool registry maps a tool name to:
  {"function": callable, "label": str}
where function(**args) -> dict returns the structured result, and label is a
short human phrase used in the status event ("Fetching jobs").
"""

import json
import queue
from concurrent.futures import ThreadPoolExecutor

from agents import progress

# Safety cap on model<->tool round-trips in a single turn. Prevents a runaway
# loop (and runaway API spend) if a model keeps calling tools forever.
MAX_STEPS = 8


def _parse_arguments(raw):
    """Return a tool call's arguments as a dict, or None if they are not a JSON object."""
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None
    return args if isinstance(args, dict) else None


def assistant_message(message):
    """The model's reply (text and/or tool calls) as a history entry.

    Saved so the next model call sees its own previous step. Arguments that are not
    valid JSON are stored as "{}": providers reject the whole conversation (HTTP 400)
    if the history holds malformed arguments, which would break every later turn.
    The tool's error result tells the model what went wrong.
    """
    entry = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        entry["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": (
                        tc.function.arguments
                        if _parse_arguments(tc.function.arguments) is not None
                        else "{}"
                    ),
                },
            }
            for tc in message.tool_calls
        ]
    return entry


def handle_tool_calls(tool_calls, registry):
    """Run each requested tool call; return (tool_messages, results).

    tool_messages are appended to the conversation so the model sees each
    tool's output on its next turn. results is a list of (name, data) pairs the
    caller can surface to the UI as result events. A tool that raises, or a call
    whose arguments are not valid JSON, is caught so a single failure does not
    crash the chat -- the error travels back to the model as data instead.
    """
    tool_messages = []
    results = []
    for call in tool_calls:
        name = call.function.name
        args = _parse_arguments(call.function.arguments)
        entry = registry.get(name)
        if entry is None:
            data = {"error": f"Unknown tool: {name}"}
        elif args is None:
            data = {"error": f"The arguments for {name} were not valid JSON. Call it again with a JSON object."}
        else:
            try:
                data = entry["function"](**args)
            except Exception as exc:  # surface failure to the model, keep chat alive
                data = {"error": str(exc)}
        results.append((name, data))
        tool_messages.append(
            {"role": "tool", "tool_call_id": call.id, "content": json.dumps(data)}
        )
    return tool_messages, results


def run_tools_with_progress(tool_calls, registry):
    """Run the tool calls like handle_tool_calls, yielding progress events meanwhile.

    A tool can take minutes, and a plain call would block until it finished. So the
    tools run in a worker thread while this generator hands the UI the progress
    events they publish (agents/progress.py). Its return value is handle_tool_calls'
    (tool_messages, results), received with `yield from`.
    """
    events = queue.Queue()
    progress.set_sink(events.put)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(handle_tool_calls, tool_calls, registry)
            # Keep going until the tools are done AND every queued event is passed on.
            while not future.done() or not events.empty():
                try:
                    yield events.get(timeout=0.2)
                except queue.Empty:
                    pass
            return future.result()
    finally:
        progress.set_sink(None)


def run_agent(client, model, system_prompt, history, tools, registry, agent):
    """Drive the model<->tool loop, yielding events; updates history in place.

    history is the rolling conversation (user/assistant/tool messages, no system
    message -- system_prompt is prepended on each call). agent is the display
    name the LLM calls are recorded under for usage tracking. The loop: call the
    model; if it asked for tools, run them, append the results, and call again;
    otherwise yield the assistant text and stop.
    """
    for _ in range(MAX_STEPS):
        messages = [{"role": "system", "content": system_prompt}, *history]
        response = client.chat(model=model, messages=messages, tools=tools, agent=agent)
        choice = response.choices[0]
        message = choice.message

        history.append(assistant_message(message))

        # Some models set finish_reason="stop" yet still return tool_calls, so
        # branch on the tool_calls themselves rather than finish_reason.
        if message.tool_calls:
            for tc in message.tool_calls:
                label = registry.get(tc.function.name, {}).get("label", tc.function.name)
                yield {"type": "status", "text": f"{label}...", "name": tc.function.name}
            tool_messages, results = yield from run_tools_with_progress(message.tool_calls, registry)
            history.extend(tool_messages)
            for name, data in results:
                yield {"type": "result", "name": name, "data": data}
            continue  # loop so the model can react to the tool results

        # No tool call -- this is the final reply for this turn.
        if message.content:
            yield {"type": "message", "text": message.content}
        return

    # Hit the step cap without a plain reply -- tell the user rather than hang.
    yield {"type": "message", "text": "Stopped after too many tool steps. Please try again."}


def run_sub_agent(client, model, system_prompt, tools, registry, request, *,
                  agent, max_turns, done, logger):
    """Run one agent's own turns (Agent 1, 2 or 3) and return (report, results).

    The agent's model gets the request as its only user message, then takes at most
    max_turns turns:
      - turn 1 must call a tool (tool_choice "required");
      - once done(results) is true, or on the last turn, it may not call a tool ("none"),
        so it writes its report and no tool's work is done twice;
      - otherwise it chooses ("auto").
    A turn without a tool call ends the loop, and its text is the report.

    results maps each tool name to its latest result. The agent, not this loop, decides
    from them whether its work succeeded. agent is the name its LLM calls are recorded
    under; logger gets one line per turn that ran tools.
    """
    history = [{"role": "user", "content": request}]
    results = {}  # tool name -> its latest result
    report = ""
    for turn in range(1, max_turns + 1):
        if turn == 1:
            tool_choice = "required"
        elif done(results) or turn == max_turns:
            tool_choice = "none"
        else:
            tool_choice = "auto"
        messages = [{"role": "system", "content": system_prompt}, *history]
        response = client.chat(model=model, messages=messages, tools=tools,
                               tool_choice=tool_choice, agent=agent)
        message = response.choices[0].message
        if tool_choice == "none" or not message.tool_calls:
            report = message.content or ""
            break
        history.append(assistant_message(message))
        tool_messages, tool_results = handle_tool_calls(message.tool_calls, registry)
        history.extend(tool_messages)
        results.update(tool_results)
        logger.info(f"{agent} turn {turn}: " + "; ".join(
            f"{name} -> {data.get('status', 'error')}" for name, data in tool_results))
    return report, results
