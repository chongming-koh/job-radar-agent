"""
progress.py -- Progress bars that show in the terminal AND in the chat.

Agents use Progress where they would otherwise use a plain tqdm bar. It draws the
same terminal bar and also publishes each change as a framework-neutral event:

  {"type": "progress", "label": str, "done": int, "total": int,
   "percent": int, "unit": str, "note": str}

agent_runtime.run_agent sets the "sink" (a function that takes one event) while a
tool is running, and passes the events on to the UI, which draws them in the chat.
With no sink -- an agent script run from the terminal -- Progress is just a tqdm bar.

A bar whose counts mean nothing to the reader (the fetch stage, which is a 0-100
average over several sources) is made with unit="": the terminal then shows only the
percentage and note, and the chat omits the "X of Y" part.
"""

from tqdm import tqdm

# Where progress events go while a tool runs; None means nowhere.
_sink = None


def set_sink(sink):
    """Set the function that receives progress events, or None to stop sending."""
    global _sink
    _sink = sink


class Progress:
    """A terminal progress bar that also reports to the chat.

    Same calls as tqdm: update(n), set_postfix_str(text), close(). A change is
    published only when the whole-number percentage or the note changes, so a loop
    over hundreds of items does not flood the chat with identical updates.
    """

    def __init__(self, total, desc, unit):
        self.total = total
        self.label = desc
        self.unit = unit
        self.done = 0
        self.note = ""
        self._last = None
        # disable=None: tqdm switches itself off when output is not a terminal.
        counts = "{l_bar}{bar}| {postfix}" if not unit else None  # None = tqdm's default
        self._bar = tqdm(total=total, desc=desc, unit=unit, disable=None, bar_format=counts)
        self._publish()

    def update(self, n=1, note=None):
        """Advance by n; a note given here changes together with the count, in one update."""
        self.done += n
        self._bar.update(n)
        if note is not None:
            self.note = note
            self._bar.set_postfix_str(note)
        self._publish()

    def set_postfix_str(self, text):
        self.note = text
        self._bar.set_postfix_str(text)
        self._publish()

    def close(self):
        self._bar.close()

    def _publish(self):
        percent = int(100 * self.done / self.total) if self.total else 0
        if _sink is None or (percent, self.note) == self._last:
            return
        self._last = (percent, self.note)
        _sink({
            "type": "progress", "label": self.label, "done": self.done,
            "total": self.total, "percent": percent, "unit": self.unit, "note": self.note,
        })
