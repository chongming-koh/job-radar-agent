"""
main.py -- Entry point. Launches the chat UI (Streamlit).

The UI is swappable: to use a different UI, write a new agents/ui_<framework>.py
exposing launch() and import it here instead. Nothing else changes.

A --fetch-on-launch flag (run discovery before the chat opens, for scheduled or
cron runs) is reserved for the future and not implemented yet.
"""

from agents.ui_streamlit import launch


def main():
    launch()


if __name__ == "__main__":
    main()
