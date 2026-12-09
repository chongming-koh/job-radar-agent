"""
ui_streamlit_settings.py -- the three settings views of the Streamlit UI.

Career setup (with the CV and the profile), Search settings and Agent models. Each view
reads and saves through agents/settings.py; the profile drafter and the search suggester
(one LLM call each) run only when the user asks. ui_streamlit.py draws the page and calls
render_setup(), render_settings() or render_models() for the view picked at the top.

This file holds no agent logic. It never imports ui_streamlit.py: Streamlit runs that
file as the script, so importing it would load a second copy.
"""

import difflib

import streamlit as st

from agents import settings
from agents.profile_drafter import draft_profile
from agents.search_suggester import suggest_terms
from agents.utils import load_config

# The lists on the Search settings view, in two groups: the key in config/discovery_settings.json,
# a plain title and explanation, and whether the list may be left empty. An empty search list
# would make that source find nothing, so those three are required. The Google queries
# (GOOGLE) are the one list kept elsewhere, in config/search_keywords.json.
GOOGLE = "google_queries"
SETTING_LISTS = [
    {"group": "Searches", "key": "jobspy_search_terms", "title": "Indeed searches", "required": True,
     "help": "Each line is one search on Indeed, for example `engineering manager`. "
             "Every line takes about 5 seconds, so a long list makes fetching slower."},
    {"group": "Searches", "key": "mycareersfuture_search_terms", "title": "MyCareersFuture searches",
     "required": True,
     "help": "Each line is one search on MyCareersFuture, the Singapore government jobs site. "
             "Every line takes about a second."},
    {"group": "Searches", "key": GOOGLE, "title": "Google searches (Serper)", "required": True,
     "help": "Each line is one Google search, run through Serper.dev, so it needs SERPER_API_KEY in .env. "
             "Google search syntax works: quoted phrases and OR, for example "
             "`\"engineering manager\" \"platform\" OR \"infrastructure\" Singapore`. A comma stays part "
             "of the search. Every line uses one Serper credit and takes about 3 seconds each time you "
             "fetch jobs. Saved to config/search_keywords.json as one list."},
    {"group": "Job title filters", "key": "relevance_keywords", "title": "Job title keywords",
     "required": False,
     "help": "A job is kept only if its title contains at least one of these words or phrases. "
             "This removes unrelated jobs (hotel, retail) before they are scored, whichever site "
             "they came from. Leave it empty to keep every job."},
    {"group": "Job title filters", "key": "exclude_title_terms", "title": "Always remove titles with",
     "required": False,
     "help": "A job whose title has any of these is removed, for example `intern` or `contract`. "
             "Leave it empty to remove none this way."},
    {"group": "Job title filters", "key": "conditional_exclude_title_terms", "title": "Remove titles with",
     "required": False,
     "help": "A job whose title has any of these is removed, unless its title also has a word from the "
             "next list. For example remove `developer` jobs, unless the title also says `manager`. "
             "Leave it empty to switch this off."},
    {"group": "Job title filters", "key": "conditional_exclude_unless", "title": "...unless the title also has",
     "required": False,
     "help": "The exceptions to the list above. Leave it empty for no exceptions."},
]
SETTING_GROUP_HELP = {
    "Searches": "What each site is searched for.",
    "Job title filters": "Which found jobs are kept. Words are matched as whole words in the job title, "
                         "ignoring capital letters. Jobs outside Singapore are always removed.",
}

# The suggested lists (agents/search_suggester.py): the key the model returns, a title, and
# where the list goes when the user accepts it.
SUGGESTED_LISTS = [
    {"key": "search_phrases", "title": "Search phrases",
     "target": "Use as my Indeed and MyCareersFuture searches (replaces both lists)"},
    {"key": "title_keywords", "title": "Job title keywords",
     "target": "Use as my job title keywords (replaces the list)"},
    {"key": GOOGLE, "title": "Google searches",
     "target": "Use as my Google searches (replaces all {count})"},
]

# The agents, named as on the agent board: the key in config/agent_models.json and a plain
# explanation.
MODEL_AGENTS = [
    {"key": "orchestrator", "name": "Buddy", "role": "Chat assistant (Orchestrator)",
     "help": "Reads what you type and decides which agent to run. It must be a model that supports "
             "tool calling."},
    {"key": "agent1_evaluation", "name": "Analyst", "role": "Agent 1 - Evaluation",
     "help": "Scores every fetched job. It reads each job description, so it handles by far the most "
             "text and usually costs the most. Its choice matters most for cost and speed. It must "
             "support tool calling."},
    {"key": "agent2_ranking", "name": "Ranker", "role": "Agent 2 - Ranking",
     "help": "Runs the ranking tool and reports the result in a few lines. The order itself is "
             "worked out in Python, so it never depends on this model; a low-cost model is enough, "
             "but it must support tool calling."},
    {"key": "agent3_outreach", "name": "Writer", "role": "Agent 3 - Outreach",
     "help": "Writes the LinkedIn messages, cover letters and CVs. Its text is what you send to people, "
             "so quality matters more than price here. It must support tool calling."},
    {"key": "profile_drafter", "name": "Profile drafter", "role": "Career setup",
     "help": "Drafts your profile from your CV on the Career setup tab. It runs only when you ask, so it "
             "costs little; a strong model gives a better first draft."},
    {"key": "search_suggester", "name": "Search suggester", "role": "Search settings",
     "help": "Suggests starter search terms from your Career setup on the Search settings tab. It runs "
             "only when you ask, so it costs little."},
]

# The guidance beside the target seniority box on the Career setup view.
SENIORITY_PROMPTS = """**What to write**
1. Your current level and title.
2. The levels you will accept: the lowest and the highest.
3. How titles compare across employer types in your field.
4. The scope that matters to you: team size, budget, regional or global remit.
"""
SENIORITY_EXAMPLES = [
    ("Banking", "Currently VP, Product. Target VP to Director. VP at a global bank = Head of Product at a "
                "regional bank = Senior Director at a large fintech. Regional scope and a team of 3+ preferred."),
    ("Technology", "Currently Senior Engineering Manager. Target Senior Manager to Director. Staff Engineer at "
                   "a large tech firm is about Senior Manager at a startup. Want to lead 10+ engineers."),
    ("Healthcare", "Currently Nurse Clinician. Target Nurse Clinician to Nurse Manager. "
                   "Want ward-level responsibility."),
]


# ---------------------------------------------------------------------------
# Shared by the three views
# ---------------------------------------------------------------------------

def _show_message(key):
    """Show the outcome a button left in st.session_state[key], a pair such as
    ("success", "Saved."), then forget it so it shows only once."""
    kind, text = st.session_state.pop(key, (None, None))
    if kind:
        getattr(st, kind)(text)


def _fill_box(box, saved):
    """Put the saved value in an edit box when its view opens. Streamlit forgets a box once
    its view is left, so unsaved edits are dropped and the next visit shows what is saved."""
    if box not in st.session_state:
        st.session_state[box] = saved


# ---------------------------------------------------------------------------
# Search settings view
# ---------------------------------------------------------------------------

def _load_list(key):
    """Return one saved list: the Google queries from search_keywords.json, any other list
    from discovery_settings.json."""
    return settings.load_google_queries() if key == GOOGLE else settings.load_terms(key)


def _clean_list(key, text):
    """Tidy one typed list. A Google query may contain a comma, so only a new line ends it."""
    return settings.clean_terms(text, commas=key != GOOGLE)


def _save_settings():
    """Save button: tidy what was typed, then save all the lists, or none if a list is not allowed.

    Runs as the button's callback, so it may rewrite the text boxes (to show the tidied lists)
    before the page is drawn again. The outcome is left in session_state for render_settings.
    """
    cleaned, repeats = {}, []
    for item in SETTING_LISTS:
        terms, duplicates = _clean_list(item["key"], st.session_state[f"setting_{item['key']}"])
        if item["required"] and not terms:
            st.session_state["settings_message"] = (
                "error", f"{item['title']} cannot be empty: add at least one line. Nothing was saved.")
            return
        cleaned[item["key"]] = terms
        if duplicates:
            repeats.append(f"{item['title']}: {', '.join(duplicates)}")

    settings.save_terms({key: terms for key, terms in cleaned.items() if key != GOOGLE})
    # Rewritten only when changed: saving puts every query in one group, so a file whose
    # groups were set up by hand keeps them until its queries are edited here.
    if cleaned[GOOGLE] != settings.load_google_queries():
        settings.save_google_queries(cleaned[GOOGLE])
    for key, terms in cleaned.items():
        st.session_state[f"setting_{key}"] = "\n".join(terms)

    text = "Saved. The new lists are used the next time you fetch jobs."
    if repeats:
        text += " Removed repeated lines - " + "; ".join(repeats) + "."
    if cleaned["relevance_keywords"]:
        st.session_state["settings_message"] = ("success", text)
    else:
        st.session_state["settings_message"] = (
            "warning", text + " Job title keywords is empty, so no job will be removed for its title.")


def _suggest_terms():
    """Ask the search suggester for starter lists (one LLM call) and put them in the edit boxes."""
    with st.spinner("Suggesting search terms. This takes up to a minute."):
        try:
            lists = suggest_terms(settings.load_setup(), settings.read_text(settings.PROFILE_FILE))
        except Exception as error:  # show the failure on the page instead of a stack trace
            st.session_state["suggest_message"] = ("error", f"Could not suggest terms: {error}")
            return
    for key, terms in lists.items():
        st.session_state[f"suggest_{key}"] = "\n".join(terms)
        st.session_state[f"suggest_use_{key}"] = False
    st.session_state["suggestions_ready"] = True
    st.rerun()  # draw the page again: the lists show and the button goes (docs/debug.md #54)


def _discard_suggestions():
    for item in SUGGESTED_LISTS:
        st.session_state.pop(f"suggest_{item['key']}", None)
        st.session_state.pop(f"suggest_use_{item['key']}", None)
    st.session_state.pop("suggestions_ready", None)


def _apply_suggestions():
    """Apply button: save the ticked suggested lists and show them in the lists below."""
    ticked = [item for item in SUGGESTED_LISTS if st.session_state[f"suggest_use_{item['key']}"]]
    if not ticked:
        st.session_state["suggest_message"] = ("error", "Tick at least one list to use. Nothing was saved.")
        return
    used = {}
    for item in ticked:
        terms, _ = _clean_list(item["key"], st.session_state[f"suggest_{item['key']}"])
        if not terms:
            st.session_state["suggest_message"] = ("error", f"{item['title']} is empty. Nothing was saved.")
            return
        used[item["key"]] = terms
    lists = {}
    if "search_phrases" in used:
        lists["jobspy_search_terms"] = lists["mycareersfuture_search_terms"] = used["search_phrases"]
    if "title_keywords" in used:
        lists["relevance_keywords"] = used["title_keywords"]
    settings.save_terms(lists)
    if GOOGLE in used:
        settings.save_google_queries(used[GOOGLE])
        lists[GOOGLE] = used[GOOGLE]  # so its box below shows them too
    for key, terms in lists.items():  # show the new lists in the form below
        st.session_state[f"setting_{key}"] = "\n".join(terms)
    _discard_suggestions()
    st.session_state["suggest_message"] = (
        "success", "Saved: " + ", ".join(item["title"].lower() for item in ticked)
                   + ". They are used the next time you fetch jobs.")


def _render_suggestions():
    """Starter suggestions: lists drafted from the Career setup, edited and accepted by the user."""
    setup = settings.load_setup()
    ready = setup["target_industry"] or setup["target_roles"]
    with st.expander("Suggest starter terms from your Career setup",
                     expanded=bool(st.session_state.get("suggestions_ready"))):
        st.caption("The app suggests search phrases, job title keywords and Google queries from your target "
                   "industry and roles (Career setup tab) and your profile, not from your past roles. "
                   "You check them, and tick the lists to use, before anything is saved.")
        if not st.session_state.get("suggestions_ready"):
            if st.button("Suggest starter terms", disabled=not ready,
                         help=None if ready else "Fill in your target industry or roles on the Career setup tab."):
                _suggest_terms()
        if st.session_state.get("suggestions_ready"):
            google_count = len(settings.load_google_queries())
            for item in SUGGESTED_LISTS:
                st.text_area(item["title"], key=f"suggest_{item['key']}", height=200)
                st.checkbox(item["target"].format(count=google_count), key=f"suggest_use_{item['key']}")
            apply, discard = st.columns([1, 4])
            apply.button("Use the ticked lists", type="primary", on_click=_apply_suggestions)
            discard.button("Discard suggestions", on_click=_discard_suggestions)
        _show_message("suggest_message")


def render_settings():
    """The Search settings view: starter suggestions, then edit the lists, one phrase per line."""
    st.markdown(
        "These are the words the agents search for and filter by. Type **one phrase per line**. "
        "Changes apply the next time you fetch jobs; nothing needs restarting."
    )
    _render_suggestions()
    group = None
    with st.form("search_settings", border=False):
        for item in SETTING_LISTS:
            if item["group"] != group:
                group = item["group"]
                st.markdown(f"#### {group}")
                st.caption(SETTING_GROUP_HELP[group])
            saved = _load_list(item["key"])
            box = f"setting_{item['key']}"
            _fill_box(box, "\n".join(saved))
            st.markdown(f"**{item['title']}** ({len(saved)} saved)")
            st.caption(item["help"])
            st.text_area(item["title"], key=box, height=230, label_visibility="collapsed")
        st.form_submit_button("Save changes", type="primary", on_click=_save_settings)
    # Shown under the button, where the user is looking after clicking it.
    _show_message("settings_message")
    st.caption("Leaving this view without saving discards your edits.")


# ---------------------------------------------------------------------------
# Agent models view
# ---------------------------------------------------------------------------

def _save_models():
    """Save button: save the model typed for every agent, or nothing if a name is not valid.

    Runs as the button's callback, so it may rewrite the text boxes (to show the names without
    stray spaces) before the page is drawn again.
    """
    chosen = {item["key"]: st.session_state[f"model_{item['key']}"].strip() for item in MODEL_AGENTS}
    try:
        settings.save_models(chosen)
    except ValueError as error:
        st.session_state["models_message"] = ("error", f"{error} Nothing was saved.")
        return
    for item in MODEL_AGENTS:
        st.session_state[f"model_{item['key']}"] = chosen[item["key"]]
    names = ", ".join(f"{item['name']}: {chosen[item['key']]}" for item in MODEL_AGENTS)
    st.session_state["models_message"] = (
        "success", f"Saved. {names}. Each agent uses its model the next time it runs.")


def render_models():
    """The Agent models view: type the model each agent should use."""
    st.markdown(
        "Type the name of the AI model each agent should use, exactly as OpenRouter writes it, for "
        "example `openai/gpt-6-luna`. Names are listed at https://openrouter.ai/models. Changes apply "
        "the next time that agent runs; nothing needs restarting."
    )
    saved = settings.load_models()
    with st.form("agent_models", border=False):
        for item in MODEL_AGENTS:
            box = f"model_{item['key']}"
            _fill_box(box, saved[item["key"]])
            st.markdown(f"**{item['name']}** - {item['role']}")
            st.caption(item["help"])
            st.text_input(item["name"], key=box, placeholder="provider/model, for example openai/gpt-6-luna",
                          label_visibility="collapsed")
        st.form_submit_button("Save changes", type="primary", on_click=_save_models)
    # Shown under the button, where the user is looking after clicking it.
    _show_message("models_message")


# ---------------------------------------------------------------------------
# Career setup view: 1. what you look for, 2. your CV, 3. your profile
# ---------------------------------------------------------------------------

def _save_setup():
    """Save button of the Career setup form: tidy the fields and save them all.

    Runs as the button's callback, so it may rewrite the boxes (to show the tidied role
    list) before the page is drawn again. The outcome is left in session_state.
    """
    roles, repeats = settings.clean_terms(st.session_state["setup_target_roles"])
    setup = {field: " ".join(st.session_state[f"setup_{field}"].split())  # one line, no extra spaces
             for field in settings.SETUP_FIELDS if field not in ("target_roles", "target_seniority")}
    setup["target_roles"] = roles
    setup["target_seniority"] = st.session_state["setup_target_seniority"].strip()
    settings.save_setup(setup)
    for field, value in setup.items():
        st.session_state[f"setup_{field}"] = "\n".join(value) if field == "target_roles" else value
    text = "Saved. The next evaluation uses it."
    if repeats:
        text += " Removed repeated role titles: " + ", ".join(repeats) + "."
    st.session_state["setup_message"] = ("success", text)


def _render_setup_form():
    """Step 1: the setup fields, with the seniority guidance beside its box."""
    saved = settings.load_setup()
    for field in settings.SETUP_FIELDS:
        _fill_box(f"setup_{field}", "\n".join(saved[field]) if field == "target_roles" else saved[field])

    st.markdown("#### 1. What you are looking for")
    with st.form("career_setup", border=False):
        st.text_input("Target industry", key="setup_target_industry",
                      placeholder="for example software engineering, healthcare, transaction banking",
                      help="The field you want to work in.")
        st.text_area("Target role titles (one per line)", key="setup_target_roles", height=110,
                     placeholder="Engineering Manager\nSenior Engineering Manager")
        left, right = st.columns([3, 2])
        with left:
            st.text_area("Target seniority", key="setup_target_seniority", height=230,
                         placeholder="A few lines in the words of your field. See the guidance on the right.")
        with right:
            st.markdown(SENIORITY_PROMPTS)
            for field, example in SENIORITY_EXAMPLES:
                st.caption(f"{field}: {example}")
        st.caption("A short text is fine, and you can change it at any time: the change applies to the "
                   "next evaluation. A role clearly below the lowest level you accept scores no more than "
                   f"{load_config('thresholds.json')['below_level_block_b_max']} on seniority (Block B).")
        pay_left, pay_right = st.columns(2)
        pay_left.text_input("Current pay, with currency", key="setup_current_pay",
                            placeholder="for example SGD 150,000 a year")
        pay_right.text_input("Expected pay, with currency", key="setup_expected_pay",
                             placeholder="for example SGD 170,000 to 200,000 a year")
        st.text_input("Current industry (only if you are changing career)", key="setup_current_industry",
                      placeholder="for example hospital nursing; leave empty otherwise",
                      help="Filled in, it tells the agents you are changing career: jobs in your target field "
                           "get credit for transferable skills, and the gap is named honestly.")
        st.form_submit_button("Save setup", type="primary", on_click=_save_setup)
    _show_message("setup_message")
    if not saved["target_seniority"]:
        st.info("Target seniority is empty, so seniority (Block B) is judged from your CV and profile alone.")


def _save_cv(upload):
    """Save button for a checked CV: keep the Word file (if any) and write master_cv.md."""
    if settings.CV_FILE.exists() and not st.session_state.get("cv_replace_ok"):
        st.session_state["cv_message"] = ("error", "Tick the box to confirm replacing your current CV. "
                                                   "Nothing was saved.")
        return
    if upload.name.lower().endswith(".docx"):
        settings.save_word_cv(upload.name, upload.getvalue())
    settings.save_text(settings.CV_FILE, st.session_state["cv_draft"])
    st.session_state["cv_saved_id"] = upload.file_id
    st.session_state["cv_message"] = ("success", "Saved your CV to profile/master_cv.md.")
    # A profile written from the earlier CV may now be out of date: offer to update it.
    st.session_state["cv_is_new"] = settings.PROFILE_FILE.exists()


def _render_cv_step():
    """Step 2: upload a CV (.docx or .md), check the converted text, save it."""
    st.markdown("#### 2. Your CV")
    cv = settings.read_text(settings.CV_FILE)
    st.caption(f"Saved: `profile/master_cv.md` ({len(cv.splitlines())} lines). Uploading a new CV replaces it."
               if cv else "No CV saved yet. Upload your CV as a Word file (.docx) or as markdown (.md).")
    upload = st.file_uploader("Upload your CV", type=["docx", "md"], key="cv_upload")
    if upload is None or upload.file_id == st.session_state.get("cv_saved_id"):
        _show_message("cv_message")
        return
    if st.session_state.get("cv_converted_id") != upload.file_id:  # a new upload: convert it once
        data = upload.getvalue()
        st.session_state["cv_draft"] = (settings.docx_to_markdown(data) if upload.name.lower().endswith(".docx")
                                        else data.decode("utf-8"))
        st.session_state["cv_converted_id"] = upload.file_id
    st.markdown("Check the text below and correct it before saving. Word layouts such as two columns, "
                "tables or text boxes can come out in the wrong order.")
    st.text_area("Your CV as markdown", key="cv_draft", height=420)
    if cv:
        st.checkbox("Replace my current CV. Edits I made to profile/master_cv.md will be lost.",
                    key="cv_replace_ok")
    st.button("Save as my CV", type="primary", on_click=_save_cv, args=(upload,))
    _show_message("cv_message")


def _save_profile():
    """Save button for a checked profile draft."""
    if settings.PROFILE_FILE.exists() and not st.session_state.get("profile_replace_ok"):
        st.session_state["profile_message"] = ("error", "Tick the box to confirm replacing your current "
                                                        "profile. Nothing was saved.")
        return
    settings.save_text(settings.PROFILE_FILE, st.session_state["profile_draft"])
    st.session_state["profile_message"] = ("success", "Saved your profile to profile/candidate_profile.md. "
                                                      "The next evaluation uses it.")
    _discard_profile_draft()


def _discard_profile_draft():
    for key in ("profile_draft", "profile_before", "profile_replace_ok", "cv_is_new"):
        st.session_state.pop(key, None)


def _draft_profile(update):
    """Ask the profile drafter for a draft (one LLM call) and put it in the edit box."""
    current = settings.read_text(settings.PROFILE_FILE) if update else ""
    with st.spinner("Drafting your profile. This takes up to a minute."):
        try:
            draft = draft_profile(settings.read_text(settings.CV_FILE), settings.load_setup(), current)
        except Exception as error:  # show the failure on the page instead of a stack trace
            st.session_state["profile_message"] = ("error", f"Could not draft the profile: {error}")
            return
    st.session_state["profile_draft"] = draft
    st.session_state["profile_before"] = current
    st.rerun()  # draw the page again: the draft shows and the buttons go (docs/debug.md #54)


def _render_profile_step():
    """Step 3: draft the profile from the CV (or update it after a new CV), edit, save."""
    st.markdown("#### 3. Your profile")
    has_cv, profile = settings.CV_FILE.exists(), settings.read_text(settings.PROFILE_FILE)
    st.caption("Saved: `profile/candidate_profile.md`. It gives the direction (what you want); your CV gives "
               "the evidence. Agent 1 scores every job against both." if profile else
               "No profile yet. The app can draft one from your CV and step 1, for you to check and edit.")
    if "profile_draft" not in st.session_state:
        if st.session_state.get("cv_is_new"):
            st.info("Your profile was written from your earlier CV. Update it from the new one? "
                    "You see the changes before anything is saved.")
            if st.button("Update my profile from the new CV", type="primary"):
                _draft_profile(update=True)
        if st.button("Draft my profile from my CV", disabled=not has_cv,
                     help=None if has_cv else "Save your CV in step 2 first."):
            _draft_profile(update=False)
    if "profile_draft" in st.session_state:
        st.markdown("Check and edit the draft. Replace every `[TO FILL: ...]` with your own words: "
                    "nothing is used until you save it.")
        st.text_area("Profile draft", key="profile_draft", height=500)
        if st.session_state.get("profile_before"):
            changes = "".join(difflib.unified_diff(
                st.session_state["profile_before"].splitlines(keepends=True),
                st.session_state["profile_draft"].splitlines(keepends=True),
                "current profile", "updated draft"))
            with st.expander("What changed"):
                st.code(changes or "No changes.", language="diff")
        if profile:
            st.checkbox("Replace my current profile.", key="profile_replace_ok")
        save, discard = st.columns([1, 4])
        save.button("Save as my profile", type="primary", on_click=_save_profile)
        discard.button("Discard draft", on_click=_discard_profile_draft)
    _show_message("profile_message")


def render_setup():
    """The Career setup view: what you look for, your CV, your profile."""
    st.markdown("Tell the agents who you are and what you are looking for, in three steps. Everything is "
                "saved on this computer only, and changes apply to the next evaluation.")
    _render_setup_form()
    st.divider()
    _render_cv_step()
    st.divider()
    _render_profile_step()
