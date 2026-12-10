# CareerBuddyAgent

An AI-powered job search agent for jobs in Singapore. You set it up for your
own field with your CV, a short profile and the employers you want. It finds
new roles, scores each one against your setup, ranks the best matches and
drafts your outreach.

![CareerBuddyAgent chat UI](images/atwork.png)

## Objectives

Job postings are spread across many platforms and arrive in high volume, so
relevant roles are easy to miss and checking them by hand takes hours.
CareerBuddyAgent automates the search end to end:

- **Discover** new postings from several job sources (MyCareersFuture and
  Indeed).
- **Evaluate** each role against your career setup, CV, profile and employer
  list, and give it a score.
- **Rank** the roles and write a report of the best matches.
- **Prepare outreach** (LinkedIn message, cover letter, tailored CV) for the
  top roles and for any other role you pick.

You stay in control: the agents draft, you decide. Everything runs locally on
your own machine, and your personal files never leave it except as prompts to
the AI model.

## Set up on your machine

### 1. Prerequisites

- **Python 3.12**
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** (Python
  package manager)
- **An OpenRouter API key** (required). OpenRouter is one account that gives
  you access to many AI models, so the agents can think and write. You top up
  a small credit balance and pay only for what you use:
  https://openrouter.ai/keys
- **A Serper API key** (optional, recommended). Serper lets the app run Google
  searches for job postings. Without it the app still finds jobs on Indeed and
  MyCareersFuture, but you miss what Google turns up. New accounts get free
  search credits: https://serper.dev

### 2. Clone and install

```bash
git clone https://github.com/chongming-koh/job-radar-agent.git
cd job-radar-agent
uv sync                              # creates .venv and installs dependencies
uv run playwright install chromium   # browser used to read full job postings
```

### 3. Add your API keys

Copy the template and fill in your keys:

```bash
copy .env.example .env     # Windows
cp .env.example .env       # macOS / Linux
```

Then open `.env` and set:

```
OPENROUTER_API_KEY=your-key-here
SERPER_API_KEY=your-key-here
```

Paste each key after the `=` sign, with no quotes or spaces. You can leave
`SERPER_API_KEY` empty and the app will skip Google search.

### 4. Start the app

```bash
uv run python main.py
```

The chat UI opens in your browser at `http://127.0.0.1:8501` (local only).

### 5. Try it with the example user (optional)

The repo includes a complete made-up user, Sam Lee, an engineering manager in
Singapore, in the files ending in `_example`. To see the app work before
entering your own details, copy them to the real file names:

```bash
# Windows
copy config\career_setup_example.json config\career_setup.json
copy profile\master_cv_example.md profile\master_cv.md
copy profile\candidate_profile_example.md profile\candidate_profile.md
copy profile\employer_tiers_example.md profile\employer_tiers.md

# macOS / Linux
cp config/career_setup_example.json config/career_setup.json
cp profile/master_cv_example.md profile/master_cv.md
cp profile/candidate_profile_example.md profile/candidate_profile.md
cp profile/employer_tiers_example.md profile/employer_tiers.md
```

Then go to the **Chat** tab, type `fetch jobs`, then `evaluate`.

### 6. Set it up for your own field

The app knows nothing about you until you tell it. Do these in order in the
app (the files they save are gitignored, so they stay on your computer):

1. **Career setup tab, step 1 - What you are looking for.** Target industry,
   job titles, seniority and (optionally) pay. Press **Save setup**.
2. **Career setup tab, step 2 - Your CV.** Upload a Word (`.docx`) or markdown
   CV, check the converted text, press **Save as my CV**.
3. **Career setup tab, step 3 - Your profile.** Press **Draft my profile from
   my CV**, replace every `[TO FILL: ...]` with your own words, press **Save as
   my profile**.
4. **Your employers (a file).** Copy `profile/employer_tiers_dummy.md` to
   `profile/employer_tiers.md` and list the employers you want in four tiers.
   Employers you do not list score lower on Employer Quality.
5. **Search settings tab.** Press **Suggest starter terms**, tick the lists
   you want and press **Use the ticked lists**. Adjust the searches (Indeed,
   MyCareersFuture and Google) and the title filters for your field and press
   **Save changes**.
6. **Agent models tab (optional).** Choose the OpenRouter model each agent
   uses. Every agent calls tools, so pick models that support tool calling.

### 7. Run a search

In the **Chat** tab:

1. `fetch jobs` - searches the job sources (or name one, e.g.
   `fetch jobs from MyCareersFuture`).
2. `evaluate` - scores and ranks every role and writes a report.
3. Ask for outreach drafts for any role in the ranking.

All outputs are saved as markdown files under `jobs/`. The **What can I
type?** panel in the chat lists every instruction.
