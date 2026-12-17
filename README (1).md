# 🚀 Agentic Internship Finder

An agentic AI app that reads your resume, hunts **live internship postings** across multiple job sites, and ranks them using **retrieval-augmented (RAG) matching**. For each posting it shows a match score, why it fits, what you're missing, a tip, and the pay (paid / unpaid / expected stipend).

Built with Streamlit and Groq. A full run usually takes about 20–40 seconds.

## Features

- **Three cooperating agents** (profile analysis, tool-calling job search, RAG-grounded matching)
- **Live postings** from LinkedIn (public job search, last 30 days), Internshala, and Remotive (remote roles)
- **RAG over your resume**: the most relevant resume chunks are retrieved for each posting and used as evidence for scoring
- **Pay detection**: paid / unpaid / not stated, with the stipend amount when available, plus pay filters
- **Skill-gap analysis**: lists what each posting asks for and which of those skills your resume doesn't show
- **Transparent**: expandable candidate profile, agent trace (every search the Scout ran), and the retrieved resume evidence per result
- **Graceful fallbacks**: if the LLM step fails, you still get postings ordered by resume similarity, plus the actual error message

## How it works

```
Resume PDF + preferences
        │
        ▼
┌──────────────────────┐
│ Agent 1              │  extracts skills, projects, level,
│ Profile Analyst      │  and best search keywords
└──────────┬───────────┘
           ▼
┌──────────────────────┐   search_jobs(source, keyword, location)
│ Agent 2              │──► LinkedIn / Internshala / Remotive
│ Job Scout            │   runs searches in parallel, refines the
│ (tool-calling)       │   search if results are thin (max 3 rounds)
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│ RAG retrieval        │  1. prefilter postings by similarity to resume
│ (TF-IDF, scikit-learn)│ 2. fetch full descriptions + detect pay
│                      │  3. apply pay filters
│                      │  4. retrieve top resume chunks per posting
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│ Agent 3              │  scores postings using ONLY the retrieved
│ Match Analyst        │  resume evidence; lists requirements, gaps,
│                      │  tips, and a pay estimate if pay isn't stated
└──────────────────────┘
```

### Why it's fast
Each agent is a direct Groq call (no heavy agent framework). Fetching runs in parallel. The Scout is capped at 3 rounds, and only the 12 best-matching postings are sent to the ranking LLM.

## Setup

**Requirements:** Python 3.9+ and a free [Groq API key](https://console.groq.com)

```bash
# (recommended) virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
streamlit run agentic_app.py
```

`requirements.txt`:

```
streamlit
pypdf
requests
beautifulsoup4
groq
scikit-learn
```

## Usage

1. Paste your Groq API key in the sidebar
2. Upload your resume (PDF)
3. Set your preferences:
   - **Target Role / Domain**, e.g. `Software Engineering or AI/ML Internship`
   - **Location / Mode**, e.g. `Remote or Bengaluru`
   - **Pay**: `Any`, `Exclude unpaid`, or `Confirmed paid only`
   - **Min stipend (₹/month)**: `0` means no minimum
4. Click **Run Agents**

### Understanding the output

Each result shows:

| Field | Meaning |
|-------|---------|
| 💰 / 🚫 / ❓ | Paid (with amount if known) / Unpaid / Not stated |
| Match Score | 1–10 fit, based on retrieved resume evidence |
| Why it fits | Specific resume skills/projects matching the posting |
| Posting asks for | Up to 5 requirements extracted from the posting |
| Gap | Required skills your resume doesn't show |
| Tip | One concrete way to improve your chances |
| Expected pay | **AI estimate**, shown only when the posting states no pay. It is a rough guess, not from the posting |

### Where pay information comes from

1. **The listing's stipend field** (Internshala and Remotive provide this), the most reliable
2. **The posting text**, scanned for phrases like "unpaid" or "stipend of ₹15k per month"
3. **An AI estimate** when nothing is stated, labeled as an estimate

LinkedIn rarely lists stipends, so many LinkedIn results will show "Not stated".

### Pay filter behavior

- `Exclude unpaid` removes postings known to be unpaid and keeps unknown ones
- `Confirmed paid only` keeps only postings with confirmed pay
- The minimum stipend applies to rupee amounts per month. Postings whose pay can't be compared (other currencies, hourly rates, or no amount) are kept, unless `Confirmed paid only` is selected
- When a pay filter is on, the app checks up to 20 candidates instead of 14, since some get filtered out

## Configuration

| Setting | Location | Default |
|---------|----------|---------|
| Model | Sidebar dropdown | `llama-3.3-70b-versatile` (or `openai/gpt-oss-120b`) |
| Scout max rounds | `scout_agent()` | 3 |
| Candidates before description fetch | `prefilter(keep=...)` | 14 (20 with a pay filter) |
| Postings sent to ranking LLM | main flow | 12 |
| Stored description length | `fetch_description()` | 3000 characters |
| Resume text used | `extract_resume_text()` | First 4000 characters |

## Troubleshooting

**"Match Analyst failed: ..." appears**
The error message shows the actual cause. The most common one is Groq's free-tier rate limit. The app automatically retries once with a smaller batch after a short wait. If it still fails, wait a minute and rerun.

**Everything says "Not stated" for pay**
Expected for LinkedIn-heavy results. Check the Agent trace to confirm that Internshala searches returned results, since Internshala has the best pay data.

**Gaps look vague or say "(inferred)"**
Check the status line `Fetched descriptions for X/Y postings`. If X is low, the description endpoints are failing or rate-limiting you, so the model only had job titles to work with. Wait a few minutes and rerun.

**Internshala or LinkedIn returns nothing**
Both are scraped, so their page structure can change and requests can be throttled. Check the CSS selectors in `fetch_internshala()` and `fetch_linkedin()`, or wait and retry.

**Scout falls back to plain searches**
Occasionally the model's tool-calling fails. The Agent trace shows this, and the app then runs deterministic searches with your profile keywords so you still get results.

## Limitations

- Scraping depends on third-party page structure, which can change without notice, and may be restricted by a site's terms of service. This project is intended for personal use, so check each site's terms before using it more widely.
- Retrieval uses TF-IDF keyword similarity, not semantic embeddings, so it can miss synonyms (for example "ML" vs "machine learning").
- Expected-pay estimates are rough AI guesses, not data.
- Scanned or image-only PDFs won't work, because text can't be extracted.
- The free Groq tier has tight per-minute token limits, which is why the number of postings ranked at once is capped.

## Roadmap ideas

- Swap TF-IDF for embedding-based retrieval (for example `fastembed`)
- Paginate LinkedIn results for more postings
- Use the [Adzuna API](https://developer.adzuna.com/) for reliable India job data without scraping
- Export results to CSV
- Add a Cover Letter agent that drafts a tailored note for the top matches
