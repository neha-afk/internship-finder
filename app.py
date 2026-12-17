import re
import json
from concurrent.futures import ThreadPoolExecutor

import requests
import streamlit as st
from bs4 import BeautifulSoup
from pypdf import PdfReader

st.set_page_config(page_title="Internship Finder", page_icon="🚀", layout="wide")
st.title("🚀 Internship Finder")
st.markdown("Pulls live postings from LinkedIn, Internshala and Remotive, then ranks them against your resume.")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
TIMEOUT = 10


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("1. Groq API Key (for ranking)")
    groq_api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    st.caption("Optional: without it you still get the live listings, just unranked.")

    st.header("2. Resume")
    uploaded_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])

    st.header("3. Preferences")
    role_pref = st.text_input("Target Role / Domain", value="Software Engineering or AI/ML Internship")
    location_pref = st.text_input("Location / Mode", value="Remote or Bengaluru")
    model_name = st.selectbox("Ranking model", ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"])


# ---------------- HELPERS ----------------
def split_terms(s: str):
    parts = re.split(r",|\bor\b|\band\b", s, flags=re.I)
    cleaned = []
    for p in parts:
        p = re.sub(r"\binternships?\b", "", p, flags=re.I).strip()
        if p:
            cleaned.append(p)
    return cleaned


def extract_resume_text(pdf_file) -> str:
    reader = PdfReader(pdf_file)
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    return text[:3000]


def job(title, company, location, url, source, posted="", extra=""):
    return {
        "title": title.strip(), "company": company.strip(), "location": location.strip(),
        "url": url, "source": source, "posted": posted, "extra": extra,
    }


# ---------------- SOURCES ----------------
def fetch_linkedin(kw, loc, remote):
    url = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
    params = {"keywords": f"{kw} intern", "location": loc, "f_E": "1",  # f_E=1 -> internships
              "f_TPR": "r2592000", "start": 0}                          # last 30 days
    if remote:
        params["f_WT"] = "2"
    r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
    if r.status_code != 200:
        return []
    soup = BeautifulSoup(r.text, "html.parser")
    out = []
    for li in soup.select("li"):
        a = li.select_one("a.base-card__full-link")
        if not a:
            continue
        g = lambda sel: (li.select_one(sel).get_text(" ", strip=True) if li.select_one(sel) else "")
        t = li.select_one("time")
        out.append(job(g(".base-search-card__title"), g(".base-search-card__subtitle"),
                       g(".job-search-card__location"), a["href"].split("?")[0],
                       "LinkedIn", t.get("datetime", "") if t else ""))
    return out


def fetch_internshala(kw):
    slug = re.sub(r"[^a-z0-9]+", "-", kw.lower()).strip("-")
    r = requests.get(f"https://internshala.com/internships/keywords-{slug}/",
                     headers=HEADERS, timeout=TIMEOUT)
    if r.status_code != 200:
        return []
    soup = BeautifulSoup(r.text, "html.parser")
    out = []
    for card in soup.select("div.individual_internship"):
        a = card.select_one("a.job-title-href") or card.select_one("a[href*='/internship/detail']")
        href = (a.get("href") if a else None) or card.get("data-href")
        if not href:
            continue
        txt = lambda sel: (card.select_one(sel).get_text(" ", strip=True) if card.select_one(sel) else "")
        title = a.get_text(" ", strip=True) if a else txt(".job-internship-name")
        if href.startswith("/"):
            href = "https://internshala.com" + href
        out.append(job(title, txt(".company-name"), txt(".locations"), href,
                       "Internshala", "", f"Stipend: {txt('.stipend')}"))
    return out


def fetch_remotive(kw):
    r = requests.get("https://remotive.com/api/remote-jobs", params={"search": kw, "limit": 50},
                     headers=HEADERS, timeout=TIMEOUT)
    if r.status_code != 200:
        return []
    out = []
    for j in r.json().get("jobs", []):
        if "intern" not in j.get("title", "").lower():
            continue
        out.append(job(j["title"], j.get("company_name", ""), j.get("candidate_required_location", "Remote"),
                       j["url"], "Remotive", j.get("publication_date", "")[:10]))
    return out


@st.cache_data(ttl=900, show_spinner=False)  # repeat searches within 15 min are instant
def fetch_all(role_pref: str, location_pref: str):
    kws = split_terms(role_pref)[:2] or ["software"]
    loc_terms = split_terms(location_pref)[:2] or ["India"]
    wants_remote = any("remote" in l.lower() for l in loc_terms)

    tasks = []
    for kw in kws:
        for loc in loc_terms:
            if "remote" in loc.lower():
                tasks.append((fetch_linkedin, (kw, "India", True)))
            else:
                tasks.append((fetch_linkedin, (kw, loc, False)))
        tasks.append((fetch_internshala, (kw,)))
        if wants_remote:
            tasks.append((fetch_remotive, (kw,)))

    def run(t):
        fn, args = t
        try:
            return fn(*args)
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(run, tasks))

    seen, jobs = set(), []
    for batch in results:
        for j in batch:
            if j["url"] and j["title"] and j["url"] not in seen:
                seen.add(j["url"])
                jobs.append(j)
    return jobs[:30]


# ---------------- RANKING (single LLM call) ----------------
def rank_jobs(jobs, resume_text, role_pref, location_pref, api_key, model):
    from groq import Groq
    client = Groq(api_key=api_key)

    listing = "\n".join(
        f"{i} | {j['title']} | {j['company']} | {j['location']} | {j['source']} {j['extra']}"
        for i, j in enumerate(jobs)
    )
    prompt = f"""Candidate wants: {role_pref} | Location: {location_pref}

RESUME:
{resume_text}

INTERNSHIP LISTINGS (id | title | company | location | source):
{listing}

Pick the 8 best-fitting listings for this candidate and rank them best first.
Return ONLY JSON in this form:
{{"rankings":[{{"id":<int id from list>,"score":<1-10>,"why":"<specific resume skills/projects that match>","tip":"<one quick tip to improve chances>"}}]}}
Use only ids that appear in the list."""

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content).get("rankings", [])


def show_job(j, prefix=""):
    st.markdown(f"**{prefix}[{j['title']}]({j['url']})**  \n"
                f"{j['company']} · {j['location']} · _{j['source']}_ {j['posted']} {j['extra']}")


# ---------------- MAIN ----------------
if st.button("🔍 Find & Rank Internships", type="primary"):
    if not uploaded_file:
        st.error("Please upload your resume PDF in the sidebar.")
        st.stop()

    with st.spinner("Fetching live postings..."):
        jobs = fetch_all(role_pref, location_pref)

    if not jobs:
        st.warning("No postings came back. A source may be rate-limiting you; wait a minute and retry, "
                   "or loosen the role/location text.")
        st.stop()

    st.success(f"Found {len(jobs)} live postings.")

    if not groq_api_key:
        st.info("Add a Groq API key in the sidebar to get them ranked against your resume.")
        for j in jobs:
            show_job(j)
            st.markdown("---")
        st.stop()

    resume_text = extract_resume_text(uploaded_file)
    with st.spinner("Ranking against your resume..."):
        try:
            rankings = rank_jobs(jobs, resume_text, role_pref, location_pref, groq_api_key, model_name)
        except Exception as e:
            st.error(f"Ranking failed ({e}). Showing unranked listings instead.")
            rankings = []

    if rankings:
        n = 0
        for r in rankings:
            try:
                j = jobs[int(r["id"])]
            except (KeyError, ValueError, IndexError):
                continue
            n += 1
            show_job(j, prefix=f"#{n} ")
            st.markdown(f"**Match Score:** {r.get('score', '?')}/10  \n"
                        f"**Why it fits:** {r.get('why', '')}  \n"
                        f"**Tip:** {r.get('tip', '')}")
            st.markdown("---")
    else:
        for j in jobs:
            show_job(j)
            st.markdown("---")