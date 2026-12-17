"""
Agentic + RAG Internship Finder

Agents
  1. Profile Analyst  - reads the resume, extracts skills + search keywords
  2. Job Scout        - tool-calling agent; decides which sources/keywords to search,
                        and refines its search if results are thin
  3. Match Analyst    - RAG: retrieves the most relevant resume chunks for each job,
                        then scores jobs grounded in that retrieved evidence
"""
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import streamlit as st
from bs4 import BeautifulSoup
from pypdf import PdfReader
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Agentic Internship Finder", page_icon="🚀", layout="wide")
st.title("🚀 Agentic Internship Finder")
st.markdown("Three AI agents analyse your resume, hunt live postings, and rank them using retrieval-grounded matching.")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
TIMEOUT = 10

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("1. Groq API Key")
    groq_api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    st.caption("Free key at console.groq.com")

    st.header("2. Resume")
    uploaded_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])

    st.header("3. Preferences")
    role_pref = st.text_input("Target Role / Domain", value="Software Engineering or AI/ML Internship")
    location_pref = st.text_input("Location / Mode", value="Remote or Bengaluru")
    pay_pref = st.selectbox("Pay", ["Any", "Exclude unpaid", "Confirmed paid only"])
    min_stipend = st.number_input("Min stipend (₹/month, 0 = no minimum)", min_value=0, value=0, step=1000)
    st.caption("Postings whose stipend can't be compared are kept, unless you pick 'Confirmed paid only'.")
    model_name = st.selectbox("Model", ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"])


# ---------------- GENERIC HELPERS ----------------
def split_terms(s: str):
    parts = re.split(r",|\bor\b|\band\b", s, flags=re.I)
    out = []
    for p in parts:
        p = re.sub(r"\binternships?\b", "", p, flags=re.I).strip()
        if p:
            out.append(p)
    return out


def extract_resume_text(pdf_file) -> str:
    reader = PdfReader(pdf_file)
    return "\n".join((p.extract_text() or "") for p in reader.pages)[:4000]


def job(title, company, location, url, source, posted="", extra="", desc="", stipend=""):
    return {"title": title.strip(), "company": company.strip(), "location": location.strip(),
            "url": url, "source": source, "posted": posted, "extra": extra, "desc": desc,
            "stipend": (stipend or "").strip()}


def dedupe(jobs):
    seen, out = set(), []
    for j in jobs:
        if j["url"] and j["title"] and j["url"] not in seen:
            seen.add(j["url"])
            out.append(j)
    return out


def llm_json(client, model, prompt, temperature=0.2):
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}],
        temperature=temperature, response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content or ""
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)) if m else {}


# ---------------- JOB SOURCES (the Scout's tools) ----------------
def fetch_linkedin(kw, loc, remote):
    url = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search"
    params = {"keywords": f"{kw} intern", "location": loc, "f_E": "1", "f_TPR": "r2592000", "start": 0}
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
    r = requests.get(f"https://internshala.com/internships/keywords-{slug}/", headers=HEADERS, timeout=TIMEOUT)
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
                       "Internshala", stipend=txt(".stipend")))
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
        desc = BeautifulSoup(j.get("description", ""), "html.parser").get_text(" ", strip=True)[:3000]
        out.append(job(j["title"], j.get("company_name", ""), j.get("candidate_required_location", "Remote"),
                       j["url"], "Remotive", j.get("publication_date", "")[:10], desc=desc,
                       stipend=str(j.get("salary", "") or "")))
    return out


def run_search(source, keyword, location):
    try:
        if source == "linkedin":
            remote = "remote" in location.lower()
            loc = "India" if (remote or not location.strip()) else location
            return fetch_linkedin(keyword, loc, remote)
        if source == "internshala":
            return fetch_internshala(keyword)
        if source == "remotive":
            return fetch_remotive(keyword)
    except Exception:
        return []
    return []


def fetch_description(j):
    """Fetch the full posting text so the Match Analyst has something real to compare against."""
    if j["desc"]:
        return j["desc"]
    try:
        if j["source"] == "LinkedIn":
            m = re.search(r"(\d{6,})/?$", j["url"])
            if m:
                r = requests.get(f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{m.group(1)}",
                                 headers=HEADERS, timeout=TIMEOUT)
                el = BeautifulSoup(r.text, "html.parser").select_one(".show-more-less-html__markup")
                return el.get_text(" ", strip=True)[:3000] if el else ""
        elif j["source"] == "Internshala":
            r = requests.get(j["url"], headers=HEADERS, timeout=TIMEOUT)
            soup = BeautifulSoup(r.text, "html.parser")
            el = soup.select_one(".internship_details") or soup.select_one(".detail_view")
            return el.get_text(" ", strip=True)[:3000] if el else ""
    except Exception:
        pass
    return ""


# ---------------- PAY DETECTION ----------------
_CUR = r"(?:₹|rs\.?|inr|\$|usd|€|eur|£|gbp)"
AMOUNT_RE = re.compile(
    rf"({_CUR})\s?(\d[\d,]*(?:\.\d+)?)(k\b)?"
    rf"(?:\s?(?:-|–|to)\s?(?:{_CUR})?\s?(\d[\d,]*(?:\.\d+)?)(k\b)?)?"
    rf"(?:\s?(?:/|per|a)\s?(month|mo|hour|hr|week|year|yr|annum)\b)?",
    re.I,
)
UNPAID_RE = re.compile(r"\b(unpaid|no stipend|without (?:a )?stipend|not paid|non-paid|"
                       r"volunteer(?:ing)? (?:position|role|basis))\b", re.I)
PAID_HINT_RE = re.compile(r"\b(paid internship|stipend|salary|compensation|pay)\b", re.I)
SYMBOLS = {"₹": "₹", "rs": "₹", "rs.": "₹", "inr": "₹", "$": "$", "usd": "$",
           "€": "€", "eur": "€", "£": "£", "gbp": "£"}


def parse_amount(text):
    m = AMOUNT_RE.search(text or "")
    if not m:
        return None
    cur, lo, lo_k, hi, hi_k, per = m.groups()
    num = lambda x, k: (float(x.replace(",", "").rstrip(".")) * (1000 if k else 1)) if x else None
    lo_v, hi_v = num(lo, lo_k), num(hi, hi_k)
    if hi_v is None:
        hi_v = lo_v
    if hi_k and not lo_k and lo_v is not None and lo_v < 1000 <= hi_v:  # "10-15k"
        lo_v *= 1000
    period = {"mo": "month", "hr": "hour", "yr": "year", "annum": "year"}.get((per or "").lower(),
                                                                              (per or "").lower())
    return {"symbol": SYMBOLS.get(cur.lower(), cur), "lo": lo_v, "hi": hi_v, "period": period}


def fmt_amount(a):
    s = f"{a['symbol']}{a['lo']:,.0f}"
    if a["hi"] and a["hi"] != a["lo"]:
        s += f" – {a['hi']:,.0f}"
    return s + (f" /{a['period']}" if a["period"] else "")


def detect_pay(j):
    """Returns {'status': paid|unpaid|unknown, 'label': str, 'amount': dict|None}."""
    unknown = {"status": "unknown", "label": "Not stated", "amount": None}
    s = (j.get("stipend") or "").strip()
    if s:
        if UNPAID_RE.search(s) or s.lower() in ("none", "-", "n/a"):
            return {"status": "unpaid", "label": "Unpaid", "amount": None}
        a = parse_amount(s)
        if a:
            return {"status": "paid", "label": fmt_amount(a), "amount": a}
        return {"status": "paid", "label": s, "amount": None}  # e.g. "Performance based"
    text = f"{j.get('title', '')} {j.get('desc', '')}"
    if UNPAID_RE.search(text):
        return {"status": "unpaid", "label": "Unpaid (per posting text)", "amount": None}
    a = parse_amount(text)
    if a and PAID_HINT_RE.search(text):
        return {"status": "paid", "label": fmt_amount(a) + " (from posting text)", "amount": a}
    if re.search(r"\bpaid internship\b", text, re.I):
        return {"status": "paid", "label": "Paid (amount not stated)", "amount": None}
    return unknown


def meets_min(j, min_stipend):
    p = j["pay"]
    if p["status"] == "unpaid":
        return False
    a = p["amount"]
    if not a or a["symbol"] != "₹" or a["period"] not in ("month", ""):
        return True  # can't compare, keep it
    return (a["hi"] or 0) >= min_stipend


def pay_filter(jobs, pay_pref, min_stipend):
    out = []
    for j in jobs:
        status_ = j["pay"]["status"]
        if pay_pref != "Any" and status_ == "unpaid":
            continue
        if pay_pref == "Confirmed paid only" and status_ != "paid":
            continue
        if min_stipend and not meets_min(j, min_stipend):
            continue
        out.append(j)
    return out


def pay_badge(j):
    p = j.get("pay")
    if not p:
        return ""
    return {"paid": "💰 ", "unpaid": "🚫 ", "unknown": "❓ "}[p["status"]] + p["label"]


# ---------------- AGENT 1: PROFILE ANALYST ----------------
def profile_agent(client, model, resume_text, role_pref):
    prompt = f"""You are a technical recruiter. Analyse this resume for an internship search.
Target: {role_pref}

RESUME:
{resume_text}

Return ONLY JSON:
{{"name": "<candidate name or ''>",
  "skills": ["<top 10 concrete technical skills>"],
  "projects": ["<up to 3 projects, 10 words each>"],
  "level": "<e.g. 2nd-year B.Tech, CS>",
  "search_keywords": ["<4-5 short job-search keywords (1-3 words) best matching this candidate, e.g. 'machine learning', 'python backend'>"]}}"""
    try:
        return llm_json(client, model, prompt)
    except Exception:
        return {"name": "", "skills": [], "projects": [], "level": "",
                "search_keywords": split_terms(role_pref)}


# ---------------- AGENT 2: JOB SCOUT (tool-calling) ----------------
SCOUT_TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_jobs",
        "description": "Search one job source for internship postings. Returns result count and sample titles.",
        "parameters": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "enum": ["linkedin", "internshala", "remotive"]},
                "keyword": {"type": "string", "description": "Short role/skill keyword, e.g. 'machine learning'"},
                "location": {"type": "string", "description": "A city name, or 'Remote'"},
            },
            "required": ["source", "keyword", "location"],
        },
    },
}]


def scout_agent(client, model, profile, role_pref, location_pref, log):
    collected = []
    system = (
        "You are an internship Scout agent. You have one tool: search_jobs. "
        "ROUND 1: issue several search_jobs calls at once, covering different sources (linkedin, internshala, "
        "remotive for remote roles) and different keywords drawn from the candidate profile. "
        "After seeing results, if the total is under 15 postings or a keyword returned 0, do ONE more round with "
        "broader or alternative keywords. Then stop calling tools and reply with the single word DONE. "
        "Never exceed 3 rounds."
    )
    user = (f"Target role: {role_pref}\nLocation preference: {location_pref}\n"
            f"Candidate skills: {', '.join(profile.get('skills', [])[:8])}\n"
            f"Suggested keywords: {', '.join(profile.get('search_keywords', []))}")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

    for rnd in range(1, 4):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, tools=SCOUT_TOOLS,
                tool_choice="auto", temperature=0.1)
        except Exception as e:
            log.append(f"Scout round {rnd}: LLM/tool-call error ({str(e)[:80]}), stopping.")
            break
        msg = resp.choices[0].message
        if not msg.tool_calls:
            log.append(f"Scout round {rnd}: decided it has enough results.")
            break

        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                           for tc in msg.tool_calls],
        })

        def exec_call(tc):
            try:
                args = json.loads(tc.function.arguments)
            except Exception:
                args = {}
            return tc, args, run_search(args.get("source", ""), args.get("keyword", ""), args.get("location", ""))

        with ThreadPoolExecutor(max_workers=8) as ex:
            outs = list(ex.map(exec_call, msg.tool_calls))

        for tc, args, res in outs:
            collected.extend(res)
            log.append(f"Scout round {rnd}: search_jobs({args.get('source')}, '{args.get('keyword')}', "
                       f"'{args.get('location')}') -> {len(res)} results")
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps({"results": len(res),
                                                    "sample_titles": [r['title'] for r in res[:4]]})})
    return dedupe(collected)


# ---------------- RAG: RETRIEVAL OVER THE RESUME ----------------
def chunk_resume(text, size=280):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    chunks, cur = [], ""
    for l in lines:
        if len(cur) + len(l) < size:
            cur += " " + l
        else:
            if cur.strip():
                chunks.append(cur.strip())
            cur = l
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def similarity_matrix(chunks, texts):
    """TF-IDF cosine similarity: rows = job texts, cols = resume chunks."""
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    mat = vec.fit_transform(chunks + texts)
    return cosine_similarity(mat[len(chunks):], mat[:len(chunks)])


def retrieve_evidence(chunks, texts, k=2):
    if not chunks or not texts:
        return [[] for _ in texts]
    sims = similarity_matrix(chunks, texts)
    out = []
    for row in sims:
        idx = row.argsort()[::-1][:k]
        out.append([(chunks[i], float(row[i])) for i in idx if row[i] > 0])
    return out


def prefilter(jobs, chunks, keep=14):
    """Cheap retrieval step: keep the jobs whose titles look most like the resume."""
    if len(jobs) <= keep or not chunks:
        return jobs[:keep]
    sims = similarity_matrix(chunks, [f"{j['title']} {j['company']}" for j in jobs]).max(axis=1)
    order = sorted(range(len(jobs)), key=lambda i: -sims[i])
    return [jobs[i] for i in order[:keep]]


# ---------------- AGENT 3: MATCH ANALYST (RAG) ----------------
REQ_HEAD_RE = re.compile(
    r"(requirements?|qualifications?|skills?\s*required|skill\(s\)\s*required|what you(?:'|’)ll need|"
    r"who can apply|we(?:'|’)re looking for|must have|eligibility)", re.I)


def requirements_snippet(desc, n):
    """Prefer the part of the posting that lists requirements, not the company intro."""
    if not desc:
        return "not available"
    m = REQ_HEAD_RE.search(desc)
    if m and m.start() > 120:
        return desc[:120] + " ... " + desc[m.start(): m.start() + n]
    return desc[:n]

def matcher_agent(client, model, profile, jobs, evidence, desc_chars=600):
    blocks = []
    for i, j in enumerate(jobs):
        ev = " || ".join(c[:220] for c, _ in evidence[i]) or "(no strong resume match retrieved)"
        blocks.append(f"[{i}] {j['title']} @ {j['company']} ({j['location']}, {j['source']})\n"
                      f"Pay: {j['pay']['label']}\n"
                      f"Posting text: {requirements_snippet(j['desc'], desc_chars)}\n"
                      f"Retrieved resume evidence: {ev}")
    prompt = f"""You are a Match Analyst. Score internships for this candidate using ONLY the
retrieved resume evidence and profile below. Do not invent skills the candidate doesn't have.

Candidate: {profile.get('level', '')} | skills: {', '.join(profile.get('skills', []))}

LISTINGS:
{chr(10).join(blocks)}

Return ONLY JSON:
{{"rankings":[{{"id":<int>,"score":<1-10>,
"why":"<cite specific resume evidence that matches the posting>",
"required_skills":["<up to 5 specific skills/requirements this posting asks for>"],
"gap":"<which of required_skills are NOT shown in the candidate's skills or evidence; name them specifically. If posting text is 'not available', infer typical requirements from the title and start with '(inferred) '. Write 'none' ONLY if every required skill is clearly covered>",
"tip":"<one concrete tip to improve chances>",
"pay_estimate":"<ONLY if Pay is 'Not stated': a rough typical monthly stipend range for this kind of internship, e.g. '₹10k-25k/month (rough estimate)'; otherwise empty string>"}}]}}
Rank the best 8 first. If posting text is 'not available', judge from title/company and say so."""
    return llm_json(client, model, prompt).get("rankings", [])


# ---------------- UI ----------------
def show_job(j, prefix=""):
    st.markdown(f"**{prefix}[{j['title']}]({j['url']})**  \n"
                f"{j['company']} · {j['location']} · _{j['source']}_ {j['posted']} {j['extra']}  \n"
                f"{pay_badge(j)}")


if st.button("🔍 Run Agents", type="primary"):
    if not groq_api_key:
        st.error("Enter your Groq API key in the sidebar.")
        st.stop()
    if not uploaded_file:
        st.error("Upload your resume PDF in the sidebar.")
        st.stop()

    client = Groq(api_key=groq_api_key)
    log, t0 = [], time.time()
    resume_text = extract_resume_text(uploaded_file)
    chunks = chunk_resume(resume_text)

    with st.status("Agents working...", expanded=True) as status:
        # Agent 1
        st.write("🧠 **Agent 1 · Profile Analyst** reading your resume...")
        profile = profile_agent(client, model_name, resume_text, role_pref)
        log.append(f"Profile Analyst done in {time.time() - t0:.1f}s. Keywords: {profile.get('search_keywords')}")
        st.write(f"   Keywords: `{', '.join(profile.get('search_keywords', []))}`")

        # Agent 2
        st.write("🔎 **Agent 2 · Job Scout** choosing sources and searching...")
        t1 = time.time()
        jobs = scout_agent(client, model_name, profile, role_pref, location_pref, log)
        if not jobs:  # safety net if tool-calling failed
            log.append("Scout fallback: running deterministic searches.")
            kws = profile.get("search_keywords", [])[:2] or split_terms(role_pref)[:2]
            with ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(run_search, s, k, location_pref) for k in kws
                        for s in ("linkedin", "internshala")]
                jobs = dedupe([j for f in futs for j in f.result()])
        st.write(f"   Found **{len(jobs)}** postings in {time.time() - t1:.1f}s")

        if not jobs:
            status.update(label="No postings found", state="error")
            st.warning("No postings came back. A source may be rate-limiting; wait a minute and retry.")
            st.stop()

        # RAG retrieval
        st.write("📚 **RAG** · retrieving postings + matching resume chunks...")
        t2 = time.time()
        pay_filtering = pay_pref != "Any" or bool(min_stipend)
        for j in jobs:
            j["pay"] = detect_pay(j)
        if pay_filtering:  # drop postings already known to be unpaid
            jobs = [j for j in jobs if j["pay"]["status"] != "unpaid"]
        jobs = prefilter(jobs, chunks, keep=20 if pay_filtering else 14)
        with ThreadPoolExecutor(max_workers=8) as ex:
            descs = list(ex.map(fetch_description, jobs))
        for j, d in zip(jobs, descs):
            j["desc"] = d
            j["pay"] = detect_pay(j)  # re-check now that full text is available
        n_before = len(jobs)
        jobs = pay_filter(jobs, pay_pref, min_stipend)
        if not jobs:
            status.update(label="No postings match the pay filter", state="error")
            st.warning(f"All {n_before} candidate postings were removed by the pay filter. "
                       "Try 'Any' or 'Exclude unpaid', or lower the minimum stipend.")
            st.stop()
        texts = [f"{j['title']} {j['desc']}" for j in jobs]
        evidence = retrieve_evidence(chunks, texts, k=2)
        order = sorted(range(len(jobs)), key=lambda i: -sum(sc for _, sc in evidence[i]))[:12]
        jobs = [jobs[i] for i in order]
        evidence = [evidence[i] for i in order]
        counts = {k: sum(1 for j in jobs if j["pay"]["status"] == k) for k in ("paid", "unpaid", "unknown")}
        st.write(f"   Fetched descriptions for {sum(1 for d in descs if d)}/{n_before} postings "
                 f"in {time.time() - t2:.1f}s")
        st.write(f"   Pay: 💰 {counts['paid']} paid · 🚫 {counts['unpaid']} unpaid · ❓ {counts['unknown']} not stated")

        # Agent 3
        st.write("🎯 **Agent 3 · Match Analyst** scoring with retrieved evidence...")
        rankings, matcher_error = [], None
        for n_jobs, d_chars in ((len(jobs), 600), (min(6, len(jobs)), 300)):
            try:
                rankings = matcher_agent(client, model_name, profile, jobs[:n_jobs], evidence[:n_jobs], d_chars)
                if rankings:
                    matcher_error = None
                    break
                matcher_error = "The model returned no rankings."
            except Exception as e:
                matcher_error = str(e)
                log.append(f"Match Analyst attempt ({n_jobs} postings) failed: {matcher_error[:200]}")
                if "rate" in matcher_error.lower() or "429" in matcher_error:
                    st.write("   Rate-limited by Groq, retrying with a smaller batch...")
                    time.sleep(8)

        status.update(label=f"Done in {time.time() - t0:.1f}s", state="complete")

    if matcher_error and not rankings:
        st.error(f"Match Analyst failed: {matcher_error[:400]}")
        st.info("Showing a fallback ordering by resume-text similarity instead (no LLM scoring).")

    with st.expander("🧠 Candidate profile (Agent 1 output)"):
        st.json(profile)
    with st.expander("📜 Agent trace"):
        for line in log:
            st.markdown(f"- {line}")

    st.markdown("---")
    shown = 0
    for r in rankings:
        try:
            i = int(r["id"])
            j = jobs[i]
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        shown += 1
        show_job(j, prefix=f"#{shown} ")
        st.markdown(f"**Match Score:** {r.get('score', '?')}/10  \n"
                    f"**Why it fits:** {r.get('why', '')}  \n"
                    f"**Posting asks for:** {', '.join(map(str, r.get('required_skills') or [])) or 'n/a'}  \n"
                    f"**Gap:** {r.get('gap', '')}  \n"
                    f"**Tip:** {r.get('tip', '')}")
        if j["pay"]["status"] == "unknown" and r.get("pay_estimate"):
            st.caption(f"Expected pay (AI estimate, NOT from the posting): {r['pay_estimate']}")
        if evidence[i]:
            with st.expander("Retrieved resume evidence (RAG)"):
                for chunk, score in evidence[i]:
                    st.markdown(f"- _(similarity {score:.2f})_ {chunk}")
        st.markdown("---")

    if not shown:
        for i, j in enumerate(jobs):
            show_job(j, prefix=f"#{i + 1} ")
            if evidence[i]:
                with st.expander("Retrieved resume evidence (RAG)"):
                    for chunk, score in evidence[i]:
                        st.markdown(f"- _(similarity {score:.2f})_ {chunk}")
            st.markdown("---")