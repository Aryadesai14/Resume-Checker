from __future__ import annotations

import re
from typing import Dict, List, Iterable, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


SECTION_PATTERNS = {
    "Education": re.compile(r"\beducation\b|\bacademic background\b", re.I),
    "Experience": re.compile(r"\bexperience\b|\bwork history\b|\bemployment\b", re.I),
    "Skills": re.compile(r"\bskills?\b|\btechnical skills\b", re.I),
    "Contact Info": re.compile(r"\b(contact|email|phone|linkedin)\b", re.I),
}

KEYWORDS = [
    "Python", "Django", "SQL", "Leadership", "Communication",
]


def analyze_resume(text: str) -> Dict[str, object]:
    if not text:
        text = ""

    normalized = text.strip()

    # Section presence
    missing_sections: List[str] = []
    for section, pattern in SECTION_PATTERNS.items():
        if not pattern.search(normalized):
            missing_sections.append(section)

    # Formatting issues (heuristics)
    formatting_issues: List[str] = []
    if re.search(r"\|.*\|", normalized):  # table-like pipes
        formatting_issues.append("Uses tables which may parse poorly")
    if re.search(r"\[image|img\]", normalized, re.I) or re.search(r"<img\b", normalized, re.I):
        formatting_issues.append("Contains images that ATS may ignore")

    # Keyword matching
    keyword_match: Dict[str, bool] = {}
    for kw in KEYWORDS:
        keyword_match[kw] = re.search(rf"\b{re.escape(kw)}\b", normalized, re.I) is not None

    # Score heuristic (more conservative)
    base = 60
    section_weight = 12  # up to -48
    keyword_bonus = 4     # up to +20
    format_penalty = 8    # -8 each

    score = base
    score -= section_weight * len(missing_sections)
    score += keyword_bonus * sum(1 for v in keyword_match.values() if v)
    score -= format_penalty * len(formatting_issues)
    score = max(0, min(95, score))  # reserve 100% for perfect structured resumes only

    suggestions: List[str] = []
    if missing_sections:
        suggestions.append(f"Add missing sections: {', '.join(missing_sections)}")
    if not keyword_match.get("Python"):
        suggestions.append("Mention Python if relevant to your background")
    if not keyword_match.get("Django"):
        suggestions.append("Include Django experience if applicable")
    if not keyword_match.get("SQL"):
        suggestions.append("Highlight SQL experience or coursework")
    if not keyword_match.get("Leadership"):
        suggestions.append("Add examples demonstrating leadership")
    if not keyword_match.get("Communication"):
        suggestions.append("Emphasize communication skills")
    if formatting_issues:
        suggestions.append("Avoid tables/images; use clean text lists instead")

    return {
        "score": int(score),
        "missing_sections": missing_sections,
        "keyword_match": keyword_match,
        "formatting_issues": formatting_issues,
        "suggestions": suggestions,
    }


def match_with_job_description(resume_text: str, job_description: str) -> Dict[str, object]:
    resume_text = (resume_text or "").strip()
    job_description = (job_description or "").strip()

    documents = [job_description, resume_text]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=1)
    tfidf = vectorizer.fit_transform(documents)
    sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]

    # -------------------- Token filtering utils --------------------
    MONTHS = {
        "jan","january","feb","february","mar","march","apr","april","may","jun","june","jul","july","aug","august","sep","sept","september","oct","october","nov","november","dec","december"
    }
    TECH_STOPWORDS = {
        # generic
        "project","projects","experience","experienced","developer","engineer","engineering","resume","work","team","teams","year","years","requirement","requirements","responsible","responsibilities","knowledge","skill","skills","ability","abilities","strong","good","excellent","great","proficient","familiar","including","etc","using","use","used","based","build","built","develop","developed","implement","implemented","maintain","maintained","support","supporting","preferred","plus","nice","need","looking","role","position","job","description","computer","bachelor","degree",
        # tech-generic
        "application","applications","system","systems","software","solution","solutions","platform","service","services","web","backend","frontend","fullstack","stack","cloud","api","apis"
    }

    SKILL_WHITELIST = {
        # programming
        "python","django","flask","fastapi","java","javascript","typescript","react","node","express","spring","c#","dotnet","go","golang","rust","c++","c","html","css","sass","less",
        # data / ml
        "sql","mysql","postgres","postgresql","sqlite","mongodb","redis","elasticsearch","kafka","spark","hadoop","pandas","numpy","scikit-learn","sklearn","tensorflow","pytorch","nlp","computer vision","time series","statistics","feature engineering","modeling","classification","regression",
        # devops / cloud
        "aws","azure","gcp","docker","kubernetes","helm","terraform","ansible","git","linux","ci","cd","github actions","gitlab ci",
        # business / practices
        "agile","scrum","jira","leadership","communication","problem solving","testing","unittest","pytest","rest","graphql","microservices"
    }

    def normalize_token(tok: str) -> str:
        t = tok.lower()
        t = re.sub(r"^[^a-z]+|[^a-z]+$", "", t)  # trim non-letters ends
        # simple stemming: plural and common suffixes
        for suf in ("ing","ized","ises","ies","ers","ment","ments","ness","able","s"):
            if t.endswith(suf) and len(t) - len(suf) >= 3:
                t = t[: -len(suf)]
                break
        return t

    def is_noise(tok: str) -> bool:
        if len(tok) < 3:
            return True
        if tok.isdigit():
            return True
        if tok in MONTHS:
            return True
        if re.search(r"@|https?://|\d", tok):
            return True
        if tok in TECH_STOPWORDS:
            return True
        return False

    def tokenize(text: str) -> List[str]:
        raw = re.findall(r"[A-Za-z][A-Za-z0-9+.#/-]{1,}", text)
        out: List[str] = []
        for r in raw:
            n = normalize_token(r)
            if not n or is_noise(n):
                continue
            out.append(n)
        return out

    # Candidate terms from JD with weights
    jd_feature_names = vectorizer.get_feature_names_out()
    jd_vec = tfidf[0].toarray().ravel()
    feature_to_weight = {jd_feature_names[i]: float(jd_vec[i]) for i in range(len(jd_feature_names))}

    jd_tokens = set(tokenize(job_description))
    # keep whitelist items that appear anywhere in JD text
    jd_tokens |= {w for w in SKILL_WHITELIST if w in job_description.lower()}

    resume_tokens = set(tokenize(resume_text))

    # Missing tokens ranked by TF-IDF weight if present, else by length
    def weight(tok: str) -> float:
        return feature_to_weight.get(tok, feature_to_weight.get(tok.replace(" ", ""), 0.0)) or (len(tok) / 100.0)

    candidates = [t for t in jd_tokens if t not in resume_tokens]
    candidates.sort(key=lambda t: weight(t), reverse=True)

    # Deduplicate near-duplicates by substring
    filtered: List[str] = []
    for term in candidates:
        if any(term in kept or kept in term for kept in filtered):
            continue
        filtered.append(term)
        if len(filtered) >= 20:
            break

    missing = filtered

    return {
        "match_score": int(round(float(sim) * 100)),
        "missing_keywords": missing[:50],
    }

