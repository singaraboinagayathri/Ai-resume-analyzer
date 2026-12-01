"""Text preprocessing and keyword extraction (skills, qualifications, experience)."""
import re
from datetime import date

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .skills_db import SKILLS

# ---------------------------------------------------------------- preprocessing
_NOISE = re.compile(r"(https?://\S+|www\.\S+|\S+@\S+\.\S+)")
_TOKEN = re.compile(r"[a-z][a-z0-9+#.]*[a-z0-9+#]|[a-z]|\d+")


def tokenize(text: str) -> list:
    """Lowercase, drop URLs/emails, keep tokens like c++, c#, node.js."""
    text = _NOISE.sub(" ", text.lower())
    return [t for t in _TOKEN.findall(text) if t not in ENGLISH_STOP_WORDS]


def clean_text(text: str) -> str:
    """Normalised text used for TF-IDF similarity."""
    return " ".join(tokenize(text))


# -------------------------------------------------------------------- sections
_SECTION_HEADINGS = {
    "experience": r"(work |professional |employment )?(experience|history)|employment",
    "education": r"education|academic.*|qualifications?",
    "skills": r"(technical |key |core )?skills|technologies|tech stack",
    "projects": r"projects?|academic projects?",
    "certifications": r"certifications?|licenses?|courses?",
    "summary": r"summary|profile|objective|about me",
}


def split_sections(text: str) -> dict:
    """Group resume lines under the nearest preceding heading."""
    sections, current = {"other": []}, "other"
    for line in text.splitlines():
        stripped = line.strip().strip(":").strip()
        key = None
        if 0 < len(stripped) <= 40:
            for name, pattern in _SECTION_HEADINGS.items():
                if re.fullmatch(pattern, stripped.lower()):
                    key = name
                    break
        if key:
            current = key
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v) for k, v in sections.items()}


# ---------------------------------------------------------------------- skills
def _alias_pattern(alias: str):
    return re.compile(r"(?<![a-z0-9+#])" + re.escape(alias.lower()) + r"(?![a-z0-9+#])")


_SKILL_PATTERNS = {
    skill: [_alias_pattern(a) for a in aliases] for skill, aliases in SKILLS.items()
}


def extract_skills(text: str) -> list:
    """Return canonical skill names found in text (dictionary keyword match)."""
    lowered = text.lower()
    found = [
        skill
        for skill, patterns in _SKILL_PATTERNS.items()
        if any(p.search(lowered) for p in patterns)
    ]
    return sorted(found)


# -------------------------------------------------------------- qualifications
DEGREE_LEVELS = {"Diploma": 1, "Bachelor's": 2, "Master's": 3, "PhD": 4}

_DEGREE_PATTERNS = {
    "PhD": r"\bph\.?\s?d\b|\bdoctorate\b|\bdoctor of philosophy\b",
    "Master's": r"\bmaster'?s?\b|\bm\.?\s?tech\b|\bm\.?\s?sc\b|\bm\.s\b|\bms\s+in\b|\bmba\b|\bmca\b",
    "Bachelor's": r"\bbachelor'?s?\b|\bb\.?\s?tech\b|\bb\.e\b|\bb\.?\s?sc\b|\bb\.s\b|\bbs\s+in\b|\bbca\b|\bb\.?\s?com\b",
    "Diploma": r"\bdiploma\b",
}


def extract_degrees(text: str) -> list:
    lowered = text.lower()
    return [d for d, p in _DEGREE_PATTERNS.items() if re.search(p, lowered)]


def highest_degree_level(degrees) -> int:
    return max((DEGREE_LEVELS[d] for d in degrees), default=0)


def extract_certifications(text: str, limit: int = 6) -> list:
    certs = []
    for line in text.splitlines():
        if re.search(r"certif", line, re.I) and len(line.strip()) <= 120:
            line = re.sub(r"^[\s\-*•·]+", "", line).strip()
            if line and line.lower().strip(": ") not in {"certification", "certifications"} and line not in certs:
                certs.append(line)
    return certs[:limit]


def extract_qualifications(text: str) -> dict:
    degrees = extract_degrees(text)
    return {
        "degrees": degrees,
        "highest_level": highest_degree_level(degrees),
        "certifications": extract_certifications(text),
    }


# ------------------------------------------------------------------ experience
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec"
_RANGE = re.compile(
    rf"(?:({_MON})[a-z]*\.?,?\s+)?((?:19|20)\d{{2}})\s*(?:-|–|—|to)\s*"
    rf"(?:(?:({_MON})[a-z]*\.?,?\s+)?((?:19|20)\d{{2}})|(present|current|now|ongoing|till date))",
    re.I,
)
_STATED_YEARS = re.compile(
    r"(\d{1,2})(?:\.\d)?\s*\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+[\w/+#.-]+){0,4}?\s+experience",
    re.I,
)
_TITLE_WORDS = re.compile(
    r"\b(engineer|developer|analyst|scientist|manager|intern|consultant|architect|"
    r"designer|administrator|lead|specialist|associate|programmer|trainee)\b",
    re.I,
)


def _month_index(year: int, month_name) -> int:
    month = _MONTHS.get((month_name or "jun")[:3].lower(), 6)
    return year * 12 + month


def years_from_date_ranges(text: str, today=None) -> float:
    """Sum non-overlapping date ranges such as 'Jan 2021 - Present'."""
    today = today or date.today()
    spans = []
    for m in _RANGE.finditer(text):
        start = _month_index(int(m.group(2)), m.group(1))
        if m.group(5):
            end = today.year * 12 + today.month
        else:
            end = _month_index(int(m.group(4)), m.group(3))
        if 0 < end - start <= 12 * 45:
            spans.append((start, end))
    spans.sort()
    total, cur_start, cur_end = 0, None, None
    for s, e in spans:
        if cur_end is None or s > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = s, e
        else:
            cur_end = max(cur_end, e)
    if cur_end is not None:
        total += cur_end - cur_start
    return round(total / 12, 1)


def stated_years(text: str) -> float:
    """Largest 'N years of experience' claim, e.g. '5+ years of experience'."""
    return float(max((int(m.group(1)) for m in _STATED_YEARS.finditer(text)), default=0))


def extract_experience(text: str, today=None) -> dict:
    sections = split_sections(text)
    if sections.get("experience", "").strip():
        exp_text = sections["experience"]
    else:  # no heading found: use everything except the education block
        exp_text = "\n".join(v for k, v in sections.items() if k != "education")
    computed = years_from_date_ranges(exp_text, today)
    claimed = stated_years(text)
    titles = []
    for line in exp_text.splitlines():
        line = line.strip(" \t-*•·")
        if 3 < len(line) <= 90 and _TITLE_WORDS.search(line) and line not in titles:
            titles.append(line)
    return {
        "years": max(computed, claimed),
        "years_from_dates": computed,
        "years_claimed": claimed,
        "roles": titles[:6],
    }


def extract_required_years(job_description: str) -> float:
    """Years of experience the job description asks for (0 if not stated)."""
    return stated_years(job_description) or float(
        max((int(n) for n in re.findall(r"(\d{1,2})\s*\+\s*(?:years?|yrs?)", job_description, re.I)), default=0)
    )


def required_degree_level(job_description: str) -> int:
    """Lowest degree level the job description mentions (0 if none)."""
    levels = [DEGREE_LEVELS[d] for d in extract_degrees(job_description)]
    return min(levels, default=0)
