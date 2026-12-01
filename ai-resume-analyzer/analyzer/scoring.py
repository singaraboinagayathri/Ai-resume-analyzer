"""Match a resume against a job description and compute the fit score."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import nlp

# Weights for each component. If a component cannot be evaluated (e.g. the job
# description names no years of experience) it is dropped and the remaining
# weights are re-normalised.
WEIGHTS = {"skills": 0.60, "similarity": 0.20, "experience": 0.12, "qualification": 0.08}
_LEVEL_NAMES = {1: "Diploma", 2: "Bachelor's", 3: "Master's", 4: "PhD"}


def text_similarity(resume: str, job: str) -> float:
    """TF-IDF (1-2 grams) cosine similarity, scaled so ~0.5 counts as a full match."""
    corpus = [nlp.clean_text(resume), nlp.clean_text(job)]
    if not all(corpus):
        return 0.0
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    matrix = vec.fit_transform(corpus)
    cosine = float(cosine_similarity(matrix[0], matrix[1])[0][0])
    return min(cosine / 0.5, 1.0)


def _label(score: float) -> str:
    if score >= 75:
        return "Strong fit"
    if score >= 50:
        return "Moderate fit"
    return "Needs work"


def _suggestions(missing, experience_gap, degree_gap) -> list:
    tips = []
    if missing:
        tips.append("Add or build evidence for: " + ", ".join(missing[:8]) + ".")
        tips.append("If you already have these skills, name them explicitly in your skills and project sections.")
    if experience_gap > 0:
        tips.append(f"The role asks for about {experience_gap:g} more year(s) than your resume shows. "
                    "Highlight internships, freelance work and substantial projects.")
    if degree_gap:
        tips.append(f"The job lists a {degree_gap} requirement that your resume does not show.")
    if not tips:
        tips.append("Your resume covers the stated requirements. Tailor your summary to the role's wording.")
    return tips


def analyze(resume_text: str, job_description: str, today=None) -> dict:
    resume_skills = nlp.extract_skills(resume_text)
    job_skills = nlp.extract_skills(job_description)
    qualifications = nlp.extract_qualifications(resume_text)
    experience = nlp.extract_experience(resume_text, today)

    matched = [s for s in job_skills if s in resume_skills]
    missing = [s for s in job_skills if s not in resume_skills]
    extra = [s for s in resume_skills if s not in job_skills]

    components = {}
    if job_skills:
        components["skills"] = len(matched) / len(job_skills)
    components["similarity"] = text_similarity(resume_text, job_description)

    required_years = nlp.extract_required_years(job_description)
    experience_gap = 0.0
    if required_years:
        components["experience"] = min(experience["years"] / required_years, 1.0)
        experience_gap = max(required_years - experience["years"], 0)

    required_level = nlp.required_degree_level(job_description)
    degree_gap = None
    if required_level:
        have = qualifications["highest_level"]
        components["qualification"] = 1.0 if have >= required_level else (0.5 if have else 0.0)
        if have < required_level:
            degree_gap = _LEVEL_NAMES[required_level]

    total_weight = sum(WEIGHTS[k] for k in components)
    score = 100 * sum(WEIGHTS[k] * v for k, v in components.items()) / total_weight

    return {
        "score": round(score),
        "label": _label(score),
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra,
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "qualifications": qualifications,
        "experience": experience,
        "required_years": required_years,
        "required_degree": _LEVEL_NAMES.get(required_level),
        "breakdown": {k: round(v * 100) for k, v in components.items()},
        "suggestions": _suggestions(missing, experience_gap, degree_gap),
    }
