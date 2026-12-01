# AI Resume Analyzer using NLP

A Flask web app that checks how well a resume fits a target job role. Upload a resume, paste the job description, and get a **fit score**, the **skills you already match**, and the **skill gaps** to work on before you apply.

**Tech stack:** Python · NLP · Scikit-learn · Flask

## Features

- Upload a resume as **PDF, DOCX or TXT** (or paste the text)
- NLP pipeline that extracts three categories from unstructured text:
  - **Skills** (keyword extraction against a 120+ skill vocabulary with aliases)
  - **Qualifications** (degrees and certifications)
  - **Work experience** (years of experience from date ranges and stated claims, plus job titles)
- Matches extracted keywords against the job description to compute a **resume–role fit score**
- **Match summary** with matching skills, skill gaps, extra skills and improvement tips
- JSON endpoint (`/api/analyze`) for use in other tools
- Resumes are processed in memory and never saved

## How it works

```
Resume (PDF/DOCX/TXT) ──► text extraction ──► preprocessing ──► skills / qualifications / experience
                                                                        │
Job description ─────────────────────────────► same extraction ────────┤
                                                                        ▼
                                              keyword matching + TF-IDF similarity ──► fit score + summary
```

1. **Text extraction** (`analyzer/parser.py`): `pypdf` for PDFs, `python-docx` for Word files.
2. **Preprocessing** (`analyzer/nlp.py`): lowercasing, URL/email removal, tokenization that keeps tokens like `c++`, `c#`, `node.js`, and stop-word removal.
3. **Keyword extraction**: whole-token matching so `java` does not match `javascript` and `sql` does not match `mysql`. The resume is split into sections (experience, education, skills...) so education dates are not counted as work experience.
4. **Scoring** (`analyzer/scoring.py`): the fit score is a weighted mix of four components.

| Component | Weight | How it is measured |
|-----------|-------:|--------------------|
| Skill match | 60% | Job-description skills found in the resume ÷ job-description skills |
| Text similarity | 20% | TF-IDF (1–2 grams) cosine similarity between resume and job description |
| Experience | 12% | Resume years ÷ years the job asks for (capped at 100%) |
| Qualification | 8% | Highest degree level vs. level the job asks for |

If the job description does not state years or a degree, that component is skipped and the other weights are re-normalised.

Score labels: **75+** Strong fit · **50–74** Moderate fit · **below 50** Needs work.

## Project structure

```
.
├── app.py                    # Flask routes
├── analyzer/
│   ├── parser.py             # PDF / DOCX / TXT to text
│   ├── nlp.py                # preprocessing + skills, qualifications, experience extraction
│   ├── scoring.py            # matching, fit score, suggestions
│   └── skills_db.py          # skill vocabulary and aliases
├── templates/                # base, index (form), result (report)
├── static/style.css
├── samples/                  # example resume and job description
├── tests/test_analyzer.py
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/singaraboinagayathri/legal-docementation.git
cd legal-docementation

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py
```

Open <http://127.0.0.1:5000>. To try it quickly, use the files in `samples/`.

> If you create a separate repository for this project, update the clone URL above.

### API example

```bash
curl -X POST http://127.0.0.1:5000/api/analyze \
  -F "resume_file=@samples/sample_resume.txt" \
  -F "job_description=<samples/sample_job_description.txt"
```

### Run the tests

```bash
python -m unittest discover -s tests -v
```

## Example output

For the files in `samples/`, the app reports a **52% (Moderate fit)** score. Matched: Python, SQL, Machine Learning, NLP, Scikit-learn, Git. Gaps: Docker, AWS, TensorFlow, PyTorch, Deep Learning, CI/CD, REST APIs, Communication.

## Limitations

- Skill detection uses a fixed vocabulary, so skills missing from `skills_db.py` are not detected. Add new entries to support other roles.
- "X or Y" requirements (for example "TensorFlow or PyTorch") count both skills as required.
- Scanned (image-only) PDFs have no text layer and cannot be read without OCR.
- The score is a guide for improving a resume, not a hiring decision.

## Future improvements

- Section-aware scoring for skills used in projects vs. only listed
- spaCy named-entity recognition for companies, institutions and dates
- Semantic matching with sentence embeddings to catch related skills
- OCR support for scanned resumes
- Downloadable PDF report

## Author

**Singaraboina Gayathri** · [@singaraboinagayathri](https://github.com/singaraboinagayathri)

## License

MIT. See [LICENSE](LICENSE).
