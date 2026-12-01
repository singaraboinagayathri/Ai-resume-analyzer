"""Flask web app for the AI Resume Analyzer."""
import os

from flask import Flask, jsonify, render_template, request

from analyzer import analyze
from analyzer.parser import UnsupportedFileError, extract_text

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit

MIN_JD_CHARS = 30


def _read_inputs():
    """Return (resume_text, job_description) from the submitted form."""
    job_description = (request.form.get("job_description") or "").strip()
    resume_text = (request.form.get("resume_text") or "").strip()
    upload = request.files.get("resume_file")

    if upload and upload.filename:
        resume_text = extract_text(upload.filename, upload.read()).strip()

    if not resume_text:
        raise ValueError("Upload a resume file or paste your resume text.")
    if len(job_description) < MIN_JD_CHARS:
        raise ValueError("Paste the full job description (at least a few lines).")
    return resume_text, job_description


@app.get("/")
def index():
    return render_template("index.html", error=None)


@app.post("/analyze")
def analyze_route():
    try:
        resume_text, job_description = _read_inputs()
        result = analyze(resume_text, job_description)
    except (ValueError, UnsupportedFileError) as exc:
        return render_template("index.html", error=str(exc)), 400
    except Exception:  # unreadable / corrupt file
        app.logger.exception("Analysis failed")
        return render_template(
            "index.html", error="We could not read that file. Try a text-based PDF, DOCX or TXT."
        ), 400
    return render_template("result.html", r=result)


@app.post("/api/analyze")
def api_analyze():
    try:
        resume_text, job_description = _read_inputs()
        return jsonify(analyze(resume_text, job_description))
    except (ValueError, UnsupportedFileError) as exc:
        return jsonify(error=str(exc)), 400


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", error="File is too large. The limit is 5 MB."), 413


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=int(os.environ.get("PORT", 5000)))
