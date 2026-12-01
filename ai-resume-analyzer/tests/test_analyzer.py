import io
import os
import sys
import unittest
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyzer import analyze, nlp  # noqa: E402
from app import app  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")


def read(name):
    with open(os.path.join(SAMPLES, name), encoding="utf-8") as f:
        return f.read()


class SkillExtraction(unittest.TestCase):
    def test_whole_token_matching(self):
        skills = nlp.extract_skills("Built apps in JavaScript and MySQL, plus C++ and C#.")
        self.assertIn("JavaScript", skills)
        self.assertIn("MySQL", skills)
        self.assertIn("C++", skills)
        self.assertIn("C#", skills)
        self.assertNotIn("Java", skills)  # 'javascript' must not match 'java'
        self.assertNotIn("SQL", skills)   # 'mysql' must not match 'sql'

    def test_aliases(self):
        self.assertIn("Scikit-learn", nlp.extract_skills("I used sklearn"))
        self.assertIn("Node.js", nlp.extract_skills("Backend in Node.js."))


class Qualifications(unittest.TestCase):
    def test_degrees(self):
        self.assertEqual(nlp.extract_degrees("B.Tech in CSE"), ["Bachelor's"])
        self.assertIn("Master's", nlp.extract_degrees("MBA from XYZ"))
        self.assertEqual(nlp.highest_degree_level(["Bachelor's", "PhD"]), 4)


class Experience(unittest.TestCase):
    def test_date_ranges_merge_overlap(self):
        today = date(2025, 1, 1)
        text = "Jan 2020 - Dec 2021\nJun 2021 - Jun 2022"
        self.assertAlmostEqual(nlp.years_from_date_ranges(text, today), 2.4, places=1)

    def test_present(self):
        self.assertEqual(nlp.years_from_date_ranges("Jan 2023 - Present", date(2025, 1, 1)), 2.0)

    def test_education_dates_excluded(self):
        text = "EXPERIENCE\nDeveloper\nJan 2022 - Jan 2023\nEDUCATION\nB.Tech 2016 - 2020"
        self.assertEqual(nlp.extract_experience(text, date(2025, 1, 1))["years"], 1.0)

    def test_required_years(self):
        self.assertEqual(nlp.extract_required_years("Need 3+ years of experience in Python"), 3.0)


class Scoring(unittest.TestCase):
    def test_sample_files(self):
        r = analyze(read("sample_resume.txt"), read("sample_job_description.txt"), date(2025, 6, 1))
        self.assertIn("Python", r["matched_skills"])
        self.assertIn("Docker", r["missing_skills"])
        self.assertTrue(0 < r["score"] < 100)
        self.assertEqual(r["required_years"], 3.0)

    def test_perfect_resume_scores_high(self):
        jd = "Looking for 2+ years of experience. Python, SQL and Docker required. Bachelor's degree."
        resume = "EXPERIENCE\nEngineer\nJan 2020 - Jan 2024\nPython SQL Docker\nEDUCATION\nBachelor of Science"
        self.assertGreaterEqual(analyze(resume, jd, date(2025, 1, 1))["score"], 85)

    def test_unrelated_resume_scores_low(self):
        r = analyze("Chef with ten years cooking pasta.", "Python SQL Docker AWS engineer with 5+ years of experience")
        self.assertLess(r["score"], 25)


class WebApp(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_upload_flow(self):
        data = {
            "job_description": read("sample_job_description.txt"),
            "resume_file": (io.BytesIO(read("sample_resume.txt").encode()), "resume.txt"),
        }
        resp = self.client.post("/analyze", data=data, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Skill gaps", resp.data)

    def test_validation_errors(self):
        resp = self.client.post("/analyze", data={"job_description": "x"})
        self.assertEqual(resp.status_code, 400)

    def test_bad_extension(self):
        data = {"job_description": "a" * 50, "resume_file": (io.BytesIO(b"x"), "resume.exe")}
        resp = self.client.post("/analyze", data=data, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 400)

    def test_api(self):
        resp = self.client.post("/api/analyze", data={
            "job_description": read("sample_job_description.txt"),
            "resume_text": read("sample_resume.txt")})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("score", resp.get_json())


if __name__ == "__main__":
    unittest.main()
