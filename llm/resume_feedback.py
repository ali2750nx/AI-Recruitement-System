import google.generativeai as genai
from configure import GEMINI_API_KEY, GEMINI_MODEL

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(GEMINI_MODEL)

def generate_resume_feedback(resume_text, job_title="", job_skills=None):
    job_context = ""
    if job_title:
        job_context = f"The candidate is applying for: {job_title}."
    if job_skills:
        job_context += f" Required skills: {', '.join(job_skills)}."

    prompt = f"""
    You are a professional resume coach and recruiter.
    {job_context}

    Resume content:
    {resume_text[:3000]}

    Give feedback in EXACTLY this format:
    OVERALL: [2 sentence overall impression]
    STRENGTHS: [point 1] | [point 2] | [point 3]
    WEAKNESSES: [point 1] | [point 2]
    SUGGESTIONS: [point 1] | [point 2] | [point 3]
    ATS_SCORE: [number 1-100]
    """

    try:
        response = model.generate_content(prompt)
        return parse_feedback(response.text)
    except Exception as e:
        return {
            "overall": f"Could not generate feedback: {str(e)}",
            "strengths": [],
            "weaknesses": [],
            "suggestions": [],
            "ats_score": 0
        }

def parse_feedback(text):
    result = {
        "overall": "",
        "strengths": [],
        "weaknesses": [],
        "suggestions": [],
        "ats_score": 50,
    }
    for line in text.strip().split('\n'):
        if line.startswith("OVERALL:"):
            result["overall"] = line.split(":", 1)[1].strip()
        elif line.startswith("STRENGTHS:"):
            result["strengths"] = [s.strip() for s in line.split(":", 1)[1].split("|") if s.strip()]
        elif line.startswith("WEAKNESSES:"):
            result["weaknesses"] = [s.strip() for s in line.split(":", 1)[1].split("|") if s.strip()]
        elif line.startswith("SUGGESTIONS:"):
            result["suggestions"] = [s.strip() for s in line.split(":", 1)[1].split("|") if s.strip()]
        elif line.startswith("ATS_SCORE:"):
            try:
                result["ats_score"] = int(line.split(":", 1)[1].strip().split()[0])
            except Exception:
                pass
    return result