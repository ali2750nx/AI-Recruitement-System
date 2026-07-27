from configure import SKILLS

def extract_skills(text):
    found = []
    text_lower = text.lower()
    for skill in SKILLS:
        if skill in text_lower:
            found.append(skill)
    return sorted(set(found))

def group_skills_by_category(skills):
    categories = {
        "programming": ["python", "java", "javascript", "html", "css"],
        "frameworks": ["react", "node.js", "django", "flask", "fastapi"],
        "data & ml": ["machine learning", "deep learning", "pandas", 
                      "numpy", "scikit-learn", "tensorflow", "pytorch"],
        "devops": ["docker", "git", "aws", "kubernetes"],
        "soft skills": ["communication", "leadership", "teamwork"],
    }
    grouped = {}
    for category, category_skills in categories.items():
        matched = [s for s in skills if s in category_skills]
        if matched:
            grouped[category] = matched
    return grouped

def skill_match_percent(candidate_skills, job_skills):
    if not job_skills:
        return 0.0
    candidate_set = set(candidate_skills)
    job_set = set(job_skills)
    matched = candidate_set & job_set
    return round(len(matched) / len(job_set) * 100, 1)