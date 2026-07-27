def calculate_match(candidate_skills, job_skills):
    if not job_skills:
        return 0.0
    candidate_set = set(candidate_skills)
    job_set = set(job_skills)
    matched = candidate_set & job_set
    score = (len(matched) / len(job_set)) * 100
    return round(score, 2)

def get_missing_skills(candidate_skills, job_skills):
    candidate_set = set(candidate_skills)
    job_set = set(job_skills)
    return sorted(job_set - candidate_set)

def get_bonus_skills(candidate_skills, job_skills):
    candidate_set = set(candidate_skills)
    job_set = set(job_skills)
    return sorted(candidate_set - job_set)

def score_label(score):
    if score >= 80:
        return "Excellent Match", "🟢"
    elif score >= 60:
        return "Good Match", "🟡"
    elif score >= 40:
        return "Partial Match", "🟠"
    else:
        return "Low Match", "🔴"