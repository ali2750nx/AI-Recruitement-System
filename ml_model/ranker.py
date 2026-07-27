import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ml_model.candidate_match import calculate_match, score_label

def rank_candidates(candidates, job):
    job_text = " ".join(job.get("required_skills", [])) + " " + job.get("description", "")
    
    rows = []
    for candidate in candidates:
        skill_score = calculate_match(
            candidate.get("skills", []),
            job.get("required_skills", [])
        )
        
        tfidf_score = get_tfidf_similarity(
            candidate.get("resume_text", ""),
            job_text
        )
        
        exp_bonus = min(
            (candidate.get("experience_years", 0) - job.get("experience_years", 0)) * 5,
            20
        )
        
        final_score = round(skill_score * 0.6 + tfidf_score * 30 + exp_bonus, 1)
        final_score = max(0, min(final_score, 100))
        
        label, emoji = score_label(final_score)
        
        rows.append({
            "Candidate": candidate.get("name", "Unknown"),
            "Skill Match %": skill_score,
            "Similarity %": round(tfidf_score * 100, 1),
            "Experience Years": candidate.get("experience_years", 0),
            "Final Score": final_score,
            "Rating": f"{emoji} {label}",
        })
    
    df = pd.DataFrame(rows)
    df = df.sort_values("Final Score", ascending=False).reset_index(drop=True)
    df.index += 1
    return df

def get_tfidf_similarity(resume_text, job_text):
    if not resume_text or not job_text:
        return 0.0
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([resume_text, job_text])
        score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return float(score)
    except Exception:
        return 0.0