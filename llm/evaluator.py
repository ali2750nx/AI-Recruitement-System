import google.generativeai as genai
from configure import GEMINI_API_KEY, GEMINI_MODEL

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(GEMINI_MODEL)

def evaluate_answer(question, answer, role=""):
    prompt = f"""
    You are an experienced interviewer for: {role}
    
    Question: {question}
    Candidate Answer: {answer}
    
    Evaluate the answer and respond in EXACTLY this format:
    SCORE: [number 1-10]
    STRENGTHS: [what was good in one sentence]
    IMPROVEMENTS: [what could be better in one sentence]
    VERDICT: [one word only: Excellent or Good or Average or Poor]
    """
    
    try:
        response = model.generate_content(prompt)
        return parse_evaluation(response.text)
    except Exception as e:
        return {
            "score": 0,
            "strengths": "Error evaluating answer.",
            "improvements": str(e),
            "verdict": "Error"
        }

def evaluate_all_answers(qa_pairs, role=""):
    results = []
    for i, qa in enumerate(qa_pairs, 1):
        result = evaluate_answer(qa["question"], qa["answer"], role)
        result["question_num"] = i
        result["question"] = qa["question"]
        result["answer"] = qa["answer"]
        results.append(result)
    return results

def calculate_overall_score(evaluations):
    if not evaluations:
        return {"average": 0, "total": 0, "grade": "N/A"}
    
    scores = [e.get("score", 0) for e in evaluations]
    average = round(sum(scores) / len(scores), 1)
    
    if average >= 8:
        grade = "Outstanding"
    elif average >= 6:
        grade = "Recommended"
    elif average >= 4:
        grade = "Borderline"
    else:
        grade = "Not Recommended"
    
    return {
        "average": average,
        "total": sum(scores),
        "max_possible": len(scores) * 10,
        "grade": grade,
    }

def parse_evaluation(text):
    result = {
        "score": 5,
        "strengths": "",
        "improvements": "",
        "verdict": "Average"
    }
    for line in text.strip().split('\n'):
        if line.startswith("SCORE:"):
            try:
                result["score"] = int(line.split(":", 1)[1].strip().split()[0])
            except Exception:
                pass
        elif line.startswith("STRENGTHS:"):
            result["strengths"] = line.split(":", 1)[1].strip()
        elif line.startswith("IMPROVEMENTS:"):
            result["improvements"] = line.split(":", 1)[1].strip()
        elif line.startswith("VERDICT:"):
            result["verdict"] = line.split(":", 1)[1].strip()
    return result