import google.generativeai as genai
from configure import GEMINI_API_KEY, GEMINI_MODEL
import re

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(GEMINI_MODEL)

def generate_questions(role, skills=None, num_questions=10):
    skills_str = ", ".join(skills) if skills else "general skills"
    
    prompt = f"""
    You are a senior technical recruiter.
    Generate exactly {num_questions} interview questions
    for a candidate applying for: {role}
    The candidate has these skills: {skills_str}
    
    Mix the questions like this:
    - 3 technical questions
    - 3 behavioral questions
    - 2 problem solving questions
    - 2 situational questions
    
    Return ONLY a numbered list. Nothing else.
    Example:
    1. First question here?
    2. Second question here?
    """
    
    try:
        response = model.generate_content(prompt)
        text = response.text.strip()
        questions = parse_questions(text)
        return questions[:num_questions]
    except Exception as e:
        return [f"Error generating questions: {str(e)}"]

def parse_questions(text):
    lines = text.split('\n')
    questions = []
    for line in lines:
        line = line.strip()
        if line and line[0].isdigit():
            question = re.sub(r'^\d+[\.\)]\s*', '', line).strip()
            if question:
                questions.append(question)
    return questions