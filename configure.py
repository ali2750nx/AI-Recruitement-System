import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_KEY_HERE")
GEMINI_MODEL = "gemini-2.5-flash"

APP_TITLE = "AI Recruitment & Interview Intelligence Platform"
APP_ICON = "🤖"

SKILLS = [
    "python", "java", "javascript", "html", "css",
    "react", "node.js", "sql", "machine learning",
    "deep learning", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "docker", "git", "aws",
    "communication", "leadership", "teamwork",
]