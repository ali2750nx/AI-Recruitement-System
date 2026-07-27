from PyPDF2 import PdfReader
import re

def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text

def extract_name(text):
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    return lines[0] if lines else "Unknown"

def extract_email(text):
    pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    match = re.search(pattern, text)
    return match.group(0) if match else "Not found"

def extract_phone(text):
    pattern = r'(\+?\d[\d\s\-().]{7,}\d)'
    match = re.search(pattern, text)
    return match.group(0).strip() if match else "Not found"

def extract_experience_years(text):
    pattern = r'(\d+)\+?\s*years?\s*(of\s*)?(experience|exp)'
    matches = re.findall(pattern, text.lower())
    if matches:
        return max(int(m[0]) for m in matches)
    return 0