import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json
from configure import APP_TITLE, APP_ICON

from resume_parser.extract_pdf import (
    extract_text, extract_email, extract_phone,
    extract_name, extract_experience_years
)
from resume_parser.skill_extractor import extract_skills, group_skills_by_category
from ml_model.candidate_match import calculate_match, get_missing_skills, score_label
from ml_model.ranker import rank_candidates
from ml_model.ml_models import get_all_predictions
from llm.interview_generator import generate_questions
from llm.evaluator import evaluate_all_answers, calculate_overall_score
from llm.resume_feedback import generate_resume_feedback

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=70)
    st.title("AI Recruitment")
    st.caption("Intelligence Platform")
    st.divider()
    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "📄 Resume Analyzer",
            "🎯 Job Matcher",
            "🤖 AI Interviewer",
            "📊 Candidate Ranker",
            "📋 Recruiter Dashboard",
        ],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("🚀 Developed by Ali Shafique")

if page == "🏠 Home":
    st.title("🤖 AI Recruitment & Interview Intelligence Platform")
    st.markdown("### Your end-to-end AI powered hiring solution")
    st.markdown("")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Resume Parsing", "NLP + PDF", "AI Powered")
    with col2:
        st.metric("Candidate Matching", "ML + TF-IDF", "Smart Ranking")
    with col3:
        st.metric("AI Interviews", "Gemini LLM", "Dynamic Q&A")
    with col4:
        st.metric("Attention Tracking", "MediaPipe CV", "Real-time")
    st.markdown("---")
    st.markdown("### How it works")
    cols = st.columns(5)
    steps = [
        ("1️⃣", "Upload Resume", "PDF parsing and skill extraction"),
        ("2️⃣", "Match Job", "ML scoring against job description"),
        ("3️⃣", "AI Interview", "LLM generates and evaluates Q&A"),
        ("4️⃣", "Track Attention", "Computer vision monitoring"),
        ("5️⃣", "Get Report", "Full candidate intelligence report"),
    ]
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"**{icon} {title}**")
            st.caption(desc)
    st.markdown("---")
    st.info("👈 Select a page from the sidebar to get started!")

elif page == "📄 Resume Analyzer":
    st.title("📄 Resume Analyzer")
    st.markdown("Upload a resume PDF to extract skills and get AI feedback.")
    uploaded = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
    if uploaded:
        with st.spinner("Analyzing resume..."):
            text = extract_text(uploaded)
        if not text:
            st.error("Could not extract text. Try another PDF.")
            st.stop()
        name = extract_name(text)
        email = extract_email(text)
        phone = extract_phone(text)
        exp = extract_experience_years(text)
        skills = extract_skills(text)
        grouped = group_skills_by_category(skills)
        st.subheader(f"👤 {name}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Email", email)
        c2.metric("Phone", phone)
        c3.metric("Experience", f"{exp} years")
        st.markdown("---")
        st.markdown("#### 🛠 Extracted Skills")
        for cat, cat_skills in grouped.items():
            st.markdown(f"**{cat.title()}**")
            st.markdown(" | ".join(cat_skills))
        st.markdown("---")
        st.session_state["resume_text"] = text
        st.session_state["resume_skills"] = skills
        st.session_state["candidate_name"] = name
        st.success("✅ Resume analyzed! Go to Job Matcher or AI Interviewer.")
        st.markdown("---")
        st.markdown("## 🤖 ML Model Predictions")
        st.info("Running 3 ML models on this candidate...")
        candidate_data = {
            "skills_count": len(skills),
            "experience_years": exp,
            "skill_match": len(skills) * 6.5,
            "has_degree": 1,
            "num_projects": min(len(skills), 10),
        }
        with st.spinner("Training and running ML models..."):
            predictions = get_all_predictions(candidate_data)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("### 📈 Linear Regression")
            st.metric("Success Score", f"{predictions['success_score']}/100")
            st.caption(f"Model Accuracy: {predictions['lr_accuracy']}%")
        with col2:
            st.markdown("### 🌲 Random Forest")
            st.metric("Hiring Decision", predictions['decision'])
            st.metric("Confidence", f"{predictions['confidence']}%")
            st.caption(f"Model Accuracy: {predictions['rf_accuracy']}%")
        with col3:
            st.markdown("### 🔵 KMeans Clustering")
            st.metric(
                "Candidate Profile",
                f"{predictions['cluster_emoji']} {predictions['cluster']}"
            )

elif page == "🎯 Job Matcher":
    st.title("🎯 Job Matcher")
    st.markdown("Match your resume against a job and see your score.")
    with open("data/sample_jobs.json") as f:
        jobs = json.load(f)
    job_titles = [j["title"] for j in jobs]
    selected = st.selectbox("Select a job", job_titles)
    job = next(j for j in jobs if j["title"] == selected)
    st.markdown(f"**Company:** {job['company']}")
    st.markdown(f"**Description:** {job['description']}")
    st.markdown("**Required Skills:** " + ", ".join(f"`{s}`" for s in job["required_skills"]))
    st.markdown("---")
    if "resume_skills" not in st.session_state:
        st.warning("⚠️ Please analyze a resume first on the Resume Analyzer page.")
    else:
        skills = st.session_state["resume_skills"]
        score = calculate_match(skills, job["required_skills"])
        missing = get_missing_skills(skills, job["required_skills"])
        label, emoji = score_label(score)
        c1, c2, c3 = st.columns(3)
        c1.metric("Match Score", f"{score}%")
        c2.metric("Rating", f"{emoji} {label}")
        c3.metric("Missing Skills", len(missing))
        if missing:
            st.markdown("#### ❌ Skills you are missing:")
            st.markdown(" | ".join(f"`{s}`" for s in missing))
        else:
            st.success("🎉 You have all the required skills for this job!")

elif page == "🤖 AI Interviewer":
    st.title("🤖 AI Interviewer")
    st.markdown("Start a live AI powered interview session.")
    role = st.selectbox("Select role to interview for:", [
        "Software Engineer", "Data Scientist", "ML Engineer",
        "Frontend Developer", "Backend Developer"
    ])
    skills = st.session_state.get("resume_skills", [])
    num_q = st.slider("Number of questions", 3, 10, 5)
    if "interview_questions" not in st.session_state:
        st.session_state["interview_questions"] = []
        st.session_state["interview_results"] = []
    if st.button("🎯 Generate Interview Questions", type="primary"):
        with st.spinner("Gemini is creating your interview..."):
            questions = generate_questions(role, skills, num_q)
        st.session_state["interview_questions"] = questions
        st.session_state["interview_results"] = []
        st.success(f"Generated {len(questions)} questions!")
    questions = st.session_state.get("interview_questions", [])
    if questions:
        st.markdown("---")
        st.markdown(f"### Interview for: **{role}**")
        answers = []
        for i, q in enumerate(questions, 1):
            st.markdown(f"**Q{i}.** {q}")
            ans = st.text_area(f"Your answer:", key=f"ans_{i}", height=100, label_visibility="collapsed")
            answers.append(ans)
        st.markdown("---")
        if st.button("📊 Submit and Evaluate", type="primary"):
            qa_pairs = [{"question": q, "answer": a} for q, a in zip(questions, answers) if a.strip()]
            if not qa_pairs:
                st.error("Please answer at least one question.")
            else:
                with st.spinner("Gemini is evaluating your answers..."):
                    results = evaluate_all_answers(qa_pairs, role)
                    overall = calculate_overall_score(results)
                st.session_state["interview_results"] = results
                st.session_state["overall_score"] = overall
    if st.session_state.get("interview_results"):
        results = st.session_state["interview_results"]
        overall = st.session_state["overall_score"]
        st.markdown("---")
        st.markdown("## 📊 Interview Results")
        o1, o2, o3 = st.columns(3)
        o1.metric("Average Score", f"{overall['average']}/10")
        o2.metric("Total Points", f"{overall['total']}/{overall['max_possible']}")
        o3.metric("Verdict", overall["grade"])
        with st.expander("📋 Detailed Feedback"):
            for r in results:
                st.markdown(f"**Q{r['question_num']}.** {r['question']}")
                st.markdown(f"**Score:** {r['score']}/10 — {r['verdict']}")
                st.markdown(f"✅ {r['strengths']}")
                st.markdown(f"💡 {r['improvements']}")
                st.divider()

elif page == "📊 Candidate Ranker":
    st.title("📊 Candidate Ranker")
    st.markdown("Upload multiple resumes and rank them against a job.")
    with open("data/sample_jobs.json") as f:
        jobs = json.load(f)
    selected = st.selectbox("Select job:", [j["title"] for j in jobs])
    job = next(j for j in jobs if j["title"] == selected)
    uploaded_resumes = st.file_uploader("Upload multiple resumes", type=["pdf"], accept_multiple_files=True)
    if uploaded_resumes and st.button("🏆 Rank Candidates", type="primary"):
        candidates = []
        with st.spinner("Ranking candidates..."):
            for f in uploaded_resumes:
                text = extract_text(f)
                candidates.append({
                    "name": extract_name(text),
                    "skills": extract_skills(text),
                    "experience_years": extract_experience_years(text),
                    "resume_text": text,
                })
        df = rank_candidates(candidates, job)
        st.markdown(f"### 🏆 Rankings for: **{job['title']}**")
        st.dataframe(df, use_container_width=True)

elif page == "📋 Recruiter Dashboard":
    st.title("📋 Recruiter Dashboard")
    st.markdown("Overview of all active job postings.")
    with open("data/sample_jobs.json") as f:
        jobs = json.load(f)
    c1, c2, c3 = st.columns(3)
    c1.metric("Active Jobs", len(jobs))
    c2.metric("Total Candidates", "—")
    c3.metric("Interviews Done", "—")
    st.markdown("---")
    st.markdown("### 📌 Active Job Postings")
    for job in jobs:
        with st.expander(f"**{job['title']}** @ {job['company']}"):
            st.markdown(job["description"])
            st.markdown(f"Experience required: **{job['experience_years']}+ years**")
            st.markdown("Required skills: " + " | ".join(f"`{s}`" for s in job["required_skills"]))