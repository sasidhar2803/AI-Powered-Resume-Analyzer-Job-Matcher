# AI-Powered-Resume-Analyzer-Job-Matcher
import streamlit as st
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄")

st.title("AI-Powered Resume Analyzer & Job Matcher")
st.write("Upload your resume and compare it with a job description.")

# Resume text extraction
def extract_resume(file):

    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

        return text

    elif file.name.endswith(".docx"):
        doc = Document(file)
        text = ""

        for para in doc.paragraphs:
            text += para.text + "\n"

        return text

    elif file.name.endswith(".txt"):
        return file.getvalue().decode("utf-8", errors="ignore")

    return ""


# Calculate resume matching score
def calculate_score(resume, job):

    documents = [resume, job]

    vectorizer = TfidfVectorizer(stop_words="english")

    vectors = vectorizer.fit_transform(documents)

    score = cosine_similarity(vectors[0], vectors[1])[0][0]

    return round(score * 100, 2)


# Find matched and missing skills
def find_skills(resume, job):

    skills = [
        "python", "java", "sql", "machine learning",
        "deep learning", "data analysis", "pandas",
        "numpy", "tensorflow", "html", "css",
        "javascript", "communication", "power bi",
        "excel", "scikit-learn", "nlp", "git"
    ]

    resume = resume.lower()
    job = job.lower()

    matched = []
    missing = []

    for skill in skills:

        if skill in job:

            if skill in resume:
                matched.append(skill)
            else:
                missing.append(skill)

    return matched, missing


# User input
resume_file = st.file_uploader(
    "Upload Your Resume",
    type=["pdf", "docx", "txt"]
)

job_description = st.text_area(
    "Paste Job Description",
    height=200
)


# Analyze button
if st.button("Analyze Resume"):

    if resume_file and job_description.strip():

        resume_text = extract_resume(resume_file)

        if not resume_text.strip():
            st.error("Could not extract text from your resume.")

        else:
            score = calculate_score(
                resume_text,
                job_description
            )

            matched, missing = find_skills(
                resume_text,
                job_description
            )

            # Display results
            st.subheader("Resume Analysis Results")

            st.metric(
                "Resume Matching Score",
                str(score) + "%"
            )

            st.progress(score / 100)

            st.subheader("Matched Skills")

            if matched:
                st.success(", ".join(matched))
            else:
                st.info("No matching skills found.")

            st.subheader("Missing Skills")

            if missing:
                st.warning(", ".join(missing))
            else:
                st.success("No missing skills found.")

            st.subheader("Recommendations")

            if score >= 70:
                st.success(
                    "Your resume has good similarity with the job description."
                )

            elif score >= 40:
                st.info(
                    "Improve your resume by adding relevant skills and projects."
                )

            else:
                st.warning(
                    "Your resume has low similarity. Improve your resume according to the job requirements."
                )

    else:
        st.error("Please upload a resume and enter a job description.")
