"""
gap_analyzer.py
───────────────
LangGraph agentic curriculum gap analyzer.

Given a UWI course description, this agent:
  1. Extracts skills from the course using Claude
  2. Retrieves the most similar job postings from a FAISS vector store
  3. Extracts required skills from those jobs using Claude
  4. Reasons about which job-required skills are missing from the course
  5. Outputs structured gap recommendations

Traced end-to-end with LangSmith.

Usage:
  python pipeline/agents/gap_analyzer.py
"""

import json
import os
from pathlib import Path
from typing import TypedDict, Annotated
import operator

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END

load_dotenv()

# ── LangSmith tracing ─────────────────────────────────────────────────────────
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
os.environ.setdefault("LANGCHAIN_PROJECT", "curriculum-gap-analyzer")
# Set LANGCHAIN_API_KEY in your .env to enable tracing

ROOT      = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
JOB_CORPUS = ROOT / "data" / "raw" / "job_postings" / "_corpus.json"

MODEL = "claude-haiku-4-5"


# ── State ─────────────────────────────────────────────────────────────────────

class GapAnalyzerState(TypedDict):
    course_title:      str
    course_text:       str
    course_skills:     list[str]
    retrieved_jobs:    list[dict]
    job_skills:        list[str]
    gap_skills:        list[str]
    recommendations:   list[str]
    messages:          Annotated[list, operator.add]


# ── LLM ───────────────────────────────────────────────────────────────────────

def get_llm():
    return ChatAnthropic(
        model=MODEL,
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        max_tokens=1024,
    )


# ── Vector store ──────────────────────────────────────────────────────────────

_vectorstore = None

def get_vectorstore():
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    print("  Building FAISS index from job corpus...")
    raw = json.loads(JOB_CORPUS.read_text(encoding="utf-8"))
    jobs = raw if isinstance(raw, list) else raw.get("jobs", [])

    # Normalize text
    for job in jobs:
        if "text" not in job:
            job["text"] = (
                job.get("description", "") or
                job.get("body", "") or
                job.get("job_description", "") or ""
            )

    jobs = [j for j in jobs if len(j.get("text", "")) >= 100]

    texts    = [j["text"][:2000] for j in jobs]
    metadatas = [{"id": str(j.get("id", i)), "title": j.get("title", ""), "source": j.get("source", "")}
                 for i, j in enumerate(jobs)]

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    _vectorstore = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    print(f"  FAISS index built: {len(texts)} jobs")
    return _vectorstore


# ── Nodes ─────────────────────────────────────────────────────────────────────

def extract_course_skills(state: GapAnalyzerState) -> dict:
    """Node 1: Extract skills from the course description."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="""You are a curriculum analyst. Extract the concrete skills 
taught in this course. Return ONLY a JSON array of skill strings, lowercase, canonical form.
Example: ["python", "data structures", "algorithm design"]"""),
        HumanMessage(content=f"Course: {state['course_title']}\n\n{state['course_text']}")
    ])

    response = llm.invoke(prompt.format_messages())
    raw = response.content.strip()

    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        skills = json.loads(raw)
        if not isinstance(skills, list):
            skills = []
        skills = [s.lower().strip() for s in skills if isinstance(s, str)]
    except Exception:
        skills = []

    print(f"  Course skills extracted: {len(skills)} → {skills[:5]}...")
    return {
        "course_skills": skills,
        "messages": [HumanMessage(content=f"Extracted {len(skills)} course skills")]
    }


def retrieve_similar_jobs(state: GapAnalyzerState) -> dict:
    """Node 2: Retrieve top-k most relevant job postings via FAISS."""
    vs = get_vectorstore()
    query = f"{state['course_title']} {' '.join(state['course_skills'][:10])}"
    docs = vs.similarity_search(query, k=10)

    jobs = []
    for doc in docs:
        jobs.append({
            "text": doc.page_content,
            "title": doc.metadata.get("title", ""),
            "source": doc.metadata.get("source", ""),
        })

    print(f"  Retrieved {len(jobs)} similar jobs")
    return {
        "retrieved_jobs": jobs,
        "messages": [HumanMessage(content=f"Retrieved {len(jobs)} relevant job postings")]
    }


def extract_job_skills(state: GapAnalyzerState) -> dict:
    """Node 3: Extract required skills from retrieved job postings."""
    llm = get_llm()

    all_skills = set()
    for job in state["retrieved_jobs"]:
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""Extract required skills from this job posting.
Return ONLY a JSON array of skill strings, lowercase, canonical form."""),
            HumanMessage(content=job["text"][:2000])
        ])

        try:
            response = llm.invoke(prompt.format_messages())
            raw = response.content.strip()
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            skills = json.loads(raw)
            if isinstance(skills, list):
                all_skills.update(s.lower().strip() for s in skills if isinstance(s, str))
        except Exception:
            continue

    job_skills = sorted(all_skills)
    print(f"  Job skills extracted: {len(job_skills)} unique skills")
    return {
        "job_skills": job_skills,
        "messages": [HumanMessage(content=f"Extracted {len(job_skills)} unique job skills")]
    }


def compute_gaps(state: GapAnalyzerState) -> dict:
    """Node 4: Identify skills required by jobs but missing from the course."""
    llm = get_llm()

    course_skills_str = ", ".join(state["course_skills"])
    job_skills_str    = ", ".join(state["job_skills"])

    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="""You are a curriculum gap analyst for Caribbean universities.
Given course skills and job market skills, identify which job skills are missing from the course.

Rules:
- Only flag a skill as missing if it is NOT covered (even partially) by the course skills
- Use semantic matching — "machine learning" covers "ML", "scikit-learn" does not cover "tensorflow"
- Return a JSON object with two keys:
  "gap_skills": list of skills missing from the course
  "recommendations": list of 3-5 actionable course improvement recommendations"""),
        HumanMessage(content=f"""Course: {state['course_title']}
Course skills: {course_skills_str}

Job market requires: {job_skills_str}

Identify gaps and provide recommendations.""")
    ])

    response = llm.invoke(prompt.format_messages())
    raw = response.content.strip()

    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        result = json.loads(raw)
        gap_skills      = result.get("gap_skills", [])
        recommendations = result.get("recommendations", [])
    except Exception:
        gap_skills      = []
        recommendations = []

    print(f"  Gaps identified: {len(gap_skills)}")
    print(f"  Recommendations: {len(recommendations)}")
    return {
        "gap_skills":      gap_skills,
        "recommendations": recommendations,
        "messages": [HumanMessage(content=f"Found {len(gap_skills)} skill gaps")]
    }


def format_report(state: GapAnalyzerState) -> dict:
    """Node 5: Format final gap report."""
    report = {
        "course":          state["course_title"],
        "course_skills":   state["course_skills"],
        "job_skills_seen": state["job_skills"],
        "gap_skills":      state["gap_skills"],
        "recommendations": state["recommendations"],
        "n_jobs_analyzed": len(state["retrieved_jobs"]),
    }

    out_path = PROCESSED / f"gap_report_{state['course_title'][:30].replace(' ', '_').lower()}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'='*55}")
    print(f"GAP REPORT: {state['course_title']}")
    print(f"{'='*55}")
    print(f"Course teaches:   {len(state['course_skills'])} skills")
    print(f"Jobs require:     {len(state['job_skills'])} skills")
    print(f"Gaps found:       {len(state['gap_skills'])} missing skills")
    print(f"\nTop missing skills:")
    for s in state["gap_skills"][:10]:
        print(f"  • {s}")
    print(f"\nRecommendations:")
    for r in state["recommendations"]:
        print(f"  → {r}")
    print(f"\n✓ Report saved → {out_path}")

    return {"messages": [HumanMessage(content="Report complete")]}


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(GapAnalyzerState)

    graph.add_node("extract_course_skills", extract_course_skills)
    graph.add_node("retrieve_similar_jobs", retrieve_similar_jobs)
    graph.add_node("extract_job_skills",    extract_job_skills)
    graph.add_node("compute_gaps",          compute_gaps)
    graph.add_node("format_report",         format_report)

    graph.set_entry_point("extract_course_skills")
    graph.add_edge("extract_course_skills", "retrieve_similar_jobs")
    graph.add_edge("retrieve_similar_jobs", "extract_job_skills")
    graph.add_edge("extract_job_skills",    "compute_gaps")
    graph.add_edge("compute_gaps",          "format_report")
    graph.add_edge("format_report",         END)

    return graph.compile()


# ── Main ──────────────────────────────────────────────────────────────────────

def analyze_course(title: str, description: str):
    app = build_graph()
    result = app.invoke({
        "course_title":    title,
        "course_text":     description,
        "course_skills":   [],
        "retrieved_jobs":  [],
        "job_skills":      [],
        "gap_skills":      [],
        "recommendations": [],
        "messages":        [],
    })
    return result


if __name__ == "__main__":
    # Example: analyze a typical UWI CS course
    analyze_course(
        title="COMP3850 - Machine Learning",
        description="""
        This course introduces students to the fundamentals of machine learning.
        Topics include supervised learning (linear regression, logistic regression,
        decision trees, SVMs), unsupervised learning (k-means clustering, PCA),
        neural networks basics, model evaluation and cross-validation.
        Programming is done in Python using scikit-learn and numpy.
        Students complete assignments and a final project on a dataset of their choice.
        """
    )