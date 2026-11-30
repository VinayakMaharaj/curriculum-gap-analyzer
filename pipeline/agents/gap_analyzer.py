"""
Gap Analyzer Agent — LangGraph pipeline
Traces via LangSmith when LANGCHAIN_TRACING_V2=true
"""

import os
import re
import json
import operator
from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
load_dotenv()

os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
os.environ.setdefault("LANGCHAIN_PROJECT", "curriculum-gap-analyzer")

from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

import wandb

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH   = "data/processed/benchmark_sample.json"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL   = "claude-haiku-4-5"
TOP_K       = 5

# ── State ─────────────────────────────────────────────────────────────────────
class GapAnalyzerState(TypedDict):
    course_title:    str
    course_text:     str
    course_skills:   list[str]
    retrieved_jobs:  list[dict]
    job_skills:      list[str]
    gap_skills:      list[str]
    recommendations: list[str]
    messages:        Annotated[list, operator.add]

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_jobs() -> list[dict]:
    with open(DATA_PATH, encoding="utf-8") as f:
        return json.load(f)

def build_vectorstore(jobs: list[dict]) -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    splitter   = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
    docs = []
    for job in jobs:
        text = f"{job.get('title','')} {job.get('description','')}"
        chunks = splitter.split_text(text)
        for chunk in chunks:
            docs.append(Document(page_content=chunk, metadata={"id": str(job.get("id",""))}))
    return FAISS.from_documents(docs, embeddings)

def parse_json_response(text: str) -> list:
    """Strip markdown code fences then parse JSON."""
    text = text.strip()
    # Remove ```json ... ``` or ``` ... ```
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
        return []
    except Exception:
        return []

# ── LLM ───────────────────────────────────────────────────────────────────────
llm = ChatAnthropic(model=LLM_MODEL, temperature=0)

# ── Nodes ─────────────────────────────────────────────────────────────────────
def extract_course_skills(state: GapAnalyzerState) -> dict:
    prompt = (
        f"Extract a flat list of technical and professional skills from this course description.\n"
        f"Return ONLY a valid JSON array of strings, with no markdown, no explanation.\n\n"
        f"Course: {state['course_title']}\n\n{state['course_text']}"
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    skills = parse_json_response(response.content)
    return {
        "course_skills": skills,
        "messages": [AIMessage(content=f"Extracted {len(skills)} course skills.")],
    }


def retrieve_similar_jobs(state: GapAnalyzerState) -> dict:
    query = f"{state['course_title']} {' '.join(state['course_skills'][:10])}"
    results = vectorstore.similarity_search(query, k=TOP_K)
    seen, jobs = set(), []
    for doc in results:
        jid = doc.metadata["id"]
        if jid not in seen:
            seen.add(jid)
            jobs.append({"id": jid, "text": doc.page_content})
    return {
        "retrieved_jobs": jobs,
        "messages": [AIMessage(content=f"Retrieved {len(jobs)} relevant jobs.")],
    }


def extract_job_skills(state: GapAnalyzerState) -> dict:
    combined = "\n---\n".join(j["text"] for j in state["retrieved_jobs"])
    prompt = (
        "Extract the union of all technical and professional skills mentioned across these job postings.\n"
        "Return ONLY a valid JSON array of strings, with no markdown, no explanation.\n\n"
        f"{combined}"
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    skills = parse_json_response(response.content)
    return {
        "job_skills": skills,
        "messages": [AIMessage(content=f"Extracted {len(skills)} job skills.")],
    }


def compute_gaps(state: GapAnalyzerState) -> dict:
    course_set = {s.lower().strip() for s in state["course_skills"]}
    job_set    = {s.lower().strip() for s in state["job_skills"]}
    gaps = sorted(job_set - course_set)
    return {
        "gap_skills": gaps,
        "messages": [AIMessage(content=f"Found {len(gaps)} skill gaps.")],
    }


def format_report(state: GapAnalyzerState) -> dict:
    prompt = (
        f"A student studied: {state['course_title']}.\n"
        f"Skills taught: {state['course_skills']}\n"
        f"Skills employers want: {state['job_skills']}\n"
        f"Gap skills: {state['gap_skills']}\n\n"
        "Write 3-5 specific, actionable recommendations to close these gaps. "
        "Return ONLY a valid JSON array of strings, with no markdown, no explanation."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    recs = parse_json_response(response.content)
    if not recs:
        recs = [response.content]
    return {
        "recommendations": recs,
        "messages": [AIMessage(content="Report ready.")],
    }

# ── Graph ─────────────────────────────────────────────────────────────────────
def build_graph():
    g = StateGraph(GapAnalyzerState)
    g.add_node("extract_course_skills",  extract_course_skills)
    g.add_node("retrieve_similar_jobs",  retrieve_similar_jobs)
    g.add_node("extract_job_skills",     extract_job_skills)
    g.add_node("compute_gaps",           compute_gaps)
    g.add_node("format_report",          format_report)

    g.set_entry_point("extract_course_skills")
    g.add_edge("extract_course_skills", "retrieve_similar_jobs")
    g.add_edge("retrieve_similar_jobs", "extract_job_skills")
    g.add_edge("extract_job_skills",    "compute_gaps")
    g.add_edge("compute_gaps",          "format_report")
    g.add_edge("format_report",         END)
    return g.compile()

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading jobs and building vectorstore...")
    jobs = load_jobs()
    global vectorstore
    vectorstore = build_vectorstore(jobs)
    print(f"Vectorstore ready — {len(jobs)} jobs indexed.")

    run = wandb.init(
        project="curriculum-gap-analyzer",
        name="gap_analyzer_agent",
        config={"top_k": TOP_K, "llm": LLM_MODEL, "embed": EMBED_MODEL},
    )

    graph = build_graph()

    initial_state: GapAnalyzerState = {
        "course_title":    "Introduction to Data Science",
        "course_text":     (
            "This course covers Python programming, statistics, data wrangling with pandas, "
            "data visualization with matplotlib, and an introduction to machine learning "
            "using scikit-learn. Students complete a final project analyzing a real dataset."
        ),
        "course_skills":   [],
        "retrieved_jobs":  [],
        "job_skills":      [],
        "gap_skills":      [],
        "recommendations": [],
        "messages":        [],
    }

    print("\nRunning gap analyzer agent...")
    result = graph.invoke(initial_state)

    print("\n── RESULTS ──────────────────────────────")
    print(f"Course skills ({len(result['course_skills'])}):", result["course_skills"])
    print(f"\nJob skills ({len(result['job_skills'])}):", result["job_skills"])
    print(f"\nGaps ({len(result['gap_skills'])}):", result["gap_skills"])
    print(f"\nRecommendations:")
    for i, r in enumerate(result["recommendations"], 1):
        print(f"  {i}. {r}")

    wandb.log({
        "course_skills_count": len(result["course_skills"]),
        "job_skills_count":    len(result["job_skills"]),
        "gap_count":           len(result["gap_skills"]),
        "gaps":                result["gap_skills"],
    })

    report = {
        "course_title":    result["course_title"],
        "course_skills":   result["course_skills"],
        "job_skills":      result["job_skills"],
        "gap_skills":      result["gap_skills"],
        "recommendations": result["recommendations"],
    }
    out_path = "data/processed/gap_report.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {out_path}")

    artifact = wandb.Artifact("gap_report", type="report")
    artifact.add_file(out_path)
    wandb.log_artifact(artifact)
    wandb.finish()
    print("W&B run complete.")