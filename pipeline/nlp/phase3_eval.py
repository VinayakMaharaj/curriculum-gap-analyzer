"""
phase3_eval.py
──────────────
Phase 3: Comparative evaluation of three skill extraction methods.

Methods compared:
  1. SkillNER   — Mohammed et al. baseline (already run in Phase 1)
  2. BERTopic   — embedding-based topic model
  3. LLM        — Claude Haiku direct extraction (zero-shot)

Each method is run on the same 100-job benchmark sample.
Results are scored against the Phase 2 ground truth using
token-level precision, recall, and F1.

Output:
  data/processed/phase3_skillner_preds.json
  data/processed/phase3_bertopic_preds.json
  data/processed/phase3_llm_preds.json
  data/processed/phase3_eval_results.json
  data/processed/phase3_eval_results.csv

Usage:
  python pipeline/nlp/phase3_eval.py
"""

import json
import os
import time
import csv
from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv

load_dotenv()

ROOT      = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"

# ── Scoring ───────────────────────────────────────────────────────────────────

def normalize(skill: str) -> str:
    return skill.lower().strip()


def token_set(skill: str) -> set:
    return set(normalize(skill).split())


def score_prediction(gold: list[str], pred: list[str]) -> dict:
    if not gold and not pred:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    if not pred:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": 0, "fn": len(gold)}
    if not gold:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "fp": len(pred), "fn": 0}

    gold_tokens = [token_set(g) for g in gold]
    pred_tokens = [token_set(p) for p in pred]

    def is_match(pt, gt):
        if not pt or not gt:
            return False
        overlap = len(pt & gt) / max(len(pt), len(gt))
        return overlap >= 0.5

    matched_gold = set()
    tp = 0
    for pt in pred_tokens:
        for gi, gt in enumerate(gold_tokens):
            if gi not in matched_gold and is_match(pt, gt):
                tp += 1
                matched_gold.add(gi)
                break

    fp = len(pred) - tp
    fn = len(gold) - tp

    precision = tp / len(pred) if pred else 0.0
    recall    = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "tp": tp, "fp": fp, "fn": fn,
    }


def aggregate_scores(scores: list[dict]) -> dict:
    if not scores:
        return {}
    keys = ["precision", "recall", "f1"]
    return {k: round(sum(s[k] for s in scores) / len(scores), 4) for k in keys}


# ── Method 1: SkillNER ───────────────────────────────────────────────────────

def load_skillner_preds(sample: list[dict]) -> dict[str, list[str]]:
    skills_path = PROCESSED / "skills_jobs.json"
    if not skills_path.exists():
        print("[ERROR] skills_jobs.json not found — run phase1_skillner.py first")
        return {}

    data = json.loads(skills_path.read_text(encoding="utf-8"))
    skillner_by_id = {}
    for entry in data:
        eid = str(entry.get("id", ""))
        skillner_by_id[eid] = entry.get("skills", [])

    preds = {}
    for job in sample:
        idx = job["_idx"]
        orig_id = str(job.get("id") or job.get("job_id") or "")
        preds[idx] = skillner_by_id.get(orig_id, [])
    return preds


# ── Method 2: BERTopic ────────────────────────────────────────────────────────

def run_bertopic(sample: list[dict]) -> dict[str, list[str]]:
    try:
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("[ERROR] BERTopic not installed. Run: pip install bertopic sentence-transformers")
        return {}

    print("  Fitting BERTopic on benchmark sample...")
    texts = [job.get("text", "")[:3000] for job in sample]
    ids   = [job["_idx"] for job in sample]

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    topic_model = BERTopic(
        embedding_model=embedding_model,
        nr_topics="auto",
        verbose=False,
        calculate_probabilities=True,
    )

    topics, probs = topic_model.fit_transform(texts)

    preds = {}
    for i, (doc_id, topic_id) in enumerate(zip(ids, topics)):
        if topic_id == -1:
            if probs is not None and len(probs[i]) > 1:
                sorted_topics = sorted(enumerate(probs[i]), key=lambda x: x[1], reverse=True)
                topic_id = next((t for t, _ in sorted_topics if t != -1), -1)

        if topic_id != -1:
            topic_words = topic_model.get_topic(topic_id)
            skills = [word.lower().strip() for word, _ in topic_words[:15] if word.strip()]
        else:
            skills = []

        preds[doc_id] = skills

    print(f"  BERTopic: {len(set(topics)) - (1 if -1 in topics else 0)} topics found")
    return preds


# ── Method 3: LLM (Claude Haiku) ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert technical recruiter and skills taxonomy specialist.
Your job is to extract a precise, canonical list of skills from job postings.

Rules:
- Extract only concrete, specific skills (not vague phrases)
- Include: technical tools, programming languages, frameworks, platforms, methodologies, soft skills
- Normalize to canonical form: "machine learning" not "ML", "python" not "Python"
- Lowercase everything
- Return 5-20 skills per posting — be selective, not exhaustive
- Do NOT include: job titles, company names, years of experience, education requirements
"""

EXTRACTION_PROMPT = """Extract all skills from this job posting. Return ONLY a JSON array of skill strings, nothing else.

Job posting:
{text}

Return format: ["skill1", "skill2", "skill3", ...]"""


def run_llm_extraction(sample: list[dict]) -> dict[str, list[str]]:
    import anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("[ERROR] ANTHROPIC_API_KEY not set")
        return {}

    client = anthropic.Anthropic(api_key=api_key)
    preds  = {}
    model  = "claude-haiku-4-5"

    print(f"  Running LLM extraction with {model}...")
    for i, job in enumerate(sample):
        job_id = job["_idx"]
        text   = job.get("text", "")[:3000]

        if i % 10 == 0:
            print(f"    [{i}/{len(sample)}]...")

        try:
            message = client.messages.create(
                model=model,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": EXTRACTION_PROMPT.format(text=text)}]
            )
            raw = message.content[0].text.strip()

            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            skills = json.loads(raw)
            if isinstance(skills, list):
                skills = [s.lower().strip() for s in skills if isinstance(s, str)]
            else:
                skills = []

        except Exception as e:
            print(f"    [WARN] Job {job_id}: {e}")
            skills = []

        preds[job_id] = skills
        time.sleep(0.3)

    return preds


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    gt_path     = PROCESSED / "benchmark_ground_truth.json"
    sample_path = PROCESSED / "benchmark_sample.json"

    if not gt_path.exists():
        print("[ERROR] Run phase2_synthetic_gt.py first.")
        return

    ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))
    sample       = json.loads(sample_path.read_text(encoding="utf-8"))

    # Positional index as canonical key — both files are in the same order
    gold = {str(i): entry["gold_skills"] for i, entry in enumerate(ground_truth)}
    for i, job in enumerate(sample):
        job["_idx"] = str(i)

    sample_ids = set(gold.keys())

    print(f"Benchmark: {len(gold)} jobs\n")

    results = {}

    # 1. SkillNER
    print("=== Method 1: SkillNER ===")
    skillner_preds = load_skillner_preds(sample)
    skillner_scores = {}
    for jid in sample_ids:
        pred = skillner_preds.get(jid, [])
        skillner_scores[jid] = score_prediction(gold[jid], pred)
    results["skillner"] = skillner_scores

    agg = aggregate_scores(list(skillner_scores.values()))
    print(f"  Precision: {agg['precision']:.3f}  Recall: {agg['recall']:.3f}  F1: {agg['f1']:.3f}\n")

    (PROCESSED / "phase3_skillner_preds.json").write_text(
        json.dumps(skillner_preds, indent=2), encoding="utf-8"
    )

    # 2. BERTopic
    print("=== Method 2: BERTopic ===")
    bertopic_preds = run_bertopic(sample)
    if bertopic_preds:
        bertopic_scores = {}
        for jid in sample_ids:
            pred = bertopic_preds.get(jid, [])
            bertopic_scores[jid] = score_prediction(gold[jid], pred)
        results["bertopic"] = bertopic_scores

        agg = aggregate_scores(list(bertopic_scores.values()))
        print(f"  Precision: {agg['precision']:.3f}  Recall: {agg['recall']:.3f}  F1: {agg['f1']:.3f}\n")

        (PROCESSED / "phase3_bertopic_preds.json").write_text(
            json.dumps(bertopic_preds, indent=2), encoding="utf-8"
        )
    else:
        print("  [SKIP] BERTopic unavailable\n")

    # 3. LLM
    print("=== Method 3: LLM (Claude Haiku) ===")
    llm_preds = run_llm_extraction(sample)
    if llm_preds:
        llm_scores = {}
        for jid in sample_ids:
            pred = llm_preds.get(jid, [])
            llm_scores[jid] = score_prediction(gold[jid], pred)
        results["llm"] = llm_scores

        agg = aggregate_scores(list(llm_scores.values()))
        print(f"  Precision: {agg['precision']:.3f}  Recall: {agg['recall']:.3f}  F1: {agg['f1']:.3f}\n")

        (PROCESSED / "phase3_llm_preds.json").write_text(
            json.dumps(llm_preds, indent=2), encoding="utf-8"
        )

    # Summary table
    print("\n" + "=" * 55)
    print(f"{'Method':<15} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 55)

    summary_rows = []
    for method, scores in results.items():
        agg = aggregate_scores(list(scores.values()))
        print(f"  {method:<13} {agg['precision']:>10.3f} {agg['recall']:>8.3f} {agg['f1']:>8.3f}")
        summary_rows.append({"method": method, **agg})

    print("=" * 55)

    eval_out = {
        "n_jobs": len(gold),
        "methods": {
            method: aggregate_scores(list(scores.values()))
            for method, scores in results.items()
        },
        "per_job": {
            method: {jid: s for jid, s in scores.items()}
            for method, scores in results.items()
        }
    }
    (PROCESSED / "phase3_eval_results.json").write_text(
        json.dumps(eval_out, indent=2), encoding="utf-8"
    )

    csv_path = PROCESSED / "phase3_eval_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n✓ Eval results saved → {PROCESSED}/phase3_eval_results.json")
    print(f"✓ Paper table CSV   → {csv_path}")


if __name__ == "__main__":
    main()