"""
log_to_wandb.py
───────────────
Retroactively logs Phase 1, 2, and 3 results to Weights & Biases.

Creates three runs:
  - phase1_baseline   : LDA topics, skill frequencies, gap table
  - phase2_ground_truth: benchmark dataset stats
  - phase3_eval       : precision/recall/F1 for all 3 methods

Usage:
  python pipeline/nlp/log_to_wandb.py
"""

import json
import wandb
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"

PROJECT = "curriculum-gap-analyzer"
ENTITY  = None  # uses your default wandb entity


def log_phase1():
    run = wandb.init(
        project=PROJECT,
        entity=ENTITY,
        name="phase1_baseline",
        tags=["phase1", "lda", "skillner", "baseline"],
        config={
            "k_topics": 17,
            "lda_passes": 20,
            "lda_iterations": 400,
            "random_state": 42,
            "min_skill_freq": 2,
            "method": "SkillNER + LDA",
            "corpus": "Caribbean + UK + Canada",
        }
    )

    summary_path = PROCESSED / "phase1_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        wandb.log(summary)

    gap_path = PROCESSED / "gap_table.json"
    if gap_path.exists():
        gap_table = json.loads(gap_path.read_text(encoding="utf-8"))
        table = wandb.Table(
            columns=["skill", "job_count", "job_prevalence", "course_coverage", "gap_score", "in_courses"]
        )
        for row in gap_table[:50]:
            table.add_data(
                row["skill"],
                row["job_count"],
                row["job_prevalence"],
                row["course_coverage"],
                row["gap_score"],
                row["in_courses"],
            )
        wandb.log({"gap_table": table})

        for i, row in enumerate(gap_table[:10]):
            wandb.log({f"top_gap/{row['skill']}": row["gap_score"]})

    freq_path = PROCESSED / "skill_freq_jobs.json"
    if freq_path.exists():
        freq = json.loads(freq_path.read_text(encoding="utf-8"))
        wandb.log({"n_unique_skills_jobs": len(freq)})

    freq_path = PROCESSED / "skill_freq_courses.json"
    if freq_path.exists():
        freq = json.loads(freq_path.read_text(encoding="utf-8"))
        wandb.log({"n_unique_skills_courses": len(freq)})

    topics_path = PROCESSED / "lda_topics.json"
    if topics_path.exists():
        topics = json.loads(topics_path.read_text(encoding="utf-8"))
        topic_table = wandb.Table(columns=["topic_id", "top_words", "coherence"])
        for t in topics:
            topic_table.add_data(
                t.get("topic_id", ""),
                ", ".join([w for w, _ in t.get("words", [])[:8]]),
                t.get("coherence", 0),
            )
        wandb.log({"lda_topics": topic_table})

    print(f"  ✓ Phase 1 logged → {run.url}")
    wandb.finish()


def log_phase2():
    run = wandb.init(
        project=PROJECT,
        entity=ENTITY,
        name="phase2_ground_truth",
        tags=["phase2", "ground_truth", "claude_haiku", "synthetic"],
        config={
            "model": "claude-haiku-4-5",
            "sample_size": 100,
            "random_seed": 42,
            "rate_limit_delay": 0.3,
            "method": "LLM synthetic ground truth",
        }
    )

    gt_path = PROCESSED / "benchmark_ground_truth.json"
    if gt_path.exists():
        gt = json.loads(gt_path.read_text(encoding="utf-8"))

        all_skills = [s for entry in gt for s in entry["gold_skills"]]
        skill_counts = {}
        for s in all_skills:
            skill_counts[s] = skill_counts.get(s, 0) + 1

        avg_skills = sum(e["n_skills"] for e in gt) / len(gt)
        skipped    = sum(1 for e in gt if e["n_skills"] == 0)

        wandb.log({
            "n_jobs_processed": len(gt),
            "n_jobs_skipped": skipped,
            "avg_skills_per_job": round(avg_skills, 2),
            "n_unique_skills": len(skill_counts),
        })

        top_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:30]
        skill_table = wandb.Table(columns=["skill", "job_count", "prevalence_pct"])
        for skill, count in top_skills:
            skill_table.add_data(skill, count, round(count / len(gt) * 100, 1))
        wandb.log({"top_gold_skills": skill_table})

        sources = {}
        for entry in gt:
            src = entry.get("source", "unknown")
            sources[src] = sources.get(src, 0) + 1
        wandb.log({f"source/{k}": v for k, v in sources.items()})

    print(f"  ✓ Phase 2 logged → {run.url}")
    wandb.finish()


def log_phase3():
    run = wandb.init(
        project=PROJECT,
        entity=ENTITY,
        name="phase3_eval",
        tags=["phase3", "eval", "comparison", "skillner", "bertopic", "llm"],
        config={
            "n_benchmark_jobs": 100,
            "scoring": "token_level_f1",
            "overlap_threshold": 0.5,
            "methods": ["skillner", "bertopic", "llm"],
            "llm_model": "claude-haiku-4-5",
            "bertopic_embedding": "all-MiniLM-L6-v2",
        }
    )

    eval_path = PROCESSED / "phase3_eval_results.json"
    if eval_path.exists():
        results = json.loads(eval_path.read_text(encoding="utf-8"))
        methods = results.get("methods", {})

        for method, scores in methods.items():
            wandb.log({
                f"{method}/precision": scores["precision"],
                f"{method}/recall":    scores["recall"],
                f"{method}/f1":        scores["f1"],
            })

        table = wandb.Table(columns=["method", "precision", "recall", "f1"])
        for method in ["skillner", "bertopic", "llm"]:
            if method in methods:
                s = methods[method]
                table.add_data(method, s["precision"], s["recall"], s["f1"])
        wandb.log({"eval_comparison": table})

        wandb.log({
            "f1_comparison/skillner": methods.get("skillner", {}).get("f1", 0),
            "f1_comparison/bertopic": methods.get("bertopic", {}).get("f1", 0),
            "f1_comparison/llm":      methods.get("llm",      {}).get("f1", 0),
        })

        per_job = results.get("per_job", {})
        for method, job_scores in per_job.items():
            f1_scores = [s["f1"] for s in job_scores.values()]
            if f1_scores:
                wandb.log({
                    f"{method}/f1_mean": round(sum(f1_scores) / len(f1_scores), 4),
                    f"{method}/f1_min":  round(min(f1_scores), 4),
                    f"{method}/f1_max":  round(max(f1_scores), 4),
                })

    print(f"  ✓ Phase 3 logged → {run.url}")
    wandb.finish()


def main():
    print("Logging to Weights & Biases...")
    print(f"  Project: {PROJECT}\n")

    print("Phase 1: baseline...")
    log_phase1()

    print("Phase 2: ground truth...")
    log_phase2()

    print("Phase 3: eval...")
    log_phase3()

    print("\n✓ All runs logged. View at: https://wandb.ai")


if __name__ == "__main__":
    main()