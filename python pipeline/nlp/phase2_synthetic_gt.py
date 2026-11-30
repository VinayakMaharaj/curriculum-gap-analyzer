"""
phase2_synthetic_gt.py
──────────────────────
Phase 2: Generate synthetic ground-truth skill labels using Claude Haiku.

For each sampled job posting, we ask Claude to extract a gold-standard
skill list. This becomes the benchmark dataset that Phase 3 uses to
evaluate SkillNER, BERTopic, and LLM extraction head-to-head.

Output:
  data/processed/benchmark_ground_truth.json   — 100 jobs with gold skills
  data/processed/benchmark_sample.json         — the 100 raw job texts used

Usage:
  python pipeline/nlp/phase2_synthetic_gt.py
"""

import json
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv
import anthropic

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parents[2]
JOB_CORPUS   = ROOT / "data" / "raw" / "job_postings" / "_corpus.json"
PROCESSED    = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE  = 100
RANDOM_SEED  = 42
MODEL        = "claude-haiku-4-5"   # cheapest, fast enough
MAX_TOKENS   = 512
RATE_LIMIT_DELAY = 0.3              # seconds between calls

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


def extract_skills_claude(client: anthropic.Anthropic, text: str, job_id: str) -> list[str]:
    """Call Claude Haiku to extract gold-standard skills from a job posting."""
    truncated = text[:3000]  # stay within token budget
    try:
        message = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": EXTRACTION_PROMPT.format(text=truncated)}
            ]
        )
        raw = message.content[0].text.strip()

        # Parse JSON array from response
        # Handle cases where model wraps in markdown code block
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        skills = json.loads(raw)
        if not isinstance(skills, list):
            return []

        # Normalize
        skills = [s.lower().strip() for s in skills if isinstance(s, str) and s.strip()]
        return skills

    except (json.JSONDecodeError, IndexError, anthropic.APIError) as e:
        print(f"  [WARN] Job {job_id}: {e}")
        return []


def main():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("[ERROR] ANTHROPIC_API_KEY not set in .env")
        return

    client = anthropic.Anthropic(api_key=api_key)

    # ── Load job corpus ────────────────────────────────────────────────────────
    print(f"Loading job corpus...")
    raw = json.loads(JOB_CORPUS.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        all_jobs = raw
    else:
        all_jobs = raw.get("jobs", [])

    # Normalize text field
    for job in all_jobs:
        if "text" not in job:
            job["text"] = (
                job.get("description", "") or
                job.get("body", "") or
                job.get("job_description", "") or ""
            )

    # Filter to jobs with meaningful text
    all_jobs = [j for j in all_jobs if len(j.get("text", "")) >= 100]
    print(f"  {len(all_jobs)} jobs with sufficient text")

    # ── Stratified sample ─────────────────────────────────────────────────────
    # Keep regional distribution roughly proportional
    random.seed(RANDOM_SEED)

    caribbean = [j for j in all_jobs if j.get("source") == "caribbean" or j.get("region") == "caribbean"]
    uk        = [j for j in all_jobs if j.get("source") == "uk"        or j.get("region") == "uk"]
    canada    = [j for j in all_jobs if j.get("source") == "canada"    or j.get("region") == "canada"]
    other     = [j for j in all_jobs if j not in caribbean + uk + canada]

    print(f"  Caribbean: {len(caribbean)}, UK: {len(uk)}, Canada: {len(canada)}, Other: {len(other)}")

    # Proportional sample with Caribbean oversampled (it's our primary target)
    sample = []
    if caribbean:
        sample += random.sample(caribbean, min(len(caribbean), 20))
    remaining = SAMPLE_SIZE - len(sample)

    pool = uk + canada + other
    if pool:
        sample += random.sample(pool, min(len(pool), remaining))

    # Pad to SAMPLE_SIZE if needed
    if len(sample) < SAMPLE_SIZE:
        leftover = [j for j in all_jobs if j not in sample]
        sample += random.sample(leftover, min(len(leftover), SAMPLE_SIZE - len(sample)))

    sample = sample[:SAMPLE_SIZE]
    print(f"  Sampled {len(sample)} jobs for benchmark")

    # Save the sample
    (PROCESSED / "benchmark_sample.json").write_text(
        json.dumps(sample, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ── Extract ground truth ───────────────────────────────────────────────────
    print(f"\nExtracting ground-truth skills with {MODEL}...")
    print(f"  Estimated cost: ~${len(sample) * 0.0005:.2f} USD\n")

    ground_truth = []
    skipped = 0

    for i, job in enumerate(sample):
        job_id = job.get("id") or job.get("job_id") or str(i)
        text   = job.get("text", "")
        source = job.get("source") or job.get("region") or "unknown"

        if i % 10 == 0:
            print(f"  [{i}/{len(sample)}] processing...")

        skills = extract_skills_claude(client, text, job_id)

        if not skills:
            skipped += 1

        ground_truth.append({
            "id":           job_id,
            "source":       source,
            "text_preview": text[:200],
            "gold_skills":  skills,
            "n_skills":     len(skills),
        })

        time.sleep(RATE_LIMIT_DELAY)

    # ── Save results ───────────────────────────────────────────────────────────
    out_path = PROCESSED / "benchmark_ground_truth.json"
    out_path.write_text(
        json.dumps(ground_truth, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ── Summary ────────────────────────────────────────────────────────────────
    all_skills = [s for entry in ground_truth for s in entry["gold_skills"]]
    skill_counts = {}
    for s in all_skills:
        skill_counts[s] = skill_counts.get(s, 0) + 1

    top_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:20]
    avg_skills = sum(e["n_skills"] for e in ground_truth) / len(ground_truth)

    print(f"\n=== GROUND TRUTH SUMMARY ===")
    print(f"  Jobs processed : {len(ground_truth)}")
    print(f"  Jobs skipped   : {skipped}")
    print(f"  Avg skills/job : {avg_skills:.1f}")
    print(f"  Unique skills  : {len(skill_counts)}")
    print(f"\n  Top 20 gold skills:")
    for skill, count in top_skills:
        print(f"    {skill:<40} {count:>3} jobs")

    print(f"\n✓ Ground truth saved → {out_path}")
    print(f"Next: python pipeline/nlp/phase3_eval.py")


if __name__ == "__main__":
    main()