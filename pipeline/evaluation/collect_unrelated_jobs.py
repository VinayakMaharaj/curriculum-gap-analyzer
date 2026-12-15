"""
collect_unrelated_jobs.py
─────────────────────────
Collect postings from occupations unrelated to computing. They serve as the
LOWER-BOUND corpus in alignment_bounds.py and as the bootstrap baseline in
mohammed_replication.py (same role as the ten unrelated occupations in
Mohammed et al.).

Uses the JobDataLake REST API. Each search page and each job detail call costs
1 credit (free key = 1,000 credits). 10 occupations x 50 jobs = 10 searches
plus about 500 detail calls.

Setup:
    set JOBDATALAKE_API_KEY=your_key        (PowerShell: $env:JOBDATALAKE_API_KEY="your_key")
Run from the repo root:
    python pipeline/evaluation/collect_unrelated_jobs.py
    python pipeline/evaluation/collect_unrelated_jobs.py --per-occupation 50 --countries GB,CA,US
"""

import argparse
import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import certifi

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "unrelated_jobs" / "_corpus.json"
BASE = "https://api.jobdatalake.com"

OCCUPATIONS = [
    "registered nurse", "chef", "retail sales assistant", "waiter",
    "warehouse operative", "primary school teacher", "electrician",
    "delivery driver", "hotel housekeeper", "receptionist",
    "cleaner",
]
DESC_KEYS = ("description", "job_description", "description_text", "content", "body")

CTX = ssl.create_default_context(cafile=certifi.where())


def get(path: str, params: dict | None, key: str):
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={
        "X-API-Key": key,
        "User-Agent": "curriculum-gap-analyzer/1.0 (research)",
        "Accept": "application/json",
    })
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if e.code == 402:
                raise SystemExit("[STOP] JobDataLake credits exhausted (HTTP 402). "
                                 "Progress is saved; rerun later or buy credits.")
            body = e.read().decode("utf-8", "replace")[:500]
            raise SystemExit(f"[HTTP {e.code}] {url}\n{body}")
    raise RuntimeError(f"Too many retries for {url}")


def description_of(detail: dict) -> str:
    job = detail.get("job", detail) if isinstance(detail, dict) else {}
    for k in DESC_KEYS:
        if job.get(k):
            return str(job[k])
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-occupation", type=int, default=50)
    ap.add_argument("--countries", default="")
    args = ap.parse_args()

    key = os.environ.get("JOBDATALAKE_API_KEY")
    if not key:
        raise SystemExit("Set JOBDATALAKE_API_KEY first.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    seen = {c["id"] for c in corpus}
    print(f"Existing records: {len(corpus)}")

    for occ in OCCUPATIONS:
        have = sum(1 for c in corpus if c["occupation"] == occ)
        need = args.per_occupation - have
        if need <= 0:
            continue
        params = {"q": occ, "per_page": min(100, need * 2), "sort_by": "posted_at:desc"}
        if args.countries:
            params["countries"] = args.countries
        res = get("/v1/jobs", params, key)
        time.sleep(0.12)
        hits = [j for j in res.get("jobs", []) if j.get("job_handle") not in seen]
        print(f"{occ}: {res.get('found')} found, fetching up to {need}")
        got = 0
        for j in hits:
            if got >= need:
                break
            handle = j["job_handle"]
            detail = get(f"/v1/jobs/{urllib.parse.quote(handle)}", None, key)
            time.sleep(0.12)
            desc = description_of(detail)
            if len(desc) < 200:
                if got == 0 and not desc:
                    print("  [note] no description field found; detail keys:",
                          list((detail.get("job", detail)).keys())[:20])
                continue
            corpus.append({"id": handle, "title": j.get("title", ""), "occupation": occ,
                           "company": j.get("company_name", ""), "countries": j.get("countries", []),
                           "description": desc})
            seen.add(handle)
            got += 1
        print(f"  kept {got}")
        OUT.write_text(json.dumps(corpus, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"Done. {len(corpus)} unrelated postings -> {OUT}")


if __name__ == "__main__":
    main()