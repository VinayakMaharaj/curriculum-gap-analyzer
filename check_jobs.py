import json, random, re, collections
from pathlib import Path

p = Path("data/raw/job_postings/_corpus.json")
raw = json.loads(p.read_text(encoding="utf-8"))
recs = raw if isinstance(raw, list) else next(v for v in raw.values() if isinstance(v, list))
print("records:", len(recs))
print("keys of first record:", list(recs[0].keys()))

for k in ("source", "site", "board", "query", "occupation", "role", "category", "search_term"):
    if k in recs[0]:
        print(f"\n{k}:", collections.Counter(r.get(k) for r in recs).most_common(15))

def text(r):
    return (r.get("text") or r.get("description") or r.get("body")
            or r.get("full_text") or r.get("job_description") or "")

lens = [len(text(r)) for r in recs]
print("\nmean text length:", sum(lens) // len(lens), "| under 200 chars:", sum(l < 200 for l in lens))

tech = re.compile(r"data|software|machine learning|python|analyst|engineer|developer|scientist", re.I)
print("titles matching tech words:", sum(bool(tech.search(r.get("title", ""))) for r in recs), "of", len(recs))

print("\n20 random titles:")
for r in random.Random(1).sample(recs, 20):
    print(" -", r.get("title", "")[:90])