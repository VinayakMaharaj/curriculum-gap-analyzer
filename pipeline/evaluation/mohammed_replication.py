"""
mohammed_replication.py
───────────────────────
Re-runs every evaluation reported in Mohammed et al. on our corpora, so the
extension paper can report them side by side with the new results:

  Table I    dataset distribution (documents, skill tokens, unique tokens)
  Sec IV-B   Cv coherence for k = 1..19 on the curriculum and the job corpus
  Tables II/III  LDA topics, job topics labelled by lift
  Sec IV-C   bootstrapped baseline gap test (1,000 resamples from unrelated
             postings, 5th percentile rule) -> gap table (Table IV analogue)
  Added      sensitivity to the percentile cutoff (1%, 5%, 10%), empirical
             p-values with Benjamini-Hochberg correction (Limitation 4 in
             the original paper), and a length-normalised score variant.

Impact (new): skill-level gap list. For every skill that appears in at least 2% of
target postings, report demand (share of postings), specificity (target share over
unrelated share, so generic skills like "communication" drop out), whether the
curriculum names the skill, and its best semantic match to any course chunk.
Gap score = demand x (1 - best match). Written to skill_gaps.csv.

Remediation (Table V) is handled by the RAG engine, not this script.

Uses the same 500 target jobs and 500 unrelated jobs as alignment_bounds.py
(same seeds), so both analyses describe the same sample.

Run from the repo root:
    python pipeline/evaluation/mohammed_replication.py
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "pipeline" / "nlp"))

from alignment_bounds import (DEFAULT_COURSES, DEFAULT_JOBS, DEFAULT_UNRELATED,  # noqa: E402
                              clean_line, course_chunks, load_records, make_backend,
                              sample_jobs, sim)

OUT = ROOT / "data" / "processed" / "mohammed_replication"

SPELLING = {"modelling": "modeling", "programme": "program", "programmes": "program",
            "organisation": "organization", "analyse": "analyze", "visualisation": "visualization",
            "optimisation": "optimization", "behaviour": "behavior"}


# ── Normalisation (shared across all three sources, as in the original) ──────
def norm_skill(s: str) -> str:
    s = re.sub(r"[^a-z0-9+#. ]", " ", s.lower())
    toks = []
    for t in s.split():
        t = SPELLING.get(t, t)
        if len(t) > 3 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
            t = t[:-1]
        toks.append(t)
    return " ".join(toks).strip()


def stem_tok(t: str) -> str:
    """Crude suffix stripper applied to BOTH skills and course text, so SkillNER's
    stemmed output ("kubernete", "machine learn") still matches "kubernetes", "machine learning"."""
    for suf in ("ing", "ed", "es", "s", "e"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[:-len(suf)]
    return t


def stem_phrase(p: str) -> str:
    return " ".join(stem_tok(t) for t in p.split())


def surface_names(cache: Path) -> dict:
    """normalised skill -> most common raw SkillNER string, for readable tables."""
    if not cache.exists():
        return {}
    counts = {}
    for r in json.loads(cache.read_text()):
        for sk in r["skills"]:
            counts.setdefault(norm_skill(sk), Counter())[sk.lower()] += 1
    return {k: v.most_common(1)[0][0] for k, v in counts.items() if k}


def course_doc_text(rec: dict) -> str:
    parts = [rec.get("description", ""), rec.get("aims", "")]
    parts += [clean_line(o) for o in rec.get("learning_outcomes", [])]
    for h, bs in (rec.get("course_content") or {}).items():
        parts.append(clean_line(h))
        parts += [clean_line(b) for b in bs]
    return ". ".join(p for p in parts if p)


# ── Skill extraction with cache ──────────────────────────────────────────────
def extract_all(docs: list[dict], cache: Path, label: str) -> list[list[str]]:
    """docs: [{'id', 'text'}]. Returns normalised skill lists, cached on disk."""
    if cache.exists():
        stored = {r["id"]: r["skills"] for r in json.loads(cache.read_text())}
    else:
        stored = {}
    todo = [d for d in docs if d["id"] not in stored]
    if todo:
        from phase1_skillner import load_skillner, extract_skills
        ex = load_skillner()
        for i, d in enumerate(todo):
            if i % 50 == 0:
                print(f"  [{label}] SkillNER {i}/{len(todo)}")
            stored[d["id"]] = extract_skills(ex, d["text"])
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([{"id": k, "skills": v} for k, v in stored.items()], indent=1))
    return [[norm_skill(s) for s in stored[d["id"]] if norm_skill(s)] for d in docs]


# ── Statistics ───────────────────────────────────────────────────────────────
def table_one(corpora: dict) -> list[dict]:
    rows = []
    for name, docs in corpora.items():
        toks = [t for d in docs for t in d]
        rows.append({"dataset": name, "documents": len(docs), "tokens": len(toks),
                     "unique_tokens": len(set(toks))})
    return rows


def coherence_sweep(docs, kmax, seed):
    from gensim.corpora import Dictionary
    from gensim.models import LdaModel
    from gensim.models.coherencemodel import CoherenceModel
    docs = [d for d in docs if d]
    dic = Dictionary(docs)
    bow = [dic.doc2bow(d) for d in docs]
    out = {}
    for k in range(1, kmax + 1):
        try:
            lda = LdaModel(bow, num_topics=k, id2word=dic, passes=20, iterations=400,
                           random_state=seed, alpha="auto", eta="auto")
            cv = CoherenceModel(model=lda, texts=docs, dictionary=dic, coherence="c_v").get_coherence()
            out[k] = float(cv)
        except Exception as e:                                    # noqa: BLE001
            out[k] = None
            print(f"  k={k}: coherence failed ({e})")
    return out


def fit_topics(docs, k, seed):
    from gensim.corpora import Dictionary
    from gensim.models import LdaModel
    docs = [d for d in docs if d]
    dic = Dictionary(docs)
    bow = [dic.doc2bow(d) for d in docs]
    lda = LdaModel(bow, num_topics=k, id2word=dic, passes=20, iterations=400,
                   random_state=seed, alpha="auto", eta="auto")
    phi = lda.get_topics()                                         # (k, V)
    counts = np.zeros(len(dic))
    for d in bow:
        for w, c in d:
            counts[w] += c
    pw = counts / counts.sum()
    lift = phi / (pw + 1e-12)
    words = np.array([dic[i] for i in range(len(dic))])
    topics = []
    for t in range(k):
        order = np.argsort(-lift[t])[:3]
        top_prob = np.argsort(-phi[t])[:5]
        topics.append({"topic": t, "label_lift": ", ".join(words[order]),
                       "top_terms_prob": ", ".join(words[top_prob])})
    return dic, phi, topics


def score_bag(tokens, dic, phi, normalise):
    f = np.zeros(phi.shape[1])
    for t in tokens:
        i = dic.token2id.get(t)
        if i is not None:
            f[i] += 1
    if normalise and f.sum() > 0:
        f = f / f.sum()
    return phi @ f                                                 # (k,)


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, i in zip(range(n, 0, -1), order[::-1]):
        prev = min(prev, p[i] * n / rank)
        adj[i] = prev
    return adj


def gap_test(course_docs, unrelated_docs, dic, phi, topics, resamples, baseline_docs, seed):
    rng = np.random.default_rng(seed)
    curric = [t for d in course_docs for t in d]
    result = {}
    for variant, normalise in (("raw_count", False), ("length_normalised", True)):
        cur = score_bag(curric, dic, phi, normalise)
        base = np.zeros((resamples, phi.shape[0]))
        for r in range(resamples):
            idx = rng.integers(0, len(unrelated_docs), size=baseline_docs)
            toks = [t for i in idx for t in unrelated_docs[i]]
            base[r] = score_bag(toks, dic, phi, normalise)
        pvals = (1 + (base <= cur).sum(axis=0)) / (resamples + 1)
        padj = bh_adjust(pvals)
        rows = []
        for t in range(phi.shape[0]):
            row = {"topic": t, "label": topics[t]["label_lift"], "curriculum_score": float(cur[t]),
                   "p_empirical": float(pvals[t]), "p_bh": float(padj[t])}
            for q in (1, 5, 10):
                thr = float(np.percentile(base[:, t], q))
                row[f"baseline_p{q}"] = thr
                row[f"gap_at_p{q}"] = bool(cur[t] < thr)
            row["gap_bh_0.05"] = bool(padj[t] < 0.05)
            rows.append(row)
        result[variant] = rows
    return result


# ── Skill-level gap list (impact analysis) ───────────────────────────────────
def skill_gaps(target_docs, unrel_docs, courses, embed, min_share=0.02, min_specificity=2.0, surface=None):
    surface = surface or {}
    n_t, n_u = len(target_docs), len(unrel_docs)
    df_t, df_u = Counter(), Counter()
    for d in target_docs:
        df_t.update(set(d))
    for d in unrel_docs:
        df_u.update(set(d))
    skills = [k for k, c in df_t.items() if c / n_t >= min_share]
    if not skills:
        return []
    chunks, owner = [], []
    for c in courses:
        for ch in course_chunks(c)["all"]:
            chunks.append(ch)
            owner.append(c["course_code"])
    backend = make_backend(embed, chunks + skills)
    s = sim(backend.encode(skills), backend.encode(chunks))
    best, arg = s.max(axis=1), s.argmax(axis=1)
    cur_norm = " " + stem_phrase(norm_skill(" ".join(course_doc_text(c) for c in courses))) + " "
    rows = []
    for i, k in enumerate(skills):
        share_t = df_t[k] / n_t
        share_u = df_u.get(k, 0) / n_u
        spec = share_t / max(share_u, 1.0 / n_u)
        rows.append({"skill": surface.get(k, k), "skill_norm": k, "share_target": round(share_t, 4), "share_unrelated": round(share_u, 4),
                     "specificity": round(spec, 2), "named_in_curriculum": f" {stem_phrase(k)} " in cur_norm,
                     "best_match": round(float(best[i]), 3), "best_course": owner[int(arg[i])],
                     "gap_score": round(share_t * (1 - float(best[i])), 4),
                     "specific": spec >= min_specificity})
    rows.sort(key=lambda r: -r["gap_score"])
    return rows


def summarise_gaps(rows):
    spec = [r for r in rows if r["specific"]]
    if not spec:
        return {}
    demand = sum(r["share_target"] for r in spec)
    named = sum(r["share_target"] for r in spec if r["named_in_curriculum"])
    return {"n_skills_considered": len(rows), "n_specific_skills": len(spec),
            "share_of_specific_skills_not_named": float(np.mean([not r["named_in_curriculum"] for r in spec])),
            "demand_weighted_named_share": float(named / demand),
            "top_gaps": [r for r in spec if not r["named_in_curriculum"]][:25]}


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--courses", default=str(DEFAULT_COURSES))
    ap.add_argument("--jobs", default=str(DEFAULT_JOBS))
    ap.add_argument("--unrelated", default=str(DEFAULT_UNRELATED))
    ap.add_argument("--n-jobs", type=int, default=500)
    ap.add_argument("--n-unrelated", type=int, default=500)
    ap.add_argument("--kmax", type=int, default=19)
    ap.add_argument("--k", type=int, default=17, help="topic count for the gap test (Mohammed used 17)")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--baseline-docs", type=int, default=96)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--embed", choices=["auto", "sbert", "tfidf"], default="auto")
    ap.add_argument("--skills-only", action="store_true",
                    help="reuse cached skills, redo only the skill-gap list (skips LDA and gap test)")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    courses = load_records(Path(args.courses))
    target = sample_jobs(Path(args.jobs), args.n_jobs, args.seed, "target jobs")
    unrel = sample_jobs(Path(args.unrelated), args.n_unrelated, args.seed + 1, "unrelated jobs")

    course_docs = extract_all([{"id": c["course_code"], "text": course_doc_text(c)} for c in courses],
                              OUT / "skills_courses.json", "courses")
    target_docs = extract_all([{"id": j["id"], "text": j["text"]} for j in target],
                              OUT / "skills_target.json", "target")
    unrel_docs = extract_all([{"id": j["id"], "text": j["text"]} for j in unrel],
                             OUT / "skills_unrelated.json", "unrelated")

    surface = surface_names(OUT / "skills_target.json")
    if args.skills_only:
        gaps = skill_gaps(target_docs, unrel_docs, courses, args.embed, surface=surface)
        summ = summarise_gaps(gaps)
        if gaps:
            with open(OUT / "skill_gaps.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(gaps[0]))
                w.writeheader()
                w.writerows(gaps)
        rp = OUT / "results.json"
        if rp.exists():
            r0 = json.loads(rp.read_text())
            r0["skill_gap_summary"] = summ
            rp.write_text(json.dumps(r0, indent=2))
        print_gaps(summ)
        return
    results = run_analysis(course_docs, target_docs, unrel_docs, args)
    gaps = skill_gaps(target_docs, unrel_docs, courses, args.embed, surface=surface)
    results["skill_gap_summary"] = summarise_gaps(gaps)
    if gaps:
        with open(OUT / "skill_gaps.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(gaps[0]))
            w.writeheader()
            w.writerows(gaps)
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    write_csvs(results)
    print_report(results)

    if args.wandb:
        import wandb
        run = wandb.init(project="curriculum-gap-analyzer", name="mohammed-replication", config=vars(args))
        run.log({"cv_best_k_jobs": results["best_k_jobs"], "cv_best_jobs": results["cv_jobs"][str(results["best_k_jobs"])],
                 "n_gaps_p5_raw": sum(r["gap_at_p5"] for r in results["gap_test"]["raw_count"]),
                 "n_gaps_p5_norm": sum(r["gap_at_p5"] for r in results["gap_test"]["length_normalised"])})
        run.finish()


def run_analysis(course_docs, target_docs, unrel_docs, args):
    res = {"table_I": table_one({"Curriculum": course_docs, "Target-role jobs": target_docs,
                                 "Unrelated (baseline)": unrel_docs})}
    print("Cv sweep, curriculum ...")
    cv_c = coherence_sweep(course_docs, args.kmax, args.seed)
    print("Cv sweep, jobs ...")
    cv_j = coherence_sweep(target_docs, args.kmax, args.seed)
    best = lambda d: max((k for k in d if k >= 2 and d[k] is not None), key=lambda k: d[k])  # k=1 is not a topic model
    res.update({"cv_curriculum": cv_c, "cv_jobs": cv_j,
                "best_k_curriculum": best(cv_c), "best_k_jobs": best(cv_j)})
    for tag, k in (("k_fixed", args.k), ("k_best", res["best_k_jobs"])):
        dic, phi, topics = fit_topics(target_docs, k, args.seed)
        gt = gap_test(course_docs, [d for d in unrel_docs if d], dic, phi, topics,
                      args.resamples, args.baseline_docs, args.seed)
        res[tag] = {"k": k, "topics": topics, "gap_test": gt}
    res["gap_test"] = res["k_fixed"]["gap_test"]
    res["best_k_jobs"] = int(res["best_k_jobs"])
    res["best_k_curriculum"] = int(res["best_k_curriculum"])
    res["cv_curriculum"] = {str(k): v for k, v in cv_c.items()}
    res["cv_jobs"] = {str(k): v for k, v in cv_j.items()}
    return res


def write_csvs(res):
    with open(OUT / "table_I.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res["table_I"][0]))
        w.writeheader()
        w.writerows(res["table_I"])
    for variant, rows in res["gap_test"].items():
        with open(OUT / f"gap_table_{variant}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def print_report(res):
    print("\n== Table I ==============================")
    for r in res["table_I"]:
        print(f" {r['dataset']:<24} docs {r['documents']:>4}  tokens {r['tokens']:>6}  unique {r['unique_tokens']:>5}")
    print(f"\n Cv best k: curriculum {res['best_k_curriculum']}, jobs {res['best_k_jobs']}")
    for variant, rows in res["gap_test"].items():
        n = {q: sum(r[f'gap_at_p{q}'] for r in rows) for q in (1, 5, 10)}
        nb = sum(r["gap_bh_0.05"] for r in rows)
        print(f" gaps [{variant}] k={len(rows)}: p1={n[1]}  p5={n[5]}  p10={n[10]}  BH<0.05={nb}")
    print_gaps(res.get("skill_gap_summary") or {})


def print_gaps(g):
    if g:
        print(f"\n Skill gaps: {g['n_specific_skills']} job-specific skills (of {g['n_skills_considered']} at >=2% demand)")
        print(f"   not named anywhere in the curriculum : {100 * g['share_of_specific_skills_not_named']:.1f}% of skills")
        print(f"   demand-weighted share that is named   : {100 * g['demand_weighted_named_share']:.1f}%")
        print("   top unnamed skills (share of postings, best match):")
        for r in g["top_gaps"][:20]:
            print(f"     {r['skill']:<32} {100 * r['share_target']:5.1f}%   match {r['best_match']:.2f} ({r['best_course']})")


if __name__ == "__main__":
    main()