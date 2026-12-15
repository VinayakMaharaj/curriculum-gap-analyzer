"""
alignment_bounds.py
───────────────────
Calibrated course-to-job alignment score between 0 and 1, with an empirical
upper bound and lower bound.

  UPPER bound : a course compared with itself (random split-half of its own
                content, plus learning outcomes vs content of the same course).
  LOWER bound : each course compared with N postings from unrelated occupations.
  MIDDLE      : each course compared with N postings for the target role.

Raw score for two texts A and B (each split into short chunks):
    P = mean over chunks a in A of  max_b cos(a, b)
    R = mean over chunks b in B of  max_a cos(a, b)
    F = 2PR / (P + R)                      (symmetric, in [0, 1])

Calibrated alignment index (0 = as aligned as unrelated jobs, 1 = as aligned
as the course is with itself):
    index = clip((F - L) / (U - L), 0, 1)
    L = mean F over (course, unrelated job) pairs
    U = mean split-half F over courses

Also computes the impact analysis: how much of each job posting the whole
curriculum fails to cover, and which requirement terms are most often uncovered.

Usage (from repo root):
    python pipeline/evaluation/alignment_bounds.py
    python pipeline/evaluation/alignment_bounds.py --embed tfidf --wandb
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COURSES   = ROOT / "data" / "raw" / "outcomes_and_content.json"
DEFAULT_JOBS      = ROOT / "data" / "raw" / "job_postings" / "_corpus.json"
DEFAULT_UNRELATED = ROOT / "data" / "raw" / "unrelated_jobs" / "_corpus.json"
DEFAULT_OUT       = ROOT / "data" / "processed" / "alignment"

EPS = 1e-9
BOILERPLATE = re.compile(
    r"equal opportunity|equal employment|we are an? .*employer|apply (now|today)|"
    r"401\(k\)|health insurance|dental|paid time off|pto\b|competitive salary|"
    r"reasonable accommodation|background check|privacy (policy|notice)|"
    r"click (here|the link)|cookies?\b",
    re.I,
)


# ── Text cleaning and chunking ───────────────────────────────────────────────
def clean_line(s: str) -> str:
    s = re.sub(r"\(cross-?reference[^)]*\)?", " ", s or "", flags=re.I)
    s = re.sub(r"^\s*(\d+(\.\d+)*\.?|[a-z]\))\s+", "", s)       # leading numbering
    s = re.sub(r"^\s*\d+(\.\d+)+\.?\s*", "", s)                  # "1.2.3" glued to text
    s = re.sub(r"[•●▪◦·]", " ", s)
    return re.sub(r"\s+", " ", s).strip(" -–:;,.")


def n_words(s: str) -> int:
    return len(re.findall(r"[A-Za-z][A-Za-z+#./-]*", s))


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+|\s[•●▪◦]\s", text or "")
    return [clean_line(p) for p in parts if p and p.strip()]


def dedup(seq: list[str]) -> list[str]:
    seen, out = set(), []
    for x in seq:
        k = x.lower()
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def course_chunks(rec: dict) -> dict:
    """Return {'all': [...], 'outcomes': [...], 'content': [...]} for one course."""
    prose = split_sentences(rec.get("description", "")) + split_sentences(rec.get("aims", ""))
    outcomes = [clean_line(o) for o in rec.get("learning_outcomes", [])]
    content = []
    for head, bullets in (rec.get("course_content") or {}).items():
        content.append(clean_line(head))
        content.extend(clean_line(b) for b in bullets)
    keep = lambda xs, m: dedup([x for x in xs if n_words(x) >= m])
    prose, outcomes, content = keep(prose, 3), keep(outcomes, 3), keep(content, 2)
    return {"all": dedup(prose + outcomes + content), "outcomes": outcomes, "content": content}


def job_chunks(text: str, max_chunks: int = 80) -> list[str]:
    out = []
    for s in split_sentences(text):
        if 4 <= n_words(s) <= 80 and not BOILERPLATE.search(s):
            out.append(s)
    return dedup(out)[:max_chunks]


# ── Corpus loading ───────────────────────────────────────────────────────────
def load_records(path: Path, key_options=("jobs", "postings", "courses")) -> list:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for k in key_options:
            if isinstance(raw.get(k), list):
                return raw[k]
        sys.exit(f"[ERROR] {path}: dict without any of {key_options}")
    return raw


def job_text(rec: dict) -> str:
    body = (rec.get("text") or rec.get("description") or rec.get("body")
            or rec.get("full_text") or rec.get("job_description") or "")
    return body


def sample_jobs(path: Path, n: int, seed: int, label: str) -> list[dict]:
    recs = [r for r in load_records(path) if len(job_text(r)) >= 200]
    if len(recs) < n:
        print(f"[WARN] {label}: only {len(recs)} usable postings, wanted {n}. Using all.")
        n = len(recs)
    rng = random.Random(seed)
    picked = rng.sample(recs, n)
    return [{"id": r.get("id") or r.get("job_id") or r.get("url") or f"row{i}",
             "title": r.get("title", ""),
             "text": job_text(r),
             "chunks": job_chunks(job_text(r))} for i, r in enumerate(picked)]


# ── Embedding backends ───────────────────────────────────────────────────────
class TfidfBackend:
    name = "tfidf"

    def __init__(self, all_texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                   stop_words="english", min_df=2, norm="l2")
        self.vec.fit(all_texts)

    def encode(self, texts):
        return self.vec.transform(texts)          # sparse, L2-normalised


class SbertBackend:
    name = "sbert"

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def encode(self, texts):
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)


def make_backend(choice: str, all_texts):
    if choice in ("auto", "sbert"):
        try:
            return SbertBackend()
        except Exception as e:                                     # noqa: BLE001
            if choice == "sbert":
                sys.exit(f"[ERROR] sentence-transformers unavailable: {e}")
            print(f"[WARN] sentence-transformers unavailable ({e}); falling back to TF-IDF")
    return TfidfBackend(all_texts)


def sim(a, b) -> np.ndarray:
    s = a @ b.T
    s = s.toarray() if hasattr(s, "toarray") else np.asarray(s)
    return np.clip(s, 0.0, 1.0)


def vstack(mats):
    if hasattr(mats[0], "tocsr"):
        from scipy.sparse import vstack as sv
        return sv(mats).tocsr()
    return np.vstack(mats)


def f_from(P, R):
    return 2 * P * R / (P + R + EPS)


# ── Scoring ──────────────────────────────────────────────────────────────────
def pair_f(a, b):
    """P, R, F for two chunk matrices."""
    s = sim(a, b)
    P = s.max(axis=1).mean()
    R = s.max(axis=0).mean()
    return P, R, f_from(P, R)


class JobBlock:
    """All job chunks stacked once, so one matmul scores a course against every job."""

    def __init__(self, backend, jobs):
        counts = [len(j["chunks"]) for j in jobs]
        self.jobs = jobs
        self.ok = np.array([c > 0 for c in counts])
        flat = [c for j in jobs for c in j["chunks"]]
        self.mat = backend.encode(flat)
        self.counts = np.array(counts)
        self.starts = np.concatenate([[0], np.cumsum(self.counts)[:-1]])

    def score_against(self, cmat):
        """Per-job P, R, F against one course (or whole curriculum) chunk matrix."""
        s = sim(self.mat, cmat)                                    # (all job chunks, n_c)
        nz = self.counts > 0
        st = self.starts[nz]
        row_max = s.max(axis=1)
        P = np.zeros(len(self.jobs))
        R = np.zeros(len(self.jobs))
        P[nz] = np.add.reduceat(row_max, st) / self.counts[nz]
        R[nz] = np.maximum.reduceat(s, st, axis=0).mean(axis=1)
        return P, R, f_from(P, R), row_max


def split_half(cmat, rng, reps):
    n = cmat.shape[0]
    vals = []
    for _ in range(reps):
        idx = rng.permutation(n)
        h = n // 2
        vals.append(pair_f(cmat[idx[:h]], cmat[idx[h:2 * h]])[2])
    return float(np.mean(vals))


def boot_ci(x, reps=2000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(reps, len(x)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def auc(pos, neg):
    from scipy.stats import mannwhitneyu
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--courses", default=str(DEFAULT_COURSES))
    ap.add_argument("--jobs", default=str(DEFAULT_JOBS))
    ap.add_argument("--unrelated", default=str(DEFAULT_UNRELATED))
    ap.add_argument("--n-jobs", type=int, default=500)
    ap.add_argument("--n-unrelated", type=int, default=500)
    ap.add_argument("--embed", choices=["auto", "sbert", "tfidf"], default="auto")
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # data
    courses_raw = load_records(Path(args.courses))
    courses = []
    for r in courses_raw:
        ch = course_chunks(r)
        if len(ch["all"]) >= 3:
            courses.append({"code": r["course_code"], **ch})
        else:
            print(f"[WARN] {r['course_code']}: fewer than 3 usable chunks, skipped")
    print(f"{len(courses)} courses, {sum(len(c['all']) for c in courses)} chunks")

    if not Path(args.unrelated).exists():
        sys.exit(f"[ERROR] {args.unrelated} not found. Run collect_unrelated_jobs.py first.")
    target = sample_jobs(Path(args.jobs), args.n_jobs, args.seed, "target jobs")
    unrel = sample_jobs(Path(args.unrelated), args.n_unrelated, args.seed + 1, "unrelated jobs")
    print(f"{len(target)} target jobs, {len(unrel)} unrelated jobs")

    all_texts = [c for co in courses for c in co["all"]] + \
                [c for j in target + unrel for c in j["chunks"]]
    backend = make_backend(args.embed, all_texts)
    print(f"Backend: {backend.name}")

    for co in courses:
        co["mat"] = backend.encode(co["all"])
    cur_mat = vstack([co["mat"] for co in courses])
    jb_t, jb_u = JobBlock(backend, target), JobBlock(backend, unrel)

    rng = np.random.default_rng(args.seed)

    # upper bound
    upper_split, upper_oc = {}, {}
    for co in courses:
        if len(co["all"]) >= 8:
            upper_split[co["code"]] = split_half(co["mat"], rng, args.splits)
        if len(co["outcomes"]) >= 3 and len(co["content"]) >= 3:
            upper_oc[co["code"]] = pair_f(backend.encode(co["outcomes"]),
                                          backend.encode(co["content"]))[2]
    U = float(np.mean(list(upper_split.values())))

    # lower and middle
    F_mid = np.full((len(courses), len(target)), np.nan)
    F_low = np.full((len(courses), len(unrel)), np.nan)
    for i, co in enumerate(courses):
        F_mid[i] = jb_t.score_against(co["mat"])[2]
        F_low[i] = jb_u.score_against(co["mat"])[2]
    F_mid[:, ~jb_t.ok] = np.nan
    F_low[:, ~jb_u.ok] = np.nan
    L = float(np.nanmean(F_low))
    M = float(np.nanmean(F_mid))
    if U <= L:
        print(f"[WARN] upper bound ({U:.3f}) is not above lower bound ({L:.3f}); "
              "calibrated index is not meaningful.")

    idx = lambda f: np.clip((f - L) / max(U - L, EPS), 0, 1)
    I_mid = idx(F_mid)

    # per course table
    per_course = []
    for i, co in enumerate(courses):
        pos, neg = F_mid[i][~np.isnan(F_mid[i])], F_low[i][~np.isnan(F_low[i])]
        top = np.argsort(-np.nan_to_num(F_mid[i], nan=-1))[:3]
        per_course.append({
            "course": co["code"], "n_chunks": len(co["all"]),
            "upper_split_half": upper_split.get(co["code"]),
            "upper_outcomes_vs_content": upper_oc.get(co["code"]),
            "lower_mean": float(neg.mean()), "mid_mean": float(pos.mean()),
            "index_mid_mean": float(np.nanmean(I_mid[i])),
            "auc_target_vs_unrelated": auc(pos, neg),
            "top_jobs": [target[j]["title"] for j in top],
        })

    # per job: best matching courses
    per_job = []
    for j, job in enumerate(target):
        if not jb_t.ok[j]:
            continue
        order = np.argsort(-I_mid[:, j])[:3]
        per_job.append({"id": job["id"], "title": job["title"],
                        "best_index": float(I_mid[order[0], j]),
                        "best_courses": [courses[k]["code"] for k in order]})

    # curriculum-level coverage and impact analysis
    _, _, _, rowmax_t = jb_t.score_against(cur_mat)
    _, _, _, rowmax_u = jb_u.score_against(cur_mat)
    Pcov_t = np.add.reduceat(rowmax_t, jb_t.starts[jb_t.counts > 0]) / jb_t.counts[jb_t.counts > 0]
    Pcov_u = np.add.reduceat(rowmax_u, jb_u.starts[jb_u.counts > 0]) / jb_u.counts[jb_u.counts > 0]
    cov_p95 = float(np.percentile(Pcov_u, 95))
    chunk_tau = float(np.percentile(rowmax_u, 95))
    uncovered_frac_per_job = []
    unc_docs, all_docs = [], []
    pos_ = 0
    for j, job in enumerate(target):
        n = jb_t.counts[j]
        if n == 0:
            continue
        rm = rowmax_t[jb_t.starts[j]:jb_t.starts[j] + n]
        unc = [c for c, r in zip(job["chunks"], rm) if r <= chunk_tau]
        uncovered_frac_per_job.append(len(unc) / n)
        unc_docs.append(unc)
        all_docs.append(job["chunks"])
    top_terms = uncovered_terms(unc_docs, all_docs)

    summary = {
        "backend": backend.name, "n_courses": len(courses),
        "n_target_jobs": int(jb_t.ok.sum()), "n_unrelated_jobs": int(jb_u.ok.sum()),
        "upper_bound_split_half": {"mean": U, "ci95_over_courses": boot_ci(list(upper_split.values()))},
        "upper_bound_outcomes_vs_content_mean": float(np.mean(list(upper_oc.values()))) if upper_oc else None,
        "upper_bound_identity": 1.0,
        "lower_bound": {"mean": L, "ci95_over_pairs": boot_ci(F_low[~np.isnan(F_low)].ravel()[::20])},
        "middle": {"mean": M, "ci95_over_pairs": boot_ci(F_mid[~np.isnan(F_mid)].ravel()[::20])},
        "calibrated_index_mid": {"mean": float(np.nanmean(I_mid)),
                                 "median": float(np.nanmedian(I_mid)),
                                 "p90": float(np.nanpercentile(I_mid, 90))},
        "mean_best_course_index_per_job": float(np.mean([p["best_index"] for p in per_job])),
        "mean_auc_target_vs_unrelated": float(np.mean([p["auc_target_vs_unrelated"] for p in per_course])),
        "impact": {
            "curriculum_coverage_target_mean": float(Pcov_t.mean()),
            "curriculum_coverage_unrelated_mean": float(Pcov_u.mean()),
            "coverage_unrelated_p95": cov_p95,
            "share_target_jobs_not_above_unrelated_p95": float((Pcov_t <= cov_p95).mean()),
            "uncovered_chunk_threshold": chunk_tau,
            "mean_share_of_requirement_text_uncovered": float(np.mean(uncovered_frac_per_job)),
            "top_uncovered_terms": top_terms,
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "per_course.json").write_text(json.dumps(per_course, indent=2))
    (out / "per_job.json").write_text(json.dumps(per_job, indent=2))
    np.save(out / "F_mid.npy", F_mid)
    np.save(out / "F_low.npy", F_low)
    make_figure(out, upper_split, F_low, F_mid, I_mid, courses)
    print_report(summary, per_course)

    if args.wandb:
        import wandb
        run = wandb.init(project="curriculum-gap-analyzer", name=f"alignment-bounds-{backend.name}",
                         config=vars(args))
        flat = {"upper": U, "lower": L, "middle": M,
                "index_mid_mean": summary["calibrated_index_mid"]["mean"],
                "uncovered_share": summary["impact"]["mean_share_of_requirement_text_uncovered"]}
        run.log(flat)
        run.log({"alignment_figure": wandb.Image(str(out / "alignment_bounds.png"))})
        run.finish()


def uncovered_terms(unc_docs, all_docs, top=25):
    """Terms over-represented in requirement chunks the curriculum does not cover.
    Lift = P(term | uncovered chunk) / P(term | any chunk). Each doc is a list of
    chunks, so n-grams never cross chunk boundaries."""
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(ngram_range=(1, 2), stop_words="english", binary=True, min_df=5,
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z+#.]{1,}\b")
    flat = [c for d in all_docs for c in d]
    flat_unc = [c for d in unc_docs for c in d]
    try:
        cv.fit(flat)
    except ValueError:
        return []
    if not flat_unc:
        return []
    Xa, Xu = cv.transform(flat), cv.transform(flat_unc)
    p_all = np.asarray(Xa.mean(axis=0)).ravel()
    p_unc = np.asarray(Xu.mean(axis=0)).ravel()
    job_share = np.mean([cv.transform(d).max(axis=0).toarray().ravel() if d
                         else np.zeros(len(cv.vocabulary_)) for d in unc_docs], axis=0)
    terms = np.array(cv.get_feature_names_out())
    lift = p_unc / (p_all + EPS)
    keep = (job_share >= 0.03) & (lift >= 1.2)
    order = np.argsort(-(job_share * lift) * keep)[:top]
    return [{"term": terms[i], "share_jobs_with_uncovered_mention": float(job_share[i]),
             "p_term_in_uncovered_chunks": float(p_unc[i]),
             "p_term_in_all_chunks": float(p_all[i]), "lift": float(lift[i])}
            for i in order if keep[i]]


def make_figure(out, upper_split, F_low, F_mid, I_mid, courses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    data = [list(upper_split.values()), F_mid[~np.isnan(F_mid)].ravel()[::10],
            F_low[~np.isnan(F_low)].ravel()[::10]]
    ax[0].boxplot(data, showfliers=False)
    ax[0].set_xticks([1, 2, 3])
    ax[0].set_xticklabels(["Upper\n(course vs itself)", "Middle\n(course vs target jobs)",
                           "Lower\n(course vs unrelated jobs)"])
    ax[0].set_ylabel("Raw alignment score F (0 to 1)")
    ax[0].set_title("Bounds and observed alignment")
    means = np.nanmean(I_mid, axis=1)
    order = np.argsort(-means)
    ax[1].bar(range(len(order)), means[order])
    ax[1].set_xticks(range(len(order)))
    ax[1].set_xticklabels([courses[i]["code"] for i in order], rotation=90, fontsize=6)
    ax[1].set_ylabel("Calibrated alignment index (0 to 1)")
    ax[1].set_title("Mean index per course (target role)")
    fig.tight_layout()
    fig.savefig(out / "alignment_bounds.png", dpi=200)
    plt.close(fig)


def print_report(s, per_course):
    print("\n══ Alignment bounds ══════════════════════════════")
    print(f" backend                 : {s['backend']}")
    print(f" UPPER  split-half       : {s['upper_bound_split_half']['mean']:.3f}  CI {np.round(s['upper_bound_split_half']['ci95_over_courses'], 3)}")
    print(f" UPPER  outcomes-vs-cont.: {s['upper_bound_outcomes_vs_content_mean']}")
    print(f" MIDDLE course vs target : {s['middle']['mean']:.3f}  CI {np.round(s['middle']['ci95_over_pairs'], 3)}")
    print(f" LOWER  course vs unrel. : {s['lower_bound']['mean']:.3f}  CI {np.round(s['lower_bound']['ci95_over_pairs'], 3)}")
    print(f" calibrated index (mid)  : {s['calibrated_index_mid']}")
    print(f" mean AUC target>unrel.  : {s['mean_auc_target_vs_unrelated']:.3f}")
    i = s["impact"]
    print(f" curriculum coverage     : target {i['curriculum_coverage_target_mean']:.3f} vs unrelated {i['curriculum_coverage_unrelated_mean']:.3f}")
    print(f" target jobs not above unrelated p95 : {100 * i['share_target_jobs_not_above_unrelated_p95']:.1f}%")
    print(f" requirement text uncovered (mean)    : {100 * i['mean_share_of_requirement_text_uncovered']:.1f}%")
    print(" top uncovered terms:", [t["term"] for t in i["top_uncovered_terms"][:12]])
    best = sorted(per_course, key=lambda r: -r["index_mid_mean"])
    print(" best 5 courses :", [(r["course"], round(r["index_mid_mean"], 3)) for r in best[:5]])
    print(" worst 5 courses:", [(r["course"], round(r["index_mid_mean"], 3)) for r in best[-5:]])


if __name__ == "__main__":
    main()