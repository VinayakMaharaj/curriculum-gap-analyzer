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

Three score variants are computed in one run and each is validated (AUC of
target vs unrelated jobs, averaged over courses):
    f    : symmetric best-match F above (penalises length and generic text)
    cov  : job-to-course coverage, mean over job chunks of max cosine to the course
    topk : mean of the top 10% best-matched job chunks (ignores unrelated filler)
--primary auto picks the variant with the highest mean AUC and reports all three.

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


# Impact analysis only: keep job sentences that read like requirements, drop recruiter
# and company copy so the "uncovered" share is about skills, not marketing text.
REQ_CUE = re.compile(
    r"\b(experience|proficien\w*|knowledge|skills?|ability|able to|familiar\w*|understanding|"
    r"degree|must|required|requirements?|responsible|responsibilit\w*|develop\w*|build\w*|"
    r"design\w*|implement\w*|maintain\w*|using|including|such as|working with|expertise|"
    r"background in|qualification\w*|deploy\w*|analy[sz]\w*|manage\w*|test\w*)\b", re.I)
NON_REQ = re.compile(
    r"recruit\w*|course fees?|\bfees?\b|proud|salary|benefits?|about (us|the company|the role)|"
    r"\bour (clients?|company|mission|values|culture)\b|visa|sponsor\w*|relocation|\bapply\b|"
    r"vacanc\w*|candidates?\b|\bUK\b|agency|on behalf of|\bCV\b|interview process", re.I)
GENERIC_TERMS = {"required", "requirements", "requirement", "experience", "role", "roles", "job",
                 "people", "work", "working", "team", "teams", "support", "strong", "ability",
                 "skills", "skill", "knowledge", "including", "ensure", "years", "year",
                 "candidate", "company", "business", "using", "use", "new", "good", "excellent"}


def is_requirement(chunk: str) -> bool:
    return bool(REQ_CUE.search(chunk)) and not NON_REQ.search(chunk)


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


MODES = ["f", "cov", "topk"]
TOPK_FRAC = 0.10


def agg_topk(row_max):
    n = len(row_max)
    k = min(n, max(3, int(np.ceil(TOPK_FRAC * n))))
    return float(np.sort(row_max)[-k:].mean())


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
        """Per-job scores against one course (or whole curriculum) chunk matrix."""
        s = sim(self.mat, cmat)                                    # (all job chunks, n_c)
        nz = self.counts > 0
        st = self.starts[nz]
        row_max = s.max(axis=1)
        P = np.zeros(len(self.jobs))
        R = np.zeros(len(self.jobs))
        P[nz] = np.add.reduceat(row_max, st) / self.counts[nz]
        R[nz] = np.maximum.reduceat(s, st, axis=0).mean(axis=1)
        topk = np.zeros(len(self.jobs))
        for j in np.flatnonzero(nz):
            topk[j] = agg_topk(row_max[self.starts[j]:self.starts[j] + self.counts[j]])
        return {"f": f_from(P, R), "cov": P, "topk": topk, "row_max": row_max}


def split_half(cmat, rng, reps):
    """Random split of a course's own chunks; returns the mean score per variant."""
    n = cmat.shape[0]
    acc = {m: [] for m in MODES}
    for _ in range(reps):
        idx = rng.permutation(n)
        h = n // 2
        s = sim(cmat[idx[:h]], cmat[idx[h:2 * h]])
        rm = s.max(axis=1)
        P, R = rm.mean(), s.max(axis=0).mean()
        acc["f"].append(f_from(P, R))
        acc["cov"].append(P)
        acc["topk"].append(agg_topk(rm))
    return {m: float(np.mean(v)) for m, v in acc.items()}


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
    ap.add_argument("--primary", choices=["auto"] + MODES, default="auto",
                    help="score variant used for the calibrated index; auto = highest mean AUC")
    ap.add_argument("--uncovered-pct", type=int, default=75,
                    help="percentile of unrelated-job chunk max-similarity below which a job "
                         "chunk counts as uncovered (50/75/95 are all reported)")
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
    nc = len(courses)

    rng = np.random.default_rng(args.seed)

    # upper bound, all variants
    upper_split = {m: {} for m in MODES}
    upper_oc = {}
    for co in courses:
        if len(co["all"]) >= 8:
            res = split_half(co["mat"], rng, args.splits)
            for m in MODES:
                upper_split[m][co["code"]] = res[m]
        if len(co["outcomes"]) >= 3 and len(co["content"]) >= 3:
            upper_oc[co["code"]] = pair_f(backend.encode(co["outcomes"]),
                                          backend.encode(co["content"]))[2]

    # lower and middle, all variants
    M_t = {m: np.full((nc, len(target)), np.nan) for m in MODES}
    M_u = {m: np.full((nc, len(unrel)), np.nan) for m in MODES}
    for i, co in enumerate(courses):
        rt, ru = jb_t.score_against(co["mat"]), jb_u.score_against(co["mat"])
        for m in MODES:
            M_t[m][i], M_u[m][i] = rt[m], ru[m]
    for m in MODES:
        M_t[m][:, ~jb_t.ok] = np.nan
        M_u[m][:, ~jb_u.ok] = np.nan

    # per-variant validity (AUC) and bounds
    def course_aucs(m):
        return [auc(M_t[m][i][~np.isnan(M_t[m][i])], M_u[m][i][~np.isnan(M_u[m][i])])
                for i in range(nc)]
    aucs = {m: course_aucs(m) for m in MODES}
    stats = {}
    for m in MODES:
        U_m = float(np.mean(list(upper_split[m].values())))
        L_m = float(np.nanmean(M_u[m]))
        M_m = float(np.nanmean(M_t[m]))
        idx_m = np.clip((M_t[m] - L_m) / max(U_m - L_m, EPS), 0, 1)
        stats[m] = {"upper": U_m, "lower": L_m, "middle": M_m,
                    "mean_auc": float(np.mean(aucs[m])),
                    "median_auc": float(np.median(aucs[m])),
                    "courses_auc_above_0.6": int(sum(a > 0.6 for a in aucs[m])),
                    "index_mean": float(np.nanmean(idx_m))}
    primary = args.primary if args.primary != "auto" else max(MODES, key=lambda m: stats[m]["mean_auc"])
    print(f"Primary score variant: {primary}")

    U, L, M = stats[primary]["upper"], stats[primary]["lower"], stats[primary]["middle"]
    F_mid, F_low = M_t[primary], M_u[primary]
    if U <= L:
        print(f"[WARN] upper bound ({U:.3f}) is not above lower bound ({L:.3f}); "
              "calibrated index is not meaningful.")
    I_mid = np.clip((F_mid - L) / max(U - L, EPS), 0, 1)

    # per course table
    per_course = []
    for i, co in enumerate(courses):
        pos, neg = F_mid[i][~np.isnan(F_mid[i])], F_low[i][~np.isnan(F_low[i])]
        top = np.argsort(-np.nan_to_num(F_mid[i], nan=-1))[:3]
        per_course.append({
            "course": co["code"], "n_chunks": len(co["all"]),
            "upper_split_half": upper_split[primary].get(co["code"]),
            "upper_outcomes_vs_content": upper_oc.get(co["code"]),
            "lower_mean": float(neg.mean()), "mid_mean": float(pos.mean()),
            "index_mid_mean": float(np.nanmean(I_mid[i])),
            "auc_target_vs_unrelated": aucs[primary][i],
            "auc_by_variant": {m: aucs[m][i] for m in MODES},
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
    rowmax_t = jb_t.score_against(cur_mat)["row_max"]
    rowmax_u = jb_u.score_against(cur_mat)["row_max"]
    Pcov_t = np.add.reduceat(rowmax_t, jb_t.starts[jb_t.counts > 0]) / jb_t.counts[jb_t.counts > 0]
    Pcov_u = np.add.reduceat(rowmax_u, jb_u.starts[jb_u.counts > 0]) / jb_u.counts[jb_u.counts > 0]
    cov_p95 = float(np.percentile(Pcov_u, 95))
    cov_auc = auc(Pcov_t, Pcov_u)

    req_mask_u = np.array([is_requirement(c) for j in unrel for c in j["chunks"]])
    n_req_chunks = []

    def uncovered(pct):
        tau = float(np.percentile(rowmax_u[req_mask_u], pct))
        fracs, unc_docs, all_docs = [], [], []
        n_req_chunks.clear()
        for j, job in enumerate(target):
            n = jb_t.counts[j]
            if n == 0:
                continue
            rm = rowmax_t[jb_t.starts[j]:jb_t.starts[j] + n]
            req = [(c, r) for c, r in zip(job["chunks"], rm) if is_requirement(c)]
            if not req:
                continue
            unc = [c for c, r in req if r <= tau]
            fracs.append(len(unc) / len(req))
            unc_docs.append(unc)
            all_docs.append([c for c, _ in req])
            n_req_chunks.append(len(req))
        return tau, float(np.mean(fracs)), unc_docs, all_docs

    unc_by_pct = {}
    for p in (50, 75, 95):
        tau, share, _, _ = uncovered(p)
        unc_by_pct[str(p)] = {"threshold": tau, "mean_share_uncovered": share}
    chunk_tau, unc_share, unc_docs, all_docs = uncovered(args.uncovered_pct)
    top_terms = uncovered_terms(unc_docs, all_docs)

    summary = {
        "backend": backend.name, "n_courses": nc,
        "n_target_jobs": int(jb_t.ok.sum()), "n_unrelated_jobs": int(jb_u.ok.sum()),
        "primary_variant": primary,
        "variants": stats,
        "upper_bound_split_half": {"mean": U, "ci95_over_courses": boot_ci(list(upper_split[primary].values()))},
        "upper_bound_outcomes_vs_content_mean": float(np.mean(list(upper_oc.values()))) if upper_oc else None,
        "upper_bound_identity": 1.0,
        "lower_bound": {"mean": L, "ci95_over_pairs": boot_ci(F_low[~np.isnan(F_low)].ravel()[::20])},
        "middle": {"mean": M, "ci95_over_pairs": boot_ci(F_mid[~np.isnan(F_mid)].ravel()[::20])},
        "calibrated_index_mid": {"mean": float(np.nanmean(I_mid)),
                                 "median": float(np.nanmedian(I_mid)),
                                 "p90": float(np.nanpercentile(I_mid, 90))},
        "mean_best_course_index_per_job": float(np.mean([p["best_index"] for p in per_job])),
        "mean_auc_target_vs_unrelated": stats[primary]["mean_auc"],
        "impact": {
            "curriculum_coverage_target_mean": float(Pcov_t.mean()),
            "curriculum_coverage_unrelated_mean": float(Pcov_u.mean()),
            "curriculum_coverage_auc_target_vs_unrelated": cov_auc,
            "coverage_unrelated_p95": cov_p95,
            "share_target_jobs_not_above_unrelated_p95": float((Pcov_t <= cov_p95).mean()),
            "uncovered_percentile_used": args.uncovered_pct,
            "mean_requirement_chunks_per_job": float(np.mean(n_req_chunks)) if n_req_chunks else 0.0,
            "jobs_with_requirement_chunks": len(n_req_chunks),
            "uncovered_chunk_threshold": chunk_tau,
            "mean_share_of_requirement_text_uncovered": unc_share,
            "uncovered_share_by_percentile": unc_by_pct,
            "top_uncovered_terms": top_terms,
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "per_course.json").write_text(json.dumps(per_course, indent=2))
    (out / "per_job.json").write_text(json.dumps(per_job, indent=2))
    np.save(out / "F_mid.npy", F_mid)
    np.save(out / "F_low.npy", F_low)
    make_figure(out, upper_split[primary], F_low, F_mid, I_mid, courses)
    print_report(summary, per_course)

    if args.wandb:
        import wandb
        run = wandb.init(project="curriculum-gap-analyzer",
                         name=f"alignment-bounds-{backend.name}-{primary}", config=vars(args))
        flat = {"upper": U, "lower": L, "middle": M, "mean_auc": stats[primary]["mean_auc"],
                "index_mid_mean": summary["calibrated_index_mid"]["mean"],
                "uncovered_share": unc_share}
        run.log(flat)
        run.log({"alignment_figure": wandb.Image(str(out / "alignment_bounds.png"))})
        run.finish()


def uncovered_terms(unc_docs, all_docs, top=25):
    """Terms over-represented in requirement chunks the curriculum does not cover.
    Lift = P(term | uncovered chunk) / P(term | any chunk). Each doc is a list of
    chunks, so n-grams never cross chunk boundaries."""
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
    cv = CountVectorizer(ngram_range=(1, 2), stop_words=list(ENGLISH_STOP_WORDS | GENERIC_TERMS),
                         binary=True, min_df=5,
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
    print("\n== Alignment bounds ==============================")
    print(f" backend                 : {s['backend']}")
    print(" score variants (validity = mean per-course AUC, target > unrelated):")
    print(f"   {'variant':6} {'upper':>7} {'middle':>7} {'lower':>7} {'meanAUC':>8} {'medAUC':>7} {'courses>0.6':>12} {'index':>7}")
    for m, v in s["variants"].items():
        flag = "  <- primary" if m == s["primary_variant"] else ""
        print(f"   {m:6} {v['upper']:7.3f} {v['middle']:7.3f} {v['lower']:7.3f} {v['mean_auc']:8.3f} "
              f"{v['median_auc']:7.3f} {v['courses_auc_above_0.6']:12d} {v['index_mean']:7.3f}{flag}")
    print(f" UPPER  split-half       : {s['upper_bound_split_half']['mean']:.3f}  CI {np.round(s['upper_bound_split_half']['ci95_over_courses'], 3)}")
    print(f" UPPER  outcomes-vs-cont.: {s['upper_bound_outcomes_vs_content_mean']}")
    print(f" MIDDLE course vs target : {s['middle']['mean']:.3f}  CI {np.round(s['middle']['ci95_over_pairs'], 3)}")
    print(f" LOWER  course vs unrel. : {s['lower_bound']['mean']:.3f}  CI {np.round(s['lower_bound']['ci95_over_pairs'], 3)}")
    print(f" calibrated index (mid)  : {s['calibrated_index_mid']}")
    i = s["impact"]
    print(f" curriculum coverage     : target {i['curriculum_coverage_target_mean']:.3f} vs unrelated {i['curriculum_coverage_unrelated_mean']:.3f}  (AUC {i['curriculum_coverage_auc_target_vs_unrelated']:.3f})")
    print(f" target jobs not above unrelated p95 : {100 * i['share_target_jobs_not_above_unrelated_p95']:.1f}%")
    print(f" requirement chunks per job (mean): {i['mean_requirement_chunks_per_job']:.1f} over {i['jobs_with_requirement_chunks']} jobs")
    print(" requirement text uncovered by threshold percentile:",
          {k: round(100 * v['mean_share_uncovered'], 1) for k, v in i["uncovered_share_by_percentile"].items()}, "(%)")
    print(f" terms below use p{i['uncovered_percentile_used']}:", [t["term"] for t in i["top_uncovered_terms"][:12]])
    best = sorted(per_course, key=lambda r: -r["index_mid_mean"])
    print(" best 5 courses :", [(r["course"], round(r["index_mid_mean"], 3)) for r in best[:5]])
    print(" worst 5 courses:", [(r["course"], round(r["index_mid_mean"], 3)) for r in best[-5:]])


if __name__ == "__main__":
    main()