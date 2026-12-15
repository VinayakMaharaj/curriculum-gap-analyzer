"""
score_vs_hand_labels.py
Rescore all methods against the hand labels from hand_label.py, using the same
matching logic as phase3_eval.py (loaded from its source, not re-implemented).

Usage:
  python pipeline/evaluation/score_vs_hand_labels.py
Output: data/processed/hand_label_eval.json
"""
import ast
import collections
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
P3 = ROOT / "pipeline" / "nlp" / "phase3_eval.py"


def load_scorer():
    """Pull score_prediction and its helpers out of phase3_eval.py without running it."""
    tree = ast.parse(P3.read_text(encoding="utf-8"))
    ns = {
        "__file__": str(P3), "re": re, "json": json, "os": os, "Path": Path,
        "collections": collections, "defaultdict": collections.defaultdict,
        "Counter": collections.Counter,
    }
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.Assign, ast.AnnAssign)):
            try:
                exec(compile(ast.Module([node], []), str(P3), "exec"), ns)
            except Exception:
                pass
    if "score_prediction" not in ns:
        raise SystemExit("Could not load score_prediction from phase3_eval.py")
    return ns["score_prediction"]


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def agg(rows):
    out = {k: round(mean([r[k] for r in rows]), 4) for k in ("precision", "recall", "f1")}
    out["n"] = len(rows)
    return out


def main():
    score = load_scorer()
    gt = json.loads((PROC / "benchmark_ground_truth.json").read_text(encoding="utf-8"))
    hand_path = PROC / "hand_labels.json"
    if not hand_path.exists():
        raise SystemExit("Run hand_label.py first (no hand_labels.json).")
    hand = {r["idx"]: r["skills"] for r in json.loads(hand_path.read_text(encoding="utf-8"))}
    print(f"Hand-labelled postings: {len(hand)}")

    methods = {}
    for name, fn in [("SkillNER", "phase3_skillner_preds.json"),
                     ("BERTopic", "phase3_bertopic_preds.json"),
                     ("Haiku zero-shot", "phase3_llm_preds.json")]:
        p = PROC / fn
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            methods[name] = {int(k): v for k, v in d.items()}

    ft = PROC / "eval_finetuned_results.json"
    if ft.exists():
        d = json.loads(ft.read_text(encoding="utf-8"))
        id_to_idx = {str(e["id"]): i for i, e in enumerate(gt)}
        m = {}
        for ex in d.get("per_example", []):
            if str(ex["id"]) in id_to_idx:
                m[id_to_idx[str(ex["id"])]] = ex["predicted"]
        methods["Fine-tuned Llama 3.2 3B"] = m
        print(f"Fine-tuned results cover {len(m)} of {len(gt)} postings")

    # The Haiku gold labels scored against the human labels
    methods["Haiku gold labels"] = {i: e["gold_skills"] for i, e in enumerate(gt)}

    def run(idxs, title):
        print(f"\n{title}")
        print(f"{'method':28s} {'n':>3s} {'P':>6s} {'R':>6s} {'F1':>6s}   F1 vs Haiku gold")
        res = {}
        for name, preds in methods.items():
            use = [i for i in idxs if i in preds]
            if not use:
                continue
            h = agg([score(hand[i], preds[i]) for i in use])
            if name == "Haiku gold labels":
                g_f1 = "-"
            else:
                g_f1 = f"{agg([score(gt[i]['gold_skills'], preds[i]) for i in use])['f1']:.3f}"
            print(f"{name:28s} {h['n']:3d} {h['precision']:6.3f} {h['recall']:6.3f} {h['f1']:6.3f}   {g_f1}")
            res[name] = {"vs_hand": h, "vs_haiku_gold_f1": g_f1}
        return res

    all_idx = sorted(hand)
    out = {"all_hand_labelled": run(all_idx, "== Each method on every hand-labelled posting it covers ==")}
    common = [i for i in all_idx if all(i in p for p in methods.values())]
    out["common_subset"] = run(common, f"== Common subset covered by every method ({len(common)} postings) ==")

    (PROC / "hand_label_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved to {PROC / 'hand_label_eval.json'}")


if __name__ == "__main__":
    main()