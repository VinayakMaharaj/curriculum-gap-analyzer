"""
Evaluate the fine-tuned Llama 3.2 3B adapter on benchmark_ground_truth.json.
Computes token-level F1 (same metric used for Claude Haiku and SkillNER baselines).
Logs results to W&B.

Usage:
    python pipeline/evaluation/eval_finetuned.py
"""

import os
import json
import re
import wandb
import torch
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
BASE_MODEL_ID   = "meta-llama/Llama-3.2-3B-Instruct"
ADAPTER_DIR     = "models/llama3-skillextract"
DATA_PATH       = "data/processed/benchmark_ground_truth.json"
WANDB_PROJECT   = "curriculum-gap-analyzer"
WANDB_RUN_NAME  = "eval-finetuned-llama3"
MAX_NEW_TOKENS  = 256
MAX_INPUT_CHARS = 1500

SYSTEM_PROMPT = (
    "You are a skill extraction assistant. Given a job posting, extract all "
    "technical and professional skills mentioned. Return a JSON array of strings only."
)

# ── Model loading ─────────────────────────────────────────────────────────────
def load_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # left-pad for generation

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()
    print(f"Loaded adapter from {ADAPTER_DIR}")
    return model, tokenizer

# ── Inference ─────────────────────────────────────────────────────────────────
def build_prompt(description: str) -> str:
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"Job posting:\n{description[:MAX_INPUT_CHARS]}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
    )

def extract_skills(model, tokenizer, description: str) -> list[str]:
    prompt = build_prompt(description)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # Parse JSON array from response
    try:
        skills = json.loads(raw)
        if isinstance(skills, list):
            return [str(s).strip().lower() for s in skills if s]
    except json.JSONDecodeError:
        pass

    # Fallback: find anything that looks like a JSON array in the response
    match = re.search(r'\[.*?\]', raw, re.DOTALL)
    if match:
        try:
            skills = json.loads(match.group())
            if isinstance(skills, list):
                return [str(s).strip().lower() for s in skills if s]
        except json.JSONDecodeError:
            pass

    # Last resort: split on commas if no JSON found
    cleaned = re.sub(r'[\[\]"\'`]', '', raw)
    return [s.strip().lower() for s in cleaned.split(',') if s.strip()]

# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_f1(pred: list[str], gold: list[str]) -> tuple[float, float, float]:
    pred_set = set(pred)
    gold_set = set(s.strip().lower() for s in gold)
    if not pred_set and not gold_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not gold_set:
        return 0.0, 0.0, 0.0
    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set)
    recall    = tp / len(gold_set)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

# ── Evaluation loop ───────────────────────────────────────────────────────────
def evaluate():
    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "base_model":   BASE_MODEL_ID,
            "adapter":      ADAPTER_DIR,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
    )

    with open(DATA_PATH, encoding="utf-8") as f:
        benchmark = json.load(f)

    model, tokenizer = load_model()

    results = []
    precisions, recalls, f1s = [], [], []

    for i, entry in enumerate(benchmark):
        desc   = entry.get("description") or entry.get("text") or entry.get("text_preview") or ""
        gold   = entry.get("gold_skills") or entry.get("skills") or []
        eid    = entry.get("id", i)

        if not desc or not gold:
            continue

        pred = extract_skills(model, tokenizer, desc)
        p, r, f1 = compute_f1(pred, gold)

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

        results.append({
            "id":        eid,
            "gold":      gold,
            "predicted": pred,
            "precision": round(p, 4),
            "recall":    round(r, 4),
            "f1":        round(f1, 4),
        })

        # Log per-example to W&B
        wandb.log({"example_f1": f1, "example_precision": p, "example_recall": r, "step": i})

        if (i + 1) % 10 == 0:
            running_f1 = sum(f1s) / len(f1s)
            print(f"[{i+1}/{len(benchmark)}] running F1: {running_f1:.4f}")

    # Aggregate
    macro_p  = sum(precisions) / len(precisions)
    macro_r  = sum(recalls)    / len(recalls)
    macro_f1 = sum(f1s)        / len(f1s)

    print("\n── Results ──────────────────────────────")
    print(f"  Precision : {macro_p:.4f}")
    print(f"  Recall    : {macro_r:.4f}")
    print(f"  F1        : {macro_f1:.4f}")
    print(f"  (Claude Haiku baseline F1: 0.9310)")
    print(f"  (SkillNER baseline F1:     0.5210)")
    print("─────────────────────────────────────────")

    wandb.log({
        "macro_precision": macro_p,
        "macro_recall":    macro_r,
        "macro_f1":        macro_f1,
        "n_examples":      len(f1s),
    })

    # Save detailed results
    out_path = "data/processed/eval_finetuned_results.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "macro_precision": round(macro_p, 4),
            "macro_recall":    round(macro_r, 4),
            "macro_f1":        round(macro_f1, 4),
            "per_example":     results,
        }, f, indent=2)
    print(f"Results saved to {out_path}")

    artifact = wandb.Artifact("finetuned-eval-results", type="evaluation")
    artifact.add_file(out_path)
    wandb.log_artifact(artifact)

    wandb.finish()

if __name__ == "__main__":
    evaluate()