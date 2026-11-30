"""
QLoRA fine-tuning of Llama 3.2 3B on synthetic skill-extraction labels.
Trains on benchmark_ground_truth.json (Claude Haiku gold labels).
Logs all metrics to W&B.
"""

import os
import json
import wandb
import torch
from datasets import Dataset
from dotenv import load_dotenv
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_ID        = "meta-llama/Llama-3.2-3B-Instruct"
DATA_PATH       = "data/processed/benchmark_ground_truth.json"
OUTPUT_DIR      = "models/llama3-skillextract"
WANDB_PROJECT   = "curriculum-gap-analyzer"
WANDB_RUN_NAME  = "qlora-llama3-3b"

MAX_SEQ_LEN     = 512         # reduced from 1024 for 6GB VRAM
EPOCHS          = 3
BATCH_SIZE      = 1           # reduced from 2 for 6GB VRAM
GRAD_ACCUM      = 16          # increased from 8; effective batch = 16 (same as before)
LR              = 2e-4
WARMUP_RATIO    = 0.05

LORA_R          = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05
LORA_TARGETS    = ["q_proj", "v_proj", "k_proj", "o_proj"]

# ── Prompt template ───────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a skill extraction assistant. Given a job posting, extract all "
    "technical and professional skills mentioned. Return a JSON array of strings only."
)

def make_prompt(description: str, skills: list[str]) -> str:
    skills_json = json.dumps(skills)
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n"
        f"Job posting:\n{description[:1500]}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n"
        f"{skills_json}<|eot_id|>"
    )

# ── Data ──────────────────────────────────────────────────────────────────────
def load_dataset() -> Dataset:
    with open(DATA_PATH, encoding="utf-8") as f:
        raw = json.load(f)

    rows = []
    for entry in raw:
        desc   = entry.get("description") or entry.get("text") or entry.get("text_preview") or ""
        skills = entry.get("gold_skills") or entry.get("skills") or []
        if desc and skills:
            rows.append({"text": make_prompt(desc, skills)})

    print(f"Loaded {len(rows)} training examples.")
    return Dataset.from_list(rows)

# ── Model ─────────────────────────────────────────────────────────────────────
def load_model_and_tokenizer():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer

# ── Train ─────────────────────────────────────────────────────────────────────
def train():
    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "model":        MODEL_ID,
            "epochs":       EPOCHS,
            "batch_size":   BATCH_SIZE,
            "grad_accum":   GRAD_ACCUM,
            "lr":           LR,
            "lora_r":       LORA_R,
            "lora_alpha":   LORA_ALPHA,
            "max_seq_len":  MAX_SEQ_LEN,
        },
    )

    dataset  = load_dataset()
    model, tokenizer = load_model_and_tokenizer()

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="wandb",
        run_name=WANDB_RUN_NAME,
        optim="paged_adamw_8bit",
        dataloader_pin_memory=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        max_seq_length=MAX_SEQ_LEN,
        dataset_text_field="text",
        packing=False,
    )

    print("Starting training...")
    trainer.train()

    # Save adapter weights
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Adapter saved to {OUTPUT_DIR}")

    # Log adapter to W&B
    artifact = wandb.Artifact("llama3-skillextract-adapter", type="model")
    artifact.add_dir(OUTPUT_DIR)
    wandb.log_artifact(artifact)
    wandb.finish()
    print("W&B run complete.")

if __name__ == "__main__":
    train()