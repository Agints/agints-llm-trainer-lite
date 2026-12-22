"""
Air-Gapped & Google Colab QLoRA Fine-Tuning CLI for Open-Weights Public-Sector Models.
Trains Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, or Llama-3.1-8B-Instruct
on PII-scrubbed municipal 3-1-1, FOIA, and permit triage JSONL datasets.

Example (Colab L4/T4 or on-prem RTX/A100):
  python src/train_lora.py \
    --base-model Qwen/Qwen2.5-7B-Instruct \
    --train-file data/civic_triage_train.jsonl \
    --output-dir checkpoints/civic-triage-lora \
    --lora-r 16 --epochs 3
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from guardrails import scrub_pii_and_verify_egress

SYSTEM_PROMPT = (
    "You are a sovereign municipal triage and FOIA classification model running strictly on-premises. "
    "Return ONLY valid JSON with keys: department, priority (EMERGENCY|HIGH|STANDARD|ROUTINE), "
    "foia_exempt (boolean), statute_ref, and summary. Never echo citizen PII."
)


def format_chat_example(record: dict) -> dict[str, str]:
    guard = scrub_pii_and_verify_egress(record["input"])
    if guard.egress_blocked:
        raise ValueError(f"Blocked disallowed cloud egress reference in {record.get('id')}")
    target = json.dumps(record["expected"], ensure_ascii=False)
    text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{guard.sanitized_text}<|im_end|>\n"
        f"<|im_start|>assistant\n{target}<|im_end|>"
    )
    return {"text": text, "audit_sha256": guard.audit_sha256}


def run_training(args: argparse.Namespace) -> None:
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    rows = [
        json.loads(line)
        for line in args.train_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    formatted = [format_chat_example(r) for r in rows]

    if args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "mode": "dry_run",
            "base_model": args.base_model,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_r * 2,
            "epochs": args.epochs,
            "offline": args.offline,
            "examples_scrubbed": len(formatted),
            "sample_audit_sha256": formatted[0]["audit_sha256"] if formatted else "",
        }
        (args.output_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        return

    # Lazy-import heavy ML stack only during actual GPU execution
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=args.offline)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=args.offline,
    )
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    sft_config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        save_strategy="epoch",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        report_to="none",
        dataset_text_field="text",
        max_length=1024,
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=Dataset.from_list(formatted),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved sovereign LoRA adapter to {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Agints Sovereign QLoRA Trainer")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train-file", type=Path, default=Path("data/civic_triage_train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/civic-triage-lora"))
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--offline", action="store_true", help="Enforce strict air-gapped local weights only")
    parser.add_argument("--dry-run", action="store_true", help="Scrub dataset and write manifest without GPU")
    run_training(parser.parse_args())


if __name__ == "__main__":
    main()
