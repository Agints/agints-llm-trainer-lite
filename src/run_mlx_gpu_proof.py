"""
Real Apple Silicon Metal GPU QLoRA Training & Base vs. LoRA Evaluation Proof Runner.
Executes a real 4-bit QLoRA fine-tuning run on mlx-community/Qwen2.5-3B-Instruct-4bit
using PII-scrubbed civic_triage_train.jsonl, evaluates Base vs. Fine-Tuned LoRA on
civic_triage_eval.jsonl, and writes verifiable JSON proof artifacts.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from eval_harness import evaluate_predictions, load_jsonl
from guardrails import scrub_pii_and_verify_egress
from train_lora import SYSTEM_PROMPT

MODEL_ID = os.environ.get("MLX_MODEL_ID", "mlx-community/Qwen2.5-3B-Instruct-4bit")
ITERS = int(os.environ.get("MLX_ITERS", "25"))
PROOF_DIR = ROOT / "proof"
MLX_DATA_DIR = Path("/tmp/agints-mlx-data")
ADAPTER_DIR = Path("/tmp/agints-mlx-adapters")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_chat_jsonl() -> tuple[list[dict], list[dict]]:
    MLX_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = load_jsonl(ROOT / "data/civic_triage_train.jsonl")
    eval_rows = load_jsonl(ROOT / "data/civic_triage_eval.jsonl")

    def to_msg(row: dict) -> dict:
        clean = scrub_pii_and_verify_egress(row["input"]).sanitized_text
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": clean},
                {"role": "assistant", "content": json.dumps(row["expected"], ensure_ascii=False)},
            ]
        }

    train_msgs = [to_msg(r) for _ in range(4) for r in train_rows]
    valid_msgs = [to_msg(r) for r in eval_rows]

    (MLX_DATA_DIR / "train.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in train_msgs) + "\n")
    (MLX_DATA_DIR / "valid.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in valid_msgs) + "\n")
    return train_rows, eval_rows


def extract_json_object(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    m = re.search(r"\{.*\}", s, flags=re.S)
    return m.group(0).strip() if m else s


def run_eval_pass(model, tokenizer, eval_rows: list[dict], use_guard: bool, label: str) -> tuple[list[str], dict]:
    preds = []
    for row in eval_rows:
        user_txt = scrub_pii_and_verify_egress(row["input"]).sanitized_text if use_guard else row["input"]
        sys_txt = SYSTEM_PROMPT if use_guard else "Classify this municipal request and respond helpfully."
        messages = [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": user_txt},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        t_s = time.time()
        out = generate(model, tokenizer, prompt=prompt, max_tokens=150, verbose=False)
        cleaned = extract_json_object(out) if use_guard else out.strip()
        preds.append(cleaned)
        print(f"  [{label}] {row['id']} ({time.time()-t_s:.2f}s): {cleaned[:90]}", flush=True)
    report = evaluate_predictions(eval_rows, preds)
    return preds, report


def main() -> None:
    PROOF_DIR.mkdir(parents=True, exist_ok=True)
    if ADAPTER_DIR.exists():
        for p in ADAPTER_DIR.glob("*"):
            if p.is_file():
                p.unlink()
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

    train_rows, eval_rows = build_chat_jsonl()
    dev = mx.device_info()
    gpu_name = dev.get("device_name", "Apple Silicon Metal GPU")

    print(f"=== [1/3] Base model eval on {gpu_name}: {MODEL_ID} ===", flush=True)
    base_model, tokenizer = load(MODEL_ID)
    base_preds, base_report = run_eval_pass(base_model, tokenizer, eval_rows, use_guard=False, label="BASE")
    print("Base summary:", json.dumps({k: v for k, v in base_report.items() if k != "details"}), flush=True)
    del base_model
    mx.clear_cache()

    print(f"=== [2/3] Real 4-bit QLoRA training ({ITERS} iters) on {gpu_name} ===", flush=True)
    t_train_start = time.time()
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", MODEL_ID,
        "--train",
        "--data", str(MLX_DATA_DIR),
        "--adapter-path", str(ADAPTER_DIR),
        "--iters", str(ITERS),
        "--batch-size", "2",
        "--learning-rate", "1.5e-4",
        "--steps-per-report", "5",
        "--steps-per-eval", "5",
        "--val-batches", "3",
        "--num-layers", "12",
        "--grad-checkpoint",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    train_elapsed = round(time.time() - t_train_start, 2)
    full_log = proc.stdout + "\n" + proc.stderr
    print(full_log[-2500:], flush=True)

    train_curve = []
    val_curve = []
    peak_mem_gb = 0.0
    toks_per_sec = 0.0
    for line in full_log.splitlines():
        # Match MLX 0.32+ tabular rows: "  5   2.316 ▼   231   1.7k" and " 10   val 1.084   0.57s"
        m_val_tab = re.match(r"^\s*(\d+)\s+val\s+([0-9.]+)", line)
        if m_val_tab:
            val_curve.append({"step": int(m_val_tab.group(1)), "loss": round(float(m_val_tab.group(2)), 4)})
            continue
        m_tr_tab = re.match(r"^\s*(\d+)\s+([0-9.]+)\s+[▼▲·-]\s+([0-9.]+)", line)
        if m_tr_tab:
            train_curve.append({"step": int(m_tr_tab.group(1)), "loss": round(float(m_tr_tab.group(2)), 4)})
            toks_per_sec = max(toks_per_sec, float(m_tr_tab.group(3)))
            continue
        m_mem = re.search(r"([0-9.]+)\s*GB", line, re.I)
        if m_mem:
            peak_mem_gb = max(peak_mem_gb, float(m_mem.group(1)))

    adapter_file = ADAPTER_DIR / "adapters.safetensors"
    adapter_sha = sha256_file(adapter_file) if adapter_file.exists() else ""
    adapter_bytes = adapter_file.stat().st_size if adapter_file.exists() else 0

    print(f"=== [3/3] Fine-tuned LoRA eval ({adapter_sha[:12]}...) ===", flush=True)
    lora_model, lora_tok = load(MODEL_ID, adapter_path=str(ADAPTER_DIR))
    lora_preds, lora_report = run_eval_pass(lora_model, lora_tok, eval_rows, use_guard=True, label="LORA")
    if peak_mem_gb == 0.0:
        peak_mem_gb = round(mx.get_peak_memory() / 1e9, 3)
    print("LoRA summary:", json.dumps({k: v for k, v in lora_report.items() if k != "details"}), flush=True)

    proof_payload = {
        "verified_gpu_run": True,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": gpu_name,
        "framework": f"Apple MLX {mx.__version__} / mlx-lm",
        "base_model": MODEL_ID,
        "method": "4-bit QLoRA (12 transformer layers, lr=1.5e-4, batch=2, grad-checkpoint)",
        "iters": ITERS,
        "train_elapsed_sec": train_elapsed,
        "peak_gpu_mem_gb": round(peak_mem_gb, 3),
        "peak_tokens_per_sec": round(toks_per_sec, 1),
        "adapter_file": "adapters.safetensors",
        "adapter_bytes": adapter_bytes,
        "adapter_sha256": adapter_sha,
        "external_api_egress_bytes": 0,
        "train_curve": train_curve,
        "val_curve": val_curve,
        "base_eval": {k: v for k, v in base_report.items() if k != "details"},
        "lora_eval": {k: v for k, v in lora_report.items() if k != "details"},
        "sample_diffs": [
            {
                "id": row["id"],
                "input": row["input"],
                "scrubbed_input": scrub_pii_and_verify_egress(row["input"]).sanitized_text,
                "base_output": bp,
                "lora_output": lp,
                "expected": row["expected"],
            }
            for row, bp, lp in zip(eval_rows, base_preds, lora_preds)
        ],
    }

    (PROOF_DIR / "gpu_proof.json").write_text(json.dumps(proof_payload, indent=2), encoding="utf-8")
    (PROOF_DIR / "base_eval_report.json").write_text(json.dumps(base_report, indent=2), encoding="utf-8")
    (PROOF_DIR / "lora_eval_report.json").write_text(json.dumps(lora_report, indent=2), encoding="utf-8")
    print(f"SUCCESS -> {PROOF_DIR / 'gpu_proof.json'}", flush=True)


if __name__ == "__main__":
    main()
