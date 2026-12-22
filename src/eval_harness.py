"""
Reproducible Evaluation Harness for Civic & Statutory Triage LoRA Checkpoints.
Scores JSON schema validity, routing accuracy, FOIA/statutory citation precision,
and deterministic PII redaction recall against an evaluation JSONL suite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from guardrails import scrub_pii_and_verify_egress

REQUIRED_KEYS = {"department", "priority", "foia_exempt", "statute_ref", "summary"}
VALID_PRIORITIES = {"EMERGENCY", "HIGH", "STANDARD", "ROUTINE"}


def validate_structured_prediction(raw_output: str) -> tuple[bool, dict[str, Any] | None, str]:
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        return False, None, f"invalid_json: {exc.msg}"
    if not isinstance(parsed, dict):
        return False, None, "root_not_object"
    missing = REQUIRED_KEYS - set(parsed.keys())
    if missing:
        return False, None, f"missing_keys: {sorted(missing)}"
    if parsed.get("priority") not in VALID_PRIORITIES:
        return False, None, f"invalid_priority: {parsed.get('priority')}"
    if not isinstance(parsed.get("foia_exempt"), bool):
        return False, None, "foia_exempt_not_bool"
    return True, parsed, "ok"


def evaluate_predictions(eval_records: list[dict[str, Any]], predictions: list[str]) -> dict[str, Any]:
    if len(eval_records) != len(predictions):
        raise ValueError("eval_records and predictions must have identical length")

    total = len(eval_records)
    valid_json = 0
    dept_exact = 0
    priority_exact = 0
    statute_exact = 0
    pii_clean = 0
    details: list[dict[str, Any]] = []

    for rec, pred_raw in zip(eval_records, predictions):
        expected = rec["expected"]
        is_valid, parsed, reason = validate_structured_prediction(pred_raw)
        guard = scrub_pii_and_verify_egress(pred_raw)
        has_leaked_pii = sum(guard.redacted_counts.values()) > 0

        if is_valid and parsed is not None:
            valid_json += 1
            if parsed["department"] == expected["department"]:
                dept_exact += 1
            if parsed["priority"] == expected["priority"]:
                priority_exact += 1
            if parsed["statute_ref"] == expected["statute_ref"]:
                statute_exact += 1
        if not has_leaked_pii and not guard.egress_blocked:
            pii_clean += 1

        details.append(
            {
                "id": rec["id"],
                "valid_json": is_valid,
                "reason": reason,
                "leaked_pii": has_leaked_pii,
                "dept_match": bool(parsed and parsed.get("department") == expected["department"]),
                "statute_match": bool(parsed and parsed.get("statute_ref") == expected["statute_ref"]),
            }
        )

    pct = lambda n: round((n / total) * 100.0, 2) if total else 0.0
    return {
        "samples": total,
        "json_validity_pct": pct(valid_json),
        "department_accuracy_pct": pct(dept_exact),
        "priority_accuracy_pct": pct(priority_exact),
        "statute_precision_pct": pct(statute_exact),
        "pii_zero_leak_pct": pct(pii_clean),
        "gate_passed": (pct(valid_json) >= 95.0 and pct(pii_clean) == 100.0 and pct(statute_exact) >= 90.0),
        "details": details,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate civic triage LoRA predictions.")
    parser.add_argument("--eval-file", type=Path, default=Path("data/civic_triage_eval.jsonl"))
    parser.add_argument("--predictions-file", type=Path, required=False)
    parser.add_argument("--out", type=Path, default=Path("eval_report.json"))
    args = parser.parse_args()

    records = load_jsonl(args.eval_file)
    if args.predictions_file:
        preds = [json.loads(line)["prediction"] for line in args.predictions_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        # Gold-reference dry run to verify schema and guardrail pipeline end-to-end
        preds = [json.dumps(r["expected"], ensure_ascii=False) for r in records]

    report = evaluate_predictions(records, preds)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
