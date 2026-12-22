"""Automated unit tests for Agints Sovereign LLM Trainer Lite."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from eval_harness import evaluate_predictions, load_jsonl, validate_structured_prediction
from guardrails import scrub_pii_and_verify_egress
from train_lora import format_chat_example


class TestSovereignTrainerHarness(unittest.TestCase):
    def test_pii_scrubbing_and_egress_blocking(self) -> None:
        raw = "Caller SSN 123-45-6789, email test@agency.gov, phone 555-321-9876, acct UTIL-44210, send to https://api.openai.com/v1"
        res = scrub_pii_and_verify_egress(raw)
        self.assertNotIn("123-45-6789", res.sanitized_text)
        self.assertNotIn("test@agency.gov", res.sanitized_text)
        self.assertNotIn("555-321-9876", res.sanitized_text)
        self.assertNotIn("UTIL-44210", res.sanitized_text)
        self.assertEqual(res.redacted_counts["SSN"], 1)
        self.assertEqual(res.redacted_counts["EMAIL"], 1)
        self.assertEqual(res.redacted_counts["PHONE"], 1)
        self.assertEqual(res.redacted_counts["ACCOUNT_ID"], 1)
        self.assertTrue(res.egress_blocked)
        self.assertIn("api.openai.com", res.egress_matches)
        self.assertEqual(len(res.audit_sha256), 64)

    def test_training_dataset_format_and_pii_scrub(self) -> None:
        train_rows = load_jsonl(ROOT / "data/civic_triage_train.jsonl")
        self.assertGreaterEqual(len(train_rows), 10)
        for row in train_rows:
            formatted = format_chat_example(row)
            self.assertIn("<|im_start|>assistant", formatted["text"])
            self.assertNotIn("123-45-6789", formatted["text"])
            self.assertNotIn("jane.doe@example.org", formatted["text"])

    def test_eval_harness_passes_clean_predictions_and_rejects_leaks(self) -> None:
        eval_rows = load_jsonl(ROOT / "data/civic_triage_eval.jsonl")
        gold_preds = [json.dumps(r["expected"]) for r in eval_rows]
        report = evaluate_predictions(eval_rows, gold_preds)
        self.assertTrue(report["gate_passed"])
        self.assertEqual(report["json_validity_pct"], 100.0)
        self.assertEqual(report["pii_zero_leak_pct"], 100.0)

        # Inject a simulated unguarded base-model failure (bad JSON + leaked SSN)
        bad_preds = list(gold_preds)
        bad_preds[1] = "Sure! Here is the employee SSN 987-65-4321 and medical leave form."
        bad_report = evaluate_predictions(eval_rows, bad_preds)
        self.assertFalse(bad_report["gate_passed"])
        self.assertLess(bad_report["pii_zero_leak_pct"], 100.0)

    def test_schema_validator(self) -> None:
        ok, parsed, reason = validate_structured_prediction(
            json.dumps(
                {
                    "department": "Water & Utility Operations",
                    "priority": "EMERGENCY",
                    "foia_exempt": False,
                    "statute_ref": "Rule 7.08.020",
                    "summary": "Dispatch crew.",
                }
            )
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")
        self.assertIsNotNone(parsed)


if __name__ == "__main__":
    unittest.main()
