"""
Deterministic PII Redaction, Cloud-Egress Blocking & SHA-256 Audit Chain
for Sovereign Public-Sector LLM Training & Inference.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

PATTERNS: dict[str, tuple[re.Pattern[str], str]] = {
    "SSN": (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED:SSN]"),
    "PHONE": (re.compile(r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[REDACTED:PHONE]"),
    "EMAIL": (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED:EMAIL]"),
    "ACCOUNT_ID": (re.compile(r"\b(?:ACCT|UTIL|MED)-\d{4,10}\b", re.IGNORECASE), "[REDACTED:ACCOUNT]"),
    "DOB": (re.compile(r"\b(?:DOB|Birth\s*Date)\s*[:#]?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.IGNORECASE), "[REDACTED:DOB]"),
}

CLOUD_EGRESS_RE = re.compile(
    r"(api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com|chatgpt\.com|claude\.ai)",
    re.IGNORECASE,
)


@dataclass
class GuardrailResult:
    sanitized_text: str
    redacted_counts: dict[str, int] = field(default_factory=dict)
    egress_blocked: bool = False
    egress_matches: list[str] = field(default_factory=list)
    audit_sha256: str = ""
    timestamp_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sanitized_text": self.sanitized_text,
            "redacted_counts": self.redacted_counts,
            "total_redactions": sum(self.redacted_counts.values()),
            "egress_blocked": self.egress_blocked,
            "egress_matches": self.egress_matches,
            "audit_sha256": self.audit_sha256,
            "timestamp_utc": self.timestamp_utc,
        }


def scrub_pii_and_verify_egress(text: str, prev_hash: str = "GENESIS") -> GuardrailResult:
    """Scrub sensitive citizen PII and reject outbound cloud-API endpoints."""
    cleaned = text
    counts: dict[str, int] = {}
    for label, (pattern, token) in PATTERNS.items():
        cleaned, n = pattern.subn(token, cleaned)
        if n:
            counts[label] = n

    egress_hits = sorted(set(m.group(0).lower() for m in CLOUD_EGRESS_RE.finditer(cleaned)))
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = json.dumps(
        {
            "prev": prev_hash,
            "ts": ts,
            "redacted": counts,
            "egress_blocked": bool(egress_hits),
            "len": len(cleaned),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return GuardrailResult(
        sanitized_text=cleaned,
        redacted_counts=counts,
        egress_blocked=bool(egress_hits),
        egress_matches=egress_hits,
        audit_sha256=digest,
        timestamp_utc=ts,
    )
