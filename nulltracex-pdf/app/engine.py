from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from typing import Literal

import fitz

Mode = Literal["invoice", "kyc", "general"]

PATTERNS: dict[str, tuple[re.Pattern[str], str]] = {
    "email": (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "high"),
    "phone_in": (re.compile(r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b"), "high"),
    "pan": (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), "high"),
    "aadhaar_like": (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "ambiguous"),
    "upi": (re.compile(r"\b[a-zA-Z0-9._-]+@[a-zA-Z]{2,}\b"), "ambiguous"),
    "account_like": (re.compile(r"\b\d{11,18}\b"), "ambiguous"),
}

POLICY_RULES: dict[Mode, dict[str, Literal["auto", "review", "keep"]]] = {
    "invoice": {
        "email": "review",
        "phone_in": "review",
        "pan": "auto",
        "aadhaar_like": "auto",
        "upi": "review",
        "account_like": "auto",
    },
    "kyc": {
        "email": "auto",
        "phone_in": "auto",
        "pan": "auto",
        "aadhaar_like": "auto",
        "upi": "auto",
        "account_like": "auto",
    },
    "general": {
        "email": "auto",
        "phone_in": "auto",
        "pan": "auto",
        "aadhaar_like": "auto",
        "upi": "review",
        "account_like": "review",
    },
}


@dataclass
class Candidate:
    page: int
    entity: str
    value: str
    confidence: str
    action: str
    rect: list[float]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_candidates(pdf_bytes: bytes, mode: Mode) -> list[Candidate]:
    rules = POLICY_RULES[mode]
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    candidates: list[Candidate] = []

    try:
        for page_idx, page in enumerate(doc):
            text = page.get_text("text") or ""
            for entity, (pattern, base_conf) in PATTERNS.items():
                action = rules[entity]
                if action == "keep":
                    continue
                seen_values: set[str] = set()
                for match in pattern.finditer(text):
                    val = match.group(0)
                    if entity == "upi" and re.fullmatch(
                        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", val
                    ):
                        continue
                    if val in seen_values:
                        continue
                    seen_values.add(val)
                    rects = page.search_for(val)
                    for r in rects:
                        candidates.append(
                            Candidate(
                                page=page_idx,
                                entity=entity,
                                value=val,
                                confidence=base_conf,
                                action=action,
                                rect=[r.x0, r.y0, r.x1, r.y1],
                            )
                        )
    finally:
        doc.close()

    return candidates


def apply_permanent_redaction(
    pdf_bytes: bytes,
    boxes: list[dict],
    fill: tuple[float, float, float] = (0, 0, 0),
) -> tuple[bytes, str]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        by_page: dict[int, list[dict]] = {}
        for b in boxes:
            by_page.setdefault(int(b["page"]), []).append(b)

        for page_idx, page_boxes in by_page.items():
            if page_idx < 0 or page_idx >= len(doc):
                continue
            page = doc[page_idx]
            for b in page_boxes:
                rect = fitz.Rect(*b["rect"])
                label = b.get("label", "REDACTED")
                page.add_redact_annot(rect, text=label, fill=fill, text_color=(1, 1, 1))
            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_PIXELS,
                graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                text=fitz.PDF_REDACT_TEXT_REMOVE,
            )

        # Strip document metadata before writing
        doc.set_metadata({})
        out = io.BytesIO()
        doc.save(out, garbage=4, deflate=True)
        out_bytes = out.getvalue()
        return out_bytes, sha256_bytes(out_bytes)
    finally:
        doc.close()