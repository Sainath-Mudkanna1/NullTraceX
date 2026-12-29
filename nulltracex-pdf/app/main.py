from __future__ import annotations

import io
import json
import zipfile
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.engine import apply_permanent_redaction, find_candidates, sha256_bytes

MAX_FILES = 5
MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB per PDF

app = FastAPI(title="NullTraceX PDF Policy Prototype", version="0.2.0")


class RedactBox(BaseModel):
    page: int
    rect: list[float]
    label: str = "REDACTED"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/preview")
async def preview_pdfs(
    files: list[UploadFile] = File(...),
    mode: Literal["invoice", "kyc", "general"] = Form("invoice"),
) -> dict:
    if not files or len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {MAX_FILES} PDFs.")

    results = []
    for f in files:
        if not (f.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"{f.filename} is not a PDF.")
        data = await f.read()
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(status_code=400, detail=f"{f.filename} exceeds 15 MB.")

        candidates = find_candidates(data, mode=mode)
        results.append(
            {
                "filename": f.filename,
                "input_sha256": sha256_bytes(data),
                "auto_count": sum(1 for c in candidates if c.action == "auto"),
                "review_count": sum(1 for c in candidates if c.action == "review"),
                "candidates": [c.__dict__ for c in candidates],
            }
        )

    return {"mode": mode, "file_count": len(results), "files": results}


@app.post("/redact")
async def redact_pdfs(
    files: list[UploadFile] = File(...),
    approved_boxes_json: str = Form("[]"),
) -> StreamingResponse:
    if not files or len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {MAX_FILES} PDFs.")

    try:
        approved_map: dict[str, list[dict]] = json.loads(approved_boxes_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid approved_boxes_json.") from exc

    zip_buf = io.BytesIO()
    receipts = []

    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            data = await f.read()
            in_hash = sha256_bytes(data)
            boxes = approved_map.get(f.filename or "", [])
            cleaned_bytes, out_hash = apply_permanent_redaction(data, boxes)

            clean_name = f"redacted_{f.filename or 'doc.pdf'}"
            zf.writestr(clean_name, cleaned_bytes)
            receipts.append(
                {
                    "file": f.filename,
                    "output": clean_name,
                    "input_sha256": in_hash,
                    "output_sha256": out_hash,
                    "redactions_applied": len(boxes),
                }
            )

        zf.writestr("receipt.json", json.dumps(receipts, indent=2))

    zip_buf.seek(0)
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=nulltracex_batch.zip"},
    )
    