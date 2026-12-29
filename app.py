from collections import defaultdict
from datetime import datetime
import gc
import hashlib
import io
import json
import os
import re
import secrets
import sys
import threading
import traceback
import uuid
import zipfile

import cv2
import fitz  # PyMuPDF
from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    make_response,
    redirect,
    render_template,
    session,
    request,
    send_from_directory,
    url_for,
)
import numpy as np
from PIL import Image, UnidentifiedImageError
import pytesseract
from pytesseract import Output as TesseractOutput
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

# External NullTraceX modules/helpers (ensure these exist in your project or adapter module)
from shield_engine import apply_nulltracex_shield, apply_selected_sensors, scan_shield_sensors
from nulltracex_patterns import (
    ACCT_PATTERN,
    EMAIL_PATTERN,
    ID_12_PATTERN,
    PAN_PATTERN,
    PHONE_PATTERNS,
    UPI_PATTERN,
    classify_line,
    dedupe_plates,
    group_words_into_lines,
    merge_boxes,
    sanitize_sensors,
    _overlap_ratio,
    _sensor_text,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SAFE_ASSET_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
SITE_URL = os.environ.get("SITE_URL", "https://www.nulltracex.cv").rstrip("/")

TEXT_SENSOR_SKIP_TYPES = {"face", "plate", "license_plate", "manual"}
OCR_PSM_MODES = (6, 11)
OCR_MIN_CONFIDENCE = 35.0
OCR_TIMEOUT_SECONDS = 12
SAFETY_RECHECK_ENABLED = True
SAFETY_MAX_PASSES = 2
TESSERACT_OK = True

PDF_MAX_FILES = 5
PDF_MAX_FILE_BYTES = 20 * 1024 * 1024

FACE_CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
FACE_CASCADE = cv2.CascadeClassifier(FACE_CASCADE_PATH) if os.path.exists(FACE_CASCADE_PATH) else None

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

STATE_LOCK = threading.Lock()
REPORT_META_CACHE = {}
RATE_LIMIT_BUCKETS = {}


def _looks_like_ocr_garbage(text: str) -> bool:
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    alnum = sum(ch.isalnum() for ch in cleaned)
    return alnum == 0


def _rate_limit_key(bucket: str) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    ip = forwarded.split(",")[0].strip() if forwarded else (request.remote_addr or "local")
    return f"{bucket}:{ip}"


def is_rate_limited(key: str, max_requests: int = 20, window_seconds: int = 60) -> bool:
    now = datetime.now().timestamp()
    with STATE_LOCK:
        timestamps = [t for t in RATE_LIMIT_BUCKETS.get(key, []) if now - t < window_seconds]
        if len(timestamps) >= max_requests:
            RATE_LIMIT_BUCKETS[key] = timestamps
            return True
        timestamps.append(now)
        RATE_LIMIT_BUCKETS[key] = timestamps
    return False


def get_csrf_token() -> str:
    tok = session.get("_csrf_token")
    if not tok:
        tok = secrets.token_urlsafe(24)
        session["_csrf_token"] = tok
    return tok


@app.context_processor
def inject_csrf_token():
    return {"csrf_token": get_csrf_token}


def verify_csrf_token() -> bool:
    expected = session.get("_csrf_token")
    provided = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
    return bool(expected and provided and secrets.compare_digest(str(expected), str(provided)))


def cleanup_directory(directory: str, max_age_seconds: int = 3600) -> None:
    if not os.path.isdir(directory):
        return
    now = datetime.now().timestamp()
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        try:
            if os.path.isfile(path) and (now - os.path.getmtime(path)) > max_age_seconds:
                os.remove(path)
        except OSError:
            pass


def _improve_sensors(sensors):
    sensors = sanitize_sensors(sensors)
    if not sensors:
        return sensors
    words, others = [], []
    for s in sensors:
        stype = str(s.get("type", "")).lower()
        text = "" if stype in TEXT_SENSOR_SKIP_TYPES else _sensor_text(s)
        if text and not _looks_like_ocr_garbage(text):
            words.append({"text": text, "bbox": list(s["bbox"]), "sensor": s})
        elif stype in TEXT_SENSOR_SKIP_TYPES:
            others.append(s)
    others = dedupe_plates(others)
    lines = group_words_into_lines(words)
    sensitive_items, normal_items = [], []
    for n, ln in enumerate(lines, 1):
        members = [w["sensor"] for w in ln["words"]]
        modes = [m.get("mask_mode", "shield") for m in members]
        common_mode = max(set(modes), key=modes.count)
        x0, y0, x1, y1 = ln["box"]
        pad = 2
        bbox = [max(0, x0 - pad), max(0, y0 - pad), (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad]
        text = ln["text"]
        preview = text if len(text) <= 28 else text[:27] + "..."
        item = {"id": f"line_{n}", "type": "text", "bbox": bbox}
        hit = classify_line(text, strict=False)
        if hit:
            kind, label = hit
            item.update(kind=kind, label=f"{label}: {preview}", selected=True, mask_mode="pixelate")
            sensitive_items.append(item)
        else:
            item.update(kind="text", label=f"Text: {preview}", selected=False, mask_mode=common_mode)
            normal_items.append(item)
    faces = [s for s in others if str(s.get("type", "")).lower() == "face"]
    rest = [s for s in others if str(s.get("type", "")).lower() != "face"]
    return faces + sensitive_items + rest + normal_items


def improve_sensors(sensors):
    try:
        return _improve_sensors(sensors)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return sensors


def ocr_words(img_bgr):
    if not TESSERACT_OK:
        return []
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    factor = min(1.8, 1400.0 / float(longest)) if longest < 1400 else 1.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if factor > 1.01:
        gray = cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    words = []
    for psm in OCR_PSM_MODES:
        data = pytesseract.image_to_data(
            gray,
            config=f"--oem 3 --psm {psm}",
            output_type=TesseractOutput.DICT,
            timeout=OCR_TIMEOUT_SECONDS,
        )
        for i, raw_text in enumerate(data.get("text", [])):
            text = (raw_text or "").strip()
            if not text or _looks_like_ocr_garbage(text):
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError, KeyError):
                conf = -1
            if conf < OCR_MIN_CONFIDENCE:
                continue
            x, y = data["left"][i], data["top"][i]
            bw, bh = data["width"][i], data["height"][i]
            words.append({
                "text": text,
                "bbox": [int(x / factor), int(y / factor), max(1, int(bw / factor)), max(1, int(bh / factor))],
            })
    return words


def sensitive_boxes(words, img_w, img_h, include_plates=True):
    boxes = []
    for ln in group_words_into_lines(words):
        if not classify_line(ln["text"], strict=True, allow_plate=include_plates):
            continue
        x0, y0, x1, y1 = ln["box"]
        lh = max(1, y1 - y0)
        pad_x = max(4, int(lh * 0.4))
        pad_y = max(3, int(lh * 0.3))
        bx0, by0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        bx1, by1 = min(img_w, x1 + pad_x), min(img_h, y1 + pad_y)
        if bx1 > bx0 and by1 > by0:
            boxes.append([bx0, by0, bx1 - bx0, by1 - by0])
    return boxes


def pixelate_box(img, box):
    x, y, w, h = [int(v) for v in box]
    roi = img[y:y + h, x:x + w]
    if roi.size == 0:
        return
    block = max(6, int(h / 2.2))
    small_w = max(1, w // block)
    small_h = max(1, h // block)
    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
    img[y:y + h, x:x + w] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def layouts_match(img_a, img_b, threshold=45.0):
    try:
        a = cv2.resize(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
        b = cv2.resize(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
        diff = np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))
        return float(diff) < threshold
    except Exception:
        return False


def _boxes_from_input(input_path, out_img, include_plates):
    inp = cv2.imread(input_path)
    if inp is None:
        return []
    oh, ow = out_img.shape[:2]
    ih, iw = inp.shape[:2]
    if ih == 0 or oh == 0 or abs(iw / float(ih) - ow / float(oh)) > 0.03:
        return []
    interp = cv2.INTER_AREA if ow < iw else cv2.INTER_CUBIC
    inp_resized = cv2.resize(inp, (ow, oh), interpolation=interp)
    if not layouts_match(inp_resized, out_img):
        return []
    return sensitive_boxes(ocr_words(inp_resized), ow, oh, include_plates)


def safety_recheck(input_path, output_path, include_plates=True, skip_boxes=None):
    if not SAFETY_RECHECK_ENABLED:
        return 0, "Safety re-check: off"
    if not TESSERACT_OK:
        return 0, "Safety re-check: skipped (OCR engine not installed on this server)"
    try:
        out_img = cv2.imread(output_path)
        if out_img is None:
            return 0, "Safety re-check: skipped"
        oh, ow = out_img.shape[:2]
        total = 0
        skips = [list(b) for b in (skip_boxes or []) if isinstance(b, (list, tuple)) and len(b) == 4]
        for pass_no in range(max(1, SAFETY_MAX_PASSES)):
            boxes = []
            if pass_no == 0:
                boxes += _boxes_from_input(input_path, out_img, include_plates)
            boxes += sensitive_boxes(ocr_words(out_img), ow, oh, include_plates)
            boxes = [b for b in merge_boxes(boxes) if not any(_overlap_ratio(b, sb) > 0.25 for sb in skips)]
            if not boxes:
                break
            for box in boxes:
                pixelate_box(out_img, box)
            total += len(boxes)
        if total:
            cv2.imwrite(output_path, out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            return total, f"Safety re-check: {total} sensitive text line(s) hidden (phone, ID, address, etc.)"
        return 0, "Safety re-check: no extra sensitive text found"
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        return 0, "Safety re-check: could not finish"


def detect_image_sensors(image_path):
    sensors = scan_shield_sensors(image_path)
    if sensors:
        return sensors
    img = cv2.imread(image_path)
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fallback_sensors = []
    idx = 1
    if FACE_CASCADE is not None and not FACE_CASCADE.empty():
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24))
        for (x, y, fw, fh) in faces:
            fallback_sensors.append({
                "id": f"sensor_{idx}",
                "label": f"Face / Portrait #{idx}",
                "type": "face",
                "bbox": [int(x), int(y), int(fw), int(fh)],
                "selected": True,
                "mask_mode": "shield",
            })
            idx += 1
    return fallback_sensors


def apply_user_sensor_masks(output_path, selected_sensors, noise_scale=1.0):
    if not selected_sensors:
        return
    img = cv2.imread(output_path)
    if img is None:
        return
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    masked_boxes = []
    applied = apply_selected_sensors(rgb, selected_sensors, noise_scale_factor=noise_scale, masked_boxes=masked_boxes)
    if applied > 0:
        cv2.imwrite(output_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


# --- Offline PDF Policy Engine (v0.2, zero cloud AI) ---
PDF_PATTERNS = {
    "email": (EMAIL_PATTERN, "high"),
    "phone": (PHONE_PATTERNS[0], "high"),
    "pan": (PAN_PATTERN, "high"),
    "id_12": (ID_12_PATTERN, "high"),
    "upi": (UPI_PATTERN, "ambiguous"),
    "account": (ACCT_PATTERN, "ambiguous"),
}
PDF_POLICY = {
    "invoice": {"email": "review", "phone": "review", "pan": "auto", "id_12": "auto", "upi": "review", "account": "auto"},
    "kyc": {"email": "auto", "phone": "auto", "pan": "auto", "id_12": "auto", "upi": "auto", "account": "auto"},
    "general": {"email": "auto", "phone": "auto", "pan": "auto", "id_12": "auto", "upi": "review", "account": "review"},
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_pdf_candidates(pdf_bytes: bytes, mode: str) -> list[dict]:
    rules = PDF_POLICY.get(mode, PDF_POLICY["invoice"])
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    out = []
    try:
        for page_idx, page in enumerate(doc):
            text = page.get_text("text") or ""
            for entity, (pat, conf) in PDF_PATTERNS.items():
                action = rules.get(entity, "review")
                if action == "keep":
                    continue
                seen = set()
                for m in pat.finditer(text):
                    val = m.group(0)
                    if entity == "upi" and EMAIL_PATTERN.fullmatch(val):
                        continue
                    if val in seen:
                        continue
                    seen.add(val)
                    for r in page.search_for(val):
                        out.append({
                            "page": page_idx,
                            "entity": entity,
                            "value": val,
                            "confidence": conf,
                            "action": action,
                            "rect": [r.x0, r.y0, r.x1, r.y1],
                            "label": "REDACTED",
                        })
    finally:
        doc.close()
    return out


def apply_pdf_redactions(pdf_bytes: bytes, boxes: list[dict]) -> tuple[bytes, str, int]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    applied = 0
    try:
        by_page = defaultdict(list)
        for b in boxes or []:
            if not isinstance(b, dict) or not isinstance(b.get("rect"), list) or len(b["rect"]) != 4:
                continue
            by_page[int(b.get("page", 0))].append(b)
        for page_idx, pboxes in by_page.items():
            if page_idx < 0 or page_idx >= len(doc):
                continue
            page = doc[page_idx]
            for b in pboxes:
                rect = fitz.Rect(*[float(v) for v in b["rect"]])
                if rect.is_empty:
                    continue
                page.add_redact_annot(
                    rect,
                    text=str(b.get("label") or "REDACTED"),
                    fill=(0, 0, 0),
                    text_color=(1, 1, 1),
                )
                applied += 1
            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_PIXELS,
                graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                text=fitz.PDF_REDACT_TEXT_REMOVE,
            )
        doc.set_metadata({})
        buf = io.BytesIO()
        doc.save(buf, garbage=4, deflate=True)
        out_bytes = buf.getvalue()
        return out_bytes, sha256_bytes(out_bytes), applied
    finally:
        doc.close()


@app.after_request
def add_security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    private_prefixes = (
        "/uploads/", "/outputs/", "/download/", "/download-report/",
        "/scan", "/shield", "/pdf/",
    )
    if request.path.startswith(private_prefixes):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    message = "Upload size exceeds the 32MB limit. Please upload a smaller compressed file."
    if request.path in ("/scan", "/pdf/preview", "/pdf/redact"):
        return jsonify({"error": message}), 413
    flash(message)
    return redirect(url_for("index"))


@app.route("/", methods=["GET"])
def index():
    cleanup_directory(app.config["UPLOAD_FOLDER"])
    cleanup_directory(app.config["OUTPUT_FOLDER"])
    return render_template("index.html")


@app.route("/photo", methods=["GET"])
def photo_page():
    cleanup_directory(app.config["UPLOAD_FOLDER"])
    cleanup_directory(app.config["OUTPUT_FOLDER"])
    return render_template("photo.html", detected_sensors=[])


@app.route("/pdf", methods=["GET"])
def pdf_page():
    cleanup_directory(app.config["UPLOAD_FOLDER"])
    cleanup_directory(app.config["OUTPUT_FOLDER"])
    return render_template("pdf.html")


@app.route("/healthz")
def healthz():
    return "ok", 200


@app.route("/robots.txt")
def robots_txt():
    body = (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /uploads/\n"
        "Disallow: /outputs/\n"
        "Disallow: /download/\n"
        "Disallow: /download-report/\n"
        f"Sitemap: {SITE_URL}/sitemap.xml\n"
    )
    resp = make_response(body)
    resp.headers["Content-Type"] = "text/plain; charset=utf-8"
    return resp


@app.route("/sitemap.xml")
def sitemap_xml():
    today = datetime.now().strftime("%Y-%m-%d")
    urls = [
        (f"{SITE_URL}/", "1.0"),
        (f"{SITE_URL}/photo", "0.9"),
        (f"{SITE_URL}/pdf", "0.9"),
    ]
    items = "".join(
        f"  <url>\n    <loc>{loc}</loc>\n    <lastmod>{today}</lastmod>\n"
        f"    <changefreq>monthly</changefreq>\n    <priority>{prio}</priority>\n  </url>\n"
        for loc, prio in urls
    )
    body = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{items}"
        "</urlset>\n"
    )
    resp = make_response(body)
    resp.headers["Content-Type"] = "application/xml; charset=utf-8"
    return resp


@app.route("/scan", methods=["POST"])
def scan_sensors():
    if is_rate_limited(_rate_limit_key("scan"), max_requests=20, window_seconds=60):
        return jsonify({"error": "Rate limit reached. Please wait a moment."}), 429
    if not verify_csrf_token():
        return jsonify({"error": "Invalid or expired form session token."}), 400
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "Please select one image to scan."}), 400
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported image format. Use JPG, JPEG, PNG, or WEBP."}), 400
    cleanup_directory(app.config["UPLOAD_FOLDER"])
    unique_id = uuid.uuid4().hex[:16]
    temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"scan_{unique_id}{file_ext}")
    file.save(temp_path)
    try:
        with Image.open(temp_path) as check_img:
            check_img.verify()
        sensors = detect_image_sensors(temp_path)
        sensors = improve_sensors(sensors)
        return jsonify({"sensors": sensors})
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        return jsonify({"error": "Invalid or corrupted image file."}), 400
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        gc.collect()


@app.route("/pdf/preview", methods=["POST"])
def pdf_preview():
    if is_rate_limited(_rate_limit_key("pdf_preview"), max_requests=20, window_seconds=60):
        return jsonify({"error": "Rate limit reached. Please wait a moment."}), 429
    if not verify_csrf_token():
        return jsonify({"error": "Invalid or expired form session token."}), 400

    files = request.files.getlist("files")
    if not files or len(files) > PDF_MAX_FILES:
        return jsonify({"error": f"Upload between 1 and {PDF_MAX_FILES} PDFs."}), 400

    mode = request.form.get("mode", "invoice")
    if mode not in PDF_POLICY:
        mode = "invoice"

    results = []
    try:
        for f in files:
            safe_name = secure_filename(f.filename or "document.pdf") or "document.pdf"
            if not safe_name.lower().endswith(".pdf"):
                return jsonify({"error": f"{safe_name} is not a PDF."}), 400
            data = f.read()
            if len(data) > PDF_MAX_FILE_BYTES:
                return jsonify({"error": f"{safe_name} exceeds the PDF size limit."}), 400
            candidates = find_pdf_candidates(data, mode=mode)
            results.append({
                "filename": safe_name,
                "input_sha256": sha256_bytes(data),
                "auto_count": sum(1 for c in candidates if c["action"] == "auto"),
                "review_count": sum(1 for c in candidates if c["action"] == "review"),
                "candidates": candidates,
            })
        return jsonify({"mode": mode, "file_count": len(results), "files": results})
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return jsonify({"error": "Could not scan PDF batch."}), 400
    finally:
        gc.collect()


@app.route("/pdf/redact", methods=["POST"])
def pdf_redact():
    if is_rate_limited(_rate_limit_key("pdf_redact"), max_requests=12, window_seconds=60):
        return jsonify({"error": "Rate limit reached. Please wait a moment."}), 429
    if not verify_csrf_token():
        return jsonify({"error": "Invalid or expired form session token."}), 400

    files = request.files.getlist("files")
    if not files or len(files) > PDF_MAX_FILES:
        return jsonify({"error": f"Upload between 1 and {PDF_MAX_FILES} PDFs."}), 400

    raw_map = request.form.get("approved_boxes_json", "{}")
    try:
        approved_map = json.loads(raw_map) if raw_map else {}
        if not isinstance(approved_map, dict):
            approved_map = {}
    except json.JSONDecodeError:
        return jsonify({"error": "Invalid approved_boxes_json."}), 400

    zip_buf = io.BytesIO()
    receipts = []
    try:
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                safe_name = secure_filename(f.filename or "document.pdf") or "document.pdf"
                if not safe_name.lower().endswith(".pdf"):
                    return jsonify({"error": f"{safe_name} is not a PDF."}), 400
                data = f.read()
                if len(data) > PDF_MAX_FILE_BYTES:
                    return jsonify({"error": f"{safe_name} exceeds the PDF size limit."}), 400
                in_hash = sha256_bytes(data)
                boxes = approved_map.get(safe_name) or approved_map.get(f.filename or "") or []
                cleaned_bytes, out_hash, applied = apply_pdf_redactions(data, boxes)
                out_name = f"redacted_{safe_name}"
                zf.writestr(out_name, cleaned_bytes)
                receipts.append({
                    "file": safe_name,
                    "output": out_name,
                    "input_sha256": in_hash,
                    "output_sha256": out_hash,
                    "redactions_applied": applied,
                    "metadata_stripped": True,
                })
            zf.writestr("receipt.json", json.dumps(receipts, indent=2))
        zip_buf.seek(0)
        resp = make_response(zip_buf.getvalue())
        resp.headers["Content-Type"] = "application/zip"
        resp.headers["Content-Disposition"] = "attachment; filename=nulltracex_pdf_batch.zip"
        return resp
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return jsonify({"error": "PDF redaction failed."}), 400
    finally:
        gc.collect()


@app.route("/shield", methods=["POST"])
def shield():
    if is_rate_limited(_rate_limit_key("shield"), max_requests=12, window_seconds=60):
        flash("Rate limit reached. Please wait a moment before submitting another image.")
        return redirect(url_for("index"))
    if not verify_csrf_token():
        flash("Invalid or expired form session token. Please refresh and try again.")
        return redirect(url_for("index"))
    cleanup_directory(app.config["UPLOAD_FOLDER"])
    cleanup_directory(app.config["OUTPUT_FOLDER"])
    file = request.files.get("file")
    if not file or not file.filename:
        flash("Please select one image.")
        return redirect(url_for("index"))
    shield_mode = request.form.get("shield_mode", "global")
    if shield_mode not in {"global", "targeted"}:
        shield_mode = "global"
    try:
        noise_scale = max(0.1, min(3.0, float(request.form.get("noise_scale", 0.8))))
    except ValueError:
        noise_scale = 0.8
    ocr_redaction = "ocr_redaction" in request.form
    plate_privacy = "plate_privacy" in request.form
    force_recheck = "force_recheck" in request.form
    selected_sensors = []
    raw_sensors = request.form.get("selected_sensors", "")
    if raw_sensors:
        try:
            parsed = json.loads(raw_sensors)
            if isinstance(parsed, list):
                cleaned = sanitize_sensors(parsed)
                selected_sensors = [s for s in cleaned if s.get("selected", True)]
        except json.JSONDecodeError:
            selected_sensors = []
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        flash("Unsupported image format. Please upload JPG, JPEG, PNG, or WEBP.")
        return redirect(url_for("index"))
    unique_id = uuid.uuid4().hex[:16]
    input_filename = f"orig_{unique_id}{file_ext}"
    output_filename = f"shielded_{unique_id}.jpg"
    input_path = os.path.join(app.config["UPLOAD_FOLDER"], input_filename)
    output_path = os.path.join(app.config["OUTPUT_FOLDER"], output_filename)
    file.save(input_path)
    try:
        with Image.open(input_path) as check_img:
            check_img.verify()
        psnr_score, metrics_summary, verification_meta = apply_nulltracex_shield(
            input_path,
            output_path,
            mode=shield_mode,
            noise_scale_factor=noise_scale,
            ocr_redaction=ocr_redaction,
            plate_privacy=plate_privacy,
            selected_sensors=selected_sensors,
        )
        psnr_score = psnr_score if psnr_score is not None else 0.0
        recheck_count = 0
        user_boxes = [s["bbox"] for s in selected_sensors if s.get("bbox")]
        if (ocr_redaction or plate_privacy) and (not user_boxes or force_recheck):
            recheck_count, recheck_note = safety_recheck(
                input_path, output_path, include_plates=plate_privacy, skip_boxes=user_boxes
            )
            metrics_summary = f"{metrics_summary} | {recheck_note}"
        elif user_boxes:
            metrics_summary = f"{metrics_summary} | Safety re-check: skipped (user selection respected)"
        meta_record = dict(verification_meta or {})
        meta_record["recheck_masked"] = recheck_count
        with STATE_LOCK:
            REPORT_META_CACHE[output_filename] = meta_record
        ssim_val = meta_record.get("ssim")
        if ssim_val is not None:
            metrics_summary = f"{metrics_summary} | SSIM: {ssim_val}"
        return render_template(
            "photo.html",
            original_img=input_filename,
            shielded_img=output_filename,
            psnr_score=psnr_score,
            ssim_score=ssim_val,
            metrics_summary=metrics_summary,
            verification_meta=meta_record,
            shield_mode=shield_mode,
            noise_scale=noise_scale,
            ocr_redaction=ocr_redaction,
            plate_privacy=plate_privacy,
            detected_sensors=selected_sensors,
        )
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as img_err:
        print(f"Invalid or unsafe image ({file.filename}): {img_err}", flush=True)
        if os.path.exists(input_path):
            os.remove(input_path)
        flash("Invalid or unsafe image file provided.")
        return redirect(url_for("index"))
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        flash(f"Processing failed due to an unexpected error ({type(exc).__name__}).")
        return redirect(url_for("index"))
    finally:
        gc.collect()


@app.route("/download-report/<filename>/<psnr>")
def download_report(filename, psnr):
    if not SAFE_ASSET_NAME.match(filename):
        abort(400)
    safe_name = secure_filename(filename) or "asset.jpg"
    psnr_text = psnr if re.fullmatch(r"[0-9.\-]{1,10}", psnr or "") else "N/A"
    summary = request.args.get("summary", "Processed via NullTraceX pipeline")[:500]
    summary = summary.replace("\r", " ").replace("\n", " ")
    with STATE_LOCK:
        meta = dict(REPORT_META_CACHE.get(filename, {}))
    ssim_line = f"SSIM Score: {meta['ssim']}\n" if meta.get("ssim") is not None else ""
    gps_line = (
        f"EXIF / GPS Audit: had_exif={meta.get('had_exif')}, had_gps={meta.get('had_gps')}, "
        f"stripped={meta.get('exif_stripped')}\n"
        if "exif_stripped" in meta else ""
    )
    hash_line = (
        f"SHA-256 (input frame):  {meta.get('input_sha256', 'N/A')}\n"
        f"SHA-256 (output frame): {meta.get('output_sha256', 'N/A')}\n"
        if meta.get("input_sha256") or meta.get("output_sha256") else ""
    )
    report_content = (
        "==================================================\n"
        "NULLTRACEX PROCESSING & VERIFICATION REPORT\n"
        "==================================================\n"
        f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Protected Asset File: {safe_name}\n"
        f"Reconstruction Quality Score (PSNR): {psnr_text} dB\n"
        f"{ssim_line}"
        f"{gps_line}"
        f"{hash_line}"
        f"Verified Pipeline Summary: {summary}\n"
        "Note: PSNR/SSIM measure visual fidelity against the resized input, not formal model-inversion resistance.\n"
        "Note: Automatic scans can miss things. Please check your photo before you share it.\n"
        "==================================================\n"
    )
    response = make_response(report_content)
    response.headers["Content-Disposition"] = f"attachment; filename=NullTraceX_Report_{safe_name}.txt"
    response.headers["Content-Type"] = "text/plain; charset=utf-8"
    return response


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    if not SAFE_ASSET_NAME.match(filename):
        abort(404)
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/outputs/<filename>")
def output_file(filename):
    if not SAFE_ASSET_NAME.match(filename):
        abort(404)
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename)


@app.route("/download/<filename>")
def download_file(filename):
    if not SAFE_ASSET_NAME.match(filename):
        abort(404)
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename, as_attachment=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)