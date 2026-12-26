import gc
import hmac
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from collections import defaultdict, deque
from datetime import datetime, timedelta

import cv2
import numpy as np
from flask import (
    Flask, abort, flash, jsonify, make_response, redirect,
    render_template, request, send_from_directory, session, url_for,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.utils import secure_filename

from shield_engine import (
    FACE_CASCADE,
    apply_nulltracex_shield,
    apply_selected_sensors,
    scan_shield_sensors,
)

try:
    import pytesseract
    from pytesseract import Output as TesseractOutput
except ImportError:
    pytesseract = None
    TesseractOutput = None

app = Flask(__name__)

DEV_FALLBACK_KEY = "nulltracex-dev-fallback-key"
ON_RENDER = bool(os.environ.get("RENDER"))
app.secret_key = (
    os.environ.get("SECRET_KEY")
    or os.environ.get("RENDER_SERVICE_ID")
    or DEV_FALLBACK_KEY
)
app.config.setdefault("SESSION_COOKIE_HTTPONLY", True)
app.config.setdefault("SESSION_COOKIE_SAMESITE", "Lax")
app.config.setdefault("SESSION_COOKIE_SECURE", ON_RENDER or os.environ.get("TRUST_PROXY") == "1")
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=8)

if ON_RENDER and app.secret_key == DEV_FALLBACK_KEY:
    print("WARNING: SECRET_KEY is not set. Set a long random value in your Render environment.", flush=True)

SITE_URL = os.environ.get("SITE_URL", "https://www.nulltracex.cv").rstrip("/")
if ON_RENDER or os.environ.get("TRUST_PROXY") == "1":
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

Image.MAX_IMAGE_PIXELS = 25_000_000

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
FILE_TTL_SECONDS = 1800
MAX_FILES_PER_DIR = 60
MAX_SENSORS_ACCEPTED = 300
SAFE_ASSET_NAME = re.compile(r"^[A-Za-z0-9._-]+$")

STATE_LOCK = threading.Lock()
REPORT_META_CACHE = {}

SAFETY_RECHECK_ENABLED = os.environ.get("NULLTRACEX_SAFETY_RECHECK", "1") != "0"
SAFETY_MAX_PASSES = int(os.environ.get("NULLTRACEX_RECHECK_PASSES", "1"))
OCR_TIMEOUT_SECONDS = int(os.environ.get("NULLTRACEX_OCR_TIMEOUT", "15"))
OCR_PSM_MODES = (11,)
OCR_MIN_CONFIDENCE = 55
DIGIT_HEAVY_MIN = 10


def _tesseract_ready():
    if pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


TESSERACT_OK = _tesseract_ready()
if SAFETY_RECHECK_ENABLED and not TESSERACT_OK:
    print(
        "NOTICE: Tesseract OCR not found. The safety re-check will be skipped. "
        "Install pytesseract and the tesseract program to turn it on.",
        flush=True,
    )

_RATE_BUCKETS = defaultdict(deque)


def is_rate_limited(bucket_key, max_requests, window_seconds):
    now = time.monotonic()
    with STATE_LOCK:
        if len(_RATE_BUCKETS) > 5000:
            stale = [k for k, v in _RATE_BUCKETS.items() if not v or (now - v[-1]) > 3600]
            for k in stale:
                _RATE_BUCKETS.pop(k, None)
        q = _RATE_BUCKETS[bucket_key]
        while q and (now - q[0]) > window_seconds:
            q.popleft()
        if len(q) >= max_requests:
            return True
        q.append(now)
        return False


def _rate_limit_key(prefix):
    token = session.get("_csrf_token")
    if token:
        return f"{prefix}:s:{token[:16]}"
    return f"{prefix}:anon"


def get_csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = uuid.uuid4().hex
        session["_csrf_token"] = token
        session.permanent = True
    return token


def verify_csrf_token():
    sent_token = (
        request.form.get("csrf_token", "")
        or request.headers.get("X-CSRF-Token", "")
        or request.headers.get("X-CSRFToken", "")
    )
    expected_token = session.get("_csrf_token", "")
    return bool(sent_token and expected_token and hmac.compare_digest(sent_token, expected_token))


app.jinja_env.globals["csrf_token"] = get_csrf_token


def cleanup_directory(folder_path, ttl_seconds=FILE_TTL_SECONDS, max_files=MAX_FILES_PER_DIR):
    if not os.path.isdir(folder_path):
        return
    with STATE_LOCK:
        now = time.time()
        entries = []
        for name in os.listdir(folder_path):
            full_path = os.path.join(folder_path, name)
            if not os.path.isfile(full_path):
                continue
            try:
                mtime = os.path.getmtime(full_path)
                if (now - mtime) > ttl_seconds:
                    os.remove(full_path)
                    REPORT_META_CACHE.pop(name, None)
                else:
                    entries.append((mtime, name, full_path))
            except OSError:
                pass
        if len(entries) > max_files:
            entries.sort(key=lambda item: item[0])
            for _, old_name, old_path in entries[: len(entries) - max_files]:
                try:
                    os.remove(old_path)
                    REPORT_META_CACHE.pop(old_name, None)
                except OSError:
                    pass


NOISE_TOKEN_RE = re.compile(r"^[^A-Za-z0-9]+$")
PHONE_PATTERNS = [
    re.compile(r"(?<!\d)(?:\+?91[\s\-.]?)?0?[6-9]\d{4}[\s\-.]?\d{5}(?!\d)"),
    re.compile(r"(?<!\d)(?:\+?91[\s\-.]?)?0?[6-9]\d{2}[\s\-.]?\d{3}[\s\-.]?\d{4}(?!\d)"),
    re.compile(r"\+\d{1,3}[\s\-.]?\(?\d{1,4}\)?(?:[\s\-.]?\d{2,4}){2,3}"),
    re.compile(r"(?<!\d)\(?\d{3}\)?[\s\-.]\d{3}[\s\-.]\d{4}(?!\d)"),
    re.compile(r"(?<!\d)0\d{2,4}[\s\-]\d{6,8}(?!\d)"),
]
ID_12_PATTERN = re.compile(r"(?<!\d)\d{4}[\s\-]\d{4}[\s\-]\d{4}(?!\d)")
CARD_PATTERN = re.compile(r"(?<!\d)(?:\d{4}[\s\-]){3}\d{3,4}(?!\d)")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
PAN_PATTERN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
IFSC_PATTERN = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
PLATE_PATTERN = re.compile(r"\b[A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{0,3}[\s\-]?\d{3,4}\b")
ID_CONTEXT_RE = re.compile(
    r"\b(uid|pan|passport|dl\s*no|licen[cs]e\s*no|voter\s*id|epic|a/c|acct|account\s*no|ifsc|policy\s*no|card\s*no)\b",
    re.I,
)
DOB_PATTERN = re.compile(
    r"\b(?:dob|d\.o\.b\.?|date\s*of\s*birth)\b[:\s\-]*\d{1,2}[/\-.]\d{1,2}[/\-.](?:19|20)\d{2}\b",
    re.I,
)
ADDR_STRONG_RE = re.compile(
    r"\b(flat|house|h\.?\s*no\.?|plot|pincode|pin\s*code|sector|society|colony|apartment|apt|block|district|taluka)\b",
    re.I,
)
TEXT_SENSOR_SKIP_TYPES = {"face", "plate"}


def _looks_like_ocr_garbage(text):
    t = (text or "").strip()
    if len(t) < 2 or NOISE_TOKEN_RE.match(t):
        return True
    if not any(ch.isalnum() for ch in t):
        return True
    if len(t) <= 3 and not any(ch.isdigit() for ch in t) and not re.search(r"[AEIOUaeiou]", t):
        return True
    return False


def classify_line(text, strict=False, allow_plate=True):
    t = re.sub(r"\s+", " ", (text or "").strip())
    if len(t) < 4 or _looks_like_ocr_garbage(t):
        return None
    upper = t.upper()
    digits = re.sub(r"\D", "", t)
    if EMAIL_PATTERN.search(t):
        return ("email", "Email")
    if ID_12_PATTERN.search(t):
        return ("id", "12-digit ID")
    if CARD_PATTERN.search(t):
        return ("id", "Card number")
    if PAN_PATTERN.search(upper) or IFSC_PATTERN.search(upper):
        return ("id", "Tax/Bank ID")
    for rx in PHONE_PATTERNS:
        if rx.search(t) and 10 <= len(digits) <= 15:
            return ("phone", "Phone number")
    if allow_plate and (PLATE_PATTERN.search(upper) or ("MH" in upper and "0000" in upper)):
        return ("plate", "Number plate")
    if DOB_PATTERN.search(t):
        return ("date", "Date of birth")
    if ID_CONTEXT_RE.search(t) and len(digits) >= 5:
        return ("id", "ID details")
    if ADDR_STRONG_RE.search(t) and (len(digits) >= 4 or "," in t):
        return ("address", "Address")
    if not strict and DIGIT_HEAVY_MIN <= len(digits) <= 16:
        return ("number", "Long number")
    return None


def _overlap_ratio(a, b):
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw = min(ax1, bx1) - max(ax0, bx0)
    ih = min(ay1, by1) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = max(1, min(a[2] * a[3], b[2] * b[3]))
    return (iw * ih) / float(smaller)


def merge_boxes(boxes):
    boxes = [list(b) for b in boxes if b and b[2] > 0 and b[3] > 0]
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            a = boxes.pop()
            i = 0
            while i < len(boxes):
                b = boxes[i]
                if _overlap_ratio(a, b) > 0.15:
                    x0 = min(a[0], b[0])
                    y0 = min(a[1], b[1])
                    x1 = max(a[0] + a[2], b[0] + b[2])
                    y1 = max(a[1] + a[3], b[1] + b[3])
                    a = [x0, y0, x1 - x0, y1 - y0]
                    boxes.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(a)
        boxes = out
    return boxes


def group_words_into_lines(words):
    items = sorted(words, key=lambda wd: (wd["bbox"][1] + wd["bbox"][3] / 2.0, wd["bbox"][0]))
    lines = []
    for wd in items:
        x, y, w, h = wd["bbox"]
        target = None
        for ln in lines:
            lx0, ly0, lx1, ly1 = ln["box"]
            lh = ly1 - ly0
            overlap = min(y + h, ly1) - max(y, ly0)
            if overlap < 0.5 * min(h, lh):
                continue
            gap = max(x - lx1, lx0 - (x + w), 0)
            if gap > 2.5 * max(min(h, lh), 10):
                continue
            target = ln
            break
        if target is None:
            lines.append({"box": [x, y, x + w, y + h], "words": [wd]})
        else:
            b = target["box"]
            target["box"] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
            target["words"].append(wd)
    for ln in lines:
        ln["words"].sort(key=lambda wd: wd["bbox"][0])
        ln["text"] = " ".join(wd["text"] for wd in ln["words"])
    lines.sort(key=lambda ln: (ln["box"][1], ln["box"][0]))
    return lines


def sanitize_sensors(raw, max_items=MAX_SENSORS_ACCEPTED):
    clean = []
    if not isinstance(raw, list):
        return clean
    for s in raw[:max_items]:
        if not isinstance(s, dict):
            continue
        bbox = s.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x, y, w, h = [int(round(float(v))) for v in bbox]
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        item = dict(s)
        item["bbox"] = [max(0, x), max(0, y), w, h]
        if item.get("mask_mode") not in ("shield", "pixelate", "blur"):
            item["mask_mode"] = "shield"
        clean.append(item)
    return clean


def _sensor_text(sensor):
    text = sensor.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    match = re.search(r"'(.*)'", str(sensor.get("label", "")))
    return match.group(1).strip() if match else ""


def dedupe_plates(sensors):
    plate_idx = [i for i, s in enumerate(sensors) if str(s.get("type", "")).lower() == "plate"]
    if len(plate_idx) < 2:
        return sensors
    ordered = sorted(plate_idx, key=lambda i: sensors[i]["bbox"][2] * sensors[i]["bbox"][3], reverse=True)
    kept = {}
    for i in ordered:
        s = sensors[i]
        merged_into = None
        for k_idx, k in kept.items():
            if _overlap_ratio(s["bbox"], k["bbox"]) > 0.6:
                merged_into = k_idx
                break
        if merged_into is None:
            kept[i] = dict(s)
        elif s.get("selected", True) is not False:
            kept[merged_into]["selected"] = True
    result = []
    n = 0
    for i, s in enumerate(sensors):
        if i in plate_idx:
            if i not in kept:
                continue
            n += 1
            s = kept[i]
            s["label"] = f"License Plate #{n}"
        result.append(s)
    return result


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


@app.after_request
def add_security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    private_prefixes = (
        "/uploads/", "/outputs/", "/download/", "/download-report/",
        "/scan", "/shield",
    )
    if request.path.startswith(private_prefixes):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    message = "Upload size exceeds the 32MB limit. Please upload a smaller compressed image."
    if request.path == "/scan":
        return jsonify({"error": message}), 413
    flash(message)
    return redirect(url_for("index"))


@app.route("/", methods=["GET"])
def index():
    cleanup_directory(app.config["UPLOAD_FOLDER"])
    cleanup_directory(app.config["OUTPUT_FOLDER"])
    return render_template("index.html", detected_sensors=[])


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
    body = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        "  <url>\n"
        f"    <loc>{SITE_URL}/</loc>\n"
        f"    <lastmod>{today}</lastmod>\n"
        "    <changefreq>monthly</changefreq>\n"
        "    <priority>1.0</priority>\n"
        "  </url>\n"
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
            "index.html",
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