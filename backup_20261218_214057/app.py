import os
import re
import hmac
import json
import time
import uuid
import csv
import gc
import threading
import traceback
from collections import defaultdict, deque
from functools import wraps
from datetime import datetime, timedelta
from flask import (
    Flask, request, session, render_template, jsonify,
    send_from_directory, flash, redirect, url_for, abort, make_response
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from shield_engine import (
    apply_nulltracex_shield,
    apply_selected_sensors,
    scan_shield_sensors,
)
from geocodes_log import (
    PRIVATE_IPS_FILE,
    is_private_ip,
    save_private_ip_record,
    view_private_ip_records,
)

try:
    import psycopg
except ImportError:
    psycopg = None

# Optional OCR for the safety re-check (needs `pip install pytesseract` AND the tesseract program)
try:
    import pytesseract
    from pytesseract import Output as TesseractOutput
except ImportError:  # the app still works without it; the re-check is skipped
    pytesseract = None
    TesseractOutput = None

app = Flask(__name__)
DEFAULT_SECRET_KEY = "dev-only-change-in-production"
DEFAULT_ADMIN_KEY = "dev-only-admin-key"
ON_RENDER = bool(os.environ.get("RENDER"))
app.secret_key = os.environ.get("SECRET_KEY") or os.environ.get("RENDER_SERVICE_ID") or "nulltracex-dev-fallback-key"
app.config.setdefault("SESSION_COOKIE_HTTPONLY", True)
app.config.setdefault("SESSION_COOKIE_SAMESITE", "Lax")
if ON_RENDER or os.environ.get("TRUST_PROXY") == "1":
    app.config.setdefault("SESSION_COOKIE_SECURE", True)
else:
    app.config.setdefault("SESSION_COOKIE_SECURE", False)
ADMIN_SECRET_KEY = os.environ.get("ADMIN_SECRET_KEY", DEFAULT_ADMIN_KEY)

# Safer in production: do not allow admin login with the public default key
ADMIN_LOGIN_ENABLED = not (ON_RENDER and ADMIN_SECRET_KEY == DEFAULT_ADMIN_KEY)
if ON_RENDER and app.secret_key == DEFAULT_SECRET_KEY:
    print("WARNING: FLASK_SECRET_KEY is not set. Set a long random value in your Render environment.")
if not ADMIN_LOGIN_ENABLED:
    print("WARNING: ADMIN_SECRET_KEY is not set. Admin login is disabled until you set it.")

SITE_URL = os.environ.get("SITE_URL", "https://nulltracex.onrender.com").rstrip("/")
if ON_RENDER or os.environ.get("TRUST_PROXY") == "1":
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("RENDER") is not None,
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
)

# Cap Pillow pixel count to mitigate decompression bombs
Image.MAX_IMAGE_PIXELS = 25_000_000

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
LOG_FOLDER = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_FOLDER, "usage_logs.csv")
DATABASE_URL = (os.environ.get("DATABASE_URL") or "").strip()

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
FILE_TTL_SECONDS = 1800
MAX_FILES_PER_DIR = 60
MAX_SENSORS_ACCEPTED = 300
LOG_HEADERS = ["Timestamp", "IP_Address", "Original_Filename", "File_Size_KB", "Mode", "PSNR", "Status"]
SAFE_ASSET_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
STATE_LOCK = threading.Lock()
_DB_READY = False

# Safety re-check settings (can be changed with environment variables)
SAFETY_RECHECK_ENABLED = os.environ.get("NULLTRACEX_SAFETY_RECHECK", "1") != "0"
SAFETY_MAX_PASSES = int(os.environ.get("NULLTRACEX_RECHECK_PASSES", "1"))
OCR_TIMEOUT_SECONDS = int(os.environ.get("NULLTRACEX_OCR_TIMEOUT", "15"))
OCR_PSM_MODES = (11,)  # 11 = sparse text, good for notes, cards and signs
OCR_MIN_CONFIDENCE = 25
DIGIT_HEAVY_MIN = 7

try:
    _cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    _cascade_path = (
        os.path.join(_cascade_dir, "haarcascade_frontalface_default.xml")
        if _cascade_dir
        else ""
    )
    FACE_CASCADE = (
        cv2.CascadeClassifier(_cascade_path)
        if hasattr(cv2, "CascadeClassifier")
        and _cascade_path
        and os.path.exists(_cascade_path)
        else None
    )
except Exception:
    FACE_CASCADE = None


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
    print("NOTICE: Tesseract OCR not found. The safety re-check will be skipped. "
          "Install pytesseract and the tesseract program to turn it on.")

with STATE_LOCK:
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode="w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LOG_HEADERS)


# =====================================================================
#  NEON POSTGRES HELPER FOR USAGE LOGS (WITH CSV FALLBACK)
# =====================================================================
def _get_db_connection():
    if not DATABASE_URL or psycopg is None:
        return None
    conn = psycopg.connect(DATABASE_URL, connect_timeout=5)
    return conn


def _ensure_usage_logs_table(conn):
    global _DB_READY
    if _DB_READY:
        return
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS usage_logs (
                id SERIAL PRIMARY KEY,
                timestamp TEXT NOT NULL,
                ip_address TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                file_size_kb DOUBLE PRECISION NOT NULL DEFAULT 0,
                mode TEXT NOT NULL,
                psnr TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )
    conn.commit()
    _DB_READY = True


def _write_usage_log_db(row):
    conn = _get_db_connection()
    if conn is None:
        return False
    try:
        with conn:
            _ensure_usage_logs_table(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO usage_logs
                        (timestamp, ip_address, original_filename, file_size_kb, mode, psnr, status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s);
                    """,
                    row,
                )
        return True
    except Exception as e:
        print(f"Postgres usage_logs write error (falling back to CSV): {e}")
        return False
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _read_usage_logs_db():
    conn = _get_db_connection()
    if conn is None:
        return None
    try:
        with conn:
            _ensure_usage_logs_table(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT timestamp, ip_address, original_filename, file_size_kb, mode, psnr, status
                    FROM usage_logs
                    ORDER BY id ASC;
                    """
                )
                rows = cur.fetchall()
        return [
            [
                str(r[0]),
                str(r[1]),
                str(r[2]),
                str(r[3]),
                str(r[4]),
                str(r[5]),
                str(r[6]),
            ]
            for r in rows
        ]
    except Exception as e:
        print(f"Postgres usage_logs read error (falling back to CSV): {e}")
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _read_usage_logs_csv():
    logs = []
    with STATE_LOCK:
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, mode="r", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader, None)
                logs = list(reader)
    return logs


# --- Lightweight In-Memory Rate Limiter (Single-Worker Friendly) ---
_RATE_BUCKETS = defaultdict(deque)


def is_rate_limited(bucket_key, max_requests, window_seconds):
    now = time.monotonic()
    with STATE_LOCK:
        # keep memory small: drop old, empty buckets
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


# --- CSRF Token Helper ---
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


# --- Client IP & File Cleanup Helpers ---
def get_client_ip():
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"


def record_private_ip_if_needed(ip_address, source="request", note=""):
    cleaned = (ip_address or "").strip()
    if cleaned and is_private_ip(cleaned):
        save_private_ip_record(
            cleaned,
            source=source,
            note=note or f"Seen on {request.path}",
        )


@app.before_request
def track_incoming_private_ips():
    # Skip static assets and health checks if you only want app traffic
    if request.path.startswith("/static/"):
        return
    ip = get_client_ip()
    record_private_ip_if_needed(ip, source="http_request", note=f"{request.method} {request.path}")


def cleanup_directory(folder_path, ttl_seconds=FILE_TTL_SECONDS, max_files=MAX_FILES_PER_DIR):
    """Prunes expired files by TTL and enforces a maximum file count per folder."""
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
                else:
                    entries.append((mtime, full_path))
            except OSError:
                pass
        if len(entries) > max_files:
            entries.sort(key=lambda item: item[0])
            for _, old_path in entries[: len(entries) - max_files]:
                try:
                    os.remove(old_path)
                except OSError:
                    pass


def _sanitize_csv_cell(value):
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def log_user_activity(ip_address, filename, file_size_kb, mode, psnr, status="SUCCESS"):
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        size_val = round(float(file_size_kb), 2)
        row = [
            _sanitize_csv_cell(timestamp),
            _sanitize_csv_cell(ip_address or "unknown"),
            _sanitize_csv_cell(filename),
            size_val,
            _sanitize_csv_cell(mode),
            _sanitize_csv_cell(psnr),
            _sanitize_csv_cell(status),
        ]

        wrote_db = _write_usage_log_db(row)
        if not wrote_db:
            with STATE_LOCK:
                os.makedirs(LOG_FOLDER, exist_ok=True)
                file_exists = os.path.exists(LOG_FILE)
                with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        writer.writerow(LOG_HEADERS)
                    writer.writerow(row)

        if ip_address and is_private_ip(ip_address):
            save_private_ip_record(
                ip_address,
                source="usage_activity",
                note=f"{status} ({filename})",
            )
    except Exception as e:
        print(f"Logging error: {e}")


# =====================================================================
#  SENSITIVE TEXT RULES (phone, ID, email, address, etc.)
# =====================================================================
PHONE_PATTERNS = [
    # Indian mobile: 98765 43210, +91 98765 43210, 9876543210
    re.compile(r"(?<!\d)(?:\+?91[\s\-.]?)?0?[6-9]\d{4}[\s\-.]?\d{5}(?!\d)"),
    # Indian mobile written 3-3-4: 987 654 3210
    re.compile(r"(?<!\d)(?:\+?91[\s\-.]?)?0?[6-9]\d{2}[\s\-.]?\d{3}[\s\-.]?\d{4}(?!\d)"),
    # Any international number that starts with +
    re.compile(r"\+\d{1,3}[\s\-.]?\(?\d{1,4}\)?(?:[\s\-.]?\d{2,5}){2,4}"),
    # US style: (555) 123-4567
    re.compile(r"(?<!\d)\(?\d{3}\)?[\s\-.]\d{3}[\s\-.]\d{4}(?!\d)"),
    # Indian landline: 020-12345678
    re.compile(r"(?<!\d)0\d{2,4}[\s\-]\d{6,8}(?!\d)"),
]
AADHAAR_PATTERN = re.compile(r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)")
CARD_PATTERN = re.compile(r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]\d{3,4}(?!\d)")
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PAN_PATTERN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
IFSC_PATTERN = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
PLATE_PATTERN = re.compile(r"\b[A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{4}\b")
DATE_PATTERN = re.compile(r"\b\d{1,2}[/\-.]\d{1,2}[/\-.](?:19|20)?\d{2}\b")
ID_LABEL = re.compile(
    r"\b(id\s*(no|number|#)|aadhaar|aadhar|uid|pan|passport|licen[cs]e|dl\s*no|voter|epic|ssn|a/c|acct|account|ifsc|policy\s*no|card\s*no)\b",
    re.I,
)
DOB_LABEL = re.compile(r"\b(dob|d\.o\.b|date\s*of\s*birth|birth)\b", re.I)
NAME_LABEL = re.compile(r"\b(name|father|mother|husband|wife|s/o|d/o|w/o|c/o)\b", re.I)
ADDRESS_WORDS = re.compile(
    r"\b(addr|address|flat|house|h\.?\s*no|plot|road|rd|street|lane|nagar|colony|sector|apartments?|"
    r"society|tower|building|bldg|block|near|opp|pincode|pin|dist|district|taluka|village|marg|chowk|wadi|complex)\b",
    re.I,
)
TEXT_SENSOR_SKIP_TYPES = {"face", "plate"}


def _has_value_after_label(text):
    parts = re.split(r"[:\-]", text, maxsplit=1)
    if len(parts) == 2:
        return len(parts[1].strip()) >= 2
    return len(text.split()) >= 3


def classify_line(text, strict=False, allow_plate=True):
    """
    Returns (kind, label) if the line looks sensitive, else None.
    strict=True is used for automatic masking (fewer false alarms).
    strict=False is used to pre-tick items in the scan list.
    """
    t = (text or "").strip()
    if len(t) < 3:
        return None
    upper = t.upper()
    digits = re.sub(r"\D", "", t)
    if AADHAAR_PATTERN.search(t):
        return ("id", "ID number")
    for rx in PHONE_PATTERNS:
        if rx.search(t):
            return ("phone", "Phone number")
    if EMAIL_PATTERN.search(t):
        return ("email", "Email")
    if CARD_PATTERN.search(t):
        return ("id", "Card number")
    if PAN_PATTERN.search(upper) or IFSC_PATTERN.search(upper):
        return ("id", "ID number")
    if allow_plate and PLATE_PATTERN.search(upper):
        return ("plate", "Number plate")
    if ID_LABEL.search(t) and (len(digits) >= 4 or _has_value_after_label(t)):
        return ("id", "ID details")
    if DOB_LABEL.search(t) and (DATE_PATTERN.search(t) or len(digits) >= 4):
        return ("date", "Date of birth")
    if not strict and DATE_PATTERN.search(t):
        return ("date", "Date")
    if NAME_LABEL.search(t) and _has_value_after_label(t):
        return ("name", "Name")
    if ADDRESS_WORDS.search(t):
        if any(ch.isdigit() for ch in t) or "," in t:
            return ("address", "Address")
        if not strict:
            return ("address", "Address")
    if len(digits) >= DIGIT_HEAVY_MIN:
        return ("number", "Long number")
    return None


# =====================================================================
#  GEOMETRY HELPERS
# =====================================================================
def _overlap_ratio(a, b):
    """Overlap area divided by the smaller box area. Boxes are [x, y, w, h]."""
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw = min(ax1, bx1) - max(ax0, bx0)
    ih = min(ay1, by1) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = max(1, min(a[2] * a[3], b[2] * b[3]))
    return (iw * ih) / float(smaller)


def merge_boxes(boxes):
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            a = boxes.pop()
            i = 0
            while i < len(boxes):
                b = boxes[i]
                if _overlap_ratio(a, b) > 0:
                    x0 = min(a[0], b[0])
                    y0 = min(a[1], b[1])
                    x1 = max(a[0] + a[2], b[0] + b[2])
                    y1 = max(a[1] + a[3], b[1] + b[3])
                    a = [x0, y0, x1 - x0, y1 - y0]
                    boxes.pop(i)
                    changed = True
                    i = 0
                else:
                    i += 1
            out.append(a)
        boxes = out
    return boxes


def group_words_into_lines(words):
    """words: list of {"text": str, "bbox": [x, y, w, h], ...}. Returns lines left-to-right."""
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


# =====================================================================
#  SCAN LIST IMPROVEMENTS (merge words into lines, flag sensitive lines)
# =====================================================================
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
    """Merges plate boxes that mostly sit on top of each other."""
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
            kept[merged_into]["selected"] = True  # never lose a selected mask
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
        if text:
            words.append({"text": text, "bbox": list(s["bbox"]), "sensor": s})
        else:
            others.append(s)
    others = dedupe_plates(others)
    lines = group_words_into_lines(words)
    sensitive_items, normal_items = [], []
    for n, ln in enumerate(lines, 1):
        members = [w["sensor"] for w in ln["words"]]
        any_selected = any(m.get("selected", True) is not False for m in members)
        modes = [m.get("mask_mode", "shield") for m in members]
        common_mode = max(set(modes), key=modes.count)
        x0, y0, x1, y1 = ln["box"]
        pad = 2
        bbox = [max(0, x0 - pad), max(0, y0 - pad), (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad]
        text = ln["text"]
        preview = text if len(text) <= 28 else text[:27] + "…"
        item = {"id": f"line_{n}", "type": "text", "bbox": bbox}
        hit = classify_line(text, strict=False)
        if hit:
            kind, label = hit
            item.update(kind=kind, label=f"{label}: {preview}", selected=True, mask_mode="pixelate")
            sensitive_items.append(item)
        else:
            item.update(kind="text", label=f"Text: {preview}", selected=any_selected, mask_mode=common_mode)
            normal_items.append(item)
    faces = [s for s in others if str(s.get("type", "")).lower() == "face"]
    rest = [s for s in others if str(s.get("type", "")).lower() != "face"]
    return faces + sensitive_items + rest + normal_items


def improve_sensors(sensors):
    try:
        return _improve_sensors(sensors)
    except Exception:
        traceback.print_exc()
        return sensors  # never break scanning if this helper fails


# =====================================================================
#  SAFETY RE-CHECK (reads the photo again and hides anything sensitive still visible)
# =====================================================================
def ocr_words(img_bgr):
    """Returns [{"text", "bbox": [x, y, w, h]}] in the coordinates of img_bgr."""
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    factor = 1.0
    if longest < 1800:
        factor = min(2.5, 1800.0 / float(longest))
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
            if not text:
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
    """Quick check that two images show the same picture in the same direction."""
    try:
        a = cv2.resize(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
        b = cv2.resize(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
        diff = np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))
        return float(diff) < threshold
    except Exception:
        return False


def _boxes_from_input(input_path, out_img, include_plates):
    """Reads the ORIGINAL photo (cleaner text) and maps boxes onto the output size."""
    inp = cv2.imread(input_path)
    if inp is None:
        return []
    oh, ow = out_img.shape[:2]
    ih, iw = inp.shape[:2]
    if ih == 0 or oh == 0 or abs(iw / float(ih) - ow / float(oh)) > 0.03:
        return []  # different shape (for example rotated): skip to avoid wrong boxes
    interp = cv2.INTER_AREA if ow < iw else cv2.INTER_CUBIC
    inp_resized = cv2.resize(inp, (ow, oh), interpolation=interp)
    if not layouts_match(inp_resized, out_img):
        return []
    return sensitive_boxes(ocr_words(inp_resized), ow, oh, include_plates)


def safety_recheck(input_path, output_path, include_plates=True):
    """Returns (number_of_lines_hidden, note_for_report). Never raises."""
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
        for pass_no in range(max(1, SAFETY_MAX_PASSES)):
            boxes = []
            if pass_no == 0:
                boxes += _boxes_from_input(input_path, out_img, include_plates)
            boxes += sensitive_boxes(ocr_words(out_img), ow, oh, include_plates)
            boxes = merge_boxes(boxes)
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
        traceback.print_exc()
        return 0, "Safety re-check: could not finish"


def detect_image_sensors(image_path):
    """Scans a single image via shield_engine and returns ordered sensor regions."""
    sensors = scan_shield_sensors(image_path)
    if sensors:
        return sensors
    img = cv2.imread(image_path)
    if img is None:
        return []
    h, w, _ = img.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fallback_sensors = []
    idx = 1
    if FACE_CASCADE is not None and not FACE_CASCADE.empty():
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24)
        )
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
    upscaled = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    thresh = cv2.adaptiveThreshold(
        upscaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (22, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        ux, uy, uw, uh = cv2.boundingRect(cnt)
        x, y, bw, bh = int(ux / 1.5), int(uy / 1.5), int(uw / 1.5), int(uh / 1.5)
        if bw < 26 or bh < 10 or (bw > w * 0.94 and bh > h * 0.94):
            continue
        fallback_sensors.append({
            "id": f"sensor_{idx}",
            "label": f"Data / Text Region #{idx} ({bw}x{bh}px)",
            "type": "text_data",
            "bbox": [max(0, x), max(0, y), min(w - max(0, x), bw), min(h - max(0, y), bh)],
            "selected": True,
            "mask_mode": "shield",
        })
        idx += 1
    return fallback_sensors


def apply_user_sensor_masks(output_path, selected_sensors, noise_scale=1.0):
    """Applies user-selected region masking ('shield', 'pixelate', or 'blur') onto output_path."""
    if not selected_sensors:
        return
    img = cv2.imread(output_path)
    if img is None:
        return
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    applied = apply_selected_sensors(rgb, selected_sensors, noise_scale_factor=noise_scale)
    if applied > 0:
        cv2.imwrite(output_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def admin_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect(url_for("admin_login"))
        return view_func(*args, **kwargs)
    return wrapped


@app.after_request
def add_security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    private_prefixes = (
        "/uploads/", "/outputs/", "/download/", "/download-report/",
        "/scan", "/shield", "/admin",
    )
    if request.path.startswith(private_prefixes):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    user_ip = get_client_ip()
    log_user_activity(user_ip, "SINGLE_UPLOAD", 0, "N/A", 0, "FAILED_TOO_LARGE")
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
        "Disallow: /admin/\n"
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
    """Scans a single uploaded image and returns all detected sensors in vertical order."""
    user_ip = get_client_ip()
    if is_rate_limited(f"scan:{user_ip}", max_requests=20, window_seconds=60):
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
    user_ip = get_client_ip()
    if is_rate_limited(f"shield:{user_ip}", max_requests=12, window_seconds=60):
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
        noise_scale = float(request.form.get("noise_scale", 1.0))
        noise_scale = max(0.1, min(3.0, noise_scale))
    except ValueError:
        noise_scale = 1.0

    ocr_redaction = "ocr_redaction" in request.form
    plate_privacy = "plate_privacy" in request.form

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
        log_user_activity(user_ip, file.filename, 0, shield_mode, 0, "FAILED_INVALID_FORMAT")
        flash("Unsupported image format. Please upload JPG, JPEG, PNG, or WEBP.")
        return redirect(url_for("index"))

    file.seek(0, os.SEEK_END)
    file_size_kb = file.tell() / 1024
    file.seek(0)

    unique_id = uuid.uuid4().hex[:16]
    input_filename = f"orig_{unique_id}{file_ext}"
    output_filename = f"shielded_{unique_id}.jpg"
    input_path = os.path.join(app.config["UPLOAD_FOLDER"], input_filename)
    output_path = os.path.join(app.config["OUTPUT_FOLDER"], output_filename)
    file.save(input_path)

    try:
        with Image.open(input_path) as check_img:
            check_img.verify()
        psnr_score, metrics_summary, _ = apply_nulltracex_shield(
            input_path,
            output_path,
            mode=shield_mode,
            noise_scale_factor=noise_scale,
            ocr_redaction=ocr_redaction,
            plate_privacy=plate_privacy,
            selected_sensors=selected_sensors,
        )
        # Extra safety: read the photo again and hide any sensitive text that is still visible
        if ocr_redaction:
            _, recheck_note = safety_recheck(input_path, output_path, include_plates=plate_privacy)
            metrics_summary = f"{metrics_summary} | {recheck_note}"

        log_user_activity(user_ip, file.filename, file_size_kb, shield_mode, psnr_score, "SUCCESS")
        return render_template(
            "index.html",
            original_img=input_filename,
            shielded_img=output_filename,
            psnr_score=psnr_score,
            metrics_summary=metrics_summary,
            shield_mode=shield_mode,
            detected_sensors=selected_sensors,
        )
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as img_err:
        print(f"Invalid or unsafe image ({file.filename}): {img_err}")
        if os.path.exists(input_path):
            os.remove(input_path)
        log_user_activity(user_ip, file.filename, file_size_kb, shield_mode, 0, "FAILED_INVALID_IMAGE")
        flash("Invalid or unsafe image file provided.")
        return redirect(url_for("index"))
    except Exception:
        traceback.print_exc()
        log_user_activity(user_ip, file.filename, file_size_kb, shield_mode, 0, "FAILED_PROCESSING_ERROR")
        flash("Processing failed due to an unexpected error.")
        return redirect(url_for("index"))
    finally:
        gc.collect()


@app.route("/download-report/<filename>/<psnr>")
def download_report(filename, psnr):
    if not SAFE_ASSET_NAME.match(filename):
        abort(400)
    psnr_text = psnr if re.fullmatch(r"[0-9.\-]{1,10}", psnr or "") else "N/A"
    summary = request.args.get("summary", "Processed via NullTraceX pipeline")[:500]
    summary = summary.replace("\r", " ").replace("\n", " ")
    report_content = f"""==================================================
NULLTRACEX PROCESSING & VERIFICATION REPORT
==================================================
Timestamp: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Protected Asset File: {filename}
Reconstruction Quality Score (PSNR): {psnr_text} dB
Verified Pipeline Summary: {summary}
Note: PSNR measures visual fidelity against the resized input, not formal model-inversion resistance.
Note: Automatic scans can miss things. Please check your photo before you share it.
==================================================
"""
    response = make_response(report_content)
    response.headers["Content-Disposition"] = f"attachment; filename=NullTraceX_Report_{filename}.txt"
    response.headers["Content-Type"] = "text/plain"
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


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    user_ip = get_client_ip()
    if request.method == "POST":
        if not ADMIN_LOGIN_ENABLED:
            flash("Admin login is disabled until ADMIN_SECRET_KEY is set on the server.")
            return render_template("admin_login.html"), 403
        if is_rate_limited(f"admin_login:{user_ip}", max_requests=6, window_seconds=60):
            flash("Too many login attempts. Please wait a minute.")
            return render_template("admin_login.html"), 429
        if not verify_csrf_token():
            flash("Invalid session token. Please try again.")
            return render_template("admin_login.html"), 400
        provided_key = request.form.get("admin_key", "")
        if provided_key and hmac.compare_digest(provided_key, ADMIN_SECRET_KEY):
            session.clear()
            session.permanent = True
            session["is_admin"] = True
            session["_csrf_token"] = uuid.uuid4().hex
            return redirect(url_for("view_private_logs"))
        flash("Invalid administrator key.")
    return render_template("admin_login.html")


@app.route("/admin/logout", methods=["POST"])
@admin_required
def admin_logout():
    if not verify_csrf_token():
        abort(400)
    session.clear()
    return redirect(url_for("admin_login"))


@app.route("/admin/logs")
@admin_required
def view_private_logs():
    db_logs = _read_usage_logs_db()
    logs = db_logs if db_logs is not None else _read_usage_logs_csv()
    return render_template("logs.html", headers=LOG_HEADERS, logs=logs)


@app.route("/admin/private-ips", methods=["GET", "POST"])
@admin_required
def admin_private_ips():
    if request.method == "POST":
        if not verify_csrf_token():
            flash("Invalid session token. Please refresh and try again.")
            return redirect(url_for("admin_private_ips"))
        manual_ip = request.form.get("manual_ip", "").strip()
        target_ip = manual_ip or get_client_ip()
        note = request.form.get("note", "").strip() or (
            "Manual entry" if manual_ip else "Captured from admin request"
        )
        if is_private_ip(target_ip):
            save_private_ip_record(target_ip, source="admin_ui", note=note)
            flash(f"Saved private IP: {target_ip}")
        else:
            flash(f"IP '{target_ip}' is not a private/local IP address.")
        return redirect(url_for("admin_private_ips"))

    records = view_private_ip_records(print_output=False)
    return render_template(
        "private_ips.html",
        records=list(reversed(records)),
        current_ip=get_client_ip(),
        private_ips_file=PRIVATE_IPS_FILE,
    )


@app.route("/admin/download-logs")
@admin_required
def download_admin_logs():
    db_logs = _read_usage_logs_db()
    if db_logs is not None:
        lines = [LOG_HEADERS] + db_logs
        out = []
        import io
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerows(lines)
        resp = make_response(buf.getvalue())
        resp.headers["Content-Disposition"] = "attachment; filename=usage_logs.csv"
        resp.headers["Content-Type"] = "text/csv; charset=utf-8"
        return resp
    with STATE_LOCK:
        return send_from_directory(LOG_FOLDER, "usage_logs.csv", as_attachment=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)