import os
import re
import hmac
import json
import time
import uuid
import csv
import gc
import threading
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

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-only-change-in-production")
ADMIN_SECRET_KEY = os.environ.get("ADMIN_SECRET_KEY", "dev-only-admin-key")

if os.environ.get("RENDER") or os.environ.get("TRUST_PROXY") == "1":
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

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
FILE_TTL_SECONDS = 1800
MAX_FILES_PER_DIR = 60

LOG_HEADERS = ["Timestamp", "IP_Address", "Original_Filename", "File_Size_KB", "Mode", "PSNR", "Status"]
SAFE_ASSET_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
STATE_LOCK = threading.Lock()

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

with STATE_LOCK:
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode="w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LOG_HEADERS)


# --- Lightweight In-Memory Rate Limiter (Single-Worker Friendly) ---
_RATE_BUCKETS = defaultdict(deque)


def is_rate_limited(bucket_key, max_requests, window_seconds):
    now = time.monotonic()
    with STATE_LOCK:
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
    return token


def verify_csrf_token():
    sent_token = request.form.get("csrf_token", "") or request.headers.get("X-CSRF-Token", "")
    expected_token = session.get("_csrf_token", "")
    return bool(sent_token and expected_token and hmac.compare_digest(sent_token, expected_token))


app.jinja_env.globals["csrf_token"] = get_csrf_token


# --- Client IP & File Cleanup Helpers ---
def get_client_ip():
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.remote_addr or "unknown"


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
        with STATE_LOCK:
            os.makedirs(LOG_FOLDER, exist_ok=True)
            file_exists = os.path.exists(LOG_FILE)
            with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(LOG_HEADERS)
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                writer.writerow([
                    _sanitize_csv_cell(timestamp),
                    _sanitize_csv_cell(ip_address or "unknown"),
                    _sanitize_csv_cell(filename),
                    round(float(file_size_kb), 2),
                    _sanitize_csv_cell(mode),
                    _sanitize_csv_cell(psnr),
                    _sanitize_csv_cell(status),
                ])

        if ip_address and is_private_ip(ip_address):
            save_private_ip_record(
                ip_address,
                source="usage_activity",
                note=f"{status} ({filename})",
            )
    except Exception as e:
        print(f"Logging error: {e}")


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

    if not FACE_CASCADE.empty():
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


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    user_ip = get_client_ip()
    log_user_activity(user_ip, "SINGLE_UPLOAD", 0, "N/A", 0, "FAILED_TOO_LARGE")
    flash("Upload size exceeds the 32MB limit. Please upload a smaller compressed image.")
    return redirect(url_for("index"))


@app.route("/", methods=["GET"])
def index():
    cleanup_directory(app.config["UPLOAD_FOLDER"])
    cleanup_directory(app.config["OUTPUT_FOLDER"])
    return render_template("index.html", detected_sensors=[])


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

    unique_id = str(uuid.uuid4())[:8]
    temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"scan_{unique_id}{file_ext}")
    file.save(temp_path)

    try:
        with Image.open(temp_path) as check_img:
            check_img.verify()
        sensors = detect_image_sensors(temp_path)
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

    # Single-image upload only (no 5-image batch limit)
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
                selected_sensors = [s for s in parsed if isinstance(s, dict) and s.get("selected", True)]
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

    unique_id = str(uuid.uuid4())[:8]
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
        import traceback
        traceback.print_exc()
        log_user_activity(user_ip, file.filename, file_size_kb, shield_mode, 0, "FAILED_PROCESSING_ERROR")
        flash("Processing failed due to an unexpected error.")
        return redirect(url_for("index"))
    finally:
        gc.collect()


@app.route("/download-report/<filename>/<float:psnr>")
def download_report(filename, psnr):
    if not SAFE_ASSET_NAME.match(filename):
        abort(400)
    summary = request.args.get("summary", "Processed via NullTraceX pipeline")[:300]
    report_content = f"""==================================================
NULLTRACEX PROCESSING & VERIFICATION REPORT
==================================================
Timestamp: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Protected Asset File: {filename}
Reconstruction Quality Score (PSNR): {psnr} dB
Verified Pipeline Summary: {summary}
Note: PSNR measures visual fidelity against the resized input, not formal model-inversion resistance.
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
        if is_rate_limited(f"admin_login:{user_ip}", max_requests=6, window_seconds=60):
            flash("Too many login attempts. Please wait a minute.")
            return render_template("admin_login.html"), 429

        if not verify_csrf_token():
            flash("Invalid session token. Please try again.")
            return render_template("admin_login.html"), 400

        provided_key = request.form.get("admin_key", "")
        if hmac.compare_digest(provided_key, ADMIN_SECRET_KEY):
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
    logs = []
    headers = []
    with STATE_LOCK:
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, mode="r", encoding="utf-8") as f:
                reader = csv.reader(f)
                headers = next(reader, [])
                logs = list(reader)

    return render_template("logs.html", headers=headers, logs=logs)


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
            with STATE_LOCK:
                save_private_ip_record(target_ip, source="admin_ui", note=note)
            flash(f"Saved private IP: {target_ip}")
        else:
            flash(f"IP '{target_ip}' is not a private/local IP address.")

        return redirect(url_for("admin_private_ips"))

    with STATE_LOCK:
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
    with STATE_LOCK:
        return send_from_directory(LOG_FOLDER, "usage_logs.csv", as_attachment=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)