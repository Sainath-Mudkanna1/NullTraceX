import os
import re
import hmac
import time
import uuid
import csv
import gc
import threading
from collections import defaultdict, deque
from functools import wraps
from datetime import datetime, timedelta
from flask import (
    Flask, request, session, render_template,
    send_from_directory, flash, redirect, url_for, abort, make_response
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix
from PIL import Image, UnidentifiedImageError
from shield_engine import apply_nulltracex_shield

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

FILE_TTL_SECONDS = 1800
MAX_FILES_PER_DIR = 60

LOG_HEADERS = ["Timestamp", "IP_Address", "Original_Filename", "File_Size_KB", "Mode", "PSNR", "Status"]
SAFE_ASSET_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
STATE_LOCK = threading.Lock()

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
    sent_token = request.form.get("csrf_token", "")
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
    except Exception as e:
        print(f"Logging error: {e}")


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
    log_user_activity(user_ip, "UNKNOWN_BATCH", 0, "N/A", 0, "FAILED_TOO_LARGE")
    flash("Total upload size exceeds the 32MB limit. Please upload smaller compressed images.")
    return redirect(url_for("index"))


@app.route("/", methods=["GET"])
def index():
    cleanup_directory(app.config["UPLOAD_FOLDER"])
    cleanup_directory(app.config["OUTPUT_FOLDER"])
    return render_template("index.html")


@app.route("/shield", methods=["POST"])
def shield():
    user_ip = get_client_ip()

    if is_rate_limited(f"shield:{user_ip}", max_requests=12, window_seconds=60):
        flash("Rate limit reached. Please wait a moment before submitting more images.")
        return redirect(url_for("index"))

    if not verify_csrf_token():
        flash("Invalid or expired form session token. Please refresh and try again.")
        return redirect(url_for("index"))

    cleanup_directory(app.config["UPLOAD_FOLDER"])
    cleanup_directory(app.config["OUTPUT_FOLDER"])

    files = request.files.getlist("file")
    if not files or files[0].filename == "":
        flash("No file(s) selected")
        return redirect(url_for("index"))

    if len(files) > 5:
        flash("Maximum batch limit is 5 images per request to stay within Render memory limits.")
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

    processed_outputs = []

    for file in files:
        if not file or not file.filename:
            continue

        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in [".jpg", ".jpeg", ".png", ".webp"]:
            log_user_activity(user_ip, file.filename, 0, shield_mode, 0, "FAILED_INVALID_FORMAT")
            continue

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
            )

            log_user_activity(user_ip, file.filename, file_size_kb, shield_mode, psnr_score, "SUCCESS")
            processed_outputs.append({
                "original": input_filename,
                "shielded": output_filename,
                "psnr": psnr_score,
                "summary": metrics_summary,
            })
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as img_err:
            print(f"Invalid or unsafe image ({file.filename}): {img_err}")
            if os.path.exists(input_path):
                os.remove(input_path)
            log_user_activity(user_ip, file.filename, file_size_kb, shield_mode, 0, "FAILED_INVALID_IMAGE")
        except Exception:
            import traceback
            traceback.print_exc()
            log_user_activity(user_ip, file.filename, file_size_kb, shield_mode, 0, "FAILED_PROCESSING_ERROR")
        finally:
            gc.collect()

    if not processed_outputs:
        flash("Processing failed or unsupported/corrupted file format provided.")
        return redirect(url_for("index"))

    res = processed_outputs[0]
    batch_notice = (
        f"Successfully processed {len(processed_outputs)} asset(s) through batch queue."
        if len(processed_outputs) > 1
        else ""
    )

    return render_template(
        "index.html",
        original_img=res["original"],
        shielded_img=res["shielded"],
        psnr_score=res["psnr"],
        metrics_summary=res["summary"],
        shield_mode=shield_mode,
        batch_notice=batch_notice,
    )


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


@app.route("/admin/download-logs")
@admin_required
def download_admin_logs():
    with STATE_LOCK:
        return send_from_directory(LOG_FOLDER, "usage_logs.csv", as_attachment=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)