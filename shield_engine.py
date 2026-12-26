import gc
import os
import re
import shutil
import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    pytesseract = None
    HAS_TESSERACT = False


RSS_SOFT_LIMIT_MB = 380.0
MAX_OCR_DIMENSION = 1280

SENSITIVE_PATTERNS = [
    re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?\d{10}\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b"),
    re.compile(r"\b[A-Z]{2}[\s-]?\d{1,2}[\s-]?[A-Z]{1,3}[\s-]?\d{3,4}\b", re.IGNORECASE),
    re.compile(r"\b(?:REF|ID|DOC|ACCT|POLICY)[-:\s#]*[A-Z0-9-]{3,}\b", re.IGNORECASE),
]

SENSITIVE_KEYWORDS = {
    "DOB", "YOB", "ID", "NO", "NUMBER", "CARD", "LICENSE", "LICENCE",
    "ADDRESS", "REF", "REFERENCE", "SYNTHETIC", "RECORD", "STATUS",
    "PHONE", "MOBILE", "EMAIL", "VISITOR", "UID", "PAN",
}


def _configure_tesseract():
    """Ensures pytesseract points to a real tesseract binary if installed."""
    if not HAS_TESSERACT:
        return False

    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd and os.path.exists(env_cmd):
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return True

    which_cmd = shutil.which("tesseract")
    if which_cmd:
        pytesseract.pytesseract.tesseract_cmd = which_cmd
        return True

    common_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]
    for path in common_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return True

    try:
        _ = pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _load_cascade(filename):
    base = getattr(getattr(cv2, "data", None), "haarcascades", "") or ""
    path = os.path.join(base, filename)
    if not base or not os.path.exists(path):
        return None
    cascade = cv2.CascadeClassifier(path)
    return None if cascade.empty() else cascade


FACE_CASCADE = _load_cascade("haarcascade_frontalface_default.xml")
FACE_ALT_CASCADE = _load_cascade("haarcascade_frontalface_alt2.xml")
PLATE_CASCADE = _load_cascade("haarcascade_russian_plate_number.xml")


def get_process_rss_mb():
    """Returns current Linux process RSS in MB, or 0.0 when unavailable."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return 0.0


def calculate_psnr(original_array, shielded_array):
    """Calculates Peak Signal-to-Noise Ratio (PSNR) between original and shielded images."""
    mse = np.mean((original_array.astype(np.float32) - shielded_array.astype(np.float32)) ** 2)
    if mse == 0:
        return 100.0
    psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    return round(float(psnr), 2)


def _pixelate_region(arr, x, y, w_box, h_box, block_divisor=9):
    h, w, _ = arr.shape
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(w, int(x + w_box))
    y2 = min(h, int(y + h_box))
    if x2 <= x1 or y2 <= y1:
        return False

    roi = arr[y1:y2, x1:x2]
    bw, bh = x2 - x1, y2 - y1
    small = cv2.resize(
        roi,
        (max(1, bw // block_divisor), max(1, bh // block_divisor)),
        interpolation=cv2.INTER_LINEAR,
    )
    arr[y1:y2, x1:x2] = cv2.resize(small, (bw, bh), interpolation=cv2.INTER_NEAREST)
    del roi, small
    return True


def _blur_region(arr, x, y, w_box, h_box, ksize=35):
    h, w, _ = arr.shape
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(w, int(x + w_box))
    y2 = min(h, int(y + h_box))
    if x2 <= x1 or y2 <= y1:
        return False

    k = max(3, int(ksize) | 1)
    roi = arr[y1:y2, x1:x2]
    arr[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    del roi
    return True


def _apply_frequency_perturbation(arr, x, y, w_box, h_box, scale_factor=1.0):
    h, w, c = arr.shape
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(w, int(x + w_box))
    y2 = min(h, int(y + h_box))
    if x2 <= x1 or y2 <= y1:
        return False

    bh, bw = y2 - y1, x2 - x1
    yy, xx = np.mgrid[0:bh, 0:bw]
    checker = np.where(((xx + yy) % 2) == 0, 1.0, -1.0).astype(np.float32)
    hf_noise = np.random.normal(loc=0.0, scale=6.0 * scale_factor, size=(bh, bw, c)).astype(np.float32)
    hf_noise += checker[:, :, None] * (3.5 * scale_factor)

    region_f = arr[y1:y2, x1:x2].astype(np.float32) + hf_noise
    arr[y1:y2, x1:x2] = np.clip(region_f, 0, 255).astype(np.uint8)
    del yy, xx, checker, hf_noise, region_f
    return True


def _detect_faces_multi(gray):
    boxes = []
    for cascade in (FACE_CASCADE, FACE_ALT_CASCADE):
        if cascade is None:
            continue
        found = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=3, minSize=(24, 24))
        for (x, y, fw, fh) in found:
            boxes.append([int(x), int(y), int(fw), int(fh)])
    # Simple overlap deduplication
    deduped = []
    for b in boxes:
        bx1, by1, bw, bh = b
        duplicate = False
        for d in deduped:
            dx1, dy1, dw, dh = d
            ix1, iy1 = max(bx1, dx1), max(by1, dy1)
            ix2, iy2 = min(bx1 + bw, dx1 + dw), min(by1 + bh, dy1 + dh)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if inter / float(min(bw * bh, dw * dh)) >= 0.5:
                    duplicate = True
                    break
        if not duplicate:
            deduped.append(b)
    return deduped


def _is_sensitive_text(text):
    cleaned = (text or "").strip()
    if len(cleaned) < 2:
        return False
    upper = cleaned.upper()
    tokens = set(re.findall(r"[A-Z0-9]+", upper))
    if tokens & SENSITIVE_KEYWORDS:
        return True
    digits = re.sub(r"\D", "", cleaned)
    if len(digits) >= 6:
        return True
    return any(p.search(cleaned) or p.search(upper) for p in SENSITIVE_PATTERNS)


def _run_ocr_passes(gray, img_w, img_h):
    """Runs OCR with psm 6 and falls back to psm 11; returns (tokens, status_msg)."""
    if not _configure_tesseract():
        return [], "OCR unavailable: tesseract binary not found"

    rss_now = get_process_rss_mb()
    if rss_now > RSS_SOFT_LIMIT_MB:
        return [], f"OCR skipped: RSS {rss_now:.0f}MB > {RSS_SOFT_LIMIT_MB:.0f}MB"

    scale = min(1.5 if max(img_w, img_h) < 900 else 1.0, MAX_OCR_DIMENSION / float(max(img_w, img_h)))
    work_w = max(1, int(img_w * scale))
    work_h = max(1, int(img_h * scale))

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    del clahe
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    ocr_view = cv2.resize(enhanced, (work_w, work_h), interpolation=interp) if scale != 1.0 else enhanced
    if scale != 1.0:
        del enhanced

    inv_x = img_w / float(work_w)
    inv_y = img_h / float(work_h)

    try:
        for psm in (6, 11):
            data = pytesseract.image_to_data(
                ocr_view,
                output_type=pytesseract.Output.DICT,
                config=f"--oem 3 --psm {psm}",
                timeout=12,
            )
            tokens = []
            lines = {}
            n_boxes = len(data.get("text", []))
            for i in range(n_boxes):
                txt = (data["text"][i] or "").strip()
                if len(txt) < 2:
                    continue
                bx = max(0, int(data["left"][i] * inv_x))
                by = max(0, int(data["top"][i] * inv_y))
                bw = min(img_w - bx, int(data["width"][i] * inv_x))
                bh = min(img_h - by, int(data["height"][i] * inv_y))
                if bw < 14 or bh < 8:
                    continue
                line_key = (
                    data.get("block_num", [0] * (i + 1))[i],
                    data.get("line_num", [0] * (i + 1))[i],
                )
                item = (txt, [bx, by, bw, bh])
                tokens.append(item)
                lines.setdefault(line_key, []).append(item)

            # Promote tokens on lines that together form PII (e.g., DOB + date, ID + number)
            line_sensitive_boxes = []
            for line_items in lines.values():
                joined = " ".join(t for t, _ in line_items)
                if _is_sensitive_text(joined):
                    x1 = min(b[0] for _, b in line_items)
                    y1 = min(b[1] for _, b in line_items)
                    x2 = max(b[0] + b[2] for _, b in line_items)
                    y2 = max(b[1] + b[3] for _, b in line_items)
                    line_sensitive_boxes.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])

            if tokens:
                return {
                    "tokens": tokens,
                    "line_boxes": line_sensitive_boxes,
                }, f"OCR ok (psm {psm}, {len(tokens)} tokens)"

        return {"tokens": [], "line_boxes": []}, "OCR ok (0 tokens)"
    except Exception as err:
        return {"tokens": [], "line_boxes": []}, f"OCR error ({type(err).__name__}: {err})"
    finally:
        del ocr_view
        gc.collect()


def _mask_license_plates(arr):
    if PLATE_CASCADE is None:
        return 0, "Plate Shield: cascade unavailable (0 masked)"
    img_h, img_w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    plates = PLATE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 15))
    del gray

    masked_count = 0
    for (x, y, pw, ph) in plates:
        if pw > img_w * 0.65 or ph > img_h * 0.35:
            continue
        pad_x = int(pw * 0.04)
        pad_y = int(ph * 0.06)
        if _pixelate_region(arr, x - pad_x, y - pad_y, pw + 2 * pad_x, ph + 2 * pad_y, block_divisor=8):
            masked_count += 1
    return masked_count, f"Plate Shield: {masked_count} region(s) masked"


def _redact_sensitive_text(arr):
    img_h, img_w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    result, status = _run_ocr_passes(gray, img_w, img_h)
    del gray

    if isinstance(result, list):
        return 0, f"OCR Redaction: {status}"

    masked_count = 0
    for (x, y, w_box, h_box) in result.get("line_boxes", []):
        pad_x = max(4, int(w_box * 0.10))
        pad_y = max(4, int(h_box * 0.18))
        if _pixelate_region(arr, x - pad_x, y - pad_y, w_box + 2 * pad_x, h_box + 2 * pad_y, block_divisor=7):
            masked_count += 1

    for token, (x, y, w_box, h_box) in result.get("tokens", []):
        if not _is_sensitive_text(token):
            continue
        pad_x = max(4, int(w_box * 0.12))
        pad_y = max(4, int(h_box * 0.20))
        if _pixelate_region(arr, x - pad_x, y - pad_y, w_box + 2 * pad_x, h_box + 2 * pad_y, block_divisor=7):
            masked_count += 1

    return masked_count, f"OCR Redaction: {masked_count} sensitive region(s) masked ({status})"


def scan_shield_sensors_with_status(image_path):
    """Returns (sensors, diagnostics) so callers can display why OCR/face detection found 0 items."""
    sensors = []
    idx = 1

    try:
        with Image.open(image_path) as opened_img:
            raw_img = ImageOps.exif_transpose(opened_img).convert("RGB")
        raw_img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        arr = np.array(raw_img, dtype=np.uint8)
        del raw_img
    except Exception as err:
        return [], {"error": f"Image open failed: {err}"}

    img_h, img_w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # 1. Faces
    faces = _detect_faces_multi(gray)
    for (x, y, fw, fh) in faces:
        sensors.append({
            "id": f"sensor_{idx}",
            "label": f"Face / Portrait #{idx}",
            "type": "face",
            "bbox": [x, y, fw, fh],
            "selected": True,
            "mask_mode": "pixelate",
            "sensitive": True,
        })
        idx += 1

    # 2. Plates
    if PLATE_CASCADE is not None:
        plates = PLATE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(36, 14))
        for (x, y, pw, ph) in plates:
            if pw > img_w * 0.65 or ph > img_h * 0.35:
                continue
            sensors.append({
                "id": f"sensor_{idx}",
                "label": f"License Plate #{idx}",
                "type": "plate",
                "bbox": [int(x), int(y), int(pw), int(ph)],
                "selected": True,
                "mask_mode": "pixelate",
                "sensitive": True,
            })
            idx += 1

    # 3. OCR tokens
    ocr_result, ocr_status = _run_ocr_passes(gray, img_w, img_h)
    tokens = ocr_result.get("tokens", []) if isinstance(ocr_result, dict) else []
    line_boxes = ocr_result.get("line_boxes", []) if isinstance(ocr_result, dict) else []

    for i, (x, y, bw, bh) in enumerate(line_boxes, start=1):
        sensors.append({
            "id": f"sensor_{idx}",
            "label": f"Sensitive Line #{i} ({bw}x{bh}px)",
            "type": "text_line",
            "bbox": [x, y, bw, bh],
            "selected": True,
            "mask_mode": "pixelate",
            "sensitive": True,
        })
        idx += 1

    for cleaned, bbox in tokens:
        bx, by, bw, bh = bbox
        is_sens = _is_sensitive_text(cleaned)
        sensors.append({
            "id": f"sensor_{idx}",
            "label": f"Text: '{cleaned[:24]}' ({bw}x{bh}px)",
            "type": "text",
            "bbox": [bx, by, bw, bh],
            "selected": is_sens,
            "mask_mode": "pixelate" if is_sens else "shield",
            "sensitive": is_sens,
        })
        idx += 1

    # 4. Contour fallback only if no OCR tokens were detected at all
    if not tokens:
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 17, 9
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (24, 5))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        added = 0
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 32 or bh < 12 or (bw > img_w * 0.94 and bh > img_h * 0.94):
                continue
            sensors.append({
                "id": f"sensor_{idx}",
                "label": f"Text / Data Block #{idx} ({bw}x{bh}px)",
                "type": "text_block",
                "bbox": [int(bx), int(by), int(bw), int(bh)],
                "selected": False,
                "mask_mode": "pixelate",
                "sensitive": False,
            })
            idx += 1
            added += 1
            if added >= 16:
                break
        del thresh, kernel, dilated

    del arr, gray
    gc.collect()
    return sensors, {
        "ocr_status": ocr_status,
        "faces_found": len(faces),
        "ocr_tokens_found": len(tokens),
        "sensitive_lines_found": len(line_boxes),
    }


def scan_shield_sensors(image_path):
    sensors, _ = scan_shield_sensors_with_status(image_path)
    return sensors


def apply_selected_sensors(arr, selected_sensors, noise_scale_factor=1.0):
    if not selected_sensors:
        return 0
    applied = 0
    for item in selected_sensors:
        if not isinstance(item, dict) or not item.get("selected", True):
            continue
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, bw, bh = [int(v) for v in bbox]
        mode = item.get("mask_mode", "shield")
        if mode == "blur":
            ok = _blur_region(arr, x, y, bw, bh, ksize=35)
        elif mode == "pixelate":
            ok = _pixelate_region(arr, x, y, bw, bh, block_divisor=8)
        else:
            ok = _apply_frequency_perturbation(arr, x, y, bw, bh, scale_factor=noise_scale_factor)
        if ok:
            applied += 1
    return applied


def apply_nulltracex_shield(
    image_path,
    output_path,
    mode="global",
    noise_scale_factor=1.0,
    ocr_redaction=False,
    plate_privacy=False,
    selected_sensors=None,
):
    with Image.open(image_path) as opened_img:
        raw_img = ImageOps.exif_transpose(opened_img).convert("RGB")

    raw_img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    original_array = np.array(raw_img, dtype=np.uint8)
    del raw_img

    shielded_array = original_array.copy()
    h, w, c = original_array.shape
    summary_parts = []
    faces_masked = 0
    plates_masked = 0
    ocr_masked = 0
    user_sensors_masked = 0
    plate_note = "Plate Shield: disabled"
    ocr_note = "OCR Redaction: disabled"

    if mode == "targeted":
        try:
            gray = cv2.cvtColor(original_array, cv2.COLOR_RGB2GRAY)
            faces = _detect_faces_multi(gray)
            del gray
            for (x, y, fw, fh) in faces:
                pixelated = _pixelate_region(shielded_array, x, y, fw, fh, block_divisor=10)
                perturbed = _apply_frequency_perturbation(
                    shielded_array, x, y, fw, fh, scale_factor=noise_scale_factor
                )
                if pixelated or perturbed:
                    faces_masked += 1
            summary_parts.append(f"Targeted Redaction: {faces_masked} face(s) masked")
        except Exception as cv_err:
            noise = np.random.normal(loc=0.0, scale=10.0 * noise_scale_factor, size=(h, w, c)).astype(np.float32)
            shielded_array = np.clip(shielded_array.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            del noise
            summary_parts.append(f"Targeted Fallback: Adversarial Noise Applied ({cv_err})")
    else:
        img_float = shielded_array.astype(np.float32)
        fine_noise = np.random.normal(loc=0.0, scale=10.0 * noise_scale_factor, size=(h, w, c)).astype(np.float32)
        img_float += fine_noise
        del fine_noise

        coarse_small = np.random.normal(
            loc=0.0, scale=8.0 * noise_scale_factor, size=(max(1, h // 4), max(1, w // 4), c)
        ).astype(np.float32)
        coarse_noise = cv2.resize(coarse_small, (w, h), interpolation=cv2.INTER_LINEAR)
        del coarse_small

        img_float += coarse_noise
        del coarse_noise

        shielded_array = np.clip(img_float, 0, 255).astype(np.uint8)
        del img_float
        summary_parts.append("Global Adversarial Noise Shield Applied")

    if plate_privacy:
        plates_masked, plate_note = _mask_license_plates(shielded_array)
        summary_parts.append(plate_note)

    if ocr_redaction:
        ocr_masked, ocr_note = _redact_sensitive_text(shielded_array)
        summary_parts.append(ocr_note)

    if selected_sensors:
        user_sensors_masked = apply_selected_sensors(
            shielded_array, selected_sensors, noise_scale_factor=noise_scale_factor
        )
        summary_parts.append(f"User Sensor Selection: {user_sensors_masked} region(s) masked")

    psnr_score = calculate_psnr(original_array, shielded_array)
    del original_array

    shielded_img = Image.fromarray(shielded_array, mode="RGB")
    del shielded_array
    shielded_img.save(output_path, "JPEG", quality=92, optimize=True)

    exif_stripped = len(shielded_img.getexif()) == 0
    shielded_img.close()
    gc.collect()
    summary_parts.append(f"EXIF Stripped: {'Yes' if exif_stripped else 'No'}")

    verification_meta = {
        "mode": mode,
        "faces_masked": faces_masked,
        "plates_masked": plates_masked,
        "ocr_masked": ocr_masked,
        "user_sensors_masked": user_sensors_masked,
        "exif_stripped": exif_stripped,
        "plate_status": plate_note,
        "ocr_status": ocr_note,
        "rss_mb_after": get_process_rss_mb(),
    }
    return psnr_score, " | ".join(summary_parts), verification_meta