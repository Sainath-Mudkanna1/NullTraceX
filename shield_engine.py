import gc
import os
import re
import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pytesseract
    from pytesseract import Output as TesseractOutput
    HAS_TESSERACT = True
except ImportError:
    pytesseract = None
    TesseractOutput = None
    HAS_TESSERACT = False


RSS_SOFT_LIMIT_MB = 380.0
MAX_OCR_DIMENSION = 1100
OCR_MIN_CONFIDENCE = 55.0
OCR_TIMEOUT_SECONDS = 12
MAX_FALLBACK_BLOCKS = 12

_JUNK_TEXT_RE = re.compile(r"^[^A-Za-z0-9]+$")
_PLATE_STRICT_RE = re.compile(r"\b[A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{4}\b")

SENSITIVE_PATTERNS = [
    re.compile(r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)"),
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    re.compile(r"(?<!\d)(?:\+?91[\s\-.]?)?0?[6-9]\d{4}[\s\-.]?\d{5}(?!\d)"),
    re.compile(r"(?<!\d)(?:\+?91[\s\-.]?)?0?[6-9]\d{2}[\s\-.]?\d{3}[\s\-.]?\d{4}(?!\d)"),
    re.compile(r"\+\d{1,3}[\s\-.]?\(?\d{1,4}\)?(?:[\s\-.]?\d{2,4}){2,3}"),
    re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b"),
    re.compile(r"\b(?:REF|ID|DOC|ACCT|POLICY|PAN|IFSC|DL|UID)[-:\s#]*[A-Z0-9-]{4,}\b", re.IGNORECASE),
    _PLATE_STRICT_RE,
]

SENSITIVE_KEYWORDS = {
    "DOB", "YOB", "AADHAAR", "AADHAR", "UID", "PAN", "IFSC", "PASSPORT",
    "LICENSE", "LICENCE", "ACCOUNT", "POLICY", "CARD", "ADDRESS", "PINCODE",
}


def _load_cascade(filename):
    cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if not cascade_dir:
        return None
    path = os.path.join(cascade_dir, filename)
    if not os.path.exists(path):
        return None
    cascade = cv2.CascadeClassifier(path)
    return None if cascade.empty() else cascade


FACE_CASCADE = _load_cascade("haarcascade_frontalface_default.xml")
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
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return round(float(psnr), 2)


def _clamp_box(x, y, w_box, h_box, img_w, img_h):
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(img_w, int(x + w_box))
    y2 = min(img_h, int(y + h_box))
    return x1, y1, x2, y2


def _pixelate_region(arr, x, y, w_box, h_box, block_divisor=9):
    """Applies heavy block pixelation to a padded bounding box inside arr."""
    h, w, _ = arr.shape
    x1, y1, x2, y2 = _clamp_box(x, y, w_box, h_box, w, h)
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
    """Applies Gaussian blur inside a bounding box inside arr."""
    h, w, _ = arr.shape
    x1, y1, x2, y2 = _clamp_box(x, y, w_box, h_box, w, h)
    if x2 <= x1 or y2 <= y1:
        return False

    k = max(3, int(ksize) | 1)
    roi = arr[y1:y2, x1:x2]
    arr[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    del roi
    return True


def _apply_frequency_perturbation(arr, x, y, w_box, h_box, scale_factor=1.0):
    """Applies high-frequency checkerboard/gradient micro-perturbation inside a target box."""
    h, w, c = arr.shape
    x1, y1, x2, y2 = _clamp_box(x, y, w_box, h_box, w, h)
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


def _is_valid_ocr_token(text, conf):
    if conf < OCR_MIN_CONFIDENCE:
        return False
    cleaned = (text or "").strip()
    if len(cleaned) < 2 or _JUNK_TEXT_RE.match(cleaned):
        return False
    alnum = "".join(ch for ch in cleaned if ch.isalnum())
    if not alnum:
        return False
    if len(alnum) <= 2 and not any(ch.isdigit() for ch in alnum):
        return False
    if len(alnum) <= 5 and not any(ch.isdigit() for ch in alnum) and not re.search(r"[AEIOUaeiou]", alnum):
        return False
    return True


def _is_sensitive_token(text):
    cleaned = (text or "").strip()
    if len(cleaned) < 3 or _JUNK_TEXT_RE.match(cleaned):
        return False
    upper = cleaned.upper()
    if upper in SENSITIVE_KEYWORDS:
        return True
    return any(pattern.search(cleaned) or pattern.search(upper) for pattern in SENSITIVE_PATTERNS)


def _prepare_ocr_view(gray, img_w, img_h):
    scale = min(1.0, MAX_OCR_DIMENSION / float(max(img_w, img_h)))
    work_w = max(1, int(img_w * scale))
    work_h = max(1, int(img_h * scale))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    del clahe
    if scale < 1.0:
        ocr_view = cv2.resize(enhanced, (work_w, work_h), interpolation=cv2.INTER_AREA)
        del enhanced
    else:
        ocr_view = enhanced
    return ocr_view, work_w, work_h


def _mask_license_plates(arr):
    """Detects candidate license plates and pixelates them. Returns (masked_count, status_note)."""
    if PLATE_CASCADE is None:
        return 0, "Plate Shield: cascade unavailable (0 masked)"

    img_h, img_w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    plates = PLATE_CASCADE.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(48, 16))
    del gray

    masked_count = 0
    for (x, y, pw, ph) in plates:
        if pw > img_w * 0.65 or ph > img_h * 0.35:
            continue
        aspect = pw / float(max(1, ph))
        if aspect < 1.5 or aspect > 7.5:
            continue
        pad_x = int(pw * 0.05)
        pad_y = int(ph * 0.08)
        if _pixelate_region(arr, x - pad_x, y - pad_y, pw + 2 * pad_x, ph + 2 * pad_y, block_divisor=8):
            masked_count += 1

    return masked_count, f"Plate Shield: {masked_count} region(s) masked"


def _redact_sensitive_text(arr):
    """Runs OCR if available and within RSS budget, filters sensitive tokens, and masks boxes."""
    if not HAS_TESSERACT:
        return 0, "OCR Redaction: pytesseract not installed (0 auto-redacted)"

    rss_now = get_process_rss_mb()
    if rss_now > RSS_SOFT_LIMIT_MB:
        return 0, f"OCR Redaction skipped under 512MB RAM guard (RSS {rss_now:.0f} MB)"

    ocr_view = None
    try:
        orig_h, orig_w, _ = arr.shape
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        ocr_view, work_w, work_h = _prepare_ocr_view(gray, orig_w, orig_h)
        del gray

        data = pytesseract.image_to_data(
            ocr_view,
            output_type=TesseractOutput.DICT,
            config="--oem 3 --psm 11",
            timeout=OCR_TIMEOUT_SECONDS,
        )

        inv_x = orig_w / float(work_w)
        inv_y = orig_h / float(work_h)
        masked_count = 0
        n_boxes = len(data.get("text", []))

        for i in range(n_boxes):
            token = data["text"][i]
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError, KeyError):
                conf = -1.0
            if not _is_valid_ocr_token(token, conf) or not _is_sensitive_token(token):
                continue

            x = int(data["left"][i] * inv_x)
            y = int(data["top"][i] * inv_y)
            w_box = int(data["width"][i] * inv_x)
            h_box = int(data["height"][i] * inv_y)

            pad_x = max(4, int(w_box * 0.14))
            pad_y = max(4, int(h_box * 0.22))
            if _pixelate_region(arr, x - pad_x, y - pad_y, w_box + 2 * pad_x, h_box + 2 * pad_y, block_divisor=7):
                masked_count += 1

        return masked_count, f"OCR Redaction: {masked_count} sensitive region(s) masked"
    except Exception as ocr_err:
        return 0, f"OCR Redaction skipped ({type(ocr_err).__name__}: {ocr_err})"
    finally:
        if ocr_view is not None:
            del ocr_view
        gc.collect()


def scan_shield_sensors(image_path):
    """
    Scans a single image across faces, license plates, and high-confidence text/PII regions.
    """
    sensors = []
    idx = 1

    try:
        with Image.open(image_path) as opened_img:
            raw_img = ImageOps.exif_transpose(opened_img).convert("RGB")
        raw_img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        arr = np.array(raw_img, dtype=np.uint8)
        del raw_img
    except Exception:
        return []

    img_h, img_w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # 1. Face sensor scan
    if FACE_CASCADE is not None:
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.12, minNeighbors=4, minSize=(28, 28)
        )
        for (x, y, fw, fh) in faces:
            sensors.append({
                "id": f"sensor_{idx}",
                "label": f"Face / Portrait #{idx}",
                "type": "face",
                "bbox": [int(x), int(y), int(fw), int(fh)],
                "selected": True,
                "mask_mode": "shield",
                "sensitive": True,
            })
            idx += 1

    # 2. License plate sensor scan
    if PLATE_CASCADE is not None:
        plates = PLATE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.12, minNeighbors=5, minSize=(48, 16)
        )
        for (x, y, pw, ph) in plates:
            if pw > img_w * 0.65 or ph > img_h * 0.35:
                continue
            aspect = pw / float(max(1, ph))
            if aspect < 1.5 or aspect > 7.5:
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

    # 3. High-precision OCR token scan (only keeps valid tokens; auto-selects PII)
    ocr_tokens_found = 0
    rss_now = get_process_rss_mb()
    if HAS_TESSERACT and rss_now <= RSS_SOFT_LIMIT_MB:
        ocr_view = None
        try:
            ocr_view, work_w, work_h = _prepare_ocr_view(gray, img_w, img_h)
            data = pytesseract.image_to_data(
                ocr_view,
                output_type=TesseractOutput.DICT,
                config="--oem 3 --psm 11",
                timeout=OCR_TIMEOUT_SECONDS,
            )
            inv_x = img_w / float(work_w)
            inv_y = img_h / float(work_h)

            for i, token in enumerate(data.get("text", [])):
                try:
                    conf = float(data["conf"][i])
                except (TypeError, ValueError, KeyError):
                    conf = -1.0
                if not _is_valid_ocr_token(token, conf):
                    continue
                cleaned = token.strip()
                bx = int(data["left"][i] * inv_x)
                by = int(data["top"][i] * inv_y)
                bw = int(data["width"][i] * inv_x)
                bh = int(data["height"][i] * inv_y)
                if bw < 18 or bh < 10:
                    continue
                is_sens = _is_sensitive_token(cleaned)
                sensors.append({
                    "id": f"sensor_{idx}",
                    "label": f"Text: '{cleaned[:24]}' ({bw}x{bh}px)",
                    "type": "text",
                    "bbox": [max(0, bx), max(0, by), min(img_w - max(0, bx), bw), min(img_h - max(0, by), bh)],
                    "selected": is_sens,
                    "mask_mode": "pixelate" if is_sens else "shield",
                    "sensitive": is_sens,
                    "confidence": round(conf, 1),
                })
                idx += 1
                ocr_tokens_found += 1
        except Exception:
            ocr_tokens_found = 0
        finally:
            if ocr_view is not None:
                del ocr_view

    # 4. Fallback contour scan only when OCR found nothing and no faces/plates were found
    if ocr_tokens_found == 0 and not sensors:
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 17, 10
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (28, 6))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if bw < 40 or bh < 14 or area > (img_w * img_h * 0.12):
                continue
            aspect = bw / float(max(1, bh))
            if aspect < 2.0 or aspect > 18.0:
                continue
            candidates.append((area, bx, by, bw, bh))

        candidates.sort(reverse=True)
        for area, bx, by, bw, bh in candidates[:MAX_FALLBACK_BLOCKS]:
            sensors.append({
                "id": f"sensor_{idx}",
                "label": f"Text / Data Block #{idx} ({bw}x{bh}px)",
                "type": "text_block",
                "bbox": [max(0, bx), max(0, by), min(img_w - max(0, bx), bw), min(img_h - max(0, by), bh)],
                "selected": False,
                "mask_mode": "shield",
                "sensitive": False,
            })
            idx += 1
        del thresh, kernel, dilated

    del arr, gray
    gc.collect()
    return sensors


def apply_selected_sensors(arr, selected_sensors, noise_scale_factor=1.0):
    """
    Applies user-selected sensor masks ('shield', 'pixelate', or 'blur') onto arr.
    Returns count of applied sensor regions.
    """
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
    """
    NullTraceX Dual-Engine Processing Suite tuned for constrained 512MB RAM hosts.
    Returns (psnr_score, metrics_summary, verification_meta).
    """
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
            faces = (
                FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(30, 30))
                if FACE_CASCADE is not None
                else []
            )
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