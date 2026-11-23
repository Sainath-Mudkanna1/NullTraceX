import gc
import os
import re
import cv2
import numpy as np
from PIL import Image

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False


RSS_SOFT_LIMIT_MB = 380.0
MAX_OCR_DIMENSION = 960

SENSITIVE_PATTERNS = [
    re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?\d{10}\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    re.compile(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b"),
    re.compile(r"\b(?:REF|ID|DOC|ACCT|POLICY)[-:\s#]*[A-Z0-9-]{4,}\b", re.IGNORECASE),
]

SENSITIVE_KEYWORDS = {
    "DOB", "YOB", "ID", "NO", "NUMBER", "CARD", "LICENSE", "LICENCE",
    "ADDRESS", "REF", "REFERENCE", "SYNTHETIC", "RECORD", "STATUS"
}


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


def _pixelate_region(arr, x, y, w_box, h_box, block_divisor=9):
    """Applies heavy block pixelation to a padded bounding box inside arr."""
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


def _apply_frequency_perturbation(arr, x, y, w_box, h_box, scale_factor=1.0):
    """Applies high-frequency checkerboard/gradient micro-perturbation inside a target box."""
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


def _mask_license_plates(arr):
    """Detects candidate license plates and pixelates them. Returns (masked_count, status_note)."""
    cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"
    if not os.path.exists(cascade_path):
        return 0, "Plate Shield: cascade unavailable (0 masked)"

    plate_cascade = cv2.CascadeClassifier(cascade_path)
    if plate_cascade.empty():
        return 0, "Plate Shield: cascade failed to load (0 masked)"

    img_h, img_w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 15))
    del gray

    masked_count = 0
    for (x, y, pw, ph) in plates:
        # Guard against oversized false-positive boxes that spill into adjacent cards
        if pw > img_w * 0.65 or ph > img_h * 0.35:
            continue
        pad_x = int(pw * 0.04)
        pad_y = int(ph * 0.06)
        if _pixelate_region(arr, x - pad_x, y - pad_y, pw + 2 * pad_x, ph + 2 * pad_y, block_divisor=8):
            masked_count += 1

    return masked_count, f"Plate Shield: {masked_count} region(s) masked"


def _is_sensitive_token(text):
    cleaned = text.strip()
    if len(cleaned) < 2:
        return False
    upper = cleaned.upper()
    if upper in SENSITIVE_KEYWORDS:
        return True
    return any(pattern.search(cleaned) or pattern.search(upper) for pattern in SENSITIVE_PATTERNS)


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
        scale = min(1.0, MAX_OCR_DIMENSION / float(max(orig_w, orig_h)))
        work_w = max(1, int(orig_w * scale))
        work_h = max(1, int(orig_h * scale))

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        del gray, clahe

        ocr_view = (
            cv2.resize(enhanced, (work_w, work_h), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else enhanced
        )
        if scale < 1.0:
            del enhanced

        data = pytesseract.image_to_data(
            ocr_view,
            output_type=pytesseract.Output.DICT,
            config="--oem 1 --psm 6",
        )

        inv_x = orig_w / float(work_w)
        inv_y = orig_h / float(work_h)
        masked_count = 0
        n_boxes = len(data.get("text", []))

        for i in range(n_boxes):
            token = data["text"][i]
            if not _is_sensitive_token(token):
                continue

            x = int(data["left"][i] * inv_x)
            y = int(data["top"][i] * inv_y)
            w_box = int(data["width"][i] * inv_x)
            h_box = int(data["height"][i] * inv_y)

            pad_x = max(4, int(w_box * 0.12))
            pad_y = max(4, int(h_box * 0.20))
            if _pixelate_region(arr, x - pad_x, y - pad_y, w_box + 2 * pad_x, h_box + 2 * pad_y, block_divisor=7):
                masked_count += 1

        return masked_count, f"OCR Redaction: {masked_count} sensitive region(s) masked"
    except Exception as ocr_err:
        return 0, f"OCR Redaction skipped ({type(ocr_err).__name__}: {ocr_err})"
    finally:
        if ocr_view is not None:
            del ocr_view
        gc.collect()


def apply_nulltracex_shield(
    image_path,
    output_path,
    mode="global",
    noise_scale_factor=1.0,
    ocr_redaction=False,
    plate_privacy=False,
):
    """
    NullTraceX Dual-Engine Processing Suite tuned for constrained 512MB RAM hosts.
    Returns (psnr_score, metrics_summary, verification_meta).
    """
    with Image.open(image_path) as opened_img:
        raw_img = opened_img.convert("RGB")

    raw_img.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    original_array = np.array(raw_img, dtype=np.uint8)
    del raw_img

    shielded_array = original_array.copy()
    h, w, c = original_array.shape
    summary_parts = []
    faces_masked = 0
    plates_masked = 0
    ocr_masked = 0
    plate_note = "Plate Shield: disabled"
    ocr_note = "OCR Redaction: disabled"

    if mode == "targeted":
        try:
            gray = cv2.cvtColor(original_array, cv2.COLOR_RGB2GRAY)
            face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            face_cascade = cv2.CascadeClassifier(face_cascade_path)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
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
        "exif_stripped": exif_stripped,
        "plate_status": plate_note,
        "ocr_status": ocr_note,
        "rss_mb_after": get_process_rss_mb(),
    }
    return psnr_score, " | ".join(summary_parts), verification_meta