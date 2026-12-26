import gc
import hashlib
import os
import re
import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pytesseract
    HAS_TESSERACT = True
except ImportError:
    pytesseract = None
    HAS_TESSERACT = False

try:
    from skimage.metrics import structural_similarity as _calc_ssim
    HAS_SSIM = True
except ImportError:
    _calc_ssim = None
    HAS_SSIM = False


RSS_SOFT_LIMIT_MB = 380.0
MAX_OCR_DIMENSION = 960
OCR_TIMEOUT_SECONDS = 12

SENSITIVE_PATTERNS = [
    re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?\d{10}\b"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b"),
    re.compile(r"\b(?:REF|ID|DOC|ACCT|POLICY)[-:\s#]*[A-Z0-9-]{4,}\b", re.IGNORECASE),
]

SENSITIVE_KEYWORDS = {
    "DOB", "YOB", "ID", "NO", "NUMBER", "CARD", "LICENSE", "LICENCE",
    "ADDRESS", "REF", "REFERENCE", "SYNTHETIC", "RECORD", "STATUS",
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
    psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    return round(float(psnr), 2)


def calculate_ssim(original_array, shielded_array):
    if not HAS_SSIM or _calc_ssim is None:
        return None
    try:
        score = _calc_ssim(original_array, shielded_array, channel_axis=-1, data_range=255)
        return round(float(score), 4)
    except Exception:
        return None


def _sha256_bytes(data_bytes):
    return hashlib.sha256(data_bytes).hexdigest()


def _inspect_exif_gps(pil_img):
    try:
        exif = pil_img.getexif()
        if not exif:
            return False, False
        has_exif = len(exif) > 0
        gps_ifd = exif.get_ifd(0x8825) if hasattr(exif, "get_ifd") else {}
        has_gps = bool(gps_ifd) or (34853 in exif)
        return has_exif, has_gps
    except Exception:
        return False, False


def _iou(box_a, box_b):
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / float(max(1, union))


def _overlaps_any(box, reference_boxes, iou_thresh=0.35):
    if not reference_boxes:
        return False
    return any(_iou(box, ref) >= iou_thresh for ref in reference_boxes)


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


def _blur_region(arr, x, y, w_box, h_box, ksize=35):
    """Applies Gaussian blur inside a bounding box inside arr."""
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


def _mask_license_plates(arr, skip_boxes=None):
    """Detects candidate license plates and pixelates them. Returns (masked_count, status_note)."""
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
        box = [x - pad_x, y - pad_y, pw + 2 * pad_x, ph + 2 * pad_y]
        if _overlaps_any(box, skip_boxes):
            continue
        if _pixelate_region(arr, box[0], box[1], box[2], box[3], block_divisor=8):
            masked_count += 1

    return masked_count, f"Plate Shield: {masked_count} region(s) masked"


def _is_sensitive_token(text):
    cleaned = (text or "").strip()
    if len(cleaned) < 2:
        return False
    upper = cleaned.upper()
    tokens = set(re.findall(r"[A-Z0-9]+", upper))
    if tokens & SENSITIVE_KEYWORDS:
        return True
    return any(pattern.search(cleaned) or pattern.search(upper) for pattern in SENSITIVE_PATTERNS)


def _redact_sensitive_text(arr, skip_boxes=None):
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
            timeout=OCR_TIMEOUT_SECONDS,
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
            box = [x - pad_x, y - pad_y, w_box + 2 * pad_x, h_box + 2 * pad_y]
            if _overlaps_any(box, skip_boxes):
                continue
            if _pixelate_region(arr, box[0], box[1], box[2], box[3], block_divisor=7):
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
    Scans a single image across faces, license plates, and text/data regions
    with higher recall so all candidate sensors can be presented in order for user selection.
    """
    sensors = []
    idx = 1

    try:
        with Image.open(image_path) as opened_img:
            raw_img = ImageOps.exif_transpose(opened_img).convert("RGB")
        raw_img.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        arr = np.array(raw_img, dtype=np.uint8)
        del raw_img
    except Exception:
        return []

    img_h, img_w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # 1. Face sensor scan
    if FACE_CASCADE is not None:
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24)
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
            gray, scaleFactor=1.1, minNeighbors=3, minSize=(36, 14)
        )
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

    # 3. OCR token scan
    ocr_boxes_added = False
    rss_now = get_process_rss_mb()
    if HAS_TESSERACT and rss_now <= RSS_SOFT_LIMIT_MB:
        ocr_view = None
        try:
            scale = min(1.0, MAX_OCR_DIMENSION / float(max(img_w, img_h)))
            work_w = max(1, int(img_w * scale))
            work_h = max(1, int(img_h * scale))
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            del clahe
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
                timeout=OCR_TIMEOUT_SECONDS,
            )
            inv_x = img_w / float(work_w)
            inv_y = img_h / float(work_h)

            for i, token in enumerate(data.get("text", [])):
                cleaned = (token or "").strip()
                if len(cleaned) < 2:
                    continue
                bx = int(data["left"][i] * inv_x)
                by = int(data["top"][i] * inv_y)
                bw = int(data["width"][i] * inv_x)
                bh = int(data["height"][i] * inv_y)
                if bw < 16 or bh < 8:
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
                })
                idx += 1
                ocr_boxes_added = True
        except Exception:
            ocr_boxes_added = False
        finally:
            if ocr_view is not None:
                del ocr_view

    # 4. Fallback contour text/data scan
    if not ocr_boxes_added:
        upscaled = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        thresh = cv2.adaptiveThreshold(
            upscaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (22, 5))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            ux, uy, uw, uh = cv2.boundingRect(cnt)
            bx, by, bw, bh = int(ux / 1.5), int(uy / 1.5), int(uw / 1.5), int(uh / 1.5)
            if bw < 26 or bh < 10 or (bw > img_w * 0.94 and bh > img_h * 0.94):
                continue
            sensors.append({
                "id": f"sensor_{idx}",
                "label": f"Text / Data Block #{idx} ({bw}x{bh}px)",
                "type": "text_block",
                "bbox": [max(0, bx), max(0, by), min(img_w - max(0, bx), bw), min(img_h - max(0, by), bh)],
                "selected": True,
                "mask_mode": "shield",
                "sensitive": True,
            })
            idx += 1
        del upscaled, thresh, kernel, dilated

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
        had_exif, had_gps = _inspect_exif_gps(opened_img)
        raw_img = ImageOps.exif_transpose(opened_img).convert("RGB")

    raw_img.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
    original_array = np.array(raw_img, dtype=np.uint8)
    input_sha256 = _sha256_bytes(original_array.tobytes())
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

    user_boxes = [
        [int(v) for v in s["bbox"]]
        for s in (selected_sensors or [])
        if isinstance(s, dict) and s.get("selected", True) and isinstance(s.get("bbox"), (list, tuple)) and len(s["bbox"]) == 4
    ]

    if mode == "targeted":
        try:
            if FACE_CASCADE is None:
                raise RuntimeError("Face cascade unavailable")
            gray = cv2.cvtColor(original_array, cv2.COLOR_RGB2GRAY)
            faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            del gray

            for (x, y, fw, fh) in faces:
                box = [int(x), int(y), int(fw), int(fh)]
                if _overlaps_any(box, user_boxes):
                    continue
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
        plates_masked, plate_note = _mask_license_plates(shielded_array, skip_boxes=user_boxes)
        summary_parts.append(plate_note)

    if ocr_redaction:
        ocr_masked, ocr_note = _redact_sensitive_text(shielded_array, skip_boxes=user_boxes)
        summary_parts.append(ocr_note)

    if selected_sensors:
        user_sensors_masked = apply_selected_sensors(
            shielded_array, selected_sensors, noise_scale_factor=noise_scale_factor
        )
        summary_parts.append(f"User Sensor Selection: {user_sensors_masked} region(s) masked")

    psnr_score = calculate_psnr(original_array, shielded_array)
    ssim_score = calculate_ssim(original_array, shielded_array)
    output_sha256 = _sha256_bytes(shielded_array.tobytes())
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
        "had_exif": had_exif,
        "had_gps": had_gps,
        "exif_stripped": exif_stripped,
        "psnr_db": psnr_score,
        "ssim": ssim_score,
        "input_sha256": input_sha256,
        "output_sha256": output_sha256,
        "plate_status": plate_note,
        "ocr_status": ocr_note,
        "rss_mb_after": get_process_rss_mb(),
    }
    return psnr_score, " | ".join(summary_parts), verification_meta