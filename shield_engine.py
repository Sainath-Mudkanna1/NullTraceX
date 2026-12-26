import gc
import hashlib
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

try:
    from skimage.metrics import structural_similarity as _calc_ssim
    HAS_SSIM = True
except ImportError:
    _calc_ssim = None
    HAS_SSIM = False

RSS_SOFT_LIMIT_MB = 380.0
MAX_OCR_DIMENSION = 1280
OCR_MIN_CONFIDENCE = 40.0
OCR_TIMEOUT_SECONDS = 12
MAX_FALLBACK_BLOCKS = 16

_JUNK_TEXT_RE = re.compile(r"^[^A-Za-z0-9]+$")
_PLATE_STRICT_RE = re.compile(r"\b[A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{4}\b")
_PLATE_OCR_RE = re.compile(
    r"\b[A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{0,3}[\s\-]?\d{1,4}\b",
    re.IGNORECASE,
)

SENSITIVE_PATTERNS = [
    re.compile(r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)"),
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    re.compile(r"(?<!\d)(?:\+?91[\s\-.]?)?0?[6-9]\d{4}[\s\-.]?\d{5}(?!\d)"),
    re.compile(r"(?<!\d)(?:\+?91[\s\-.]?)?0?[6-9]\d{2}[\s\-.]?\d{3}[\s\-.]?\d{4}(?!\d)"),
    re.compile(r"\+\d{1,3}[\s\-.]?\(?\d{1,4}\)?(?:[\s\-.]?\d{2,4}){2,3}"),
    re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b"),
    re.compile(r"\b(?:REF|ID|DOC|ACCT|POLICY|PAN|IFSC|DL|UID|PASS)[-:\s#]*[A-Z0-9-]{3,}\b", re.IGNORECASE),
    _PLATE_STRICT_RE,
]

SENSITIVE_KEYWORDS = {
    "DOB", "YOB", "AADHAAR", "AADHAR", "UID", "PAN", "IFSC", "PASSPORT",
    "LICENSE", "LICENCE", "ACCOUNT", "POLICY", "CARD", "ADDRESS", "PINCODE",
    "NAME", "PASS", "VISITOR", "ID",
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
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return 0.0


def calculate_psnr(original_array, shielded_array):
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


def _clamp_box(x, y, w_box, h_box, img_w, img_h):
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(img_w, int(x + w_box))
    y2 = min(img_h, int(y + h_box))
    return x1, y1, x2, y2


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


def _overlaps_any(box, reference_boxes, iou_thresh=0.30):
    if not reference_boxes:
        return False
    bx1, by1, bw, bh = box
    bx2, by2 = bx1 + bw, by1 + bh
    area = max(1, bw * bh)
    for ref in reference_boxes:
        if _iou(box, ref) >= iou_thresh:
            return True
        rx1, ry1, rw, rh = ref
        rx2, ry2 = rx1 + rw, ry1 + rh
        ix1, iy1 = max(bx1, rx1), max(by1, ry1)
        ix2, iy2 = min(bx2, rx2), min(by2, ry2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            if (inter / float(area)) >= 0.55:
                return True
    return False


def _dedupe_boxes(boxes, iou_thresh=0.45):
    kept = []
    for b in boxes:
        if any(_iou(b, k) >= iou_thresh for k in kept):
            continue
        kept.append(b)
    return kept


def _pixelate_region(arr, x, y, w_box, h_box, block_divisor=8):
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
    h, w, _ = arr.shape
    x1, y1, x2, y2 = _clamp_box(x, y, w_box, h_box, w, h)
    if x2 <= x1 or y2 <= y1:
        return False
    k = max(3, int(ksize) | 1)
    arr[y1:y2, x1:x2] = cv2.GaussianBlur(arr[y1:y2, x1:x2], (k, k), 0)
    return True


def blur_all_text_boxes(
    img_rgb,
    boxes,
    pad=18,
    ksize=(51, 51),
    sigma=25,
    box_format="xywh",
):
    """
    Blur all text boxes cleanly in RGB space without full-image blur overhead.
    box_format: "xywh" ([x, y, w, h]), "xyxy" ((x1, y1, x2, y2)), or "poly".
    """
    if img_rgb is None or img_rgb.size == 0 or not boxes:
        return img_rgb

    h, w = img_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for box in boxes:
        if not box or len(box) < 4:
            continue
        if box_format == "xywh":
            x, y, bw, bh = [int(v) for v in box[:4]]
            x1, y1, x2, y2 = x, y, x + bw, y + bh
        elif box_format == "xyxy":
            x1, y1, x2, y2 = [int(v) for v in box[:4]]
        else:
            pts = np.array(box, dtype=np.int32).reshape(-1, 2)
            x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
            x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    if not np.any(mask):
        return img_rgb

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15))
    mask = cv2.dilate(mask, kernel, iterations=1)

    # Blur only the bounding ROI of the mask to protect Render RSS memory
    ys, xs = np.where(mask == 255)
    rx1, rx2 = max(0, int(xs.min()) - 25), min(w, int(xs.max()) + 26)
    ry1, ry2 = max(0, int(ys.min()) - 25), min(h, int(ys.max()) + 26)

    kx = max(3, int(ksize[0]) | 1)
    ky = max(3, int(ksize[1]) | 1)
    roi = img_rgb[ry1:ry2, rx1:rx2]
    roi_blur = cv2.GaussianBlur(roi, (kx, ky), sigma)
    roi_mask = (mask[ry1:ry2, rx1:rx2, None] == 255)
    img_rgb[ry1:ry2, rx1:rx2] = np.where(roi_mask, roi_blur, roi)
    del mask, kernel, roi, roi_blur, roi_mask
    return img_rgb


def _apply_frequency_perturbation(arr, x, y, w_box, h_box, scale_factor=1.0):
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
    if len(alnum) <= 4 and not any(ch.isdigit() for ch in alnum) and not re.search(r"[AEIOUaeiou]", alnum):
        return False
    return True


def _is_sensitive_token(text):
    cleaned = (text or "").strip()
    if len(cleaned) < 2 or _JUNK_TEXT_RE.match(cleaned):
        return False
    upper = cleaned.upper()
    if upper in SENSITIVE_KEYWORDS:
        return True
    if any(ch.isdigit() for ch in cleaned) and len(cleaned) >= 4:
        return True
    return any(pattern.search(cleaned) or pattern.search(upper) for pattern in SENSITIVE_PATTERNS)


def _prepare_ocr_view(gray, img_w, img_h):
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
    return ocr_view, work_w, work_h


def _ocr_plate_boxes(gray, img_w, img_h):
    if not HAS_TESSERACT or get_process_rss_mb() > RSS_SOFT_LIMIT_MB:
        return []
    ocr_view = None
    try:
        ocr_view, work_w, work_h = _prepare_ocr_view(gray, img_w, img_h)
        data = pytesseract.image_to_data(
            ocr_view,
            output_type=TesseractOutput.DICT,
            config="--oem 3 --psm 6",
            timeout=OCR_TIMEOUT_SECONDS,
        )
    except Exception:
        return []
    finally:
        if ocr_view is not None:
            del ocr_view
    inv_x = img_w / float(max(1, work_w))
    inv_y = img_h / float(max(1, work_h))
    lines = {}
    for i, raw in enumerate(data.get("text", [])):
        txt = (raw or "").strip()
        if not txt:
            continue
        key = (
            data.get("block_num", [0] * (i + 1))[i],
            data.get("line_num", [0] * (i + 1))[i],
        )
        lines.setdefault(key, []).append((
            txt,
            int(data["left"][i] * inv_x),
            int(data["top"][i] * inv_y),
            int(data["width"][i] * inv_x),
            int(data["height"][i] * inv_y),
        ))
    boxes = []
    for tokens in lines.values():
        joined = re.sub(r"\s+", " ", " ".join(t for t, *_ in tokens)).strip()
        upper = joined.upper()
        if _PLATE_OCR_RE.search(upper) or ("MH" in upper and "0000" in upper):
            x1 = min(x for _, x, _, _, _ in tokens)
            y1 = min(y for _, _, y, _, _ in tokens)
            x2 = max(x + w for _, x, _, w, _ in tokens)
            y2 = max(y + h for _, _, y, _, h in tokens)
            pad_x = max(8, int((x2 - x1) * 0.12))
            pad_y = max(6, int((y2 - y1) * 0.25))
            bx = max(0, x1 - pad_x)
            by = max(0, y1 - pad_y)
            boxes.append([
                bx,
                by,
                min(img_w - bx, (x2 - x1) + 2 * pad_x),
                min(img_h - by, (y2 - y1) + 2 * pad_y),
            ])
    return _dedupe_boxes(boxes, iou_thresh=0.35)


def _detect_plate_boxes(gray, img_w, img_h):
    boxes = []
    if PLATE_CASCADE is not None:
        plates = PLATE_CASCADE.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(48, 16))
        for (x, y, pw, ph) in plates:
            if pw > img_w * 0.65 or ph > img_h * 0.35:
                continue
            aspect = pw / float(max(1, ph))
            if 1.5 <= aspect <= 7.5:
                boxes.append([int(x), int(y), int(pw), int(ph)])
    if not boxes:
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rect_kernel)
        grad_x = np.absolute(cv2.Sobel(tophat, cv2.CV_32F, 1, 0, ksize=3))
        max_v = float(np.max(grad_x))
        if max_v > 1e-5:
            grad_u8 = np.uint8(255 * (grad_x / max_v))
            grad_u8 = cv2.morphologyEx(cv2.GaussianBlur(grad_u8, (5, 5), 0), cv2.MORPH_CLOSE, rect_kernel)
            _, thresh = cv2.threshold(grad_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = cv2.dilate(thresh, None, iterations=2)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, pw, ph = cv2.boundingRect(cnt)
                aspect = pw / float(max(1, ph))
                if 1.8 <= aspect <= 6.8 and pw >= max(55, int(img_w * 0.06)) and ph >= 14:
                    boxes.append([int(x), int(y), int(pw), int(ph)])
            del grad_u8, thresh
        del rect_kernel, tophat, grad_x
    boxes.extend(_ocr_plate_boxes(gray, img_w, img_h))
    return _dedupe_boxes(boxes, iou_thresh=0.35)


def _detect_plate_fallback_boxes(gray):
    """Tightened fallback: avoids bright banners/ID cards unless edge density matches a plate."""
    h, w = gray.shape[:2]
    boxes = []
    _, bright = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    closed = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edges = cv2.Canny(gray, 80, 180)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if y < h * 0.14:
            continue
        aspect = bw / float(max(1, bh))
        if not (2.4 <= aspect <= 5.8 and int(w * 0.10) <= bw <= int(w * 0.45) and bh >= 18):
            continue
        roi_edges = edges[y:y + bh, x:x + bw]
        edge_density = float(np.count_nonzero(roi_edges)) / float(max(1, bw * bh))
        if edge_density >= 0.08:
            boxes.append([int(x), int(y), int(bw), int(bh)])
    del bright, closed, kernel, edges
    return _dedupe_boxes(boxes, iou_thresh=0.35)


def _detect_ocr_line_regions(gray, img_w, img_h):
    if not HAS_TESSERACT:
        return [], "OCR Redaction: pytesseract not installed (0 auto-redacted)"
    rss_now = get_process_rss_mb()
    if rss_now > RSS_SOFT_LIMIT_MB:
        return [], f"OCR Redaction skipped under 512MB RAM guard (RSS {rss_now:.0f} MB)"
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
        lines = {}
        tokens_out = []
        for i, raw_token in enumerate(data.get("text", [])):
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError, KeyError):
                conf = -1.0
            if not _is_valid_ocr_token(raw_token, conf):
                continue
            cleaned = raw_token.strip()
            bx = int(data["left"][i] * inv_x)
            by = int(data["top"][i] * inv_y)
            bw = int(data["width"][i] * inv_x)
            bh = int(data["height"][i] * inv_y)
            if bw < 16 or bh < 10:
                continue
            bbox = [max(0, bx), max(0, by), min(img_w - max(0, bx), bw), min(img_h - max(0, by), bh)]
            is_sens = _is_sensitive_token(cleaned)
            tokens_out.append((cleaned, conf, bbox, is_sens))
            line_key = (
                data.get("block_num", [0] * (i + 1))[i],
                data.get("line_num", [0] * (i + 1))[i],
            )
            lines.setdefault(line_key, []).append((cleaned, bbox, is_sens))

        sensitive_boxes = []
        all_line_boxes = []
        for tokens in lines.values():
            x1 = min(b[0] for _, b, _ in tokens)
            y1 = min(b[1] for _, b, _ in tokens)
            x2 = max(b[0] + b[2] for _, b, _ in tokens)
            y2 = max(b[1] + b[3] for _, b, _ in tokens)
            pad_x = max(4, int((x2 - x1) * 0.08))
            pad_y = max(4, int((y2 - y1) * 0.22))
            line_box = [
                max(0, x1 - pad_x),
                max(0, y1 - pad_y),
                min(img_w, (x2 - x1) + 2 * pad_x),
                min(img_h, (y2 - y1) + 2 * pad_y),
            ]
            all_line_boxes.append(line_box)
            line_text = " ".join(t for t, _, _ in tokens)
            if any(s for _, _, s in tokens) or _is_sensitive_token(line_text):
                sensitive_boxes.append(line_box)

        deduped_sensitive = _dedupe_boxes(sensitive_boxes, iou_thresh=0.4)
        deduped_all = _dedupe_boxes(all_line_boxes, iou_thresh=0.4)
        return (
            {
                "tokens": tokens_out,
                "sensitive_boxes": deduped_sensitive,
                "all_boxes": deduped_all,
            },
            "OCR Redaction: ok",
        )
    except Exception as ocr_err:
        return {"tokens": [], "sensitive_boxes": [], "all_boxes": []}, f"OCR Redaction skipped ({type(ocr_err).__name__}: {ocr_err})"
    finally:
        if ocr_view is not None:
            del ocr_view
        gc.collect()


def _mask_license_plates(arr, skip_boxes=None, masked_boxes=None):
    img_h, img_w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    plates = _detect_plate_boxes(gray, img_w, img_h)
    if not plates and HAS_TESSERACT and get_process_rss_mb() <= RSS_SOFT_LIMIT_MB:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        plates = _ocr_plate_boxes(bw, img_w, img_h)
        del bw
    if not plates:
        plates = _detect_plate_fallback_boxes(gray)
    del gray
    masked_count = 0
    for (x, y, pw, ph) in plates:
        pad_x = max(6, int(pw * 0.12))
        pad_y = max(4, int(ph * 0.20))
        box = [x - pad_x, y - pad_y, pw + 2 * pad_x, ph + 2 * pad_y]
        if _overlaps_any(box, skip_boxes):
            continue
        ok_pix = _pixelate_region(arr, box[0], box[1], box[2], box[3], block_divisor=6)
        ok_blur = _blur_region(arr, box[0], box[1], box[2], box[3], ksize=25)
        if ok_pix or ok_blur:
            masked_count += 1
            if masked_boxes is not None:
                masked_boxes.append(box)
    return masked_count, f"Plate Shield: {masked_count} region(s) masked"


def _redact_sensitive_text(arr, skip_boxes=None, masked_boxes=None, blur_all_text=False):
    img_h, img_w, _ = arr.shape
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    result, status = _detect_ocr_line_regions(gray, img_w, img_h)
    del gray
    if isinstance(result, list):
        return 0, status

    if blur_all_text:
        candidate_boxes = result.get("all_boxes", [])
        filtered = [b for b in candidate_boxes if not _overlaps_any(b, skip_boxes)]
        if filtered:
            blur_all_text_boxes(arr, filtered, pad=18, ksize=(51, 51), sigma=25, box_format="xywh")
            if masked_boxes is not None:
                masked_boxes.extend(filtered)
        return len(filtered), f"OCR Redaction (all text): {len(filtered)} line(s) blurred"

    boxes = result.get("sensitive_boxes", [])
    masked_count = 0
    for (x, y, w_box, h_box) in boxes:
        box = [x, y, w_box, h_box]
        if _overlaps_any(box, skip_boxes):
            continue
        if _pixelate_region(arr, x, y, w_box, h_box, block_divisor=7):
            masked_count += 1
            if masked_boxes is not None:
                masked_boxes.append(box)
    return masked_count, f"OCR Redaction: {masked_count} sensitive region(s) masked"


def scan_shield_sensors(image_path):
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
    if FACE_CASCADE is not None:
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(28, 28))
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
    for (x, y, pw, ph) in _detect_plate_boxes(gray, img_w, img_h):
        sensors.append({
            "id": f"sensor_{idx}",
            "label": f"License Plate #{idx}",
            "type": "plate",
            "bbox": [x, y, pw, ph],
            "selected": True,
            "mask_mode": "pixelate",
            "sensitive": True,
        })
        idx += 1
    ocr_tokens_found = 0
    ocr_result, _ = _detect_ocr_line_regions(gray, img_w, img_h)
    if not isinstance(ocr_result, list):
        seen_bboxes = []
        for cleaned, conf, bbox, is_sens in ocr_result.get("tokens", []):
            if any(_iou(bbox, sb) >= 0.45 for sb in seen_bboxes):
                continue
            seen_bboxes.append(bbox)
            bw, bh = bbox[2], bbox[3]
            sensors.append({
                "id": f"sensor_{idx}",
                "label": f"Text: '{cleaned[:24]}' ({bw}x{bh}px)",
                "type": "text",
                "bbox": bbox,
                "selected": is_sens,
                "mask_mode": "pixelate" if is_sens else "shield",
                "sensitive": is_sens,
                "confidence": round(conf, 1),
            })
            idx += 1
            ocr_tokens_found += 1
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


def apply_selected_sensors(arr, selected_sensors, noise_scale_factor=1.0, masked_boxes=None):
    if not selected_sensors:
        return 0
    applied = 0
    seen = masked_boxes if masked_boxes is not None else []
    for item in selected_sensors:
        if not isinstance(item, dict) or not item.get("selected", True):
            continue
        bbox = item.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, bw, bh = [int(v) for v in bbox]
        if any(_iou([x, y, bw, bh], sb) >= 0.7 for sb in seen):
            continue
        stype = str(item.get("type", "")).lower()
        mode = item.get("mask_mode", "shield")
        if stype in ("plate", "manual") and mode == "shield":
            mode = "pixelate"
        if mode == "blur":
            ok = _blur_region(arr, x, y, bw, bh, ksize=35)
        elif mode == "pixelate":
            ok = _pixelate_region(arr, x, y, bw, bh, block_divisor=6)
        else:
            ok = _apply_frequency_perturbation(arr, x, y, bw, bh, scale_factor=noise_scale_factor)
        if ok:
            seen.append([x, y, bw, bh])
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
    blur_all_text=False,
):
    with Image.open(image_path) as opened_img:
        had_exif, had_gps = _inspect_exif_gps(opened_img)
        raw_img = ImageOps.exif_transpose(opened_img).convert("RGB")
    raw_img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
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
    masked_boxes = []
    plate_note = "Plate Shield: disabled"
    ocr_note = "OCR Redaction: disabled"
    user_boxes = [
        [int(v) for v in s["bbox"]]
        for s in (selected_sensors or [])
        if isinstance(s, dict) and s.get("selected", True) and isinstance(s.get("bbox"), (list, tuple)) and len(s["bbox"]) == 4
    ]
    has_explicit_selection = bool(user_boxes)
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
                box = [int(x), int(y), int(fw), int(fh)]
                if has_explicit_selection and _overlaps_any(box, user_boxes):
                    continue
                pixelated = _pixelate_region(shielded_array, x, y, fw, fh, block_divisor=10)
                perturbed = _apply_frequency_perturbation(
                    shielded_array, x, y, fw, fh, scale_factor=noise_scale_factor
                )
                if pixelated or perturbed:
                    faces_masked += 1
                    masked_boxes.append(box)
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
    if selected_sensors:
        user_sensors_masked = apply_selected_sensors(
            shielded_array, selected_sensors, noise_scale_factor=noise_scale_factor, masked_boxes=masked_boxes
        )
        summary_parts.append(f"User Sensor Selection: {user_sensors_masked} region(s) masked")
    if plate_privacy:
        plates_masked, plate_note = _mask_license_plates(
            shielded_array, skip_boxes=user_boxes, masked_boxes=masked_boxes
        )
        summary_parts.append(plate_note)
    if ocr_redaction or blur_all_text:
        ocr_masked, ocr_note = _redact_sensitive_text(
            shielded_array,
            skip_boxes=user_boxes,
            masked_boxes=masked_boxes,
            blur_all_text=blur_all_text,
        )
        summary_parts.append(ocr_note)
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