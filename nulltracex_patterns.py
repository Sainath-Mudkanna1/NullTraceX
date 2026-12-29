import re

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERNS = [
    re.compile(r"(?<!\d)(?:\+?91[\s\-.]?)?0?[6-9]\d{4}[\s\-.]?\d{5}(?!\d)"),
    re.compile(r"\+\d{1,3}[\s\-.]?\(?\d{1,4}\)?(?:[\s\-.]?\d{2,4}){2,3}"),
]
PAN_PATTERN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
ID_12_PATTERN = re.compile(r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)")
UPI_PATTERN = re.compile(r"\b[A-Za-z0-9._\-]{2,}@[A-Za-z]{2,}\b")
ACCT_PATTERN = re.compile(r"\b\d{9,18}\b")
PLATE_PATTERN = re.compile(r"\b[A-Z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Z]{1,3}[\s\-]?\d{4}\b")

KEYWORD_LABELS = [
    ("pan", "PAN", re.compile(r"\bPAN\b", re.I)),
    ("ifsc", "IFSC", re.compile(r"\bIFSC\b", re.I)),
    ("passport", "Passport", re.compile(r"\bPASSPORT\b", re.I)),
    ("license", "License", re.compile(r"\bLICEN[CS]E\b", re.I)),
    ("dob", "DOB", re.compile(r"\b(?:DOB|YOB)\b", re.I)),
    ("id", "ID / Ref", re.compile(r"\b(?:ID|UID|REF|DOC|ACCT|POLICY)\b", re.I)),
]


def _sensor_text(sensor: dict) -> str:
    for key in ("text", "value", "label"):
        val = sensor.get(key)
        if isinstance(val, str) and val.strip():
            cleaned = re.sub(r"^Text:\s*['\"]?|['\"]?\s*\(\d+x\d+px\)$", "", val.strip())
            if cleaned:
                return cleaned
    return ""


def sanitize_sensors(sensors):
    out = []
    for s in sensors or []:
        if not isinstance(s, dict):
            continue
        bbox = s.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x, y, w, h = [int(v) for v in bbox]
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        item = dict(s)
        item["bbox"] = [x, y, w, h]
        item["selected"] = bool(item.get("selected", True))
        item["mask_mode"] = str(item.get("mask_mode") or "shield")
        out.append(item)
    return out


def _overlap_ratio(box_a, box_b) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    denom = max(1, min(aw * ah, bw * bh))
    return inter / float(denom)


def merge_boxes(boxes, iou_thresh=0.35):
    merged = []
    for b in boxes or []:
        x, y, w, h = [int(v) for v in b]
        placed = False
        for i, (mx, my, mw, mh) in enumerate(merged):
            if _overlap_ratio((x, y, w, h), (mx, my, mw, mh)) >= iou_thresh:
                nx1, ny1 = min(x, mx), min(y, my)
                nx2, ny2 = max(x + w, mx + mw), max(y + h, my + mh)
                merged[i] = [nx1, ny1, nx2 - nx1, ny2 - ny1]
                placed = True
                break
        if not placed:
            merged.append([x, y, w, h])
    return merged


def dedupe_plates(sensors):
    kept = []
    for n, s in enumerate(sensors or [], 1):
        bbox = s["bbox"]
        if any(str(k.get("type", "")).lower() in ("plate", "license_plate") and _overlap_ratio(bbox, k["bbox"]) >= 0.45 for k in kept):
            continue
        item = dict(s)
        if str(item.get("type", "")).lower() in ("plate", "license_plate") and not item.get("label"):
            item["label"] = f"License Plate #{n}"
        kept.append(item)
    return kept


def group_words_into_lines(words):
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (w["bbox"][1] + w["bbox"][3] * 0.5, w["bbox"][0]))
    lines = []
    for w in ordered:
        x, y, bw, bh = w["bbox"]
        cy = y + bh * 0.5
        target = None
        for ln in lines:
            lx0, ly0, lx1, ly1 = ln["box"]
            lcy = (ly0 + ly1) * 0.5
            lh = max(10.0, ly1 - ly0)
            if abs(cy - lcy) <= lh * 0.65 and x <= lx1 + lh * 2.5:
                target = ln
                break
        if target is None:
            lines.append({"words": [w], "box": [x, y, x + bw, y + bh], "text": w["text"]})
        else:
            target["words"].append(w)
            lx0, ly0, lx1, ly1 = target["box"]
            target["box"] = [min(lx0, x), min(ly0, y), max(lx1, x + bw), max(ly1, y + bh)]
            target["text"] = " ".join(item["text"] for item in sorted(target["words"], key=lambda it: it["bbox"][0]))
    return lines


def classify_line(text: str, strict: bool = False, allow_plate: bool = True):
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    upper = cleaned.upper()
    if EMAIL_PATTERN.search(cleaned):
        return ("email", "Email")
    if any(p.search(cleaned) for p in PHONE_PATTERNS):
        return ("phone", "Phone")
    if PAN_PATTERN.search(upper):
        return ("pan", "PAN")
    if ID_12_PATTERN.search(cleaned):
        return ("id_12", "12-Digit ID")
    if allow_plate and PLATE_PATTERN.search(upper):
        return ("plate", "License Plate")
    for kind, label, pat in KEYWORD_LABELS:
        if pat.search(upper):
            return (kind, label)
    if not strict and UPI_PATTERN.search(cleaned):
        return ("upi", "UPI")
    return None
