import csv
import ipaddress
import json
import os
import time
from datetime import datetime
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE_DIR, "logs", "usage_logs.csv")
UPDATED_LOG_FILE = os.path.join(BASE_DIR, "logs", "usage_logs_with_location.csv")
PRIVATE_IPS_FILE = os.path.join(BASE_DIR, "logs", "private_ips.json")


def is_private_ip(ip):
    """Checks if an IP is a local loopback, link-local, or private network address."""
    if not ip:
        return True
    cleaned = str(ip).strip()
    if cleaned.startswith("'"):
        cleaned = cleaned[1:].strip()
    if not cleaned or cleaned.lower() in {"127.0.0.1", "localhost", "::1", "unknown"}:
        return True

    try:
        addr = ipaddress.ip_address(cleaned)
        if addr.is_private or addr.is_loopback or addr.is_link_local:
            return True
    except ValueError:
        pass

    # Check standard private IPv4 ranges (10.x, 192.168.x, 172.16-31.x)
    parts = cleaned.split(".")
    if len(parts) == 4:
        try:
            p1, p2 = int(parts[0]), int(parts[1])
            if p1 == 10:
                return True
            if p1 == 192 and p2 == 168:
                return True
            if p1 == 172 and (16 <= p2 <= 31):
                return True
        except ValueError:
            pass

    return False


def _clean_ip(ip_address):
    cleaned = str(ip_address or "").strip()
    if cleaned.startswith("'"):
        cleaned = cleaned[1:].strip()
    return cleaned


def _sanitize_csv_cell(value):
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def save_private_ip_record(ip_address, source="usage_logs", note=""):
    """Saves a detected private/local IP entry with timestamp to logs/private_ips.json."""
    cleaned_ip = _clean_ip(ip_address)
    if not cleaned_ip:
        return None

    os.makedirs(os.path.dirname(PRIVATE_IPS_FILE), exist_ok=True)
    records = []
    if os.path.exists(PRIVATE_IPS_FILE):
        try:
            with open(PRIVATE_IPS_FILE, mode="r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    records = loaded
        except (OSError, json.JSONDecodeError):
            records = []

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ip_address": cleaned_ip,
        "source": source,
        "note": note or "Private / Internal IP",
    }
    records.append(entry)
    records = records[-500:]

    with open(PRIVATE_IPS_FILE, mode="w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    return entry


def view_private_ip_records(print_output=True):
    """Loads saved private IP records from logs/private_ips.json and optionally prints them."""
    if not os.path.exists(PRIVATE_IPS_FILE):
        if print_output:
            print(f"No saved private IP records found at: {PRIVATE_IPS_FILE}")
        return []

    try:
        with open(PRIVATE_IPS_FILE, mode="r", encoding="utf-8") as f:
            records = json.load(f)
            if not isinstance(records, list):
                records = []
    except (OSError, json.JSONDecodeError):
        records = []

    if print_output:
        if not records:
            print("Private IP log file is empty.")
        else:
            print(f"\n=== Saved Private IP Records ({len(records)}) ===")
            for item in records:
                print(
                    f"[{item.get('timestamp', 'N/A')}] "
                    f"IP: {item.get('ip_address', 'N/A')} | "
                    f"Source: {item.get('source', 'N/A')} | "
                    f"Note: {item.get('note', '')}"
                )

    return records


def get_location_from_ip(ip_address, cache=None):
    cleaned_ip = _clean_ip(ip_address)
    if is_private_ip(cleaned_ip):
        save_private_ip_record(cleaned_ip, source="geocodes_log", note="Internal / Local Network")
        return "Internal / Local Network"

    if cache is not None and cleaned_ip in cache:
        return cache[cleaned_ip]

    location_result = "Geolocation Unavailable"
    try:
        # Querying ipapi.co free tier (rate limit ~45 requests/minute)
        response = requests.get(f"https://ipapi.co/{cleaned_ip}/json/", timeout=5)
        if response.status_code == 200:
            data = response.json()
            if "error" in data:
                location_result = f"Lookup Failed: {data.get('reason', 'Unknown')}"
            else:
                city = data.get("city", "Unknown")
                region = data.get("region", "Unknown")
                country = data.get("country_name", "Unknown")
                org = data.get("org", "Unknown ISP")
                location_result = f"{city}, {region}, {country} ({org})"
    except Exception as e:
        print(f"Error fetching IP {cleaned_ip}: {e}")

    if cache is not None:
        cache[cleaned_ip] = location_result
    return location_result


def process_logs():
    if not os.path.exists(LOG_FILE):
        print(f"Error: {LOG_FILE} not found!")
        return

    os.makedirs(os.path.dirname(UPDATED_LOG_FILE), exist_ok=True)
    updated_rows = []
    ip_cache = {}

    with open(LOG_FILE, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return

        # Add 'Location' column to header if not already present
        if "Location" not in header:
            header.append("Location")

        for row in reader:
            if len(row) > 1:
                ip = row[1]  # IP_Address is the 2nd column
                cleaned_ip = _clean_ip(ip)
                was_cached = cleaned_ip in ip_cache
                print(f"Processing IP: {cleaned_ip}...")
                location = get_location_from_ip(cleaned_ip, cache=ip_cache)
                if not is_private_ip(cleaned_ip) and not was_cached:
                    time.sleep(0.25)
                safe_row = [_sanitize_csv_cell(cell) for cell in row]
                safe_row.append(_sanitize_csv_cell(location))
                updated_rows.append(safe_row)

    # Save to a new enriched CSV file
    with open(UPDATED_LOG_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([_sanitize_csv_cell(col) for col in header])
        writer.writerows(updated_rows)

    print(f"\nSuccessfully generated location-enriched logs at: {UPDATED_LOG_FILE}")
    view_private_ip_records(print_output=True)


if __name__ == "__main__":
    process_logs()