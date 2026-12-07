import csv
import ipaddress
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime

try:
    import psycopg
except ImportError:  # pragma: no cover
    psycopg = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE_DIR, "logs", "usage_logs.csv")
UPDATED_LOG_FILE = os.path.join(BASE_DIR, "logs", "usage_logs_with_location.csv")
PRIVATE_IPS_FILE = os.path.join(BASE_DIR, "logs", "private_ips.json")
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()

_SCHEMA_READY = False


def _get_pg_connection():
    if not DATABASE_URL or psycopg is None:
        return None
    try:
        return psycopg.connect(DATABASE_URL, connect_timeout=5)
    except Exception as e:
        print(f"PostgreSQL connection unavailable in geocodes_log: {e}")
        return None


def _ensure_pg_tables(conn):
    global _SCHEMA_READY
    if conn is None or _SCHEMA_READY:
        return
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS private_ips (
                id SERIAL PRIMARY KEY,
                timestamp TEXT NOT NULL,
                ip_address TEXT NOT NULL,
                source TEXT NOT NULL,
                note TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS enriched_usage_logs (
                id SERIAL PRIMARY KEY,
                row_data JSONB NOT NULL,
                location TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
            """
        )
    conn.commit()
    _SCHEMA_READY = True


def _clean_ip(ip_address):
    cleaned = str(ip_address or "").strip()
    if cleaned.startswith("'"):
        cleaned = cleaned[1:].strip()
    if "," in cleaned:
        cleaned = cleaned.split(",")[0].strip()
    return cleaned


def is_private_ip(ip):
    """Checks if an IP is a local loopback, link-local, or private network address."""
    cleaned = _clean_ip(ip)
    if not cleaned or cleaned.lower() in {"127.0.0.1", "localhost", "::1", "unknown"}:
        return True

    try:
        addr = ipaddress.ip_address(cleaned)
        if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_unspecified:
            return True
    except ValueError:
        pass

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


def _sanitize_csv_cell(value):
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def save_private_ip_record(ip_address, source="usage_logs", note=""):
    """Saves a detected private/local IP entry to Neon Postgres (if configured) and logs/private_ips.json."""
    cleaned_ip = _clean_ip(ip_address)
    if not cleaned_ip:
        return None

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ip_address": cleaned_ip,
        "source": source,
        "note": note or "Private / Internal IP",
    }

    conn = _get_pg_connection()
    if conn is not None:
        try:
            _ensure_pg_tables(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO private_ips (timestamp, ip_address, source, note)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (entry["timestamp"], entry["ip_address"], entry["source"], entry["note"]),
                )
            conn.commit()
        except Exception as e:
            print(f"Failed saving private IP to Postgres, falling back to JSON: {e}")
        finally:
            conn.close()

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

    records.append(entry)
    records = records[-500:]

    with open(PRIVATE_IPS_FILE, mode="w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    return entry


def view_private_ip_records(print_output=True):
    """Loads saved private IP records from Neon Postgres (or logs/private_ips.json) and optionally prints them."""
    records = []
    loaded_from_db = False

    conn = _get_pg_connection()
    if conn is not None:
        try:
            _ensure_pg_tables(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT timestamp, ip_address, source, note
                    FROM private_ips
                    ORDER BY id DESC
                    LIMIT 500
                    """
                )
                rows = cur.fetchall()
            records = [
                {
                    "timestamp": r[0],
                    "ip_address": r[1],
                    "source": r[2],
                    "note": r[3],
                }
                for r in reversed(rows)
            ]
            loaded_from_db = True
        except Exception as e:
            print(f"Failed reading private IPs from Postgres, falling back to JSON: {e}")
        finally:
            conn.close()

    if not loaded_from_db and os.path.exists(PRIVATE_IPS_FILE):
        try:
            with open(PRIVATE_IPS_FILE, mode="r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    records = loaded
        except (OSError, json.JSONDecodeError):
            records = []

    if print_output:
        if not records:
            print("No saved private IP records found.")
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
    url = f"https://ipapi.co/{cleaned_ip}/json/"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "NullTraceX-Logger/1.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("error"):
                    location_result = f"Lookup Failed: {data.get('reason', 'Unknown')}"
                else:
                    city = data.get("city", "Unknown")
                    region = data.get("region", "Unknown")
                    country = data.get("country_name", "Unknown")
                    org = data.get("org", "Unknown ISP")
                    location_result = f"{city}, {region}, {country} ({org})"
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        print(f"Error fetching IP {cleaned_ip}: {e}")

    if cache is not None:
        cache[cleaned_ip] = location_result
    return location_result


def _save_enriched_rows_to_pg(header, rows):
    if not rows:
        return
    conn = _get_pg_connection()
    if conn is None:
        return
    try:
        _ensure_pg_tables(conn)
        with conn.cursor() as cur:
            for row in rows:
                payload = {header[i] if i < len(header) else f"col_{i}": row[i] for i in range(len(row))}
                location = row[-1] if row else ""
                cur.execute(
                    """
                    INSERT INTO enriched_usage_logs (row_data, location)
                    VALUES (%s::jsonb, %s)
                    """,
                    (json.dumps(payload), location),
                )
        conn.commit()
    except Exception as e:
        print(f"Failed saving enriched logs to Postgres: {e}")
    finally:
        conn.close()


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

        if "Location" not in header:
            header.append("Location")

        for row in reader:
            if len(row) > 1:
                ip = row[1]
                cleaned_ip = _clean_ip(ip)
                was_cached = cleaned_ip in ip_cache
                print(f"Processing IP: {cleaned_ip}...")
                location = get_location_from_ip(cleaned_ip, cache=ip_cache)
                if not is_private_ip(cleaned_ip) and not was_cached:
                    time.sleep(0.25)
                safe_row = [_sanitize_csv_cell(cell) for cell in row]
                safe_row.append(_sanitize_csv_cell(location))
                updated_rows.append(safe_row)

    safe_header = [_sanitize_csv_cell(col) for col in header]
    with open(UPDATED_LOG_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(safe_header)
        writer.writerows(updated_rows)

    _save_enriched_rows_to_pg(safe_header, updated_rows)

    print(f"\nSuccessfully generated location-enriched logs at: {UPDATED_LOG_FILE}")
    view_private_ip_records(print_output=True)


if __name__ == "__main__":
    process_logs()