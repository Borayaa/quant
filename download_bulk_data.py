import os
import requests
from requests.adapters import HTTPAdapter
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
GDELT_DIR = os.path.join(DATA_DIR, "events", "gdelt")
TARGET_MIN_BYTES = 55 * 1024 * 1024 * 1024   # 55 GB target (>= 50 GB)
MAX_HOT_BYTES = 190 * 1024 * 1024 * 1024     # 190 GB safety cap (< 200 GB Hot Disk)
WORKERS = 64

session = requests.Session()
adapter = HTTPAdapter(pool_connections=WORKERS, pool_maxsize=WORKERS)
session.mount("http://", adapter)
session.mount("https://", adapter)

def get_dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total

def download_one(u):
    fname = os.path.basename(u)
    out_path = os.path.join(GDELT_DIR, fname)
    if os.path.exists(out_path):
        return 0
    try:
        r = session.get(u, timeout=20)
        if r.status_code == 200:
            with open(out_path, "wb") as f:
                f.write(r.content)
            return len(r.content)
    except Exception:
        pass
    return 0

def main():
    os.makedirs(GDELT_DIR, exist_ok=True)
    cur_size = get_dir_size(DATA_DIR)
    print(f"Current quant/data size: {cur_size / (1024**3):.2f} GB (Target: >= 50 GB)")

    url = "http://data.gdeltproject.org/gdeltv2/masterfilelist.txt"
    lines = session.get(url, timeout=60).text.splitlines()

    # Prioritize larger .gkg.csv.zip (global news/sentiment/events) + .export.CSV.zip
    event_urls = []
    for line in reversed(lines):
        parts = line.strip().split()
        if len(parts) == 3:
            u = parts[2]
            if u.endswith(".gkg.csv.zip") and ("/2025" in u or "/2026" in u):
                event_urls.append(u)

    print(f"Found {len(event_urls)} GDELT 2025-2026 GKG files. Downloading with {WORKERS} pooled threads...")
    done_count = 0
    batch_size = 500
    for i in range(0, len(event_urls), batch_size):
        if cur_size >= TARGET_MIN_BYTES or cur_size >= MAX_HOT_BYTES:
            break
        batch = event_urls[i:i + batch_size]
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(download_one, u) for u in batch]
            for f in as_completed(futs):
                cur_size += f.result()
                done_count += 1
        print(f"Progress: {done_count}/{len(event_urls)} | Total quant/data size: {cur_size / (1024**3):.2f} GB")

    print(f"Done! Final quant/data size: {get_dir_size(DATA_DIR) / (1024**3):.2f} GB")

if __name__ == "__main__":
    main()
