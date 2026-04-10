"""
download_data.py — Downloads real TrackML Particle Tracking dataset from Kaggle
using the Bearer token API authentication.
"""
import os
import sys
import zipfile
import requests

TOKEN  = "KGAT_4cb5b58a48223c6eba04418891131779"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
DATA_DIR = "data"

def download_file(url, dest_path):
    print(f"  Downloading {os.path.basename(dest_path)} ...")
    r = requests.get(url, headers=HEADERS, stream=True, allow_redirects=True)
    if r.status_code != 200:
        print(f"  ERROR {r.status_code}: {r.text[:200]}")
        return False
    total = int(r.headers.get("content-length", 0))
    done  = 0
    with open(dest_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024*256):
            f.write(chunk)
            done += len(chunk)
            if total:
                pct = 100 * done / total
                print(f"\r  Progress: {pct:.1f}%  ({done/1e6:.1f} MB / {total/1e6:.1f} MB)", end="", flush=True)
    print()
    return True

def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    # ── Try downloading train_sample.zip from the competition ─────────────────
    # The TrackML competition uses a dataset URL format
    sample_url = (
        "https://www.kaggle.com/api/v1/competitions/trackml-particle-identification"
        "/data/download/train_sample.zip"
    )

    zip_path = os.path.join(DATA_DIR, "train_sample.zip")
    print(f"\n[1/2] Downloading TrackML train_sample.zip from Kaggle competition...")
    ok = download_file(sample_url, zip_path)

    if not ok or os.path.getsize(zip_path) < 10000:
        print("\n  Competition download failed. Trying dataset endpoint...")
        # Try alternate dataset hosted by CERN/TrackML on Kaggle
        alt_url = (
            "https://www.kaggle.com/api/v1/datasets/download"
            "/cerntrackml/trackml-particle-identification?datasetVersionNumber=1"
        )
        ok = download_file(alt_url, zip_path)

    if not ok or os.path.getsize(zip_path) < 10000:
        print("\n  All Kaggle endpoints failed.")
        print("  → You likely need to accept the competition rules first at:")
        print("    https://www.kaggle.com/c/trackml-particle-identification")
        sys.exit(1)

    # ── Extract ────────────────────────────────────────────────────────────────
    print(f"\n[2/2] Extracting to {DATA_DIR}/...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DATA_DIR)

    # List extracted events
    events = sorted([
        f for f in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, f))
    ])
    csv_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")]
    print(f"  ✅ Extracted. Subdirs: {events[:5]}  CSV files: {csv_files[:5]}")

if __name__ == "__main__":
    main()
