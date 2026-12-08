"""Download and verify NIST's original, reconstructed Overhang X4 XCT TIFF stacks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import time
from urllib.request import urlopen


DATA_URL = "https://data.nist.gov/od/ds/mds2-2291/"
RAW = Path(__file__).resolve().parents[1] / "data/raw/ct"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(part):
    name = f"OverhangPartX4_Part{part}_Cropped.zip"
    path = RAW / name
    url = DATA_URL + (name if part < 3 else name.replace("_Cropped", "%20Cropped"))
    with urlopen(url + ".sha256", timeout=90) as response:
        expected = response.read().decode("ascii").strip().split()[0].lower()
    if path.exists() and digest(path) == expected:
        print(f"Part {part} already verified.", flush=True)
        return
    temporary = path.with_suffix(f".{os.getpid()}.partial")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=120) as response, temporary.open("wb") as target:
                shutil.copyfileobj(response, target, length=1024 * 1024)
            if digest(temporary) != expected:
                raise ValueError(f"Part {part}: download checksum mismatch.")
            temporary.replace(path)
            print(f"Part {part}: {path.stat().st_size:,} bytes SHA-256 {expected}", flush=True)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=int, choices=range(1, 5), nargs="+", default=range(1, 5))
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, args.parts))
