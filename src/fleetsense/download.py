import time

import requests

from fleetsense.config import BASE_URL, DATA_DIR


def _fetch(url: str, dest, retries: int = 4):
    if dest.exists():  # idempotent: skip files already verified
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=(15, 300)) as r:
                r.raise_for_status()
                expected = int(r.headers.get("Content-Length", 0))
                with open(tmp, "wb") as f:
                    f.writelines(r.iter_content(1 << 20))
            if expected and tmp.stat().st_size != expected:  # integrity check
                raise OSError(f"Incomplete download: {url}")
            tmp.rename(dest)
            return dest
        except (OSError, requests.RequestException) as e:
            last_err = e
            tmp.unlink(missing_ok=True)
            print(f"Download attempt {attempt}/{retries} failed: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {url}") from last_err


def download_month(month: str):
    name = f"yellow_tripdata_{month}.parquet"
    return _fetch(f"{BASE_URL}/trip-data/{name}", DATA_DIR / name)


def download_zones():
    return _fetch(f"{BASE_URL}/misc/taxi_zone_lookup.csv", DATA_DIR / "taxi_zone_lookup.csv")