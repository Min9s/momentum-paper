"""Download Binance USD-M monthly kline files. Refuses months after LAST_MONTH, which only the final run moves."""
import re, ssl, time, urllib.request, urllib.parse, hashlib
import certifi
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LAST_MONTH = "2024-12"
TLS = ssl.create_default_context(cafile=certifi.where())
ROOT = Path(__file__).resolve().parents[1] / "data"
LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision/"
PREFIX = "data/futures/um/monthly/klines/"

def get(url):
    for k in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60, context=TLS) as r:
                return r.read()
        except Exception:
            if k == 5:
                raise
            time.sleep(1.5 ** k)

def list_all(prefix):
    """Common prefixes and keys below a prefix, following every page."""
    keys, folders, marker = [], [], ""
    while True:
        q = urllib.parse.urlencode({"delimiter": "/", "prefix": prefix, "marker": marker})
        x = get(f"{LIST}?{q}").decode()
        k, f = re.findall(r"<Key>([^<]+)</Key>", x), re.findall(r"<CommonPrefixes><Prefix>([^<]+)", x)
        keys += k; folders += f
        if "<IsTruncated>true" not in x:
            return keys, folders
        marker = max(k + f)

def symbols():
    return sorted(f[len(PREFIX):-1] for f in list_all(PREFIX)[1])

def months(symbol, interval):
    ks = list_all(f"{PREFIX}{symbol}/{interval}/")[0]
    ms = [m.group(1) for k in ks if (m := re.search(r"-(\d{4}-\d{2})\.zip$", k))]
    return sorted(m for m in ms if m <= LAST_MONTH)

def fetch(job):
    symbol, interval, month = job
    if month > LAST_MONTH:
        raise ValueError("later months are sealed")
    name = f"{symbol}-{interval}-{month}.zip"
    out = ROOT / "raw" / interval / symbol / name
    if out.exists():
        return
    url = FILES + urllib.parse.quote(f"{PREFIX}{symbol}/{interval}/{name}")
    body = get(url)
    if hashlib.sha256(body).hexdigest() != get(url + ".CHECKSUM").decode().split()[0]:
        raise IOError(f"checksum {name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part"); tmp.write_bytes(body); tmp.rename(out)

def fetch_all(jobs, workers=24):
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fetch, jobs))
