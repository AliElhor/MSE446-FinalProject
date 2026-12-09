"""Save an annual IESO report and its provenance together, without overwriting a snapshot."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "https://reports-public.ieso.ca/public/Demand/"


def download(year, root):
    name = f"PUB_Demand_{year}.csv"
    url = ARCHIVE + name
    folder = root / "official" / str(year)
    if folder.exists():
        meta = json.loads((folder / "source.json").read_text())
        digest = sha256((folder / name).read_bytes()).hexdigest()
        if meta["source_url"] != url or digest != meta["sha256"]:
            raise ValueError(f"Snapshot provenance mismatch in {folder}")
        return folder / name
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(dir=folder.parent))
    try:
        with urlopen(url, timeout=30) as response:
            raw = response.read()
            modified = response.headers.get("Last-Modified")
        if not raw.strip() or raw.lstrip().startswith(b"<"):
            raise ValueError(f"Empty or markup response from {url}")
        digest = sha256(raw).hexdigest()
        meta = dict(source_url=url, sha256=digest, http_last_modified=modified,
                    retrieved_at_utc=datetime.now(timezone.utc).isoformat())
        (stage / name).write_bytes(raw)
        (stage / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(folder)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return folder / name


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("years", type=int, nargs="+")
    p.add_argument("--root", type=Path, default=ROOT / "data/raw")
    args = p.parse_args()
    for year in args.years:
        try:
            print(download(year, args.root))
        except (OSError, ValueError, KeyError) as exc:
            p.exit(1, f"{year}: {exc}\n")
