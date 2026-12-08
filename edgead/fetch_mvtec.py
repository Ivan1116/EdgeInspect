"""Download MVTec AD class trees from a pinned public CC BY-NC-SA 4.0 mirror."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import time
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

MIRROR = "https://huggingface.co/datasets/foersben/mvtec-ad"
REVISION = "c75b39616f84db43677bcc8228caaafaf5096d7f"
DEFAULT_CLASSES = ("bottle", "screw", "metal_nut", "capsule")
CLASSES = (*DEFAULT_CLASSES, "cable", "carpet", "grid", "hazelnut", "leather", "pill", "tile",
           "toothbrush", "transistor", "wood", "zipper")


def open_url(url: str):
    return urlopen(Request(url, headers={"User-Agent": "edgead-mvtec-research/1.0"}), timeout=35)


def manifest(categories: list[str]) -> list[dict]:
    files = [{"path": name} for name in ("license.txt", "readme.txt")]
    for category in categories:
        url = f"https://huggingface.co/api/datasets/foersben/mvtec-ad/tree/{REVISION}/{category}?recursive=true"
        selected = []
        while url:
            with open_url(url) as response:
                entries = json.load(response)
                next_links = [item.split(";")[0].strip(" <>") for item in response.headers.get("Link", "").split(",")
                              if 'rel="next"' in item]
            for entry in entries:
                path = PurePosixPath(entry["path"])
                if (entry["type"] == "file" and len(path.parts) == 4 and path.parts[0] == category
                        and path.parts[1] in {"train", "test", "ground_truth"} and path.suffix.lower() == ".png"
                        and ".." not in path.parts):
                    selected.append(entry)
            url = next_links[0] if next_links else None
        if not selected:
            raise RuntimeError(f"No image files found for {category}")
        selected.sort(key=lambda item: {"train": 0, "test": 1, "ground_truth": 2}[item["path"].split("/")[1]])
        files.extend(selected)
    return files


def fetch_file(root: Path, entry: dict) -> None:
    relative = entry["path"]
    destination = root / relative
    size = entry.get("size")
    digest = entry.get("lfs", {}).get("oid")
    if destination.is_file() and (size is None or destination.stat().st_size == size):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    url = f"{MIRROR}/resolve/{REVISION}/{quote(relative, safe='/')}"
    for attempt in range(5):
        try:
            with open_url(url) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            if size is not None and temporary.stat().st_size != size:
                raise OSError(f"Unexpected byte count for {relative}")
            if digest:
                checksum = hashlib.sha256()
                with temporary.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        checksum.update(block)
                if checksum.hexdigest() != digest:
                    raise OSError(f"Checksum mismatch for {relative}")
            temporary.replace(destination)
            return
        except (URLError, OSError) as error:
            temporary.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(f"Failed to retrieve {relative}: {error}") from error
            if isinstance(error, HTTPError) and error.code in (401, 404):
                raise
            retry_after = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
            time.sleep(min(60, int(retry_after)) if retry_after.isdecimal() else (attempt + 1) * 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/mvtec-ad"))
    parser.add_argument("--categories", nargs="+", choices=CLASSES, default=list(DEFAULT_CLASSES))
    parser.add_argument("--workers", type=int, default=16, choices=range(1, 33), metavar="1–32")
    args = parser.parse_args()
    categories = list(dict.fromkeys(args.categories))
    files = manifest(categories)
    print(f"MVTec AD ({', '.join(categories)}): {len(files)} files", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(fetch_file, args.out, item): item["path"] for item in files}
        for count, task in enumerate(concurrent.futures.as_completed(tasks), start=1):
            task.result()
            if count % 50 == 0 or count == len(tasks):
                print(f"{count}/{len(tasks)}", flush=True)
    print(f"Ready: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
