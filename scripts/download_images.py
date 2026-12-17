"""Pick a benchmark set from candidates.jsonl and download each product's selected nutrition photo."""

import json
import random
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "data" / "off" / "candidates.jsonl"
IMG_DIR = ROOT / "data" / "images"
OUT = ROOT / "data" / "benchmark.jsonl"
HEADERS = {"User-Agent": "LabelLens/0.1 (open-source benchmark)"}


def image_url(code: str, key: str, rev, size: str = "full") -> str:
    path = f"{code[:3]}/{code[3:6]}/{code[6:9]}/{code[9:]}" if len(code) > 8 else code
    return f"https://images.openfoodfacts.org/images/products/{path}/{key}.{rev}.{size}.jpg"


def main(n: int = 160, seed: int = 7) -> None:
    rows = [json.loads(line) for line in CAND.read_text().splitlines()]
    # One product per brand where possible, so the set isn't dominated by a single manufacturer.
    random.Random(seed).shuffle(rows)
    seen_brand, picked = set(), []
    for r in sorted(rows, key=lambda r: -(r.get("unique_scans_n") or 0)):
        b = (r.get("brands") or "").lower().split(",")[0].strip()
        if b and b in seen_brand:
            continue
        seen_brand.add(b)
        picked.append(r)
    picked = picked[: n + 40]  # spare in case downloads fail
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    done = []
    with httpx.Client(timeout=60, headers=HEADERS, follow_redirects=True) as c, OUT.open("w") as f:
        for r in picked:
            imgs = sorted(r["nutrition_images"], key=lambda im: (im["key"] != "nutrition_en", im["key"]))
            im = imgs[0]
            dest = IMG_DIR / f"{r['code']}.jpg"
            if not dest.exists():
                resp = c.get(image_url(r["code"], im["key"], im["rev"]))
                if resp.status_code != 200 or not resp.headers.get("content-type", "").startswith("image"):
                    continue
                dest.write_bytes(resp.content)
            r["image"] = f"images/{dest.name}"
            r["image_source"] = image_url(r["code"], im["key"], im["rev"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            done.append(r)
            print(len(done), r["code"], r["name"][:40], flush=True)
            if len(done) >= n:
                break


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 160)
