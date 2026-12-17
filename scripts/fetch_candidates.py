"""Collect Indian packaged foods (GS1 prefix 890) with a selected nutrition photo and
completed nutrition facts from the Open Food Facts dump on the Hugging Face dataset server."""

import json
import sys
import time
from pathlib import Path

import httpx

OUT = Path(__file__).resolve().parents[1] / "data" / "off" / "candidates.jsonl"
URL = "https://datasets-server.huggingface.co/filter"
WHERE = '"code" LIKE \'890%\' AND "completeness" > 0.5'
KEEP = (
    "energy-kcal",
    "energy",
    "proteins",
    "carbohydrates",
    "sugars",
    "fat",
    "saturated-fat",
    "sodium",
    "salt",
    "fiber",
    "trans-fat",
    "cholesterol",
    "added-sugars",
)


def main(max_rows: int = 6000) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with httpx.Client(timeout=120) as c, OUT.open("w") as f:
        for offset in range(0, max_rows, 100):
            for attempt in range(4):
                r = c.get(
                    URL,
                    params={
                        "dataset": "openfoodfacts/product-database",
                        "config": "default",
                        "split": "food",
                        "where": WHERE,
                        "offset": offset,
                        "length": 100,
                    },
                )
                if r.status_code == 200:
                    break
                time.sleep(3 * (attempt + 1))
            d = r.json()
            rows = d.get("rows", [])
            if not rows:
                break
            for row in rows:
                p = row["row"]
                states = set(p.get("states_tags") or [])
                if "en:nutrition-facts-completed" not in states or "en:nutrition-photo-selected" not in states:
                    continue
                if (p.get("nutrition_data_per") or "100g") != "100g":
                    continue
                nut = {
                    n["name"]: n["100g"]
                    for n in p.get("nutriments") or []
                    if n["name"] in KEEP and n.get("100g") is not None
                }
                if not {"proteins", "carbohydrates", "fat"} <= nut.keys():
                    continue
                nutrition_imgs = [im for im in p.get("images") or [] if im["key"].startswith("nutrition_")]
                if not nutrition_imgs:
                    continue
                name = next((t["text"] for t in p.get("product_name") or [] if t["lang"] in ("en", "main")), "")
                f.write(
                    json.dumps(
                        {
                            "code": p["code"],
                            "name": name,
                            "brands": p.get("brands"),
                            "nutriments_100g": nut,
                            "nutrition_images": [
                                {"key": im["key"], "rev": im.get("rev"), "sizes": im.get("sizes")}
                                for im in nutrition_imgs
                            ],
                            "countries": p.get("countries_tags"),
                            "unique_scans_n": p.get("unique_scans_n"),
                            "last_modified_t": p.get("last_modified_t"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
            print(f"offset {offset}: kept {kept} / total {d.get('num_rows_total')}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6000)
