"""Three ways to read a nutrition label, all local:

* ``vlm``      a vision-language model reads the photo directly (default gemma3:4b)
* ``ocr+llm``  Apple Vision OCR, then a text LLM structures the OCR rows (default qwen3:8b)
* ``ocr+rules`` Apple Vision OCR, then hand-written rules (no model at all)
"""

from __future__ import annotations

import io
import re
import time

from PIL import Image, ImageOps

from . import llm, ocr
from .schema import LABEL_SCHEMA, Extraction, normalise

PROMPT = """You are reading the nutrition information table on an Indian packaged-food label.
Return the numbers exactly as printed. If the label has both a "per 100 g / 100 ml" column and a "per serving" column, use the per 100 g / 100 ml column and set basis to "100g" or "100ml".
If only per-serving values are printed, set basis to "serving" and give serving_size_g.
Use null for anything that is not printed. Energy may be in kcal or kJ; report the kcal value if both are printed. Sodium is usually in mg; if only salt is printed, fill salt_g."""

OCR_PROMPT = (
    PROMPT
    + "\n\nThe label was read by OCR. Each line is one table row; cells are separated by ' | '.\n\nOCR text:\n{text}"
)


def prepare_image(data: bytes, max_side: int = 1600) -> bytes:
    """Fix EXIF rotation, flatten to RGB, cap the size (VLM cost grows with pixels)."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _result(method: str, raw: dict, t0: float) -> Extraction:
    n, basis, serving = normalise(raw)
    return Extraction(
        nutrition=n,
        basis=basis,
        serving_size_g=serving,
        raw=raw,
        method=method,
        seconds=round(time.perf_counter() - t0, 2),
    )


def _fail(method: str, err: Exception, t0: float) -> Extraction:
    from .schema import Nutrition

    return Extraction(
        nutrition=Nutrition(), method=method, error=str(err)[:300], seconds=round(time.perf_counter() - t0, 2)
    )


def with_vlm(image: bytes, model: str = "gemma3:4b") -> Extraction:
    t0 = time.perf_counter()
    try:
        raw = llm.chat_json(model, PROMPT, LABEL_SCHEMA, image=prepare_image(image))
        return _result(f"vlm:{model}", raw, t0)
    except (llm.ModelError, OSError, ValueError) as e:
        return _fail(f"vlm:{model}", e, t0)


def with_ocr_llm(image: bytes, model: str = "qwen3:8b") -> Extraction:
    t0 = time.perf_counter()
    try:
        text = ocr.rows_text(ocr.recognize(prepare_image(image, 2400)))
        raw = llm.chat_json(model, OCR_PROMPT.format(text=text), LABEL_SCHEMA)
        res = _result(f"ocr+llm:{model}", raw, t0)
        res.raw = raw | {"_ocr": text}
        return res
    except (llm.ModelError, OSError, ValueError, RuntimeError) as e:
        return _fail(f"ocr+llm:{model}", e, t0)


# ---------------- rules baseline ----------------

NUM_RE = re.compile(r"(?<![\w.])(\d{1,4}(?:[.,]\d{1,3})?)\s*(kcal|kj|mg|mcg|µg|g|kc)?", re.IGNORECASE)
# Checked in order: specific labels before general ones ("saturated fat" before "fat").
FIELD_PATTERNS = [
    ("added_sugars_g", r"added\s+sugar"),
    ("saturated_fat_g", r"saturat|sat\.?\s*fat"),
    ("trans_fat_g", r"trans"),
    ("cholesterol_mg", r"cholest"),
    ("fiber_g", r"fib(re|er)"),
    ("total_sugars_g", r"sugar"),
    ("carbohydrate_g", r"carbo"),
    ("protein_g", r"protein"),
    ("total_fat_g", r"\bfat\b|\bfats\b|lipid"),
    ("sodium_mg", r"sodium"),
    ("salt_g", r"\bsalt\b"),
    ("energy", r"energy|calori|\bkcal\b"),
]
HUNDRED = re.compile(r"100\s*(g|gm|ml)\b", re.IGNORECASE)


def _per100_column(lines: list[list[str]]) -> int | None:
    """Position of the per-100 g column among the value columns, from the table header row."""
    for cells in lines:
        cols = [c for c in cells if re.search(r"per|serv|100\s*(g|ml)|%|rda|gda", c, re.IGNORECASE)]
        if len(cols) >= 2:
            for i, c in enumerate(cols):
                if HUNDRED.search(c):
                    return i
    return None


def parse_rows(text: str) -> dict:
    """Rules baseline. Rows look like 'Label | value | value'. Uses the per-100 g column when the
    header says where it is, otherwise the first number on the row."""
    raw: dict = {"basis": "100g", "energy_unit": "kcal"}
    rows = [[c.strip() for c in line.split("|")] for line in text.splitlines() if line.strip()]
    col = _per100_column(rows)
    for cells in rows:
        label = cells[0].lower()
        field = next((f for f, pat in FIELD_PATTERNS if re.search(pat, label)), None)
        if field is None or field in raw:
            continue
        values = [m for c in cells[1:] for m in NUM_RE.finditer(c)] or list(NUM_RE.finditer(cells[0]))
        values = [m for m in values if (m.group(2) or "").lower() not in ("mcg", "µg")]
        if not values:
            continue
        m = values[col] if col is not None and col < len(values) else values[0]
        raw[field] = float(m.group(1).replace(",", "."))
        if field == "energy":
            unit = (m.group(2) or "").lower()
            if unit == "kj" or ("kj" in label and "kcal" not in label and unit != "kcal"):
                raw["energy_unit"] = "kJ"
        if field == "sodium_mg" and (m.group(2) or "").lower() == "g":
            raw[field] *= 1000
    return raw


def with_ocr_rules(image: bytes) -> Extraction:
    t0 = time.perf_counter()
    try:
        text = ocr.rows_text(ocr.recognize(prepare_image(image, 2400)))
        res = _result("ocr+rules", parse_rows(text), t0)
        res.raw = (res.raw or {}) | {"_ocr": text}
        return res
    except (OSError, ValueError, RuntimeError) as e:
        return _fail("ocr+rules", e, t0)


def cascade(first: Extraction, second) -> Extraction:
    """Keep the first reading unless it fails the consistency checks; then try the second reader."""
    from .score import sanity_checks

    if first.error is None and not sanity_checks(first.nutrition):
        first.method = "cascade"
        return first
    alt = second()
    alt.seconds = round(alt.seconds + first.seconds, 2)
    alt.method = "cascade"
    return alt if alt.error is None else first


def run(method: str, image: bytes) -> Extraction:
    if method == "cascade":  # vision model first, OCR + LLM when its numbers don't add up
        return cascade(with_vlm(image), lambda: with_ocr_llm(image))
    kind, _, model = method.partition(":")
    if kind == "vlm":
        return with_vlm(image, model or "gemma3:4b")
    if kind == "ocr+llm":
        return with_ocr_llm(image, model or "qwen3:8b")
    if kind == "ocr+rules":
        return with_ocr_rules(image)
    raise ValueError(f"unknown method {method!r}")
