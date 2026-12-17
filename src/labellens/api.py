"""FastAPI app: scan a label photo, get structured nutrition, traffic lights and flags."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import llm, ocr
from .bench import RESULTS
from .extract import prepare_image, run
from .schema import FIELDS
from .score import ingredient_flags, sanity_checks, traffic_lights

WEB = Path(__file__).parent / "web"
MAX_BYTES = 12 * 1024 * 1024
METHODS = {
    "cascade": "Vision model, re-read with OCR + qwen3:8b if the numbers don't add up (most accurate)",
    "vlm:gemma3:4b": "Vision model reads the photo (gemma3:4b)",
    "ocr+llm:qwen3:8b": "Apple Vision OCR, then qwen3:8b structures it",
    "ocr+rules": "Apple Vision OCR, then rules only (instant, no model)",
}
DEFAULT_METHOD = "cascade"  # best field accuracy in the benchmark

app = FastAPI(
    title="LabelLens API",
    version="0.1.0",
    description="Read the nutrition table on a packaged-food photo with local models. "
    "Returns per-100 g values, traffic lights, consistency warnings and ingredient flags.",
)


async def _read(upload: UploadFile) -> bytes:
    data = await upload.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 12 MB")
    try:
        prepare_image(data, 64)
    except Exception as e:  # noqa: BLE001 - PIL raises many types
        raise HTTPException(415, "not a readable image") from e
    return data


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "ocr": ocr.available(),
        "models": llm.installed_models(),
        "methods": METHODS,
        "default_method": DEFAULT_METHOD,
    }


@app.post("/api/scan")
async def scan(
    image: UploadFile = File(..., description="Photo of the nutrition table"),
    ingredients: UploadFile | None = File(None, description="Optional photo of the ingredients list"),
    method: str = Form(DEFAULT_METHOD),
    drink: bool = Form(False, description="Use drink thresholds (per 100 ml)"),
) -> dict:
    if method not in METHODS:
        raise HTTPException(422, f"method must be one of {list(METHODS)}")
    ex = run(method, await _read(image))
    if ex.error:
        raise HTTPException(502, f"extraction failed: {ex.error}")
    ingredients_text = None
    if ingredients is not None and ingredients.filename:
        lines = ocr.recognize(prepare_image(await _read(ingredients), 2400))
        ingredients_text = " ".join(ln.text for ln in lines)
    n = ex.nutrition
    return {
        "method": ex.method,
        "seconds": ex.seconds,
        "basis": ex.basis,
        "serving_size_g": ex.serving_size_g,
        "per_100": n.model_dump(),
        "units": {k: u for k, (u, _) in FIELDS.items()},
        "labels": {k: lbl for k, (_, lbl) in FIELDS.items()},
        "traffic_lights": [asdict(t) for t in traffic_lights(n, drink=drink)],
        "warnings": sanity_checks(n),
        "ingredients_text": ingredients_text,
        **ingredient_flags(ingredients_text),
    }


@app.get("/api/benchmark")
def benchmark() -> dict:
    path = RESULTS / "leaderboard.json"
    if not path.exists():
        raise HTTPException(404, "run `labellens bench` first")
    data = json.loads(path.read_text())
    for r in data["results"]:
        r.pop("rows", None)
    return data


@app.get("/api/sample/{code}", include_in_schema=False)
def sample(code: str) -> FileResponse:
    from .bench import DATA

    path = DATA / "images" / f"{code}.jpg"
    if not code.isdigit() or not path.exists():
        raise HTTPException(404, "no such sample")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
