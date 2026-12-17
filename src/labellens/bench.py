"""Benchmark extractors against photo-verified gold labels (and, separately, against Open Food Facts)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .extract import run
from .schema import FIELDS, Extraction, Nutrition
from .score import sanity_checks

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CORE = ["energy_kcal", "protein_g", "carbohydrate_g", "total_sugars_g", "total_fat_g", "saturated_fat_g", "sodium_mg"]
ABS_TOL = {"energy_kcal": 2.0, "sodium_mg": 5.0, "cholesterol_mg": 1.0}


def close(pred: float | None, gold: float, field: str) -> bool:
    if pred is None:
        return False
    return abs(pred - gold) <= max(0.02 * abs(gold), ABS_TOL.get(field, 0.15))


def off_to_nutrition(n: dict) -> Nutrition:
    kcal = n.get("energy-kcal")
    if kcal is None and n.get("energy") is not None:
        kcal = n["energy"] / 4.184
    g = lambda k: None if n.get(k) is None else round(n[k], 3)  # noqa: E731
    mg = lambda k: None if n.get(k) is None else round(n[k] * 1000, 2)  # noqa: E731
    return Nutrition(
        energy_kcal=None if kcal is None else round(kcal, 1),
        protein_g=g("proteins"),
        carbohydrate_g=g("carbohydrates"),
        total_sugars_g=g("sugars"),
        added_sugars_g=g("added-sugars"),
        total_fat_g=g("fat"),
        saturated_fat_g=g("saturated-fat"),
        trans_fat_g=g("trans-fat"),
        fiber_g=g("fiber"),
        sodium_mg=mg("sodium"),
        cholesterol_mg=mg("cholesterol"),
    )


def load_items(limit: int | None = None) -> list[dict]:
    items = [json.loads(ln) for ln in (DATA / "benchmark.jsonl").read_text().splitlines()]
    gold_path = DATA / "gold.jsonl"
    gold = {}
    if gold_path.exists():
        gold = {g["code"]: g for g in map(json.loads, gold_path.read_text().splitlines())}
    for it in items:
        it["off"] = off_to_nutrition(it["nutriments_100g"]).present()
        if g := gold.get(it["code"]):
            it["gold"] = {k: v for k, v in g["per_100g"].items() if v is not None}
            it["gold_note"] = g.get("note", "")
            it["usable"] = g.get("usable", True)
    return items[:limit] if limit else items


def extract_cached(method: str, item: dict, refresh: bool = False) -> Extraction:
    if method == "cascade":  # composed from the cached component runs
        from .extract import cascade

        first = extract_cached("vlm:gemma3:4b", item, refresh)
        return cascade(first.model_copy(), lambda: extract_cached("ocr+llm:qwen3:8b", item, refresh).model_copy())
    cache = RESULTS / "raw" / method.replace(":", "_") / f"{item['code']}.json"
    if cache.exists() and not refresh:
        return Extraction.model_validate_json(cache.read_text())
    res = run(method, (DATA / item["image"]).read_bytes())
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(res.model_dump_json(indent=1))
    return res


def score_against(pred: Nutrition, truth: dict[str, float]) -> dict[str, bool]:
    p = pred.model_dump()
    return {f: close(p.get(f), v, f) for f, v in truth.items() if f in FIELDS}


def evaluate(method: str, items: list[dict], verbose: bool = True) -> dict:
    per_field: dict[str, list[bool]] = {f: [] for f in FIELDS}
    rows, secs, errors = [], [], 0
    flagged_wrong = flagged_right = unflagged_wrong = 0
    for it in items:
        ex = extract_cached(method, it)
        secs.append(ex.seconds)
        errors += ex.error is not None
        truth = it.get("gold")
        row = {"code": it["code"], "error": ex.error, "seconds": ex.seconds}
        if truth and it.get("usable", True):
            sc = score_against(ex.nutrition, truth)
            for f, ok in sc.items():
                per_field[f].append(ok)
            core = [sc[f] for f in CORE if f in sc]
            row["all_core_correct"] = bool(core) and all(core)
            row["field_acc"] = sum(sc.values()) / max(len(sc), 1)
            warned = bool(sanity_checks(ex.nutrition))
            wrong = not row["all_core_correct"]
            flagged_wrong += warned and wrong
            flagged_right += warned and not wrong
            unflagged_wrong += (not warned) and wrong
        rows.append(row)
        if verbose:
            print(
                f"  {method} {it['code']}: {row.get('field_acc', float('nan')):.2f} {ex.seconds:.1f}s"
                + (f" ERR {ex.error[:60]}" if ex.error else ""),
                flush=True,
            )
    scored = [r for r in rows if "field_acc" in r]
    all_fields = [ok for v in per_field.values() for ok in v]
    return {
        "method": method,
        "labels": len(scored),
        "field_accuracy": sum(all_fields) / max(len(all_fields), 1),
        "label_accuracy": sum(r["all_core_correct"] for r in scored) / max(len(scored), 1),
        "per_field": {f: round(sum(v) / len(v), 3) for f, v in per_field.items() if v},
        "failures": errors,
        "median_seconds": statistics.median(secs) if secs else 0,
        "sanity_check": {"caught_wrong": flagged_wrong, "false_alarms": flagged_right, "missed_wrong": unflagged_wrong},
        "rows": rows,
    }


def off_agreement(items: list[dict]) -> dict:
    """How often Open Food Facts' crowd-entered numbers match the label in its own selected photo."""
    per_field: dict[str, list[bool]] = {}
    products = []
    for it in items:
        if "gold" not in it or not it.get("usable", True):
            continue
        sc = {f: close(it["off"].get(f), v, f) for f, v in it["gold"].items() if f in it["off"]}
        for f, ok in sc.items():
            per_field.setdefault(f, []).append(ok)
        products.append(all(sc.values()) if sc else None)
    vals = [ok for v in per_field.values() for ok in v]
    prods = [p for p in products if p is not None]
    return {
        "products": len(prods),
        "products_fully_matching": sum(prods) / max(len(prods), 1),
        "field_agreement": sum(vals) / max(len(vals), 1),
        "per_field": {f: round(sum(v) / len(v), 3) for f, v in per_field.items()},
    }


def leaderboard_md(results: list[dict]) -> str:
    lines = [
        "| method | labels all-correct | field accuracy | energy | sugars | fat | sat. fat | sodium | failures | median s/label |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: -r["field_accuracy"]):
        pf = r["per_field"]

        def g(f: str, pf: dict = pf) -> str:
            return f"{100 * pf[f]:.0f}%" if f in pf else "–"

        lines.append(
            f"| `{r['method']}` | {100 * r['label_accuracy']:.1f}% | {100 * r['field_accuracy']:.1f}% | "
            f"{g('energy_kcal')} | {g('total_sugars_g')} | {g('total_fat_g')} | {g('saturated_fat_g')} | "
            f"{g('sodium_mg')} | {r['failures']} | {r['median_seconds']:.1f} |"
        )
    return "\n".join(lines)


def main(methods: list[str], limit: int | None = None) -> None:
    items = [it for it in load_items(limit) if "gold" in it]
    print(f"{len(items)} labels with photo-verified gold")
    results = [evaluate(m, items) for m in methods]
    off = off_agreement(items)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "leaderboard.json").write_text(json.dumps({"results": results, "off_agreement": off}, indent=1))
    md = leaderboard_md(results)
    (RESULTS / "leaderboard.md").write_text(md + "\n")
    print(md)
    print(
        f"\nOpen Food Facts vs its own photo: {100 * off['products_fully_matching']:.1f}% of products match on every "
        f"field; {100 * off['field_agreement']:.1f}% of fields match ({off['products']} products)"
    )
