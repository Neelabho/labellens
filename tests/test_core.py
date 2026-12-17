import json

import pytest

from labellens import ocr
from labellens.bench import DATA, close, off_to_nutrition
from labellens.extract import parse_rows
from labellens.schema import Nutrition, normalise
from labellens.score import ingredient_flags, sanity_checks, traffic_lights


def test_normalise_converts_kj_salt_and_serving():
    n, basis, _ = normalise({"basis": "100g", "energy": 2322, "energy_unit": "kJ", "salt_g": 1.5})
    assert basis == "100g"
    assert n.energy_kcal == pytest.approx(555, abs=0.5)
    assert n.sodium_mg == pytest.approx(600)
    n, basis, serving = normalise(
        {"basis": "serving", "serving_size_g": 31, "energy": 140, "energy_unit": "kcal", "total_fat_g": 3.5}
    )
    assert serving == 31
    assert n.energy_kcal == pytest.approx(451.6, abs=0.1)
    assert n.total_fat_g == pytest.approx(11.29, abs=0.01)


def test_rules_use_the_per_100g_column():
    text = "\n".join(
        [
            "Per serve 25g | Per 100g",
            "Energy | 603.7kj | 2322kj",
            "Protein | 1.79g | 6.9g",
            "Of which sugars | 1.07g | 4.1g",
            "Fat, Total | 9.28g | 35.7g",
            "Saturated Fat | 3.67g | 14,1g",
            "Sodium | 211.9mg | 815mg",
        ]
    )
    raw = parse_rows(text)
    assert raw["energy"] == 2322 and raw["energy_unit"] == "kJ"
    assert raw["protein_g"] == 6.9
    assert raw["total_sugars_g"] == 4.1
    assert raw["total_fat_g"] == 35.7
    assert raw["saturated_fat_g"] == 14.1
    assert raw["sodium_mg"] == 815


def test_traffic_lights_and_drinks():
    n = Nutrition(total_fat_g=35.7, saturated_fat_g=14.1, total_sugars_g=4.1, sodium_mg=815)
    levels = {t.nutrient: t.level for t in traffic_lights(n)}
    assert levels == {"fat": "high", "saturates": "high", "sugars": "low", "salt": "high"}
    cola = Nutrition(total_fat_g=0, saturated_fat_g=0, total_sugars_g=10.6, sodium_mg=8.5)
    assert {t.nutrient: t.level for t in traffic_lights(cola, drink=True)}["sugars"] == "medium"


def test_sanity_checks_catch_misreads():
    good = Nutrition(energy_kcal=474, protein_g=6, carbohydrate_g=74.2, total_fat_g=17, total_sugars_g=32.6)
    assert sanity_checks(good) == []
    swapped = Nutrition(energy_kcal=474, protein_g=6, carbohydrate_g=32.6, total_fat_g=17, total_sugars_g=74.2)
    assert any("sugars are higher" in w for w in sanity_checks(swapped))
    per_serve = Nutrition(energy_kcal=79, protein_g=6, carbohydrate_g=74.2, total_fat_g=17)
    assert any("4·P" in w for w in sanity_checks(per_serve))


def test_ingredient_flags():
    f = ingredient_flags(
        "Refined Wheat Flour (Maida), Sugar, Edible Vegetable Oil (Palm), Milk Solids, "
        "Emulsifiers (INS 322 from Soy), Flavour Enhancer (INS 627)"
    )
    assert {"gluten", "milk", "soy"} <= set(f["allergens"])
    assert {"palm oil", "added sugar", "flavour enhancer (MSG)"} <= set(f["flags"])


def test_tolerance():
    assert close(6.9, 6.9, "protein_g")
    assert close(555.0, 554.9, "energy_kcal")
    assert not close(33.1, 35.7, "total_fat_g")
    assert close(0.1, 0.0, "trans_fat_g")
    assert not close(None, 1.0, "protein_g")


def test_off_conversion_handles_units():
    n = off_to_nutrition({"energy": 2322.0, "sodium": 0.815, "proteins": 6.9})
    assert n.energy_kcal == pytest.approx(555, abs=0.5)
    assert n.sodium_mg == pytest.approx(815)


def test_gold_file_is_complete_and_consistent():
    gold = [json.loads(ln) for ln in (DATA / "gold.jsonl").read_text().splitlines()]
    bench = [json.loads(ln) for ln in (DATA / "benchmark.jsonl").read_text().splitlines()]
    assert {g["code"] for g in gold} == {b["code"] for b in bench}
    for g in gold:
        n = Nutrition(**g["per_100g"])
        if g.get("usable", True):
            assert g["per_100g"], g["code"]
            # Hand transcriptions must pass the same consistency checks we apply to model output.
            assert not [w for w in sanity_checks(n) if "100 g" in w or "higher" in w], g["code"]


@pytest.mark.skipif(not ocr.available(), reason="Apple Vision OCR is macOS only")
def test_ocr_rules_end_to_end_on_a_sample():
    from labellens.extract import with_ocr_rules

    ex = with_ocr_rules((DATA / "images" / "8901262020039.jpg").read_bytes())
    assert ex.nutrition.energy_kcal == 311
    assert ex.nutrition.sodium_mg == 1220
