"""Turn extracted numbers into something a shopper can use: traffic lights and ingredient flags.

Traffic-light thresholds are the UK FSA/DHSC front-of-pack criteria (per 100 g food / 100 ml drink),
a published, widely used scheme. India's FSSAI has not finalised a front-of-pack rating, so we
use these and say so in the UI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schema import Nutrition

# nutrient: (low_max, high_min) for food, then for drinks
THRESHOLDS = {
    "fat": ((3.0, 17.5), (1.5, 8.75)),
    "saturates": ((1.5, 5.0), (0.75, 2.5)),
    "sugars": ((5.0, 22.5), (2.5, 11.25)),
    "salt": ((0.3, 1.5), (0.3, 0.75)),
}


@dataclass
class Light:
    nutrient: str
    value: float  # per 100 g/ml, in g
    level: str  # low | medium | high


def traffic_lights(n: Nutrition, drink: bool = False) -> list[Light]:
    values = {
        "fat": n.total_fat_g,
        "saturates": n.saturated_fat_g,
        "sugars": n.total_sugars_g,
        "salt": None if n.sodium_mg is None else round(n.sodium_mg * 2.5 / 1000, 2),
    }
    out = []
    for k, v in values.items():
        if v is None:
            continue
        low, high = THRESHOLDS[k][1 if drink else 0]
        out.append(Light(k, v, "low" if v <= low else "high" if v > high else "medium"))
    return out


# FSSAI (Labelling and Display) Regulations, 2020 list these allergens for mandatory declaration.
ALLERGENS = {
    "gluten": r"wheat|maida|atta|semolina|sooji|rava|barley|rye|oats?\b|gluten",
    "milk": r"milk|dairy|whey|casein|butter|ghee|cream|cheese|lactose|paneer|curd",
    "egg": r"\begg",
    "peanut": r"peanut|groundnut",
    "tree nuts": r"almond|cashew|pistachio|walnut|hazelnut|nuts\b",
    "soy": r"\bsoy|soya",
    "fish": r"\bfish",
    "crustacean": r"shrimp|prawn|crab|lobster",
    "sulphite": r"sulphite|sulfite|INS\s*22[0-8]",
    "sesame": r"sesame|\btil\b",
    "mustard": r"mustard",
}
FLAGS = {
    "palm oil": r"\bpalm\b|palmolein",
    "added sugar": r"\bsugar\b|glucose|fructose|dextrose|maltodextrin|invert\s+syrup|corn\s+syrup|jaggery|honey",
    "artificial sweetener": r"aspartame|sucralose|acesulfame|saccharin|INS\s*9(50|51|54|55)",
    "flavour enhancer (MSG)": r"monosodium glutamate|\bMSG\b|INS\s*6(21|27|31|35)",
    "synthetic colour": r"tartrazine|sunset yellow|allura|carmoisine|ponceau|INS\s*1(02|10|22|24|29|33)\b",
    "preservative": r"benzoate|sorbate|INS\s*2(00|02|11|11|23)\b|TBHQ|INS\s*319",
    "hydrogenated fat": r"hydrogenated|vanaspati|interesterified",
}


def ingredient_flags(text: str | None) -> dict[str, list[str]]:
    if not text:
        return {"allergens": [], "flags": []}
    return {
        "allergens": [k for k, p in ALLERGENS.items() if re.search(p, text, re.IGNORECASE)],
        "flags": [k for k, p in FLAGS.items() if re.search(p, text, re.IGNORECASE)],
    }


def sanity_checks(n: Nutrition) -> list[str]:
    """Cheap consistency checks that catch misreads (and some mislabelled packs)."""
    warn = []
    macros = [n.protein_g, n.carbohydrate_g, n.total_fat_g]
    if all(v is not None for v in macros):
        if sum(macros) > 101:
            warn.append(f"protein + carbohydrate + fat = {sum(macros):.1f} g, more than 100 g per 100 g")
        if n.energy_kcal is not None:
            atwater = 4 * n.protein_g + 4 * n.carbohydrate_g + 9 * n.total_fat_g
            if atwater > 40 and abs(atwater - n.energy_kcal) / atwater > 0.2:
                warn.append(
                    f"energy {n.energy_kcal:.0f} kcal differs from 4·P + 4·C + 9·F = {atwater:.0f} kcal by over 20%"
                )
    if n.total_sugars_g is not None and n.carbohydrate_g is not None and n.total_sugars_g > n.carbohydrate_g + 0.5:
        warn.append("sugars are higher than total carbohydrate")
    if n.saturated_fat_g is not None and n.total_fat_g is not None and n.saturated_fat_g > n.total_fat_g + 0.2:
        warn.append("saturated fat is higher than total fat")
    if n.added_sugars_g is not None and n.total_sugars_g is not None and n.added_sugars_g > n.total_sugars_g + 0.5:
        warn.append("added sugars are higher than total sugars")
    return warn
