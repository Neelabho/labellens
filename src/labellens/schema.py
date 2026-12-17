"""The nutrition facts we extract, always normalised to per 100 g (or 100 ml)."""

from __future__ import annotations

from pydantic import BaseModel, Field

FIELDS = {  # field: (unit, label)
    "energy_kcal": ("kcal", "Energy"),
    "protein_g": ("g", "Protein"),
    "carbohydrate_g": ("g", "Carbohydrate"),
    "total_sugars_g": ("g", "Total sugars"),
    "added_sugars_g": ("g", "Added sugars"),
    "total_fat_g": ("g", "Total fat"),
    "saturated_fat_g": ("g", "Saturated fat"),
    "trans_fat_g": ("g", "Trans fat"),
    "fiber_g": ("g", "Dietary fibre"),
    "sodium_mg": ("mg", "Sodium"),
    "cholesterol_mg": ("mg", "Cholesterol"),
}


class Nutrition(BaseModel):
    """Values per 100 g / 100 ml. None means not printed on the label."""

    energy_kcal: float | None = None
    protein_g: float | None = None
    carbohydrate_g: float | None = None
    total_sugars_g: float | None = None
    added_sugars_g: float | None = None
    total_fat_g: float | None = None
    saturated_fat_g: float | None = None
    trans_fat_g: float | None = None
    fiber_g: float | None = None
    sodium_mg: float | None = None
    cholesterol_mg: float | None = None

    def present(self) -> dict[str, float]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class Extraction(BaseModel):
    nutrition: Nutrition
    basis: str = Field("100g", description="'100g', '100ml' or 'serving' as printed")
    serving_size_g: float | None = None
    ingredients: str | None = None
    raw: dict | None = None  # what the model returned, for debugging
    method: str = ""
    seconds: float = 0.0
    error: str | None = None


# JSON schema handed to the model (Ollama structured outputs). Values as printed, with their basis.
LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "basis": {
            "type": "string",
            "enum": ["100g", "100ml", "serving"],
            "description": "Which column the numbers come from; prefer the per 100 g / 100 ml column",
        },
        "serving_size_g": {"type": ["number", "null"]},
        "energy": {"type": ["number", "null"]},
        "energy_unit": {"type": "string", "enum": ["kcal", "kJ"]},
        "protein_g": {"type": ["number", "null"]},
        "carbohydrate_g": {"type": ["number", "null"]},
        "total_sugars_g": {"type": ["number", "null"]},
        "added_sugars_g": {"type": ["number", "null"]},
        "total_fat_g": {"type": ["number", "null"]},
        "saturated_fat_g": {"type": ["number", "null"]},
        "trans_fat_g": {"type": ["number", "null"]},
        "fiber_g": {"type": ["number", "null"]},
        "sodium_mg": {"type": ["number", "null"]},
        "salt_g": {"type": ["number", "null"]},
        "cholesterol_mg": {"type": ["number", "null"]},
    },
}
# Every key is required (values may be null) so the model has to consider each nutrient.
LABEL_SCHEMA["required"] = list(LABEL_SCHEMA["properties"])


def normalise(raw: dict) -> tuple[Nutrition, str, float | None]:
    """Convert a model's raw label reading into per-100 g values."""
    basis = raw.get("basis") or "100g"
    serving = raw.get("serving_size_g")
    factor = 1.0
    if basis == "serving" and serving:
        factor = 100.0 / serving

    def num(k: str) -> float | None:
        v = raw.get(k)
        if v is None or isinstance(v, bool):
            return None
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return round(v * factor, 3)

    energy = num("energy")
    if energy is not None and (raw.get("energy_unit") or "kcal").lower() == "kj":
        energy = round(energy / 4.184, 1)
    sodium = num("sodium_mg")
    if sodium is None and (salt := num("salt_g")) is not None:
        sodium = round(salt / 2.5 * 1000, 1)
    n = Nutrition(
        energy_kcal=energy,
        protein_g=num("protein_g"),
        carbohydrate_g=num("carbohydrate_g"),
        total_sugars_g=num("total_sugars_g"),
        added_sugars_g=num("added_sugars_g"),
        total_fat_g=num("total_fat_g"),
        saturated_fat_g=num("saturated_fat_g"),
        trans_fat_g=num("trans_fat_g"),
        fiber_g=num("fiber_g"),
        sodium_mg=sodium,
        cholesterol_mg=num("cholesterol_mg"),
    )
    return n, basis, serving
