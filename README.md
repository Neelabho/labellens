# LabelLens

**Photograph the nutrition table on a packaged food. A model running on your own computer reads it, converts everything to per 100 g, and tells you what's high in fat, sugar and salt.**

LabelLens ships with a benchmark built for this job. It has 60 nutrition-table photos of Indian-barcode products. The gold values were read from each photo, not copied from a crowd database. That turned out to matter: **Open Food Facts' own numbers match the label in its own selected photo for only 62% of products.**

Everything runs locally on a 24 GB Mac: no API keys, no uploads.

![Scanning a Lay's label](docs/scan.jpg)

## What it does

- **Web app**: drop or take a photo (on a phone, `capture` opens the camera). It shows FSA-style traffic lights, the full per-100 g table, consistency checks, and, from an optional ingredients photo, allergens (FSSAI 2020 list), palm oil, added sugars, sweeteners, MSG and synthetic colours.
- **REST API**: FastAPI, docs at `/docs`. `POST /api/scan` (multipart image) returns JSON; `GET /api/benchmark` returns the leaderboard.
- **Four readers**, all local:

| reader | how |
|---|---|
| `vlm:gemma3:4b` | a vision-language model reads the photo directly, with JSON-schema-constrained output |
| `ocr+llm:qwen3:8b` | Apple Vision OCR (on-device), rows rebuilt from bounding boxes, then a text LLM fills the schema |
| `ocr+rules` | the same OCR plus hand-written rules that find the per-100 g column. No model |
| `cascade` (default) | gemma3:4b first. If its numbers fail the consistency checks, re-read with OCR + qwen3:8b |

- **Normalisation**: kJ → kcal, salt → sodium (÷ 2.5), and per-serving → per 100 g when that's all the pack prints.
- **Consistency checks** that catch misreads:
  - macros add up to at most 100 g;
  - energy is within 20% of 4·protein + 4·carbs + 9·fat (Atwater);
  - sugars ≤ carbohydrate, saturated fat ≤ fat, added sugars ≤ total sugars.

## Benchmark

58 usable labels (2 of the 60 photos show mineral water with no nutrition table). A field is correct within ±2%, or ±0.15 g / ±2 kcal / ±5 mg for small values. "Whole label" means every core field is correct: energy, protein, carbohydrate, sugars, fat, saturated fat and sodium.

![Benchmark tab](docs/benchmark.jpg)

| reader | whole label correct | field accuracy | energy | sugars | fat | sat. fat | sodium | failures | median s/label |
|---|---|---|---|---|---|---|---|---|---|
| `cascade` | 69.0% | 87.9% | 95% | 89% | 93% | 90% | 84% | 0 | 3.5 |
| `vlm:gemma3:4b` | 63.8% | 84.4% | 90% | 86% | 89% | 84% | 76% | 0 | 3.5 |
| `ocr+llm:qwen3:8b` | 63.8% | 81.5% | 96% | 80% | 80% | 76% | 84% | 0 | 3.9 |
| `ocr+rules` | 25.9% | 56.2% | 61% | 56% | 60% | 42% | 55% | 0 | 0.1 |

What the numbers say:

- **The two model readers fail differently.** OCR + qwen3:8b is best on energy and sodium, the fields where units and kJ/kcal pairs trip up the vision model. gemma3:4b is better on sugars and fats, where OCR loses row alignment on crumpled packs.
- **The consistency checks are a free verifier.** On gemma3:4b's output they flagged 7 labels and every flag was a real misread (no false alarms). Re-reading only those 7 with the other pipeline raised whole-label accuracy from 63.8% to 69.0% and field accuracy from 84.4% to 87.9%, at almost no added median latency. One caveat: the cascade was picked on this same set (two orders tried, no other tuning), so treat the gain as indicative.
- **Rules alone get 56% of fields.** Most failures are labels the rules don't anticipate: running text ("Energy-492kcal/[2], Protein-4.7g…"), rotated photos, split two-column tables, and %RDA columns that sit where a value should.

### How reliable is crowd data?

The same 58 photos were compared with what Open Food Facts stores for each product. **Only 62.1% of products match their own photo on every field** (86.2% of individual fields). Some mismatches are recipe changes since the photo. Others are data-entry errors: ketchup sodium stored as 932,099 mg (a g/mg slip), "added sugars 100 g" on honey whose label says 0 g, a cola stored at 100 kcal per 100 ml. A benchmark scored against the crowd numbers would penalise a model for reading the label correctly.

### The gold set

[`data/gold.jsonl`](data/gold.jsonl) holds per-100 g values for 60 products, read from each photo. I transcribed them with AI assistance and checked them against the photo. Every row passes the same consistency checks used on model output (a unit test enforces this). Values printed as limits ("<0.1 g", "not more than 7%") or hidden by creases or fingers are left out rather than guessed, and each row's `note` says what makes the photo hard: rotation, glare, running text, kJ only, per-serving only, multilingual tables. If you find a mistake, please open an issue.

Photos come from [Open Food Facts](https://world.openfoodfacts.org) (images CC BY-SA 3.0, database ODbL). Product codes start with India's GS1 prefix 890, one product per brand, picked by scan count. The scripts that build the set are in [`scripts/`](scripts/). The Open Food Facts search API now needs an account, so candidates come from its Hugging Face dump through the datasets-server filter API.

## Run it

Requirements: macOS (Apple Vision OCR), Python 3.12+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
ollama pull gemma3:4b && ollama pull qwen3:8b
uv sync
uv run labellens serve                      # http://127.0.0.1:8100
uv run labellens scan path/to/label.jpg     # JSON on the command line
uv run labellens bench ocr+rules vlm:gemma3:4b ocr+llm:qwen3:8b cascade
```

Model outputs are cached in `results/raw/`, so re-scoring is instant. Delete a folder to re-run that reader. On Linux the `vlm:` reader works, but the OCR readers need macOS.

## Layout

```
src/labellens/
  ocr.py       Apple Vision OCR via pyobjc, row reconstruction from boxes
  extract.py   the four readers, image prep (EXIF rotation, resizing)
  schema.py    output schema, kJ / salt / per-serving normalisation
  score.py     traffic lights, consistency checks, ingredient flags
  bench.py     scoring against gold, Open Food Facts agreement
  api.py       FastAPI + web UI (web/)
scripts/       candidate fetching and image download
data/          benchmark.jsonl, gold.jsonl, images/
results/       leaderboard and cached model outputs
```

## Limits

- Traffic-light thresholds are the UK FSA front-of-pack criteria. India's FSSAI has not finalised a front-of-pack scheme.
- 58 labels is a small benchmark: a difference of one label is 1.7 points.
- The tool reads labels; it does not judge food. Always check the pack.

## License

MIT for the code. Images and Open Food Facts data keep their own licences (CC BY-SA 3.0 / ODbL).
