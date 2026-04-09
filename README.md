# NinjaVan_SEA_Logistic
A production-ready NLP pipeline for extracting, scoring, and standardizing multilingual Southeast Asian addresses for logistics delivery systems.

## Supported Countries
| Country | Code | Postal Format | Address Hierarchy |
|---------|------|--------------|-------------------|
| Philippines | PH | 4-digit | Unit → Brgy → City → Province |
| Indonesia | ID | 5-digit | Jl → Kelurahan → Kecamatan → Kota/Prov |
| Vietnam | VN | 6-digit | Số → Đường → Phường → Quận → Tỉnh |
| Malaysia | MY | 5-digit | No → Jalan → Taman → Negeri |
| Thailand | TH | 5-digit | Moo → Tambon → Amphoe → Changwat |
| Singapore | SG | 6-digit | Blk → Street → District |

## Pipeline Stages

```
Raw Input
   │
   ▼
[1] Language / Country Detection   (heuristic keyword scoring)
   │
   ▼
[2] Normalization                   (abbreviation expansion, misspelling correction,
   │                                 filler word removal)
   ▼
[3] Component Extraction (NER)      (regex + country-specific grammar rules)
   │                                 → UNIT, STREET_NUM, STREET_NAME, VILLAGE,
   │                                   DISTRICT, PROVINCE, POSTAL_CODE, COUNTRY
   ▼
[4] Quality Scoring                 (completeness 40% + confidence 35% + deliverability 25%)
   │
   ▼
[5] Standardization                 (canonical ordering per country schema)
   │
   ▼
[6] Issue Detection & Routing       (auto-accept ≥80 / review 50-79 / reject <50)
   │
   ▼
ParsedAddress (structured output)
```

## Quick Start

```python
from sea_address_agent import SEAAddressAgent, Country

agent = SEAAddressAgent()

# Single address
result = agent.process("blk 12 lot 8 mabuhay st brgy san isidro paranaque 1700")

print(result.standardized_line)       # canonical single-line address
print(result.standardized_multiline)  # list of address lines
print(result.quality.overall)         # 0-100 composite score
print(result.quality.routing_action)  # auto_accept / needs_review / reject
print(result.detected_country)        # Country.PH

# Access components
for comp in result.components:
    print(f"{comp.type.value}: {comp.value} ({int(comp.confidence*100)}% conf)")

# With country hint
result = agent.process("123 main st 10200", country_hint=Country.PH)

# Batch processing
results = agent.process_batch([
    "jl raya bogor no 47 jakarta 13740",
    "quan 1 ho chi minh 700000",
])

# Serialise to dict / JSON
import json
print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
```

## CLI Usage

```bash
# Run built-in demo (8 addresses across 6 countries)
python run_demo.py

# Parse a single address
python run_demo.py --address "blk 12 lot 8 mabuhay st paranaque 1700"

# With country hint
python run_demo.py --address "no 7 jln tun razak kl 50470" --country MY

# JSON output
python run_demo.py --json

# Batch process a CSV file
python run_demo.py --batch addresses.csv --output results.csv
```

### CSV batch format
Input CSV must have an `address` column (or the first column is used):
```csv
address
"blk 12 lot 8 mabuhay st paranaque 1700"
"jl raya bogor no 47 jakarta 13740"
```

Output CSV includes: `standardized_line`, `detected_country`, `quality_score`,
`completeness_score`, `confidence_score`, `deliverability_score`,
`routing_action`, `issues`.

## Quality Score Tiers

| Score | Tier | Routing Action | Description |
|-------|------|----------------|-------------|
| 80–100 | High | `auto_accept` | All key components found — dispatch immediately |
| 50–79 | Medium | `needs_review` | Missing 1–2 fields — queue for agent review or SMS confirm |
| 0–49 | Low | `reject` | Critical fields absent — trigger re-collection |

## Running Tests

```bash
pip install pytest
python -m pytest tests.py -v
```

## File Structure

```
sea_logistics/
├── sea_address_agent.py   # Core pipeline: detector, normalizer, extractor, scorer
├── run_demo.py            # CLI runner + batch CSV processor
├── tests.py               # Unit + integration test suite (pytest)
└── README.md              # This file
```

## Extending the Pipeline

### Add a new country
1. Add entry to `Country` enum
2. Add detection keywords to `LanguageDetector._SIGNALS`
3. Add abbreviation map to `Normalizer`
4. Add extraction method `_extract_xx()` in `ComponentExtractor`
5. Add required components to `QualityScorer._REQUIRED`
6. Add canonical order to `AddressStandardizer._ORDER`

### Plug in a geocoding API
Override `SEAAddressAgent.process()` or add a post-processing step that calls
a geocoding service (Google Maps, HERE, OpenStreetMap Nominatim) with the
standardized address and enriches the `ParsedAddress` with lat/lng coordinates.

### Add ML-based NER
Replace `ComponentExtractor` with a fine-tuned spaCy or HuggingFace model
trained on SEA address corpora. The `ParsedAddress` data model and downstream
scoring/standardization stages require no changes.
