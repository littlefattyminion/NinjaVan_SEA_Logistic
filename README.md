# SEA Logistics RAG — Address Intelligence Platform

> Retrieval-Augmented Generation pipeline for extracting, scoring, and standardizing multilingual Southeast Asian addresses in last-mile logistics delivery systems.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Quick Start](#quick-start)
5. [Backend API](#backend-api)
6. [Frontend](#frontend)
7. [NLP Pipeline Stages](#nlp-pipeline-stages)
8. [RAG Engine](#rag-engine)
9. [Knowledge Base](#knowledge-base)
10. [Quality Scoring](#quality-scoring)
11. [Supported Countries](#supported-countries)
12. [Configuration & Scaling](#configuration--scaling)
13. [Contributing](#contributing)

---

## Overview

Southeast Asian addresses are notoriously hard to parse. They span six countries, multiple scripts, dozens of administrative hierarchies, and are often written informally — mixing abbreviations, landmark references, and local dialects.

This platform solves three logistics problems:

| Problem | Solution |
|---|---|
| Unstructured, multilingual address inputs | 6-stage NLP extraction pipeline |
| Unknown address quality at ingestion | Composite 0–100 quality score with automated routing |
| No institutional knowledge about SEA address schemas | RAG engine over a curated logistics knowledge base |

**Supported countries:** Philippines · Indonesia · Vietnam · Malaysia · Thailand · Singapore

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Client (Browser)                         │
│  Address Parser · Batch Processor · RAG Query · Analytics       │
└────────────────────────┬────────────────────────────────────────┘
                         │ HTTP / REST
┌────────────────────────▼────────────────────────────────────────┐
│                    FastAPI Backend                               │
│                                                                 │
│  ┌─────────────────┐   ┌──────────────────┐   ┌─────────────┐  │
│  │  NLP Pipeline   │   │   RAG Engine     │   │  Analytics  │  │
│  │                 │   │                  │   │  & Audit    │  │
│  │ 1. Lang Detect  │   │ ┌──────────────┐ │   │             │  │
│  │ 2. Normalize    │   │ │ Vector Store │ │   │  Stats API  │  │
│  │ 3. NER Extract  │   │ │  (TF-IDF /   │ │   │  Audit Log  │  │
│  │ 4. Quality Score│   │ │   FAISS)     │ │   │             │  │
│  │ 5. Standardize  │   │ └──────┬───────┘ │   └─────────────┘  │
│  │ 6. Issue Detect │   │        │         │                     │
│  └─────────────────┘   │ ┌──────▼───────┐ │                     │
│                        │ │  Knowledge   │ │                     │
│                        │ │    Base      │ │                     │
│                        │ │  (12 docs)   │ │                     │
│                        │ └──────────────┘ │                     │
│                        └──────────────────┘                     │
└─────────────────────────────────────────────────────────────────┘
```

### Data flow

```
Raw Address Input
      │
      ▼
[Language Detection] ──────────── Country + language label
      │
      ▼
[Normalization] ────────────────── Expand abbreviations, fix spelling, strip fillers
      │
      ▼
[Component Extraction (NER)] ───── UNIT · STREET_NUM · STREET · VILLAGE
      │                            DISTRICT · PROVINCE · POSTAL · COUNTRY
      ▼
[Quality Scoring] ──────────────── Completeness 40% + Confidence 35% + Deliverability 25%
      │
      ▼
[Standardization] ──────────────── Canonical ordering per country schema
      │
      ▼
[Issue Detection + Routing] ────── auto_accept ≥80 · needs_review 50–79 · reject <50
      │
      ▼
[RAG Enrichment] ───────────────── Retrieve relevant knowledge docs for context
      │
      ▼
ParsedAddress (structured JSON output)
```

---

## Project Structure

```
NinjaVan_SEA_Logistics/
│
├── sea_address_agent.py        # Core NLP pipeline (zero external dependencies)
│   ├── LanguageDetector        # Heuristic country + language detection
│   ├── Normalizer              # Abbreviation expansion + misspelling correction
│   ├── ComponentExtractor      # Country-specific regex NER (6 country extractors)
│   ├── QualityScorer           # Composite 0–100 scoring model
│   ├── AddressStandardizer     # Canonical address assembly
│   ├── IssueDetector           # Quality issue flagging
│   └── SEAAddressAgent         # Main orchestrator class
│
├── run_demo.py                 # CLI runner + batch CSV processor
├── tests.py                    # 28-test pytest suite
│
├── rag_backend/
│   ├── main.py                 # FastAPI application + RAG engine
│   │   ├── KNOWLEDGE_BASE      # 12 curated SEA logistics documents
│   │   ├── SimpleVectorStore   # TF-IDF cosine similarity retrieval
│   │   ├── RAGEngine           # Retrieve → synthesize orchestrator
│   │   └── API routes          # /parse /batch /query /knowledge /stats /audit
│   └── requirements.txt
│
└── rag_frontend/
    └── index.html              # Full SPA — 6 panels, zero dependencies
        ├── Address Parser      # Live NLP parse with RAG context
        ├── Batch Processor     # Multi-address processing
        ├── RAG Query           # Natural language knowledge search
        ├── Knowledge Base      # Browse + filter documents
        ├── Analytics           # Live metrics dashboard
        └── Architecture        # Pipeline + scaling docs
```

---

## Quick Start

### Prerequisites

- Python 3.9 or higher
- No external ML libraries required for the base pipeline

### 1. Install dependencies

```bash
cd Ninia_SEA_Logistics/rag_backend
pip install -r requirements.txt
```

### 2. Run the backend API

```bash
python main.py
# Server starts at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

### 3. Open the frontend

Open `rag_frontend/index.html` directly in your browser — it works fully offline using the built-in inline pipeline. Point it to the backend for live API calls.

### 4. Try the CLI demo

```bash
cd sea_logistics
python run_demo.py                                      # 8 built-in demo addresses
python run_demo.py --address "blk 12 brgy san isidro paranaque 1700"
python run_demo.py --address "jl raya bogor jakarta" --country ID
python run_demo.py --batch addresses.csv --output results.csv
python run_demo.py --json
```

### 5. Use the Python API directly

```python
from sea_address_agent import SEAAddressAgent, Country

agent = SEAAddressAgent()

# Single address
result = agent.process("blk 12 lot 8 mabuhay st brgy san isidro paranaque 1700")

print(result.standardized_line)
# → Block 12, Block 12 Lot 8 Mabuhay Street, Barangay San Isidro, Paranaque, 1700, Philippines

print(result.quality.overall)         # 85
print(result.quality.routing_action)  # RoutingAction.AUTO_ACCEPT

for comp in result.components:
    print(f"{comp.type.value}: {comp.value}  ({int(comp.confidence * 100)}%)")

# Batch
results = agent.process_batch([
    "jl raya bogor no 47 kelurahan ciracas jakarta 13740",
    "123 duong nguyen hue quan 1 ho chi minh 700000",
])

# Serialize to dict / JSON
import json
print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
```

---

## Backend API

Base URL: `http://localhost:8000`

Interactive Swagger docs: `http://localhost:8000/docs`

### Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/parse` | Parse and standardize a single address |
| `POST` | `/batch` | Process up to 100 addresses |
| `POST` | `/query` | RAG natural language query |
| `POST` | `/retrieve` | Retrieve knowledge docs without synthesis |
| `GET` | `/knowledge` | Browse knowledge base (filterable) |
| `GET` | `/stats` | Pipeline analytics and metrics |
| `GET` | `/audit` | Processing audit log |
| `POST` | `/feedback` | Submit correction feedback |
| `GET` | `/countries` | Supported countries with schema info |
| `GET` | `/health` | Health check |

### Example: Parse a single address

```bash
curl -X POST http://localhost:8000/parse \
  -H "Content-Type: application/json" \
  -d '{"address": "blk 12 lot 8 mabuhay st brgy san isidro paranaque 1700", "country_hint": "PH"}'
```

Response:

```json
{
  "detected_country": "PH",
  "detected_language": "Filipino/English",
  "quality_score": 85,
  "completeness_score": 75,
  "confidence_score": 87,
  "deliverability_score": 100,
  "routing_action": "auto_accept",
  "components": {
    "unit": {"value": "Block 12", "confidence": 88},
    "street_name": {"value": "Mabuhay Street", "confidence": 80},
    "village_barangay": {"value": "San Isidro", "confidence": 90},
    "district_city": {"value": "Paranaque", "confidence": 85},
    "postal_code": {"value": "1700", "confidence": 95}
  },
  "standardized_line": "Block 12, Mabuhay Street, Barangay San Isidro, Paranaque, 1700, Philippines",
  "standardized_multiline": [
    "Block 12, Mabuhay Street, Barangay San Isidro",
    "Paranaque",
    "1700  Philippines"
  ],
  "issues": [],
  "corrections": [
    {"original": "blk", "corrected": "Block", "type": "abbreviation"},
    {"original": "brgy", "corrected": "Barangay", "type": "abbreviation"},
    {"original": "st", "corrected": "Street", "type": "abbreviation"}
  ]
}
```

### Example: RAG query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What causes delivery failures in Southeast Asia?", "country": "PH"}'
```

### Example: Batch processing

```bash
curl -X POST http://localhost:8000/batch \
  -H "Content-Type: application/json" \
  -d '{
    "addresses": [
      "jl raya bogor no 47 jakarta 13740",
      "88/2 moo 5 tambon nong prue chonburi 20150",
      "near the market"
    ]
  }'
```

---

## Frontend

The frontend (`rag_frontend/index.html`) is a single-file SPA with zero external dependencies. It runs fully offline using the built-in pipeline simulation, or connects to the FastAPI backend for live processing.

### Panels

**Address Parser** — paste any address and run the full 6-stage pipeline. Displays quality score cards, extracted components with individual confidence bars, the standardized output, detected issues, corrections applied, and RAG knowledge context that informed the parse.

**Batch Processor** — paste up to 100 addresses (one per line) and process them all at once. Shows a routing summary with auto-accept / needs-review / reject counts and a score breakdown per row.

**RAG Query** — natural language search over the 12-document knowledge base. Retrieves relevant documents ranked by TF-IDF cosine similarity and synthesizes an answer. Try queries like "What is the RT/RW format in Indonesia?" or "When should an address be rejected?"

**Knowledge Base** — full browser of all knowledge documents with category filters: Address Format, Delivery Failure, Quality Scoring, Postal Reference, Standardization.

**Analytics** — live metrics dashboard showing processing volume, routing distribution bar, country breakdown, and audit log entry count. Updates in real time as you process addresses.

**Architecture** — interactive documentation of all 6 pipeline stages and the RAG architecture with production scaling recommendations.

---

## NLP Pipeline Stages

### Stage 1 — Language Detection

Heuristic keyword scoring over 6 country signal lists. Each list contains administrative terms, city names, and abbreviations unique to that country. The country with the highest keyword hit count wins. Falls back to postal code length when no keywords match.

```
"brgy san isidro paranaque"  →  Country.PH, "Filipino/English"
"kelurahan ciracas jakarta"  →  Country.ID, "Bahasa Indonesia"
```

### Stage 2 — Normalization

Three passes:

1. **Filler phrase removal** — strips landmark references: `near`, `beside`, `in front of`, `katabi ng`, `dekat`, `depan`, and equivalents in Tagalog, Bahasa, and Thai.
2. **Misspelling correction** — dictionary lookup for common errors: `philipines → Philippines`, `malayasia → Malaysia`, `veitnam → Vietnam`.
3. **Abbreviation expansion** — country-specific and global maps: `brgy → Barangay`, `jl → Jalan`, `jln → Jalan`, `st → Street`, `blk → Block`, `subd → Subdivision`, `ncr → Metro Manila`, and 40+ others.

### Stage 3 — Component Extraction (NER)

Rule-based named entity recognition using country-specific regex patterns. Extracts eight component types:

| Component | Description |
|---|---|
| `unit` | Apartment, block, lot, suite, floor |
| `street_number` | House or building number |
| `street_name` | Full street name including type |
| `village_barangay` | Barangay (PH), Kelurahan (ID), Phường (VN), Kampung (MY), Tambon (TH) |
| `district_city` | City, Kecamatan, Quận, Mukim, Amphoe |
| `province_state` | Province, Provinsi, Tỉnh, Negeri, Changwat |
| `postal_code` | Country-validated postal code |
| `country` | Canonical country name |

### Stage 4 — Quality Scoring

Composite score weighted across three dimensions:

```
Overall = Completeness × 0.40 + Confidence × 0.35 + Deliverability × 0.25
```

**Completeness** — percentage of country-required components present. Required sets differ by country: Philippines requires `street_name + village_barangay + district_city + postal_code`; Singapore requires `unit + street_name + postal_code`.

**Confidence** — weighted average of individual component extraction confidence scores (each component carries a 0.0–1.0 confidence from the extractor).

**Deliverability** — binary presence scoring: postal code present (+50), city/district present (+30), street name present (+20).

### Stage 5 — Standardization

Assembles extracted components into canonical order per country schema, producing both a single-line and a multiline (3-line) address suitable for shipping labels.

```
Philippines: Unit → Street No. → Street → Barangay → City → Province → Postal → Country
Indonesia:   Street → No. → Kelurahan → Kecamatan → Province → Postal → Country
Vietnam:     No. → Street → Ward → District → Province → Postal → Country
```

### Stage 6 — Issue Detection + Routing

Flags quality issues and assigns a routing action:

| Score | Action | Logistics workflow |
|---|---|---|
| 80–100 | `auto_accept` | Route directly to carrier, no human review |
| 50–79 | `needs_review` | Queue for agent review or trigger SMS confirmation |
| 0–49 | `reject` | Block dispatch, trigger address re-collection |

Common detected issues: missing postal code, no street name or unit, city not identified, low-confidence components, address too short, missing Vietnamese diacritics.

---

## RAG Engine

### How it works

The RAG engine augments every address parse and natural language query with retrieved knowledge from a curated document store.

1. **Indexing** — on startup, all 12 knowledge documents are tokenized and indexed as TF-IDF vectors.
2. **Retrieval** — for each query or address parse, the engine computes cosine similarity between the query vector and all document vectors, returning the top-K most relevant chunks. An optional country filter restricts retrieval to country-specific and universal documents.
3. **Synthesis** — retrieved chunks are injected as context and a structured answer is generated. In the current implementation this is rule-based; in production, replace with an LLM call (see [Production Scaling](#configuration--scaling)).

### Retrieval example

```python
engine = RAGEngine()

# Natural language query
result = engine.answer_query("What is the RT/RW format in Indonesia?")
print(result["answer"])
print(result["retrieved_docs"])   # list of matched docs with relevance scores
print(result["confidence"])       # 0.0–1.0

# Address-contextual retrieval
docs = engine.retrieve("PH address format barangay", country="PH", top_k=3)
```

---

## Knowledge Base

12 curated documents across 5 categories:

| Category | Documents |
|---|---|
| `address_format` | Country-specific address schemas for PH, ID, VN, MY, TH, SG |
| `delivery_failure` | Common SEA failure causes, Philippines last-mile challenges |
| `quality_scoring` | Score tier interpretation and routing guidance |
| `postal_reference` | Postal code formats and validation rules for all 6 countries |
| `standardization` | Best practices, Indonesian RT/RW handling, diacritics guidance |

### Adding documents

Add a new entry to the `KNOWLEDGE_BASE` list in `rag_backend/main.py`:

```python
{
    "id": "my-doc-001",
    "category": "address_format",          # or delivery_failure / quality_scoring / etc.
    "country": "MY",                        # or "ALL" for country-agnostic docs
    "title": "Malaysia Postal Code Guide",
    "content": "Full document text goes here...",
    "tags": ["malaysia", "postal", "poskod"],
}
```

The vector store re-indexes automatically on next startup.

---

## Quality Scoring

### Score interpretation

```
0 ──────────── 50 ──────────── 80 ──────────── 100
│    REJECT    │ NEEDS REVIEW  │  AUTO-ACCEPT  │
│  Re-collect  │  Agent / SMS  │  Route direct │
```

### Score calculation details

```python
# Completeness: % of required fields found
required_fields = {
    "PH": ["street_name", "village_barangay", "district_city", "postal_code"],
    "ID": ["street_name", "village_barangay", "district_city", "postal_code"],
    "VN": ["street_name", "district_city", "province_state", "postal_code"],
    "MY": ["street_name", "district_city", "province_state", "postal_code"],
    "TH": ["village_barangay", "district_city", "province_state", "postal_code"],
    "SG": ["unit", "street_name", "postal_code"],
}
completeness = len(found_required) / len(total_required) * 100

# Confidence: average component confidence
confidence = mean([c.confidence for c in components]) * 100

# Deliverability: binary field presence
deliverability = (50 if postal_present else 0) + \
                 (30 if city_present   else 0) + \
                 (20 if street_present else 0)

# Overall composite
overall = completeness * 0.40 + confidence * 0.35 + deliverability * 0.25
```

---

## Supported Countries

| Country | Code | Postal | Key Admin Levels | Language(s) |
|---|---|---|---|---|
| Philippines | `PH` | 4-digit | Barangay → City → Province | Filipino / English |
| Indonesia | `ID` | 5-digit | Kelurahan → Kecamatan → Kota/Kab → Provinsi | Bahasa Indonesia |
| Vietnam | `VN` | 6-digit | Phường/Xã → Quận/Huyện → Tỉnh/TP | Vietnamese |
| Malaysia | `MY` | 5-digit | Taman/Kampung → Bandar → Negeri | Bahasa Malaysia / English |
| Thailand | `TH` | 5-digit | Tambon → Amphoe → Changwat | Thai / English |
| Singapore | `SG` | 6-digit | Block → Street → Planning Area | English / Singlish |

### Adding a new country

Six steps to add support for a new country:

1. Add an entry to the `Country` enum in `sea_address_agent.py`
2. Add detection keywords to `LanguageDetector._SIGNALS`
3. Add abbreviation map to `Normalizer`
4. Add extraction method `_extract_xx()` in `ComponentExtractor`
5. Add required component list to `QualityScorer._REQUIRED`
6. Add canonical component order to `AddressStandardizer._ORDER`

---

## Configuration & Scaling

### Running tests

```bash
pip install pytest
python -m pytest tests.py -v
# 28 tests — all should pass
```

### Environment variables

The backend currently requires no environment variables. For production LLM synthesis, add:

```bash
ANTHROPIC_API_KEY=sk-ant-...     # For Claude-based synthesis
OPENAI_API_KEY=sk-...            # Alternative: GPT-4 synthesis
VECTOR_DB_URL=...                # Pinecone / Weaviate connection string
```

### Production scaling path

**Embeddings** — replace `SimpleVectorStore` (TF-IDF) with `sentence-transformers` using the `paraphrase-multilingual-MiniLM-L12-v2` model, which supports all 6 SEA languages out of the box for semantic similarity beyond keyword overlap.

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
embeddings = model.encode([doc["content"] for doc in KNOWLEDGE_BASE])
```

**Vector database** — for production scale (millions of addresses), swap in FAISS for self-hosted sub-10ms ANN search, or a managed service like Pinecone or Weaviate:

```python
import faiss
import numpy as np
index = faiss.IndexFlatIP(embedding_dim)
index.add(np.array(embeddings).astype("float32"))
```

**LLM synthesis** — replace the rule-based `_synthesize()` method with a Claude or GPT-4 call, injecting the retrieved chunks as structured context:

```python
import anthropic
client = anthropic.Anthropic()

def synthesize_with_llm(query, retrieved_docs):
    context = "\n\n".join(f"[{d['title']}]\n{d['content']}" for d in retrieved_docs)
    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer based only on the context provided:"
        }]
    )
    return response.content[0].text
```

**Geocoding enrichment** — add a post-processing step that calls Google Maps, HERE, or OpenStreetMap Nominatim with the standardized address to enrich outputs with lat/lng coordinates and validated place IDs.

**Database persistence** — replace the in-memory `_audit_log` list with PostgreSQL + pgvector to persist audit trails and enable vector search directly in the database:

```bash
pip install asyncpg pgvector sqlalchemy
```

---

## Contributing

When adding support for a new SEA country or administrative schema:

1. Add at least 3 real-world test addresses to `tests.py`
2. Document the address hierarchy in `KNOWLEDGE_BASE`
3. Add postal code format and range to the postal reference document
4. Verify abbreviation maps against official postal authority documentation

When adding knowledge base documents:

- Keep each document focused on a single topic (one country, one concept)
- Include concrete examples and abbreviation lists — these improve retrieval precision
- Tag generously; tags are included in the TF-IDF index

---

*Built for the SEA logistics community — contributions, corrections, and additional country schemas welcome.*
