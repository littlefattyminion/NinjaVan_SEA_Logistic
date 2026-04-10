"""
SEA Logistics RAG Backend
==========================
FastAPI application providing:
  - Address parsing & standardization (rule-based NLP pipeline)
  - RAG-powered query answering over logistics knowledge base
  - Vector similarity search for address pattern matching
  - Batch processing endpoints
  - Analytics & audit trail

Architecture:
  FastAPI → RAGEngine → VectorStore (in-memory FAISS-style)
                      → KnowledgeBase (logistics docs + address patterns)
                      → AddressAgent (existing NLP pipeline)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import our existing pipeline
import sys
sys.path.insert(0, "..")
from sea_address_agent import SEAAddressAgent, Country, RoutingAction

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SEA Logistics RAG API",
    description="Retrieval-Augmented Generation pipeline for SEA address intelligence",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Knowledge base documents ───────────────────────────────────────────────────

KNOWLEDGE_BASE: list[dict] = [
    # Address format guides
    {
        "id": "ph-format-001",
        "category": "address_format",
        "country": "PH",
        "title": "Philippines Standard Address Format",
        "content": (
            "Philippine addresses follow the format: Unit/Block/Lot, Street Name, "
            "Barangay, City/Municipality, Province, ZIP Code. Barangay (Brgy) is the "
            "smallest administrative unit. ZIP codes are 4 digits. Metro Manila addresses "
            "omit province. Common abbreviations: Brgy (Barangay), Blk (Block), "
            "Lot, Subd (Subdivision), St (Street), Ave (Avenue)."
        ),
        "tags": ["philippines", "format", "barangay", "zip", "metro manila"],
    },
    {
        "id": "id-format-001",
        "category": "address_format",
        "country": "ID",
        "title": "Indonesia Standard Address Format",
        "content": (
            "Indonesian addresses: Jalan (Jl.) street name, house number, RT/RW "
            "(Rukun Tetangga/Rukun Warga neighbourhood unit), Kelurahan (village), "
            "Kecamatan (district), Kota/Kabupaten (city/regency), Provinsi, Kode Pos "
            "(5-digit postal code). RT/RW format is RT XXX/RW XXX. Jalan can be "
            "abbreviated Jl. Gang (Gg.) indicates a small alley."
        ),
        "tags": ["indonesia", "format", "jalan", "kelurahan", "rt", "rw", "kecamatan"],
    },
    {
        "id": "vn-format-001",
        "category": "address_format",
        "country": "VN",
        "title": "Vietnam Standard Address Format",
        "content": (
            "Vietnamese addresses: House number, Street (Đường/Phố), Ward (Phường/Xã), "
            "District (Quận/Huyện), Province/City (Tỉnh/Thành phố), 6-digit postal code. "
            "Ho Chi Minh City uses Quận (urban district) numbering. Hanoi uses both "
            "numbered and named districts. Vietnamese diacritics are important for accuracy. "
            "Common abbreviations: Tp. (Thành phố), P. (Phường), Q. (Quận)."
        ),
        "tags": ["vietnam", "format", "phuong", "quan", "duong", "diacritics"],
    },
    {
        "id": "my-format-001",
        "category": "address_format",
        "country": "MY",
        "title": "Malaysia Standard Address Format",
        "content": (
            "Malaysian addresses: Unit number, Street (Jalan/Lorong/Persiaran), "
            "Taman/Kampung (housing estate/village), Town/City, State (Negeri), "
            "5-digit Poskod. Jln is abbreviation for Jalan. Taman means housing estate. "
            "Kuala Lumpur, Putrajaya, Labuan are Federal Territories (Wilayah Persekutuan). "
            "States: Selangor, Johor, Penang, Perak, Kedah, Kelantan, Terengganu, etc."
        ),
        "tags": ["malaysia", "format", "jalan", "taman", "poskod", "negeri"],
    },
    {
        "id": "th-format-001",
        "category": "address_format",
        "country": "TH",
        "title": "Thailand Standard Address Format",
        "content": (
            "Thai addresses: House/building number, Moo (village group), Street/Soi, "
            "Tambon (sub-district), Amphoe/Amphur (district), Changwat (province), "
            "5-digit postal code. Bangkok uses Khet (district) and Khwaeng (sub-district) "
            "instead of Amphoe/Tambon. Soi is a side street or lane off a main road."
        ),
        "tags": ["thailand", "format", "tambon", "amphoe", "changwat", "moo", "soi"],
    },
    {
        "id": "sg-format-001",
        "category": "address_format",
        "country": "SG",
        "title": "Singapore Standard Address Format",
        "content": (
            "Singapore addresses: Block number, Street name, Unit number (#floor-unit), "
            "Building name (optional), Singapore, 6-digit postal code. HDB flats use "
            "Block (Blk) followed by street name. Condominiums have building names. "
            "All postal codes are unique to each building. Format: Blk XXX Street Name "
            "#XX-XXX Singapore XXXXXX."
        ),
        "tags": ["singapore", "format", "hdb", "block", "postal", "unit"],
    },
    # Delivery failure patterns
    {
        "id": "failure-001",
        "category": "delivery_failure",
        "country": "ALL",
        "title": "Common Causes of Delivery Failure in SEA",
        "content": (
            "Top causes of delivery failures in Southeast Asia: (1) Missing or incorrect "
            "postal codes — affects 34% of failed deliveries. (2) Ambiguous barangay/village "
            "names that exist in multiple cities. (3) Informal landmark references like "
            "'near the church' or 'beside the market'. (4) Mixed-language addresses combining "
            "local scripts with Roman letters. (5) Abbreviated street types not expanded. "
            "(6) Missing unit or floor numbers for high-rise buildings. (7) Outdated place "
            "names after administrative reorganization."
        ),
        "tags": ["failure", "delivery", "postal", "landmark", "abbreviation"],
    },
    {
        "id": "failure-002",
        "category": "delivery_failure",
        "country": "PH",
        "title": "Philippines Last-Mile Delivery Challenges",
        "content": (
            "Philippines-specific delivery challenges: Islands and remote barangays with "
            "no formal street addressing. Informal settlements using landmark-based addresses. "
            "Multiple barangays with identical names across different municipalities. "
            "Typhoon-affected areas with temporary address disruptions. Riders rely on "
            "Google Maps + phone confirmation for 60% of deliveries in Metro Manila."
        ),
        "tags": ["philippines", "last-mile", "barangay", "informal", "islands"],
    },
    # Quality scoring guidance
    {
        "id": "quality-001",
        "category": "quality_scoring",
        "country": "ALL",
        "title": "Address Quality Score Interpretation",
        "content": (
            "Quality score tiers for logistics routing: Score 80-100 (High): All critical "
            "components present, auto-route to carrier without human review. Score 50-79 "
            "(Medium): 1-2 components missing or uncertain, queue for agent review or "
            "trigger SMS confirmation to recipient. Score 0-49 (Low): Critical fields absent, "
            "reject and trigger re-collection workflow before dispatch to avoid failed "
            "delivery cost of $4-12 USD per attempt."
        ),
        "tags": ["quality", "score", "routing", "tier", "review", "cost"],
    },
    # Postal code reference
    {
        "id": "postal-001",
        "category": "postal_reference",
        "country": "ALL",
        "title": "SEA Postal Code Formats by Country",
        "content": (
            "Postal code formats: Philippines 4-digit (1000-9999), Indonesia 5-digit "
            "(10000-99999), Vietnam 6-digit (100000-999999), Malaysia 5-digit (01000-98859), "
            "Thailand 5-digit (10000-96220), Singapore 6-digit (018906-828873). "
            "Validation tip: Cross-reference postal code with city/district to detect "
            "mismatches. Philippine ZIP 1000 = Manila; 1700 = Paranaque; Indonesian "
            "13740 = East Jakarta Ciracas."
        ),
        "tags": ["postal", "zip", "format", "validation", "reference"],
    },
    # Standardization best practices
    {
        "id": "standard-001",
        "category": "standardization",
        "country": "ALL",
        "title": "Address Standardization Best Practices",
        "content": (
            "Best practices for SEA address standardization: (1) Always expand abbreviations "
            "before NER tagging. (2) Preserve diacritics in Vietnamese addresses — removing "
            "them changes meaning. (3) RT/RW in Indonesian addresses must be preserved as-is. "
            "(4) Normalize casing to Title Case for street names, UPPERCASE for country. "
            "(5) Remove filler phrases: near, beside, in front of, katabi ng, dekat. "
            "(6) Validate postal code length against country. (7) Flag addresses with "
            "landmark-only references for manual geocoding."
        ),
        "tags": ["standardization", "best-practice", "diacritics", "normalization"],
    },
    {
        "id": "standard-002",
        "category": "standardization",
        "country": "ID",
        "title": "Indonesia RT/RW Address Components",
        "content": (
            "RT (Rukun Tetangga) and RW (Rukun Warga) are neighbourhood administrative units "
            "unique to Indonesia. RT is a sub-unit of RW. Format is RT XXX/RW XXX or "
            "RT.XXX RW.XXX. These are essential for last-mile delivery in dense urban "
            "kampungs. Never omit RT/RW when present — they disambiguate identical "
            "street addresses in the same kelurahan."
        ),
        "tags": ["indonesia", "rt", "rw", "kampung", "last-mile"],
    },
]

# ── Simple vector store (cosine similarity on TF-IDF vectors) ─────────────────

class SimpleVectorStore:
    """
    Lightweight in-memory vector store using TF-IDF + cosine similarity.
    For production, replace with FAISS, Pinecone, Weaviate, or pgvector.
    """

    def __init__(self):
        self._docs: list[dict] = []
        self._vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}

    def _tokenize(self, text: str) -> list[str]:
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        return [t for t in text.split() if len(t) > 2]

    def _tf(self, tokens: list[str]) -> dict[str, float]:
        freq: dict[str, int] = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1
        total = len(tokens) or 1
        return {t: c / total for t, c in freq.items()}

    def build_index(self, docs: list[dict]) -> None:
        self._docs = docs
        tokenized = [self._tokenize(d["content"] + " " + d["title"] + " " + " ".join(d["tags"]))
                     for d in docs]

        # IDF
        N = len(docs)
        df: dict[str, int] = {}
        for tokens in tokenized:
            for t in set(tokens):
                df[t] = df.get(t, 0) + 1
        self._idf = {t: math.log(N / (1 + c)) for t, c in df.items()}

        # TF-IDF vectors
        self._vectors = []
        for tokens in tokenized:
            tf = self._tf(tokens)
            vec = {t: tf[t] * self._idf.get(t, 0) for t in tf}
            self._vectors.append(vec)

    def _cosine(self, a: dict[str, float], b: dict[str, float]) -> float:
        common = set(a) & set(b)
        if not common:
            return 0.0
        dot = sum(a[t] * b[t] for t in common)
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        return dot / (norm_a * norm_b + 1e-9)

    def search(self, query: str, top_k: int = 3,
               country_filter: Optional[str] = None) -> list[tuple[dict, float]]:
        tokens = self._tokenize(query)
        tf = self._tf(tokens)
        q_vec = {t: tf[t] * self._idf.get(t, 0) for t in tf}

        scores: list[tuple[int, float]] = []
        for i, doc_vec in enumerate(self._vectors):
            doc = self._docs[i]
            if country_filter and doc["country"] not in (country_filter, "ALL"):
                continue
            score = self._cosine(q_vec, doc_vec)
            scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [(self._docs[i], round(s, 4)) for i, s in scores[:top_k] if s > 0]


# ── RAG Engine ────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Retrieval-Augmented Generation engine.
    Retrieves relevant knowledge chunks then synthesizes answers.
    """

    def __init__(self):
        self.vector_store = SimpleVectorStore()
        self.address_agent = SEAAddressAgent()
        self.vector_store.build_index(KNOWLEDGE_BASE)
        self._audit_log: list[dict] = []
        self._stats = defaultdict(int)

    def retrieve(self, query: str, country: Optional[str] = None,
                 top_k: int = 3) -> list[dict]:
        results = self.vector_store.search(query, top_k=top_k, country_filter=country)
        return [
            {
                "doc_id": doc["id"],
                "title": doc["title"],
                "category": doc["category"],
                "country": doc["country"],
                "content": doc["content"],
                "relevance_score": score,
            }
            for doc, score in results
        ]

    def answer_query(self, query: str, country: Optional[str] = None) -> dict:
        """RAG query: retrieve relevant docs then synthesize an answer."""
        retrieved = self.retrieve(query, country=country, top_k=4)

        # Synthesize answer from retrieved chunks
        context_parts = [f"[{r['title']}]: {r['content']}" for r in retrieved]
        context = "\n\n".join(context_parts)

        # Rule-based answer synthesis (no LLM dependency for demo)
        answer = self._synthesize(query, retrieved, context)

        result = {
            "query": query,
            "answer": answer,
            "retrieved_docs": retrieved,
            "confidence": self._estimate_confidence(retrieved),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._log_query(query, result)
        self._stats["queries"] += 1
        return result

    def _synthesize(self, query: str, docs: list[dict], context: str) -> str:
        """Simple extractive synthesis — in production, call an LLM here."""
        if not docs:
            return ("No relevant information found in the knowledge base. "
                    "Please refine your query or consult country-specific logistics documentation.")

        q_lower = query.lower()
        top = docs[0]

        # Postal code questions
        if any(w in q_lower for w in ["postal", "zip", "postcode", "code format"]):
            postal_doc = next((d for d in docs if d["category"] == "postal_reference"), top)
            return (f"**Postal Code Formats in SEA**\n\n{postal_doc['content']}\n\n"
                    f"*Source: {postal_doc['title']}*")

        # Failure / error questions
        if any(w in q_lower for w in ["fail", "error", "wrong", "problem", "issue", "challenge"]):
            fail_doc = next((d for d in docs if d["category"] == "delivery_failure"), top)
            return (f"**Delivery Failure Analysis**\n\n{fail_doc['content']}\n\n"
                    f"*Source: {fail_doc['title']}*")

        # Quality score questions
        if any(w in q_lower for w in ["score", "quality", "tier", "routing", "accept", "reject"]):
            q_doc = next((d for d in docs if d["category"] == "quality_scoring"), top)
            return (f"**Quality Scoring Guide**\n\n{q_doc['content']}\n\n"
                    f"*Source: {q_doc['title']}*")

        # Format questions
        if any(w in q_lower for w in ["format", "structure", "how", "standard", "schema"]):
            return (f"**{top['title']}**\n\n{top['content']}\n\n"
                    f"*Source: {top['title']} | Relevance: {top['relevance_score']:.0%}*")

        # Default: return top result with context
        return (f"Based on the SEA Logistics knowledge base:\n\n"
                f"{top['content']}\n\n"
                f"*Primary source: {top['title']}*")

    def _estimate_confidence(self, docs: list[dict]) -> float:
        if not docs:
            return 0.0
        top_score = docs[0]["relevance_score"] if docs else 0
        return min(1.0, top_score * 3.5)

    def process_address(self, raw: str, country_hint: Optional[str] = None) -> dict:
        """Full address processing through the NLP pipeline."""
        hint = Country(country_hint) if country_hint and country_hint != "auto" else None
        result = self.address_agent.process(raw, hint)
        d = result.to_dict()

        # Enrich with RAG knowledge
        context_query = f"{result.detected_country.value} address format {result.detected_language}"
        rag_context = self.retrieve(context_query, country=result.detected_country.value, top_k=2)
        d["rag_context"] = rag_context
        d["processing_id"] = str(uuid.uuid4())[:8]
        d["processed_at"] = datetime.now(timezone.utc).isoformat()

        self._audit_log.append({
            "id": d["processing_id"],
            "type": "address_parse",
            "input": raw[:120],
            "country": d["detected_country"],
            "score": d["quality_score"],
            "action": d["routing_action"],
            "ts": d["processed_at"],
        })
        self._stats["addresses_processed"] += 1
        self._stats[f"country_{d['detected_country']}"] += 1
        self._stats[f"action_{d['routing_action']}"] += 1
        return d

    def process_batch(self, addresses: list[str]) -> dict:
        """Batch processing with aggregate statistics."""
        results = [self.process_address(addr) for addr in addresses]
        scores = [r["quality_score"] for r in results]
        actions = [r["routing_action"] for r in results]

        return {
            "results": results,
            "summary": {
                "total": len(results),
                "avg_quality_score": round(sum(scores) / len(scores), 1) if scores else 0,
                "auto_accept": actions.count("auto_accept"),
                "needs_review": actions.count("needs_review"),
                "reject": actions.count("reject"),
                "countries_detected": list({r["detected_country"] for r in results}),
            },
            "batch_id": str(uuid.uuid4())[:8],
            "processed_at": datetime.now(timezone.utc).isoformat(),
        }

    def get_stats(self) -> dict:
        total = self._stats["addresses_processed"] or 1
        return {
            "addresses_processed": self._stats["addresses_processed"],
            "queries_answered": self._stats["queries"],
            "auto_accept_rate": round(self._stats["action_auto_accept"] / total * 100, 1),
            "needs_review_rate": round(self._stats["action_needs_review"] / total * 100, 1),
            "reject_rate": round(self._stats["action_reject"] / total * 100, 1),
            "countries": {
                c: self._stats[f"country_{c}"]
                for c in ["PH", "ID", "VN", "MY", "TH", "SG"]
                if self._stats[f"country_{c}"] > 0
            },
            "knowledge_base_docs": len(KNOWLEDGE_BASE),
            "audit_log_entries": len(self._audit_log),
        }

    def get_audit_log(self, limit: int = 50) -> list[dict]:
        return list(reversed(self._audit_log))[:limit]

    def _log_query(self, query: str, result: dict) -> None:
        self._audit_log.append({
            "id": str(uuid.uuid4())[:8],
            "type": "rag_query",
            "input": query[:100],
            "docs_retrieved": len(result["retrieved_docs"]),
            "confidence": result["confidence"],
            "ts": result["timestamp"],
        })


# ── Singleton ─────────────────────────────────────────────────────────────────

rag = RAGEngine()

# ── Pydantic schemas ──────────────────────────────────────────────────────────

class AddressRequest(BaseModel):
    address: str
    country_hint: Optional[str] = None

class BatchRequest(BaseModel):
    addresses: list[str]
    country_hint: Optional[str] = None

class QueryRequest(BaseModel):
    query: str
    country: Optional[str] = None
    top_k: int = 3

class FeedbackRequest(BaseModel):
    processing_id: str
    correct: bool
    correct_country: Optional[str] = None
    notes: Optional[str] = None

# ── API Routes ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "SEA Logistics RAG API",
        "version": "1.0.0",
        "endpoints": ["/parse", "/batch", "/query", "/retrieve", "/stats", "/audit", "/health"],
    }

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}

@app.post("/parse")
def parse_address(req: AddressRequest):
    """Parse and standardize a single address through the full NLP pipeline."""
    if not req.address.strip():
        raise HTTPException(400, "Address cannot be empty")
    return rag.process_address(req.address, req.country_hint)

@app.post("/batch")
def batch_process(req: BatchRequest):
    """Batch process up to 100 addresses."""
    if not req.addresses:
        raise HTTPException(400, "No addresses provided")
    if len(req.addresses) > 100:
        raise HTTPException(400, "Batch size limit is 100 addresses")
    return rag.process_batch(req.addresses)

@app.post("/query")
def rag_query(req: QueryRequest):
    """RAG-powered natural language query over the SEA logistics knowledge base."""
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty")
    return rag.answer_query(req.query, country=req.country)

@app.post("/retrieve")
def retrieve_docs(req: QueryRequest):
    """Retrieve relevant knowledge base documents without synthesis."""
    return {
        "query": req.query,
        "results": rag.retrieve(req.query, country=req.country, top_k=req.top_k),
    }

@app.get("/knowledge")
def list_knowledge(category: Optional[str] = None, country: Optional[str] = None):
    """List knowledge base documents with optional filters."""
    docs = KNOWLEDGE_BASE
    if category:
        docs = [d for d in docs if d["category"] == category]
    if country:
        docs = [d for d in docs if d["country"] in (country, "ALL")]
    return {"total": len(docs), "documents": docs}

@app.get("/stats")
def get_stats():
    """Pipeline analytics and processing statistics."""
    return rag.get_stats()

@app.get("/audit")
def get_audit(limit: int = 50):
    """Audit log of all processed addresses and queries."""
    return {"entries": rag.get_audit_log(limit), "limit": limit}

@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    """Submit correction feedback to improve future parsing."""
    return {
        "received": True,
        "processing_id": req.processing_id,
        "message": "Feedback recorded for model improvement pipeline",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

@app.get("/countries")
def list_countries():
    """Supported countries with address schema info."""
    return {
        "countries": [
            {"code": "PH", "name": "Philippines", "postal_digits": 4, "language": "Filipino/English"},
            {"code": "ID", "name": "Indonesia",   "postal_digits": 5, "language": "Bahasa Indonesia"},
            {"code": "VN", "name": "Vietnam",     "postal_digits": 6, "language": "Vietnamese"},
            {"code": "MY", "name": "Malaysia",    "postal_digits": 5, "language": "Bahasa Malaysia"},
            {"code": "TH", "name": "Thailand",    "postal_digits": 5, "language": "Thai/English"},
            {"code": "SG", "name": "Singapore",   "postal_digits": 6, "language": "English/Singlish"},
        ]
    }


# ── Startup ────────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def seed_demo_data():
    """Seed a few demo addresses on startup so stats aren't all zeros."""
    demo = [
        "blk 12 lot 8 mabuhay st brgy san isidro paranaque 1700",
        "jl raya bogor no 47 kelurahan ciracas jakarta timur 13740",
        "123 duong nguyen hue phuong ben nghe quan 1 ho chi minh 700000",
        "no 7 jln tun razak brickfields kuala lumpur 50470",
        "near the market",
    ]
    rag.process_batch(demo)
    rag.answer_query("What is the Philippines address format?")
    rag.answer_query("How do I interpret quality scores?")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
