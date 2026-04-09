"""
SEA Address Intelligence Pipeline Agent
========================================
A production-ready NLP pipeline that extracts, scores, and standardizes
multilingual Southeast Asian addresses for logistics delivery systems.

Supports: Philippines (PH), Indonesia (ID), Vietnam (VN),
          Malaysia (MY), Thailand (TH), Singapore (SG)

Usage:
    agent = SEAAddressAgent()
    result = agent.process("blk 12 lot 8 mabuhay st brgy san isidro paranaque 1700")
    print(result.standardized)
    print(result.quality_score)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# ---------------------------------------------------------------------------
# Enums & constants
# ---------------------------------------------------------------------------

class Country(str, Enum):
    PH = "PH"   # Philippines
    ID = "ID"   # Indonesia
    VN = "VN"   # Vietnam
    MY = "MY"   # Malaysia
    TH = "TH"   # Thailand
    SG = "SG"   # Singapore
    UNKNOWN = "UNKNOWN"


class RoutingAction(str, Enum):
    AUTO_ACCEPT  = "auto_accept"    # score >= 80
    NEEDS_REVIEW = "needs_review"   # score 50-79
    REJECT       = "reject"         # score < 50


class ComponentType(str, Enum):
    UNIT           = "unit"
    STREET_NUMBER  = "street_number"
    STREET_NAME    = "street_name"
    VILLAGE        = "village_barangay"
    DISTRICT       = "district_city"
    PROVINCE       = "province_state"
    POSTAL_CODE    = "postal_code"
    COUNTRY        = "country"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class AddressComponent:
    type: ComponentType
    value: str
    confidence: float           # 0.0 – 1.0
    raw_token: str = ""         # original text before correction
    corrected: bool = False


@dataclass
class QualityScore:
    overall: int                # 0-100 composite
    completeness: int           # % of key components present
    confidence: int             # avg extraction confidence
    deliverability: int         # routing feasibility score

    @property
    def routing_action(self) -> RoutingAction:
        if self.overall >= 80:
            return RoutingAction.AUTO_ACCEPT
        if self.overall >= 50:
            return RoutingAction.NEEDS_REVIEW
        return RoutingAction.REJECT


@dataclass
class Correction:
    original: str
    corrected: str
    type: str                   # "spelling" | "abbreviation" | "format"


@dataclass
class ParsedAddress:
    raw_input: str
    detected_country: Country
    detected_language: str
    components: list[AddressComponent]
    quality: QualityScore
    standardized_line: str      # single-line canonical form
    standardized_multiline: list[str]
    issues: list[str]
    corrections: list[Correction]

    def to_dict(self) -> dict:
        return {
            "raw_input": self.raw_input,
            "detected_country": self.detected_country.value,
            "detected_language": self.detected_language,
            "quality_score": self.quality.overall,
            "completeness_score": self.quality.completeness,
            "confidence_score": self.quality.confidence,
            "deliverability_score": self.quality.deliverability,
            "routing_action": self.quality.routing_action.value,
            "components": {
                c.type.value: {
                    "value": c.value,
                    "confidence": round(c.confidence * 100),
                    "corrected": c.corrected,
                }
                for c in self.components
            },
            "standardized_line": self.standardized_line,
            "standardized_multiline": self.standardized_multiline,
            "issues": self.issues,
            "corrections": [
                {"original": c.original, "corrected": c.corrected, "type": c.type}
                for c in self.corrections
            ],
        }


# ---------------------------------------------------------------------------
# Language / country detector
# ---------------------------------------------------------------------------

class LanguageDetector:
    """Heuristic country & language detection from address tokens."""

    # Keyword signals → (Country, language label)
    _SIGNALS: list[tuple[list[str], Country, str]] = [
        # Philippines
        (["brgy", "barangay", "poblacion", "sitio", "purok", "quezon", "manila",
          "cebu", "davao", "makati", "pasig", "paranaque", "caloocan", "metro manila"],
         Country.PH, "Filipino/English"),
        # Indonesia
        (["jl", "jalan", "gang", "gg", "rt", "rw", "kelurahan", "kecamatan",
          "kabupaten", "kota", "jakarta", "surabaya", "bandung", "medan", "bekasi"],
         Country.ID, "Bahasa Indonesia"),
        # Vietnam
        (["duong", "đường", "phuong", "phường", "quan", "quận", "tinh", "tỉnh",
          "huyen", "huyện", "xa", "xã", "tp", "thanh pho", "ho chi minh", "hanoi", "ha noi"],
         Country.VN, "Vietnamese"),
        # Malaysia  (listed BEFORE Indonesia so "jln" and "kuala lumpur" fire first)
        (["jln", "lrg", "persiaran", "taman", "mukim", "poskod",
          "kuala lumpur", "selangor", "johor", "penang", "pulau pinang",
          "sabah", "sarawak", "putrajaya", "brickfields", "wp"],
         Country.MY, "Bahasa Malaysia"),
        # Thailand
        (["moo", "tambon", "amphoe", "amphur", "changwat", "chonburi", "bangkok",
          "nonthaburi", "pathum thani", "phuket", "khlong"],
         Country.TH, "Thai/English"),
        # Singapore
        (["singapore", "blk", "hougang", "tampines", "jurong", "ang mo kio",
          "bedok", "woodlands", "yishun", "bishan"],
         Country.SG, "English/Singlish"),
    ]

    def detect(self, text: str) -> tuple[Country, str]:
        lower = text.lower()
        scores: dict[Country, int] = {}
        labels: dict[Country, str] = {}

        for keywords, country, language in self._SIGNALS:
            hit = sum(1 for kw in keywords if kw in lower)
            if hit:
                scores[country] = scores.get(country, 0) + hit
                labels[country] = language

        if not scores:
            # Postal code length fallback
            postal = re.search(r'\b(\d{4,6})\b', text)
            if postal:
                length = len(postal.group(1))
                if length == 4:
                    return Country.PH, "Filipino/English"
                if length == 5:
                    return Country.ID, "Bahasa Indonesia"
                if length == 6:
                    return Country.VN, "Vietnamese"
            return Country.UNKNOWN, "Unknown"

        best = max(scores, key=lambda c: scores[c])
        return best, labels[best]


# ---------------------------------------------------------------------------
# Normalization & abbreviation expansion
# ---------------------------------------------------------------------------

class Normalizer:
    """Expands abbreviations, fixes spelling, normalises casing."""

    # country-agnostic expansions
    _GLOBAL_ABBR: dict[str, str] = {
        "blk":  "Block",   "bldg": "Building", "flr":  "Floor",
        "ste":  "Suite",   "apt":  "Apartment","rm":   "Room",
        "no":   "No.",     "no.":  "No.",       "#":    "No.",
        "st":   "Street",  "st.":  "Street",   "ave":  "Avenue",
        "ave.": "Avenue",  "rd":   "Road",      "rd.":  "Road",
        "dr":   "Drive",   "dr.":  "Drive",     "expy": "Expressway",
        "hwy":  "Highway", "n":    "North",     "s":    "South",
        "e":    "East",    "w":    "West",
    }

    _PH_ABBR: dict[str, str] = {
        "brgy":  "Barangay", "bgy":   "Barangay",
        "lot":   "Lot",      "blk":   "Block",
        "subd":  "Subdivision", "subd.": "Subdivision",
        "ncr":   "Metro Manila",
    }

    _ID_ABBR: dict[str, str] = {
        "jl":   "Jalan", "jl.":  "Jalan", "gg":   "Gang",
        "kec":  "Kecamatan", "kel":  "Kelurahan",
        "kab":  "Kabupaten", "kp":   "Kampung",
        "rt":   "RT",    "rw":   "RW",
    }

    _VN_ABBR: dict[str, str] = {
        "tp":  "Thành phố", "q":   "Quận",
        "p":   "Phường",    "x":   "Xã",
        "h":   "Huyện",     "t":   "Tỉnh",
        "tt":  "Thị trấn",  "tx":  "Thị xã",
    }

    _MY_ABBR: dict[str, str] = {
        "jln":  "Jalan",    "lrg":  "Lorong",
        "kpg":  "Kampung",  "tmn":  "Taman",
        "wp":   "Wilayah Persekutuan",
    }

    # Common misspellings → corrections
    _MISSPELLINGS: dict[str, str] = {
        "philipines":  "Philippines",
        "philippins":  "Philippines",
        "indonisia":   "Indonesia",
        "malayasia":   "Malaysia",
        "malaisia":    "Malaysia",
        "veitnam":     "Vietnam",
        "viet nam":    "Vietnam",
        "bangkkok":    "Bangkok",
        "jakrta":      "Jakarta",
        "surabya":     "Surabaya",
        "maniila":     "Manila",
    }

    # Filler words to strip
    _FILLER = re.compile(
        r'\b(near|beside|in front of|behind|across from|next to|'
        r'katabi ng|malapit sa|dekat|depan|di belakang|doi dien)\b',
        re.IGNORECASE
    )

    def normalize(self, text: str, country: Country) -> tuple[str, list[Correction]]:
        corrections: list[Correction] = []
        result = text

        # Strip filler phrases
        cleaned = self._FILLER.sub("", result).strip()
        if cleaned != result:
            corrections.append(Correction(result, cleaned, "format"))
            result = cleaned

        # Misspelling correction
        for wrong, right in self._MISSPELLINGS.items():
            pattern = re.compile(r'\b' + re.escape(wrong) + r'\b', re.IGNORECASE)
            if pattern.search(result):
                fixed = pattern.sub(right, result)
                corrections.append(Correction(wrong, right, "spelling"))
                result = fixed

        # Expand abbreviations (country-specific first)
        abbr_map = {**self._GLOBAL_ABBR}
        if country == Country.PH:
            abbr_map.update(self._PH_ABBR)
        elif country == Country.ID:
            abbr_map.update(self._ID_ABBR)
        elif country == Country.VN:
            abbr_map.update(self._VN_ABBR)
        elif country == Country.MY:
            abbr_map.update(self._MY_ABBR)

        for abbr, expansion in abbr_map.items():
            pattern = re.compile(r'(?<![a-z])' + re.escape(abbr) + r'(?![a-z])', re.IGNORECASE)
            if pattern.search(result):
                fixed = pattern.sub(expansion, result)
                if fixed != result:
                    corrections.append(Correction(abbr, expansion, "abbreviation"))
                    result = fixed

        # Collapse multiple spaces
        result = re.sub(r'\s{2,}', ' ', result).strip()
        return result, corrections


# ---------------------------------------------------------------------------
# Component extractor  (rule-based NER)
# ---------------------------------------------------------------------------

class ComponentExtractor:
    """
    Extracts structured address components using country-specific regex patterns.
    Returns a list of AddressComponent objects with confidence scores.
    """

    # ── Postal code patterns ──────────────────────────────────────────────
    _POSTAL_PATTERNS: dict[Country, re.Pattern] = {
        Country.PH: re.compile(r'\b([1-9]\d{3})\b'),               # 4-digit
        Country.ID: re.compile(r'\b([1-9]\d{4})\b'),               # 5-digit
        Country.VN: re.compile(r'\b([1-9]\d{5})\b'),               # 6-digit
        Country.MY: re.compile(r'\b([1-9]\d{4})\b'),               # 5-digit
        Country.TH: re.compile(r'\b([1-9]\d{4})\b'),               # 5-digit
        Country.SG: re.compile(r'\b([0-9]\d{5})\b'),               # 6-digit
    }

    # ── Street number ─────────────────────────────────────────────────────
    _STREET_NUM = re.compile(
        r'\b(No\.?\s*\d+[a-zA-Z]?|#\s*\d+|\d+[a-zA-Z]?(?:/\d+)?)\b',
        re.IGNORECASE
    )

    # ── Unit / block / lot ────────────────────────────────────────────────
    _UNIT = re.compile(
        r'\b((?:Unit|Apt|Apartment|Suite|Ste|Rm|Room|Floor|Flr|'
        r'Block|Blk|Lot|No\.?)\s*[\w\-]+)\b',
        re.IGNORECASE
    )

    # ── Country names ─────────────────────────────────────────────────────
    _COUNTRY_NAMES = re.compile(
        r'\b(Philippines|Indonesia|Vietnam|Malaysia|Thailand|Singapore|'
        r'Pilipinas|Filipina|Viet\s*Nam|Thai(?:land)?)\b',
        re.IGNORECASE
    )

    # ── PH-specific: Barangay ─────────────────────────────────────────────
    _PH_BRGY = re.compile(r'\b(?:Barangay|Brgy\.?|Bgy\.?)\s+([\w\s]+?)(?=,|\.|$)', re.IGNORECASE)

    # ── ID-specific: RT/RW ────────────────────────────────────────────────
    _ID_RT_RW = re.compile(r'\bRT\s*(\d+)[/,\s]+RW\s*(\d+)\b', re.IGNORECASE)

    # ── VN-specific: Quan / Phuong ────────────────────────────────────────
    _VN_QUAN   = re.compile(r'\b(?:Quận|Quan)\s+([\w\s]+?)(?=,|$)', re.IGNORECASE)
    _VN_PHUONG = re.compile(r'\b(?:Phường|Phuong)\s+([\w\s]+?)(?=,|$)', re.IGNORECASE)

    def extract(self, text: str, country: Country) -> list[AddressComponent]:
        components: list[AddressComponent] = []

        # ── Postal code ──────────────────────────────────────────────────
        pattern = self._POSTAL_PATTERNS.get(country, re.compile(r'\b\d{4,6}\b'))
        m = pattern.search(text)
        if m:
            components.append(AddressComponent(
                type=ComponentType.POSTAL_CODE,
                value=m.group(1),
                confidence=0.95,
                raw_token=m.group(0),
            ))

        # ── Country name ─────────────────────────────────────────────────
        m = self._COUNTRY_NAMES.search(text)
        if m:
            components.append(AddressComponent(
                type=ComponentType.COUNTRY,
                value=m.group(1).title(),
                confidence=0.99,
                raw_token=m.group(0),
            ))

        # ── Unit / Block / Lot ────────────────────────────────────────────
        m = self._UNIT.search(text)
        if m:
            components.append(AddressComponent(
                type=ComponentType.UNIT,
                value=m.group(1),
                confidence=0.88,
                raw_token=m.group(0),
            ))

        # ── Street number ─────────────────────────────────────────────────
        m = self._STREET_NUM.search(text)
        if m and not any(c.type == ComponentType.UNIT and m.group(0) in c.raw_token
                         for c in components):
            components.append(AddressComponent(
                type=ComponentType.STREET_NUMBER,
                value=m.group(1),
                confidence=0.85,
                raw_token=m.group(0),
            ))

        # ── Country-specific component extraction ─────────────────────────
        if country == Country.PH:
            self._extract_ph(text, components)
        elif country == Country.ID:
            self._extract_id(text, components)
        elif country == Country.VN:
            self._extract_vn(text, components)
        elif country == Country.MY:
            self._extract_my(text, components)
        elif country == Country.TH:
            self._extract_th(text, components)
        elif country == Country.SG:
            self._extract_sg(text, components)

        return components

    # ── PH ────────────────────────────────────────────────────────────────
    def _extract_ph(self, text: str, out: list[AddressComponent]) -> None:
        m = self._PH_BRGY.search(text)
        if m:
            out.append(AddressComponent(
                type=ComponentType.VILLAGE, value=m.group(1).strip(),
                confidence=0.90, raw_token=m.group(0)
            ))
        # City keywords
        cities = ["City", "Manila", "Cebu", "Davao", "Quezon", "Makati",
                  "Pasig", "Paranaque", "Caloocan", "Taguig", "Pasay", "Las Pinas"]
        for city in cities:
            if re.search(r'\b' + re.escape(city) + r'\b', text, re.IGNORECASE):
                out.append(AddressComponent(
                    type=ComponentType.DISTRICT, value=city,
                    confidence=0.85, raw_token=city
                ))
                break
        # Street pattern: "<name> Street|Avenue|Road"
        m = re.search(r'([\w\s]+?)\s+(?:Street|Avenue|Road|Drive|Boulevard|Blvd)',
                      text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.STREET_NAME, value=m.group(0).strip(),
                confidence=0.80, raw_token=m.group(0)
            ))

    # ── ID ────────────────────────────────────────────────────────────────
    def _extract_id(self, text: str, out: list[AddressComponent]) -> None:
        m = re.search(r'(?:Jalan|Jl\.?)\s+([\w\s\.]+?)(?:No\.|,|\d)', text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.STREET_NAME, value="Jalan " + m.group(1).strip(),
                confidence=0.88, raw_token=m.group(0)
            ))
        m = re.search(r'\bKelurahan\s+([\w\s]+?)(?=,|$)', text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.VILLAGE, value=m.group(1).strip(),
                confidence=0.87, raw_token=m.group(0)
            ))
        m = re.search(r'\bKecamatan\s+([\w\s]+?)(?=,|$)', text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.DISTRICT, value=m.group(1).strip(),
                confidence=0.87, raw_token=m.group(0)
            ))
        m = re.search(r'\b(Jakarta|Surabaya|Bandung|Medan|Bekasi|Depok|'
                      r'Tangerang|Semarang|Makassar|Palembang)\b', text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.PROVINCE, value=m.group(1),
                confidence=0.92, raw_token=m.group(0)
            ))

    # ── VN ────────────────────────────────────────────────────────────────
    def _extract_vn(self, text: str, out: list[AddressComponent]) -> None:
        m = self._VN_PHUONG.search(text)
        if m:
            out.append(AddressComponent(
                type=ComponentType.VILLAGE, value="Phường " + m.group(1).strip(),
                confidence=0.88, raw_token=m.group(0)
            ))
        m = self._VN_QUAN.search(text)
        if m:
            out.append(AddressComponent(
                type=ComponentType.DISTRICT, value="Quận " + m.group(1).strip(),
                confidence=0.88, raw_token=m.group(0)
            ))
        m = re.search(r'(?:Đường|Duong|Phố|Pho)\s+([\w\s]+?)(?=,|\d|$)', text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.STREET_NAME, value=m.group(0).strip(),
                confidence=0.85, raw_token=m.group(0)
            ))
        m = re.search(r'\b(Hà Nội|Ha Noi|Hồ Chí Minh|Ho Chi Minh|HCMC|'
                      r'Đà Nẵng|Da Nang|Cần Thơ|Can Tho|Hải Phòng|Hai Phong)\b',
                      text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.PROVINCE, value=m.group(1),
                confidence=0.93, raw_token=m.group(0)
            ))

    # ── MY ────────────────────────────────────────────────────────────────
    def _extract_my(self, text: str, out: list[AddressComponent]) -> None:
        m = re.search(r'(?:Jalan|Jln\.?|Lorong|Lrg\.?|Persiaran)\s+([\w\s]+?)(?=,|\d|$)',
                      text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.STREET_NAME, value=m.group(0).strip(),
                confidence=0.87, raw_token=m.group(0)
            ))
        m = re.search(r'(?:Taman|Kampung|Kpg\.?|Bandar)\s+([\w\s]+?)(?=,|\d|$)',
                      text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.VILLAGE, value=m.group(0).strip(),
                confidence=0.85, raw_token=m.group(0)
            ))
        m = re.search(r'\b(Kuala Lumpur|Selangor|Johor|Penang|Pulau Pinang|'
                      r'Sabah|Sarawak|Perak|Kedah|Melaka|Negeri Sembilan|'
                      r'Pahang|Terengganu|Kelantan)\b', text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.PROVINCE, value=m.group(1),
                confidence=0.92, raw_token=m.group(0)
            ))

    # ── TH ────────────────────────────────────────────────────────────────
    def _extract_th(self, text: str, out: list[AddressComponent]) -> None:
        m = re.search(r'\bTambon\s+([\w\s]+?)(?=\s+Amphoe|,|$)', text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.VILLAGE, value="Tambon " + m.group(1).strip(),
                confidence=0.88, raw_token=m.group(0)
            ))
        m = re.search(r'\bAmphoe\s+([\w\s]+?)(?=\s+Changwat|,|$)', text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.DISTRICT, value="Amphoe " + m.group(1).strip(),
                confidence=0.88, raw_token=m.group(0)
            ))
        m = re.search(r'\b(Bangkok|Chiang Mai|Phuket|Chonburi|Pattaya|'
                      r'Nonthaburi|Pathum Thani|Khon Kaen)\b', text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.PROVINCE, value=m.group(1),
                confidence=0.92, raw_token=m.group(0)
            ))

    # ── SG ────────────────────────────────────────────────────────────────
    def _extract_sg(self, text: str, out: list[AddressComponent]) -> None:
        m = re.search(r'\b([\w\s]+?)\s+(?:Road|Street|Avenue|Drive|Close|'
                      r'Crescent|Lane|Place|Walk|Way|Link|Rise|View)\b',
                      text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.STREET_NAME, value=m.group(0).strip(),
                confidence=0.87, raw_token=m.group(0)
            ))
        m = re.search(r'\b(Ang Mo Kio|Bedok|Bishan|Bukit Batok|Bukit Merah|'
                      r'Clementi|Geylang|Hougang|Jurong|Kallang|Pasir Ris|'
                      r'Punggol|Queenstown|Sembawang|Sengkang|Serangoon|'
                      r'Tampines|Toa Payoh|Woodlands|Yishun)\b',
                      text, re.IGNORECASE)
        if m:
            out.append(AddressComponent(
                type=ComponentType.DISTRICT, value=m.group(1),
                confidence=0.90, raw_token=m.group(0)
            ))


# ---------------------------------------------------------------------------
# Quality scorer
# ---------------------------------------------------------------------------

class QualityScorer:
    """Computes composite quality scores from extracted components."""

    # Minimum required components per country
    _REQUIRED: dict[Country, list[ComponentType]] = {
        Country.PH: [ComponentType.STREET_NAME, ComponentType.VILLAGE,
                     ComponentType.DISTRICT, ComponentType.POSTAL_CODE],
        Country.ID: [ComponentType.STREET_NAME, ComponentType.VILLAGE,
                     ComponentType.DISTRICT, ComponentType.POSTAL_CODE],
        Country.VN: [ComponentType.STREET_NAME, ComponentType.DISTRICT,
                     ComponentType.PROVINCE, ComponentType.POSTAL_CODE],
        Country.MY: [ComponentType.STREET_NAME, ComponentType.DISTRICT,
                     ComponentType.PROVINCE, ComponentType.POSTAL_CODE],
        Country.TH: [ComponentType.VILLAGE, ComponentType.DISTRICT,
                     ComponentType.PROVINCE, ComponentType.POSTAL_CODE],
        Country.SG: [ComponentType.UNIT, ComponentType.STREET_NAME,
                     ComponentType.POSTAL_CODE],
        Country.UNKNOWN: [ComponentType.STREET_NAME, ComponentType.DISTRICT,
                          ComponentType.POSTAL_CODE],
    }

    def score(self, components: list[AddressComponent], country: Country) -> QualityScore:
        required = self._REQUIRED.get(country, self._REQUIRED[Country.UNKNOWN])
        present_types = {c.type for c in components}

        # Completeness: % of required components found
        found = sum(1 for r in required if r in present_types)
        completeness = int((found / len(required)) * 100)

        # Confidence: weighted average of component confidences
        if components:
            avg_conf = sum(c.confidence for c in components) / len(components)
            confidence = int(avg_conf * 100)
        else:
            confidence = 0

        # Deliverability: postal code present + city/district present
        has_postal   = ComponentType.POSTAL_CODE in present_types
        has_city     = any(t in present_types for t in
                          [ComponentType.DISTRICT, ComponentType.PROVINCE])
        has_street   = ComponentType.STREET_NAME in present_types
        deliverability = (
            (50 if has_postal else 0) +
            (30 if has_city   else 0) +
            (20 if has_street else 0)
        )

        # Overall: weighted composite
        overall = int(
            completeness  * 0.40 +
            confidence    * 0.35 +
            deliverability * 0.25
        )
        overall = min(100, overall)

        return QualityScore(
            overall=overall,
            completeness=completeness,
            confidence=confidence,
            deliverability=deliverability,
        )


# ---------------------------------------------------------------------------
# Standardizer  (assembles canonical address string)
# ---------------------------------------------------------------------------

class AddressStandardizer:
    """Formats extracted components into canonical address strings."""

    _ORDER: dict[Country, list[ComponentType]] = {
        Country.PH: [
            ComponentType.UNIT, ComponentType.STREET_NUMBER, ComponentType.STREET_NAME,
            ComponentType.VILLAGE, ComponentType.DISTRICT, ComponentType.PROVINCE,
            ComponentType.POSTAL_CODE, ComponentType.COUNTRY,
        ],
        Country.ID: [
            ComponentType.STREET_NAME, ComponentType.STREET_NUMBER,
            ComponentType.VILLAGE, ComponentType.DISTRICT,
            ComponentType.PROVINCE, ComponentType.POSTAL_CODE, ComponentType.COUNTRY,
        ],
        Country.VN: [
            ComponentType.STREET_NUMBER, ComponentType.STREET_NAME,
            ComponentType.VILLAGE, ComponentType.DISTRICT,
            ComponentType.PROVINCE, ComponentType.POSTAL_CODE, ComponentType.COUNTRY,
        ],
        Country.MY: [
            ComponentType.UNIT, ComponentType.STREET_NUMBER, ComponentType.STREET_NAME,
            ComponentType.VILLAGE, ComponentType.DISTRICT,
            ComponentType.PROVINCE, ComponentType.POSTAL_CODE, ComponentType.COUNTRY,
        ],
        Country.TH: [
            ComponentType.UNIT, ComponentType.STREET_NUMBER, ComponentType.STREET_NAME,
            ComponentType.VILLAGE, ComponentType.DISTRICT,
            ComponentType.PROVINCE, ComponentType.POSTAL_CODE, ComponentType.COUNTRY,
        ],
        Country.SG: [
            ComponentType.UNIT, ComponentType.STREET_NUMBER, ComponentType.STREET_NAME,
            ComponentType.DISTRICT, ComponentType.COUNTRY, ComponentType.POSTAL_CODE,
        ],
    }

    _COUNTRY_NAMES_MAP = {
        Country.PH: "Philippines",
        Country.ID: "Indonesia",
        Country.VN: "Vietnam",
        Country.MY: "Malaysia",
        Country.TH: "Thailand",
        Country.SG: "Singapore",
    }

    def standardize(self, components: list[AddressComponent],
                    country: Country) -> tuple[str, list[str]]:
        order = self._ORDER.get(country, list(ComponentType))
        comp_map: dict[ComponentType, str] = {c.type: c.value for c in components}

        # Ensure country name is present
        if ComponentType.COUNTRY not in comp_map and country != Country.UNKNOWN:
            comp_map[ComponentType.COUNTRY] = self._COUNTRY_NAMES_MAP.get(country, "")

        parts = [comp_map[t] for t in order if t in comp_map and comp_map[t]]

        single_line = ", ".join(parts)

        # Multiline: street on line 1, city+province on line 2, country+postal on line 3
        line1_types = [ComponentType.UNIT, ComponentType.STREET_NUMBER,
                       ComponentType.STREET_NAME, ComponentType.VILLAGE]
        line2_types = [ComponentType.DISTRICT, ComponentType.PROVINCE]
        line3_types = [ComponentType.POSTAL_CODE, ComponentType.COUNTRY]

        line1 = ", ".join(comp_map[t] for t in line1_types if t in comp_map)
        line2 = ", ".join(comp_map[t] for t in line2_types if t in comp_map)
        line3 = "  ".join(comp_map[t] for t in line3_types if t in comp_map)

        multiline = [l for l in [line1, line2, line3] if l]
        if not multiline:
            multiline = [single_line]

        return single_line, multiline


# ---------------------------------------------------------------------------
# Issue detector
# ---------------------------------------------------------------------------

class IssueDetector:
    """Identifies quality issues from components and raw text."""

    def detect(self, components: list[AddressComponent],
               raw: str, country: Country) -> list[str]:
        issues: list[str] = []
        present = {c.type for c in components}

        if ComponentType.POSTAL_CODE not in present:
            issues.append("Missing postal code — required for automated routing")

        if ComponentType.STREET_NAME not in present and ComponentType.UNIT not in present:
            issues.append("No street name or unit number detected")

        if ComponentType.DISTRICT not in present and ComponentType.PROVINCE not in present:
            issues.append("City/district not identified — delivery area ambiguous")

        # Check for low-confidence components
        low_conf = [c for c in components if c.confidence < 0.65]
        if low_conf:
            types = ", ".join(c.type.value for c in low_conf)
            issues.append(f"Low confidence on: {types}")

        # Check for digit-only street addresses (suspicious)
        if re.fullmatch(r'\d+', raw.strip()):
            issues.append("Input appears to be a number only — not a valid address")

        # Check minimum token count
        if len(raw.split()) < 3:
            issues.append("Address is too short — likely incomplete")

        # Vietnam-specific: missing diacritics
        if country == Country.VN:
            if not any(unicodedata.combining(c) for c in unicodedata.normalize('NFD', raw)):
                issues.append("Vietnamese diacritics missing — may affect accuracy")

        return issues


# ---------------------------------------------------------------------------
# Main pipeline agent
# ---------------------------------------------------------------------------

class SEAAddressAgent:
    """
    Orchestrates the full SEA address processing pipeline:
      1. Language / country detection
      2. Normalization & abbreviation expansion
      3. Component extraction (NER)
      4. Quality scoring
      5. Standardization
      6. Issue detection & routing

    Example
    -------
    >>> agent = SEAAddressAgent()
    >>> result = agent.process("blk 12 lot 8 mabuhay st brgy san isidro paranaque 1700")
    >>> print(result.quality.overall)
    >>> print(result.standardized_line)
    >>> print(result.quality.routing_action)
    """

    def __init__(self) -> None:
        self._detector    = LanguageDetector()
        self._normalizer  = Normalizer()
        self._extractor   = ComponentExtractor()
        self._scorer      = QualityScorer()
        self._standardizer = AddressStandardizer()
        self._issue_det   = IssueDetector()

    def process(self, raw_address: str,
                country_hint: Optional[Country] = None) -> ParsedAddress:
        """
        Process a single raw address string through the full pipeline.

        Parameters
        ----------
        raw_address : str
            The raw, potentially messy input address.
        country_hint : Country, optional
            Provide if the country is known; otherwise auto-detected.

        Returns
        -------
        ParsedAddress
            Fully parsed result with components, scores, and canonical form.
        """
        raw = raw_address.strip()

        # Stage 1 — detect language / country
        if country_hint:
            country, language = country_hint, country_hint.value
        else:
            country, language = self._detector.detect(raw)

        # Stage 2 — normalize
        normalized, corrections = self._normalizer.normalize(raw, country)

        # Stage 3 — extract components
        components = self._extractor.extract(normalized, country)

        # Stage 4 — score
        quality = self._scorer.score(components, country)

        # Stage 5 — standardize
        std_line, std_multi = self._standardizer.standardize(components, country)

        # Stage 6 — detect issues
        issues = self._issue_det.detect(components, raw, country)

        return ParsedAddress(
            raw_input=raw,
            detected_country=country,
            detected_language=language,
            components=components,
            quality=quality,
            standardized_line=std_line,
            standardized_multiline=std_multi,
            issues=issues,
            corrections=corrections,
        )

    def process_batch(self, addresses: list[str],
                      country_hint: Optional[Country] = None) -> list[ParsedAddress]:
        """Process multiple addresses. Returns results in input order."""
        return [self.process(addr, country_hint) for addr in addresses]

    def process_batch_dict(self, addresses: list[str]) -> list[dict]:
        """Process a batch and return serializable dicts."""
        return [self.process(addr).to_dict() for addr in addresses]
