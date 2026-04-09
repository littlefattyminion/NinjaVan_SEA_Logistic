"""
Unit tests for the SEA Address Intelligence Pipeline
Run with: python -m pytest tests.py -v
"""

from __future__ import annotations

import pytest
from sea_address_agent import (
    AddressComponent,
    ComponentType,
    Country,
    LanguageDetector,
    Normalizer,
    QualityScorer,
    RoutingAction,
    SEAAddressAgent,
)


# ── LanguageDetector ─────────────────────────────────────────────────────────

class TestLanguageDetector:
    def setup_method(self):
        self.det = LanguageDetector()

    def test_detects_philippines(self):
        country, lang = self.det.detect("brgy san isidro paranaque metro manila 1700")
        assert country == Country.PH

    def test_detects_indonesia(self):
        country, _ = self.det.detect("jl raya bogor kelurahan ciracas jakarta 13740")
        assert country == Country.ID

    def test_detects_vietnam(self):
        country, _ = self.det.detect("duong nguyen hue quan 1 tp ho chi minh")
        assert country == Country.VN

    def test_detects_malaysia(self):
        country, _ = self.det.detect("jalan tun razak brickfields kuala lumpur 50470")
        assert country == Country.MY

    def test_detects_thailand(self):
        country, _ = self.det.detect("tambon nong prue amphoe banglamung chonburi 20150")
        assert country == Country.TH

    def test_detects_singapore(self):
        country, _ = self.det.detect("Hougang Ave 6 Singapore 530432")
        assert country == Country.SG

    def test_unknown_returns_unknown(self):
        country, _ = self.det.detect("near the market")
        assert country == Country.UNKNOWN


# ── Normalizer ────────────────────────────────────────────────────────────────

class TestNormalizer:
    def setup_method(self):
        self.norm = Normalizer()

    def test_expands_brgy_abbreviation(self):
        result, corrections = self.norm.normalize("brgy san isidro", Country.PH)
        assert "Barangay" in result
        assert any(c.type == "abbreviation" for c in corrections)

    def test_expands_jl_abbreviation(self):
        result, corrections = self.norm.normalize("jl raya bogor", Country.ID)
        assert "Jalan" in result

    def test_corrects_misspelling(self):
        result, corrections = self.norm.normalize("paranaque philipines", Country.PH)
        assert "Philippines" in result
        assert any(c.type == "spelling" for c in corrections)

    def test_strips_filler_words(self):
        result, _ = self.norm.normalize("near the market san isidro", Country.PH)
        assert "near" not in result.lower()

    def test_collapses_spaces(self):
        result, _ = self.norm.normalize("jalan   raya   bogor", Country.ID)
        assert "  " not in result


# ── QualityScorer ─────────────────────────────────────────────────────────────

class TestQualityScorer:
    def setup_method(self):
        self.scorer = QualityScorer()

    def _make_comp(self, ctype: ComponentType, conf: float = 0.9) -> AddressComponent:
        return AddressComponent(type=ctype, value="test", confidence=conf)

    def test_full_components_high_score(self):
        comps = [
            self._make_comp(ComponentType.STREET_NAME),
            self._make_comp(ComponentType.VILLAGE),
            self._make_comp(ComponentType.DISTRICT),
            self._make_comp(ComponentType.POSTAL_CODE),
        ]
        score = self.scorer.score(comps, Country.PH)
        assert score.overall >= 80
        assert score.routing_action == RoutingAction.AUTO_ACCEPT

    def test_missing_postal_lowers_score(self):
        comps = [
            self._make_comp(ComponentType.STREET_NAME),
            self._make_comp(ComponentType.DISTRICT),
        ]
        score = self.scorer.score(comps, Country.PH)
        assert score.deliverability < 100

    def test_empty_components_low_score(self):
        score = self.scorer.score([], Country.PH)
        assert score.overall < 50
        assert score.routing_action == RoutingAction.REJECT

    def test_score_capped_at_100(self):
        comps = [self._make_comp(t, 1.0) for t in ComponentType]
        score = self.scorer.score(comps, Country.PH)
        assert score.overall <= 100


# ── SEAAddressAgent (integration) ─────────────────────────────────────────────

class TestSEAAddressAgent:
    def setup_method(self):
        self.agent = SEAAddressAgent()

    def test_processes_ph_address(self):
        result = self.agent.process(
            "blk 12 lot 8 mabuhay st brgy san isidro paranaque 1700"
        )
        assert result.detected_country == Country.PH
        assert result.quality.overall > 0
        assert result.standardized_line != ""

    def test_processes_id_address(self):
        result = self.agent.process(
            "jl raya bogor no 47 kelurahan ciracas jakarta timur 13740"
        )
        assert result.detected_country == Country.ID

    def test_processes_vn_address(self):
        result = self.agent.process(
            "123 duong nguyen hue phuong ben nghe quan 1 ho chi minh 700000"
        )
        assert result.detected_country == Country.VN

    def test_processes_my_address(self):
        result = self.agent.process(
            "no 7 jln tun razak kuala lumpur 50470"
        )
        assert result.detected_country == Country.MY

    def test_processes_th_address(self):
        result = self.agent.process(
            "88/2 moo 5 tambon nong prue amphoe banglamung chonburi 20150"
        )
        assert result.detected_country == Country.TH

    def test_poor_quality_address_gets_low_score(self):
        result = self.agent.process("near the market")
        assert result.quality.overall < 50
        assert result.quality.routing_action == RoutingAction.REJECT

    def test_country_hint_overrides_detection(self):
        result = self.agent.process("123 main street 10200", country_hint=Country.PH)
        assert result.detected_country == Country.PH

    def test_to_dict_has_required_keys(self):
        result = self.agent.process("blk 12 mabuhay st paranaque 1700")
        d = result.to_dict()
        required = [
            "raw_input", "detected_country", "quality_score",
            "completeness_score", "confidence_score", "deliverability_score",
            "routing_action", "components", "standardized_line",
            "standardized_multiline", "issues", "corrections"
        ]
        for key in required:
            assert key in d, f"Missing key: {key}"

    def test_batch_processing_preserves_order(self):
        addresses = [
            "brgy san isidro paranaque 1700",
            "jl raya bogor jakarta 13740",
            "quan 1 ho chi minh 700000",
        ]
        results = self.agent.process_batch(addresses)
        assert len(results) == 3
        assert results[0].detected_country == Country.PH
        assert results[1].detected_country == Country.ID
        assert results[2].detected_country == Country.VN

    def test_corrections_applied_for_misspellings(self):
        result = self.agent.process("paranaque city philipines 1700")
        spelling_fixes = [c for c in result.corrections if c.type == "spelling"]
        assert len(spelling_fixes) > 0

    def test_issues_detected_for_short_address(self):
        result = self.agent.process("12 road")
        assert len(result.issues) > 0

    def test_standardized_multiline_is_list(self):
        result = self.agent.process("blk 12 mabuhay st paranaque 1700")
        assert isinstance(result.standardized_multiline, list)
        assert len(result.standardized_multiline) >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
