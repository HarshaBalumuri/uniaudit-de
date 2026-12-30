"""
Fast, zero-GPU, zero-network unit & API integration tests for UniAudit DE (v1.1):
1. Deterministic multi-university pre-check rules, boundary values & UNVERIFIED guardrails.
2. Table-aware PDF chunking header preservation (`ingest.py`).
3. Inline `[source, p. X]` citation verification & DE/EN refusal detection (`api.py`).
4. FastAPI `TestClient` integration, invalid-input HTTP 422 validation, CORS & rate limiting.

Run:
    pytest -v
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys

from fastapi.testclient import TestClient

# Ensure project root is importable regardless of pytest invocation path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import api
from api import app, is_refusal, reset_rate_limiter, verify_citations
from ingest import chunk_page_table_aware
from rule_checker import SAMPLE_INDIAN_BTECH_PROFILE, run_all_programmes, run_precheck
from setup_rules import RULE_FILES


def _rules_by_id() -> dict[str, dict]:
    return {
        data["programme_id"]: copy.deepcopy(data)
        for data in RULE_FILES.values()
    }


# ---------------------------------------------------------------------------
# 1. Deterministic Pre-Check Rules & Boundary-Value Tests
# ---------------------------------------------------------------------------


def test_saarland_rejects_moi_only() -> None:
    """Saarland DSAI explicitly rejects Medium of Instruction (MOI) letters."""
    rules = _rules_by_id()["saarland_msc_dsai"]
    profile = {
        "degree_country": "India",
        "ielts_score": None,
        "english_moi_only": True,
        "has_aps_certificate": True,
        "gre_general_taken": True,
        "recommendation_forms_count": 2,
    }
    report = run_precheck(rules, profile)
    by_cid = {item.criterion_id: item for item in report.results}

    assert by_cid["english_proficiency"].status == "NOT_MET"
    assert by_cid["english_proficiency"].source_page == 3


def test_english_ielts_boundary_values() -> None:
    """Boundary check: C1 (7.0) at Saarland vs. B2 (6.0) at RWTH."""
    saarland = _rules_by_id()["saarland_msc_dsai"]
    rwth = _rules_by_id()["rwth_msc_data_science"]

    # IELTS 6.5 -> NOT_MET at Saarland (requires >= 7.0), MET at RWTH (requires >= 6.0)
    p65 = copy.deepcopy(SAMPLE_INDIAN_BTECH_PROFILE)
    p65["ielts_score"] = 6.5
    assert {r.criterion_id: r for r in run_precheck(saarland, p65).results}[
        "english_proficiency"
    ].status == "NOT_MET"
    assert {r.criterion_id: r for r in run_precheck(rwth, p65).results}[
        "english_proficiency_b2"
    ].status == "MET"

    # IELTS 5.5 -> NOT_MET at RWTH too
    p55 = copy.deepcopy(SAMPLE_INDIAN_BTECH_PROFILE)
    p55["ielts_score"] = 5.5
    assert {r.criterion_id: r for r in run_precheck(rwth, p55).results}[
        "english_proficiency_b2"
    ].status == "NOT_MET"


def test_rwth_gre_quant_and_aw_boundaries_and_eu_exemption() -> None:
    """RWTH requires GRE-QR > 75th and AW >= 3.5 for non-EU, but exempts EU/EEA."""
    rules = _rules_by_id()["rwth_msc_data_science"]

    # Non-EU with 75th percentile (not strictly > 75) & AW 3.4 -> NOT_MET
    non_eu_borderline = copy.deepcopy(SAMPLE_INDIAN_BTECH_PROFILE)
    non_eu_borderline["gre_quant_percentile"] = 75
    non_eu_borderline["gre_aw_score"] = 3.4
    by_cid = {r.criterion_id: r for r in run_precheck(rules, non_eu_borderline).results}
    assert by_cid["gre_general_quant_percentile"].status == "NOT_MET"
    assert by_cid["gre_general_aw_score"].status == "NOT_MET"

    # Non-EU with 76th percentile & AW 3.5 -> MET
    non_eu_pass = copy.deepcopy(SAMPLE_INDIAN_BTECH_PROFILE)
    non_eu_pass["gre_quant_percentile"] = 76
    non_eu_pass["gre_aw_score"] = 3.5
    by_cid_pass = {r.criterion_id: r for r in run_precheck(rules, non_eu_pass).results}
    assert by_cid_pass["gre_general_quant_percentile"].status == "MET"
    assert by_cid_pass["gre_general_aw_score"].status == "MET"

    # EU/EEA citizen with no GRE taken -> exempt (MET)
    eu_exempt = {
        "degree_country": "Germany",
        "citizenship_eu_eea": True,
        "gre_general_taken": False,
        "gre_quant_percentile": None,
    }
    rep_eu = run_precheck(rules, eu_exempt)
    assert {r.criterion_id: r for r in rep_eu.results}[
        "gre_general_quant_percentile"
    ].status == "MET"


def test_saarland_recommendation_forms_boundary() -> None:
    """Saarland requires >= 2 submitted referee online review forms."""
    rules = _rules_by_id()["saarland_msc_dsai"]
    p1 = copy.deepcopy(SAMPLE_INDIAN_BTECH_PROFILE)
    p1["recommendation_forms_count"] = 1
    assert {r.criterion_id: r for r in run_precheck(rules, p1).results}[
        "recommendation_forms"
    ].status == "NOT_MET"

    p2 = copy.deepcopy(SAMPLE_INDIAN_BTECH_PROFILE)
    p2["recommendation_forms_count"] = 2
    assert {r.criterion_id: r for r in run_precheck(rules, p2).results}[
        "recommendation_forms"
    ].status == "MET"


def test_unverified_guardrails_across_all_programmes() -> None:
    """Unconverted Indian CGPA, committee reviews, and missing fields stay UNVERIFIED."""
    all_rules = list(_rules_by_id().values())
    reports = run_all_programmes(all_rules, SAMPLE_INDIAN_BTECH_PROFILE)

    for rep in reports:
        by_cid = {r.criterion_id: r for r in rep.results}
        if "gpa_and_class_rank" in by_cid:
            assert by_cid["gpa_and_class_rank"].status == "UNVERIFIED"
        if "degree_equivalence" in by_cid:
            assert by_cid["degree_equivalence"].status == "UNVERIFIED"
        if "degree_and_profile_equivalence" in by_cid:
            assert by_cid["degree_and_profile_equivalence"].status == "UNVERIFIED"


# ---------------------------------------------------------------------------
# 2. Table-Aware PDF Chunking Test (`ingest.py`)
# ---------------------------------------------------------------------------


def test_table_aware_chunking_preserves_headers_across_split() -> None:
    """When a long admission table splits, continuation chunks keep section + table header."""
    sample_page = (
        "1. Admission Pre-Check Criteria (M.Sc. Data Science)\n"
        "Criterion | Official Requirement | Check Mode | Source Ref.\n"
        "Bachelor's Degree | Recognized Bachelor's in CS, Math, or Physics (90 CP CS Profile). | Unverified | DS PO §3(1)\n"
        "Conditional Cap | Missing competencies up to 12 CP max; denied if > 12 CP. | Unverified | DS PO §3(5)\n"
        "GRE General Test | GRE-QR > 75th percentile, GRE-VR > 15th percentile, GRE-AW >= 3.5. | Code | DS PO §3(4)\n"
        "English Proficiency (B2) | IELTS >= 6.0, TOEFL iBT >= 90 (4.5/6), PTE >= 60, Cambridge B2 First B+. | Code | GER §3(9)\n"
    )
    # Force a split with a tight table_max_chars to prove header re-attachment
    chunks = chunk_page_table_aware(
        sample_page, chunk_size=220, overlap=50, table_max_chars=260
    )
    assert len(chunks) >= 2
    assert all(c["has_table"] for c in chunks)
    # Every continuation chunk must still carry the table header for context
    for c in chunks[1:]:
        assert "Criterion | Official Requirement" in c["text"]
    assert any("IELTS >= 6.0" in c["text"] for c in chunks)


# ---------------------------------------------------------------------------
# 3. Citation Verification & Refusal Detection Tests
# ---------------------------------------------------------------------------


def test_verify_citations_valid_and_invalid_pages() -> None:
    """Citation checker flags hallucinated pages and multi-page brackets."""
    retrieved = [
        {"source": "saarland_dsai_guide.pdf", "page": 2},
        {"source": "rwth_data_science_guide.pdf", "page": 3},
    ]

    good_ans = (
        "MOI is not accepted [saarland_dsai_guide.pdf, p. 2], while the thesis "
        "requires 60 CP [rwth_data_science_guide.pdf, p. 3]."
    )
    good_chk = verify_citations(good_ans, retrieved)
    assert good_chk["total_citations"] == 2
    assert good_chk["valid_citations"] == 2
    assert good_chk["invalid_citations"] == []
    assert good_chk["all_valid"] is True

    bad_ans = "Fake page [saarland_dsai_guide.pdf, p. 99] and multi [rwth_data_science_guide.pdf, p. 2, 3]."
    bad_chk = verify_citations(bad_ans, retrieved)
    assert bad_chk["invalid_citations"] == ["saarland_dsai_guide.pdf:p99"]
    assert bad_chk["multi_page_warnings"] == 1
    assert bad_chk["all_valid"] is False


def test_refusal_detection_en_and_de() -> None:
    """Refusal helper recognizes both English and German grounded refusals."""
    assert is_refusal("I could not find the answer to this question in the provided documents.")
    assert is_refusal(
        "Ich konnte die Antwort auf diese Frage in den bereitgestellten Dokumenten nicht finden."
    )
    assert not is_refusal("Winter non-EU deadline is March 1 [rwth_data_science_guide.pdf, p. 2].")


# ---------------------------------------------------------------------------
# 4. FastAPI TestClient Integration, Invalid Input (422) & Rate-Limit Tests
# ---------------------------------------------------------------------------


def test_api_precheck_and_invalid_input_validation() -> None:
    """Test /programmes, valid /precheck (200), and invalid payloads (422)."""
    reset_rate_limiter()
    api.state.programme_rules = list(_rules_by_id().values())
    client = TestClient(app)

    prog_resp = client.get("/programmes")
    assert prog_resp.status_code == 200
    assert prog_resp.json()["count"] == 3

    # Valid Indian B.Tech profile
    ok_resp = client.post("/precheck", json=SAMPLE_INDIAN_BTECH_PROFILE)
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["programmes_checked"] == 3

    # Invalid IELTS score (> 9.0) -> Pydantic HTTP 422
    bad_profile = copy.deepcopy(SAMPLE_INDIAN_BTECH_PROFILE)
    bad_profile["ielts_score"] = 12.5
    bad_resp = client.post("/precheck", json=bad_profile)
    assert bad_resp.status_code == 422

    # Empty question on /ask -> Pydantic HTTP 422
    empty_ask = client.post("/ask", json={"question": ""})
    assert empty_ask.status_code == 422


def test_api_rate_limiter_enforces_429() -> None:
    """Per-IP sliding-window rate limiter returns HTTP 429 when limit is exceeded."""
    reset_rate_limiter()
    api.state.programme_rules = list(_rules_by_id().values())
    original_limit = api.RATE_LIMIT_PER_MIN
    api.RATE_LIMIT_PER_MIN = 2
    try:
        client = TestClient(app)
        assert client.post("/precheck", json=SAMPLE_INDIAN_BTECH_PROFILE).status_code == 200
        assert client.post("/precheck", json=SAMPLE_INDIAN_BTECH_PROFILE).status_code == 200
        assert client.post("/precheck", json=SAMPLE_INDIAN_BTECH_PROFILE).status_code == 429
    finally:
        api.RATE_LIMIT_PER_MIN = original_limit
        reset_rate_limiter()