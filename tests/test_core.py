"""
Fast, zero-GPU, zero-network unit tests for:
1. Deterministic multi-university pre-check rules & strict UNVERIFIED guardrails
   (`rule_checker.py` + `setup_rules.py` rule sets).
2. Inline `[source, p. X]` citation verification & DE/EN refusal detection
   (`api.py`).

Run:
    pytest -v
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys

# Ensure project root is importable regardless of pytest invocation path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api import is_refusal, verify_citations
from rule_checker import SAMPLE_INDIAN_BTECH_PROFILE, run_all_programmes, run_precheck
from setup_rules import RULE_FILES


def _rules_by_id() -> dict[str, dict]:
    return {
        data["programme_id"]: copy.deepcopy(data)
        for data in RULE_FILES.values()
    }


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


def test_rwth_gre_quant_threshold_and_eu_exemption() -> None:
    """RWTH requires GRE-QR > 75th percentile for non-EU, but exempts EU/EEA."""
    rules = _rules_by_id()["rwth_msc_data_science"]

    # Non-EU with 75th percentile (not strictly > 75) -> NOT_MET
    non_eu_borderline = copy.deepcopy(SAMPLE_INDIAN_BTECH_PROFILE)
    non_eu_borderline["gre_quant_percentile"] = 75
    rep_fail = run_precheck(rules, non_eu_borderline)
    qr_fail = {r.criterion_id: r for r in rep_fail.results}["gre_general_quant_percentile"]
    assert qr_fail.status == "NOT_MET"

    # Non-EU with 76th percentile -> MET
    non_eu_pass = copy.deepcopy(SAMPLE_INDIAN_BTECH_PROFILE)
    non_eu_pass["gre_quant_percentile"] = 76
    rep_pass = run_precheck(rules, non_eu_pass)
    qr_pass = {r.criterion_id: r for r in rep_pass.results}["gre_general_quant_percentile"]
    assert qr_pass.status == "MET"

    # EU/EEA citizen with no GRE taken -> exempt (MET)
    eu_exempt = {
        "degree_country": "Germany",
        "citizenship_eu_eea": True,
        "gre_general_taken": False,
        "gre_quant_percentile": None,
    }
    rep_eu = run_precheck(rules, eu_exempt)
    qr_eu = {r.criterion_id: r for r in rep_eu.results}["gre_general_quant_percentile"]
    assert qr_eu.status == "MET"


def test_unverified_guardrails_across_all_programmes() -> None:
    """Unconverted Indian CGPA, committee reviews, and missing fields stay UNVERIFIED."""
    all_rules = list(_rules_by_id().values())
    reports = run_all_programmes(all_rules, SAMPLE_INDIAN_BTECH_PROFILE)

    for rep in reports:
        by_cid = {r.criterion_id: r for r in rep.results}
        if "gpa_and_class_rank" in by_cid:
            # Raw Indian 8.4 CGPA with conversion_required=True must never auto-pass
            assert by_cid["gpa_and_class_rank"].status == "UNVERIFIED"
        if "degree_equivalence" in by_cid:
            assert by_cid["degree_equivalence"].status == "UNVERIFIED"
        if "degree_and_profile_equivalence" in by_cid:
            assert by_cid["degree_and_profile_equivalence"].status == "UNVERIFIED"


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