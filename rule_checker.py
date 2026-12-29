"""
Deterministic Multi-University Admission Pre-Check Engine.

Architecture & Core Guardrails:
- The LLM/human extracts rules + exact PDF citations into structured JSON files
  (`saarland_dsai_rules.json`, `tu_darmstadt_aiml_rules.json`,
   `rwth_data_science_rules.json`).
- Pure Python performs ALL numeric, set, and exemption checks — zero LLM math.
- Strict `UNVERIFIED` guardrails:
    1. Committee / subjective evaluations ALWAYS return `UNVERIFIED`.
    2. Unconverted Indian CGPA or Indian credits ALWAYS return `UNVERIFIED`
       (never silently converted to German GPA or ECTS).
    3. Silent PDFs (missing thresholds/pages) ALWAYS return `UNVERIFIED`.
    4. Missing student inputs ALWAYS return `UNVERIFIED` (never `NOT_MET`).

Usage:
    # Run built-in demo Indian B.Tech profile across all 3 universities:
    python rule_checker.py

    # Run against a specific folder of *_rules.json files:
    python rule_checker.py --rules-dir rules/

    # Run with your own student profile JSON:
    python rule_checker.py --profile my_profile.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Literal

# Ensure German umlauts (ä, ö, ü, ß, §) print cleanly in Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

Status = Literal["MET", "NOT_MET", "UNVERIFIED", "INFO"]

DEFAULT_RULE_FILES = (
    "saarland_dsai_rules.json",
    "tu_darmstadt_aiml_rules.json",
    "rwth_data_science_rules.json",
)


# ---------------------------------------------------------------------------
# 1. Data Structures
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """Result of evaluating one admission criterion for one programme."""

    criterion_id: str
    label: str
    category: str
    status: Status
    reason: str
    source_pdf: str
    document_date: str
    source_page: int | None
    section_ref: str | None


@dataclass
class ProgrammeReport:
    """Complete pre-check summary for one Master's programme."""

    programme_id: str
    programme_name: str
    source_pdf: str
    document_date: str
    disclaimer: str
    results: list[CheckResult]

    @property
    def counts(self) -> dict[str, int]:
        summary = {"MET": 0, "NOT_MET": 0, "UNVERIFIED": 0, "INFO": 0}
        for res in self.results:
            summary[res.status] = summary.get(res.status, 0) + 1
        return summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "programme_id": self.programme_id,
            "programme_name": self.programme_name,
            "source_pdf": self.source_pdf,
            "document_date": self.document_date,
            "disclaimer": self.disclaimer,
            "counts": self.counts,
            "results": [asdict(r) for r in self.results],
        }


# ---------------------------------------------------------------------------
# 2. English Proficiency Evaluation Helpers
# ---------------------------------------------------------------------------


def _evaluate_english_criterion(
    rule: dict[str, Any],
    student: dict[str, Any],
    source_pdf: str,
    doc_date: str,
) -> CheckResult:
    """
    Evaluate English proficiency rules (C1 at Saarland / TU Darmstadt, B2 at RWTH)
    from raw numeric test scores or explicit certificates in a unified profile.
    """
    cid = rule["criterion_id"]
    label = rule.get("label", cid)
    cat = rule.get("category", "language")
    page = rule.get("source_page")
    sec = rule.get("section_ref")
    allowed_set = set(rule.get("threshold") or [])

    # 1) Check direct exemption flag (e.g., in-person degree in UK/US/CA/AU/NZ/IE)
    if student.get("english_exempt_country_degree") is True:
        exempt_tokens = {
            "EXEMPT_NATIVE_OR_IN_PERSON_EN_DEGREE",
            "EXEMPT_UK_IE_AU_NZ_CA_US_DEGREE",
        }
        if allowed_set & exempt_tokens:
            return CheckResult(
                cid, label, cat, "MET",
                "Exempt via recognized English-speaking country degree / qualification.",
                source_pdf, doc_date, page, sec,
            )

    # 2) Check direct certificate token if student provided one
    cert = student.get("english_certificate")
    if isinstance(cert, str) and cert in allowed_set:
        # RWTH's English thesis/seminar paper option still requires Exam Board review
        if cert == "EXAM_BOARD_APPROVED_ENGLISH_THESIS_OR_SEMINAR_PAPER":
            return CheckResult(
                cid, label, cat, "UNVERIFIED",
                "English thesis/seminar paper requires Examination Board review.",
                source_pdf, doc_date, page, sec,
            )
        return CheckResult(
            cid, label, cat, "MET",
            f"Accepted certificate '{cert}' matches allowed set.",
            source_pdf, doc_date, page, sec,
        )

    # 3) Check numeric test scores against programme-specific cutoffs
    is_c1 = "IELTS_7.0_OR_HIGHER" in allowed_set
    ielts_min = 7.0 if is_c1 else 6.0
    toefl_ibt_min = 95 if is_c1 else 90
    toefl_2026_min = 5.0 if is_c1 else 4.5
    pte_min = 76 if "PTE_ACADEMIC_76_OR_HIGHER" in allowed_set else (
        60 if "PTE_ACADEMIC_60_OR_HIGHER" in allowed_set else None
    )

    checked_scores: list[str] = []

    ielts = student.get("ielts_score")
    if ielts is not None:
        val = float(ielts)
        if val >= ielts_min:
            return CheckResult(
                cid, label, cat, "MET",
                f"IELTS {val:.1f} meets required minimum >= {ielts_min:.1f}.",
                source_pdf, doc_date, page, sec,
            )
        checked_scores.append(f"IELTS {val:.1f} < {ielts_min:.1f}")

    toefl_ibt = student.get("toefl_ibt_score")
    if toefl_ibt is not None:
        val = float(toefl_ibt)
        if val >= toefl_ibt_min:
            return CheckResult(
                cid, label, cat, "MET",
                f"TOEFL iBT {val:g} meets required minimum >= {toefl_ibt_min}.",
                source_pdf, doc_date, page, sec,
            )
        checked_scores.append(f"TOEFL iBT {val:g} < {toefl_ibt_min}")

    toefl_2026 = student.get("toefl_2026_scale")
    if toefl_2026 is not None and (
        "TOEFL_2026_5_OF_6" in allowed_set or "TOEFL_2026_4.5_OF_6" in allowed_set
    ):
        val = float(toefl_2026)
        if val >= toefl_2026_min:
            return CheckResult(
                cid, label, cat, "MET",
                f"TOEFL (2026 1–6 scale) {val:.1f} meets minimum >= {toefl_2026_min:.1f}.",
                source_pdf, doc_date, page, sec,
            )
        checked_scores.append(f"TOEFL 2026 {val:.1f} < {toefl_2026_min:.1f}")

    pte = student.get("pte_score")
    if pte is not None:
        val = float(pte)
        if pte_min is not None:
            if val >= pte_min:
                return CheckResult(
                    cid, label, cat, "MET",
                    f"PTE Academic {val:g} meets required minimum >= {pte_min}.",
                    source_pdf, doc_date, page, sec,
                )
            checked_scores.append(f"PTE Academic {val:g} < {pte_min}")
        else:
            # TU Darmstadt PDF does not list PTE Academic explicitly
            return CheckResult(
                cid, label, cat, "UNVERIFIED",
                f"Student has PTE Academic {val:g}, which is not explicitly listed in this PDF.",
                source_pdf, doc_date, page, sec,
            )

    if checked_scores:
        return CheckResult(
            cid, label, cat, "NOT_MET",
            "Submitted English score(s) below cutoff: " + "; ".join(checked_scores) + ".",
            source_pdf, doc_date, page, sec,
        )

    # 4) Catch the Indian B.Tech Medium-of-Instruction (MOI) trap
    if student.get("english_moi_only") is True:
        if "saarland" in source_pdf.lower():
            return CheckResult(
                cid, label, cat, "NOT_MET",
                "MOI / university confirmation is explicitly NOT accepted by Saarland (p. 3).",
                source_pdf, doc_date, page, sec,
            )
        return CheckResult(
            cid, label, cat, "UNVERIFIED",
            "Student only has MOI; this PDF does not confirm MOI acceptance.",
            source_pdf, doc_date, page, sec,
        )

    # 5) RWTH English thesis/seminar paper fallback
    if student.get("english_bachelor_thesis") is True and (
        "EXAM_BOARD_APPROVED_ENGLISH_THESIS_OR_SEMINAR_PAPER" in allowed_set
    ):
        return CheckResult(
            cid, label, cat, "UNVERIFIED",
            "English Bachelor's thesis may be submitted to RWTH Exam Board (manual review).",
            source_pdf, doc_date, page, sec,
        )

    return CheckResult(
        cid, label, cat, "UNVERIFIED",
        "No English test score or accepted certificate provided in student profile.",
        source_pdf, doc_date, page, sec,
    )


# ---------------------------------------------------------------------------
# 3. GRE / GATE Evaluation Helpers
# ---------------------------------------------------------------------------


def _evaluate_gre_or_gate(
    rule: dict[str, Any],
    student: dict[str, Any],
    source_pdf: str,
    doc_date: str,
) -> CheckResult:
    """Evaluate Saarland GRE General / GATE rule and RWTH GRE percentile rules."""
    cid = rule["criterion_id"]
    label = rule.get("label", cid)
    cat = rule.get("category", "standardized_test")
    page = rule.get("source_page")
    sec = rule.get("section_ref")
    threshold = rule.get("threshold")

    # Saarland: GRE General OR Indian GATE (exempt if EHEA / CH / UK degree)
    if cid == "gre_or_gate":
        if student.get("degree_from_ehea_ch_uk") is True:
            return CheckResult(
                cid, label, cat, "MET",
                "Exempt: undergraduate degree earned within EHEA, Switzerland, or the UK.",
                source_pdf, doc_date, page, sec,
            )
        if student.get("gre_general_taken") is True:
            return CheckResult(
                cid, label, cat, "MET",
                "GRE General Test result available (no minimum score required at Saarland).",
                source_pdf, doc_date, page, sec,
            )
        if student.get("gate_india_taken") is True:
            return CheckResult(
                cid, label, cat, "MET",
                "Indian GATE result available (accepted alternative to GRE General at Saarland).",
                source_pdf, doc_date, page, sec,
            )
        if student.get("gre_general_taken") is False and student.get("gate_india_taken") is False:
            return CheckResult(
                cid, label, cat, "NOT_MET",
                "Neither GRE General Test nor Indian GATE result provided (mandatory for non-EHEA/CH/UK degrees).",
                source_pdf, doc_date, page, sec,
            )
        return CheckResult(
            cid, label, cat, "UNVERIFIED",
            "GRE General / GATE status not provided in student profile.",
            source_pdf, doc_date, page, sec,
        )

    # RWTH: Mandatory GRE General percentiles/AW for non-EU/EEA (unless Bildungsinländer)
    if cid in {
        "gre_general_quant_percentile",
        "gre_general_verbal_percentile",
        "gre_general_aw_score",
    }:
        if student.get("citizenship_eu_eea") is True or student.get("is_bildungsinlaender") is True:
            return CheckResult(
                cid, label, cat, "MET",
                "Exempt from RWTH GRE requirement (EU/EEA citizen or Bildungsinländer).",
                source_pdf, doc_date, page, sec,
            )
        if student.get("gre_general_taken") is False:
            note = (
                " (Note: GATE is not listed as a GRE substitute in RWTH DS PO §3(4).)"
                if student.get("gate_india_taken")
                else ""
            )
            return CheckResult(
                cid, label, cat, "NOT_MET",
                f"GRE General Test is mandatory at application for non-EU/EEA applicants.{note}",
                source_pdf, doc_date, page, sec,
            )

        field_map = {
            "gre_general_quant_percentile": ("gre_quant_percentile", ">", "percentile"),
            "gre_general_verbal_percentile": ("gre_verbal_percentile", ">", "percentile"),
            "gre_general_aw_score": ("gre_aw_score", ">=", "score"),
        }
        profile_key, cmp_op, unit = field_map[cid]
        val = student.get(profile_key)
        if val is None:
            return CheckResult(
                cid, label, cat, "UNVERIFIED",
                f"No value provided for '{profile_key}' in student profile.",
                source_pdf, doc_date, page, sec,
            )

        num_val = float(val)
        num_thr = float(threshold)
        passed = (num_val > num_thr) if cmp_op == ">" else (num_val >= num_thr)
        return CheckResult(
            cid, label, cat, "MET" if passed else "NOT_MET",
            f"Student GRE {profile_key}={num_val:g} {unit} vs. required {cmp_op} {num_thr:g} {unit}.",
            source_pdf, doc_date, page, sec,
        )

    return CheckResult(
        cid, label, cat, "UNVERIFIED",
        "Unrecognized standardized test criterion.",
        source_pdf, doc_date, page, sec,
    )


# ---------------------------------------------------------------------------
# 4. Core Single-Criterion Evaluator
# ---------------------------------------------------------------------------


def evaluate_criterion(
    rule: dict[str, Any],
    student: dict[str, Any],
    source_pdf: str,
    doc_date: str,
) -> CheckResult:
    """Evaluate one extracted rule against a unified student profile."""
    cid = rule["criterion_id"]
    label = rule.get("label", cid)
    cat = rule.get("category", "general")
    op = rule.get("operator")
    threshold = rule.get("threshold")
    page = rule.get("source_page")
    sec = rule.get("section_ref")

    # 1) Informational deadlines (verified date windows, not pass/fail)
    if cat == "deadline" and isinstance(threshold, dict):
        windows = " | ".join(f"{k}: {v}" for k, v in threshold.items())
        return CheckResult(
            cid, label, cat, "INFO",
            f"Verified application windows -> {windows}.",
            source_pdf, doc_date, page, sec,
        )

    # 2) Rules explicitly stating a requirement does NOT exist (German not required, no NC)
    if cid == "german_proficiency" and op == "==" and threshold is False:
        return CheckResult(
            cid, label, cat, "MET",
            "German proficiency is not required for standard admission.",
            source_pdf, doc_date, page, sec,
        )
    if cid == "gpa_cutoff" and op == "==" and threshold is False:
        return CheckResult(
            cid, label, cat, "MET",
            "No numerical GPA/NC restriction (admission depends on formal + content check).",
            source_pdf, doc_date, page, sec,
        )

    # 3) Guardrail 1: Subjective / committee-evaluated criteria ALWAYS stay UNVERIFIED
    if rule.get("subjective_or_committee") or op == "manual":
        if page is None:
            reason = "PDF is silent on this criterion — verify on official university webpage."
        else:
            reason = "Requires admissions committee / manual equivalence review (cannot be auto-checked)."
        return CheckResult(cid, label, cat, "UNVERIFIED", reason, source_pdf, doc_date, page, sec)

    # 4) Guardrail 2: Missing threshold or citation ALWAYS stays UNVERIFIED
    if op is None or threshold is None or page is None:
        return CheckResult(
            cid, label, cat, "UNVERIFIED",
            "PDF is silent or rule extraction is incomplete.",
            source_pdf, doc_date, page, sec,
        )

    # 5) Specialized evaluators for unified profile fields
    if cid in {"english_proficiency", "english_proficiency_c1", "english_proficiency_b2"}:
        return _evaluate_english_criterion(rule, student, source_pdf, doc_date)

    if cid in {
        "gre_or_gate",
        "gre_general_quant_percentile",
        "gre_general_verbal_percentile",
        "gre_general_aw_score",
    }:
        return _evaluate_gre_or_gate(rule, student, source_pdf, doc_date)

    # 6) APS Certificate (mandatory for India / China / Vietnam degrees where stated)
    if cid == "aps_certificate":
        country = str(student.get("degree_country", "")).strip().lower()
        if country and country not in {"india", "china", "vietnam"}:
            return CheckResult(
                cid, label, cat, "MET",
                f"APS not required for degree country '{student.get('degree_country')}'.",
                source_pdf, doc_date, page, sec,
            )
        has_aps = student.get("has_aps_certificate")
        if has_aps is None:
            return CheckResult(
                cid, label, cat, "UNVERIFIED",
                "APS certificate status not provided in student profile.",
                source_pdf, doc_date, page, sec,
            )
        passed = bool(has_aps) is True
        return CheckResult(
            cid, label, cat, "MET" if passed else "NOT_MET",
            "Original digitally signed APS certificate available."
            if passed
            else "Missing mandatory APS certificate for Indian/Chinese/Vietnamese degree.",
            source_pdf, doc_date, page, sec,
        )

    # 7) Map friendly unified profile keys to criterion_ids
    alias_map = {
        "recommendation_forms": "recommendation_forms_count",
        "single_cs_application_rule": "single_cs_application_acknowledged",
    }
    profile_key = alias_map.get(cid, cid)

    # Guardrail 3: Missing student input stays UNVERIFIED (never NOT_MET)
    if profile_key not in student or student[profile_key] is None:
        return CheckResult(
            cid, label, cat, "UNVERIFIED",
            f"No value provided for '{profile_key}' in student profile.",
            source_pdf, doc_date, page, sec,
        )

    # Guardrail 4: Unstated Indian-to-German grade/ECTS conversion stays UNVERIFIED
    if rule.get("conversion_required") and not student.get(f"{cid}_converted", False):
        return CheckResult(
            cid, label, cat, "UNVERIFIED",
            f"Requires official conversion to {rule.get('unit', 'German scale')} "
            "(Indian CGPA/credits are never auto-converted).",
            source_pdf, doc_date, page, sec,
        )

    value = student[profile_key]

    # Generic deterministic Python comparison
    try:
        if op == ">=":
            passed = float(value) >= float(threshold)
        elif op == "<=":
            passed = float(value) <= float(threshold)
        elif op == "==":
            passed = value == threshold
        elif op == "in_set":
            passed = value in threshold
        else:
            return CheckResult(
                cid, label, cat, "UNVERIFIED",
                f"Unsupported comparison operator '{op}'.",
                source_pdf, doc_date, page, sec,
            )
    except (TypeError, ValueError):
        return CheckResult(
            cid, label, cat, "UNVERIFIED",
            f"Could not compare student value '{value}' with threshold '{threshold}'.",
            source_pdf, doc_date, page, sec,
        )

    unit = rule.get("unit", "")
    reason = f"Student value {value} {unit} vs. required {op} {threshold} {unit}.".strip()
    return CheckResult(
        cid, label, cat, "MET" if passed else "NOT_MET", reason, source_pdf, doc_date, page, sec
    )


# ---------------------------------------------------------------------------
# 5. Programme & Multi-University Runner
# ---------------------------------------------------------------------------


def run_precheck(
    programme_rules: dict[str, Any],
    student_profile: dict[str, Any],
) -> ProgrammeReport:
    """Run deterministic pre-check across all criteria for one programme."""
    source_pdf = programme_rules["source_pdf"]
    doc_date = programme_rules.get("document_date", "unknown")
    results = [
        evaluate_criterion(rule, student_profile, source_pdf, doc_date)
        for rule in programme_rules.get("criteria", [])
    ]
    return ProgrammeReport(
        programme_id=programme_rules["programme_id"],
        programme_name=programme_rules["programme_name"],
        source_pdf=source_pdf,
        document_date=doc_date,
        disclaimer=programme_rules.get(
            "disclaimer",
            "Informational pre-check only — not an admission decision.",
        ),
        results=results,
    )


def load_rule_files(rules_dir: Path) -> list[dict[str, Any]]:
    """Load all verified `*_rules.json` files from `rules_dir`."""
    candidates = sorted(rules_dir.glob("*_rules.json"))
    if not candidates:
        candidates = [rules_dir / name for name in DEFAULT_RULE_FILES if (rules_dir / name).exists()]
    if not candidates:
        raise FileNotFoundError(
            f"No '*_rules.json' files found in '{rules_dir.resolve()}'."
        )

    loaded: list[dict[str, Any]] = []
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "programme_id" in data and "criteria" in data:
                loaded.append(data)
        except Exception as exc:
            print(f"[Warning] Skipping invalid rule file '{path.name}': {exc}", file=sys.stderr)
    return loaded


def run_all_programmes(
    rules_list: list[dict[str, Any]],
    student_profile: dict[str, Any],
) -> list[ProgrammeReport]:
    """Evaluate a unified student profile across all loaded universities."""
    return [run_precheck(rules, student_profile) for rules in rules_list]


# ---------------------------------------------------------------------------
# 6. CLI Display & Sample Indian B.Tech Profile
# ---------------------------------------------------------------------------


SAMPLE_INDIAN_BTECH_PROFILE: dict[str, Any] = {
    "degree_country": "India",
    "citizenship_eu_eea": False,
    "is_bildungsinlaender": False,
    "degree_from_ehea_ch_uk": False,
    "gpa_and_class_rank": 8.4,  # Raw Indian CGPA -> intentionally stays UNVERIFIED
    "gpa_and_class_rank_converted": False,
    "ielts_score": 7.0,
    "toefl_ibt_score": None,
    "toefl_2026_scale": None,
    "pte_score": None,
    "english_moi_only": False,
    "gre_general_taken": True,
    "gre_quant_percentile": 82,  # > 75th percentile -> MET for RWTH
    "gre_verbal_percentile": 40,  # > 15th percentile -> MET for RWTH
    "gre_aw_score": 3.5,  # >= 3.5 -> MET for RWTH
    "gate_india_taken": False,
    "has_aps_certificate": True,
    "recommendation_forms_count": 2,
    "single_cs_application_acknowledged": True,
}


def print_multi_university_report(reports: list[ProgrammeReport]) -> None:
    """Print a clean comparison summary + per-criterion audit with citations."""
    print("\n" + "=" * 82)
    print("GERMAN UNIVERSITY ADMISSION PRE-CHECK AUDITOR (DETERMINISTIC PYTHON CHECK)")
    print("Disclaimer: Informational pre-check only — NOT an official admission decision.")
    print("=" * 82)

    print(
        f"\n  {'Programme':<48} {'MET':>4} {'NOT_MET':>8} {'UNVERIF':>8} {'INFO':>5}"
    )
    print("  " + "-" * 76)
    for rep in reports:
        c = rep.counts
        short_name = rep.programme_name[:47]
        print(
            f"  {short_name:<48} {c['MET']:>4} {c['NOT_MET']:>8} "
            f"{c['UNVERIFIED']:>8} {c['INFO']:>5}"
        )

    for rep in reports:
        print("\n" + "-" * 82)
        print(f"PROGRAMME : {rep.programme_name}")
        print(f"SOURCE    : {rep.source_pdf} (Doc date: {rep.document_date})")
        print("-" * 82)
        for res in rep.results:
            cite = (
                f"[{res.section_ref or res.source_pdf}, p. {res.source_page}]"
                if res.source_page is not None
                else "[Not stated in uploaded PDFs]"
            )
            print(f"  [{res.status:<10}] {res.label}")
            print(f"               -> {res.reason}")
            print(f"               Ref: {cite}")

    print("\n" + "=" * 82 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic admission pre-check across all *_rules.json files."
    )
    parser.add_argument(
        "--rules-dir",
        type=Path,
        default=Path("."),
        help="Folder containing *_rules.json files (default: current directory).",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Optional JSON file with student profile values (uses sample Indian B.Tech profile if omitted).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full structured pre-check results as JSON.",
    )
    args = parser.parse_args()

    try:
        rules_list = load_rule_files(args.rules_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.profile is not None:
        try:
            student_profile = json.loads(args.profile.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"Error loading student profile '{args.profile}': {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        student_profile = SAMPLE_INDIAN_BTECH_PROFILE

    reports = run_all_programmes(rules_list, student_profile)
    print_multi_university_report(reports)

    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved JSON report to: {args.json_out.resolve()}")


if __name__ == "__main__":
    main()