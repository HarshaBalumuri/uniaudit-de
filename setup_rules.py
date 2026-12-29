"""
One-Click Setup Script: Creates the `rules/` folder and writes all three
verified German university admission rule JSON files in UTF-8.

Creates:
    rules/saarland_dsai_rules.json
    rules/tu_darmstadt_aiml_rules.json
    rules/rwth_data_science_rules.json

Usage (from inside your `bilingual-rag-assistant` folder):
    python setup_rules.py
    python rule_checker.py --rules-dir rules/
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

# Ensure German symbols (§, ä, ö, ü, ß) print cleanly in Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 1. Verified Admission Rules Data (All 3 Universities)
# ---------------------------------------------------------------------------

RULE_FILES: dict[str, dict[str, Any]] = {
    "saarland_dsai_rules.json": {
        "programme_id": "saarland_msc_dsai",
        "programme_name": "M.Sc. Data Science and Artificial Intelligence (Saarland University)",
        "source_pdf": "Application Guide - Saarland Informatics Campus.pdf",
        "source_url": "https://saarland-informatics-campus.de/en/studium-studies/master-english/application-guide/",
        "document_date": "2026-12-28",
        "amendment_checked": False,
        "disclaimer": (
            "Informational pre-check only — NOT an admission decision. Official guide states: "
            "'Satisfying these minimal standards, however, does not guarantee your admission!' (p. 1). "
            "German regulation text takes legal precedence."
        ),
        "criteria": [
            {
                "criterion_id": "degree_equivalence",
                "label": "Bachelor's Degree Equivalence (180 CP, CS / Informatics / Related)",
                "category": "degree",
                "operator": "manual",
                "threshold": None,
                "unit": "ECTS_equivalent",
                "conversion_required": True,
                "subjective_or_committee": True,
                "source_page": 2,
                "section_ref": "1a (DSAI §32(1); Joint PO §12(3))",
                "verbatim_excerpt": (
                    "Students seeking admission to the Master's programme shall have a Bachelor's degree "
                    "from a German university (at least 180 CP) or an equivalent qualification from a "
                    "foreign university in computer science, informatics or a related field."
                ),
                "notes": (
                    "Foreign degree equivalence and Examination Board aptitude decision (p. 4) "
                    "cannot be auto-checked -> always UNVERIFIED."
                ),
            },
            {
                "criterion_id": "subject_coverage",
                "label": "Subject Background (Maths, Theoretical & Practical CS, DSAI/ML)",
                "category": "subject_credits",
                "operator": "manual",
                "threshold": None,
                "unit": "course_match",
                "conversion_required": True,
                "subjective_or_committee": True,
                "source_page": 2,
                "section_ref": "1a (DSAI §32(2)b; Joint PO §12(4)-(5))",
                "verbatim_excerpt": (
                    "Applicants should demonstrate a level of knowledge and competence that corresponds "
                    "to that acquired in the Bachelor's degree programme..."
                ),
                "notes": (
                    "Course-by-course committee evaluation (gaps up to 30 CP may allow provisional admission)."
                ),
            },
            {
                "criterion_id": "gpa_and_class_rank",
                "label": "CGPA >= 75% (or 3.00/4.00) AND Top 10% of Graduating Class",
                "category": "gpa",
                "operator": ">=",
                "threshold": 75.0,
                "unit": "percent_plus_top10_rank",
                "conversion_required": True,
                "subjective_or_committee": False,
                "source_page": 2,
                "section_ref": "1a & Required Application Documents (p. 2, p. 5)",
                "verbatim_excerpt": (
                    "Minimal prerequisite is a cumulative undergraduate grade point average (CGPA) of 75% "
                    "or 3.00 GPA on a 4 point scale and ranking in the top 10% of the graduating class."
                ),
                "notes": (
                    "Requires official grading-system explanation (p. 5) and proof of top 10% class rank; "
                    "stays UNVERIFIED unless officially converted/verified."
                ),
            },
            {
                "criterion_id": "english_proficiency",
                "label": "English Proficiency (C1: IELTS >= 7.0, TOEFL iBT >= 95 / 5-of-6, PTE >= 76, CAE/CPE)",
                "category": "language",
                "operator": "in_set",
                "threshold": [
                    "IELTS_7.0_OR_HIGHER",
                    "TOEFL_IBT_95_OR_HIGHER",
                    "TOEFL_2026_5_OF_6",
                    "TOEFL_PAPER_600_OR_HIGHER",
                    "CAMBRIDGE_CAE",
                    "CAMBRIDGE_CPE",
                    "PTE_ACADEMIC_76_OR_HIGHER",
                    "EXEMPT_NATIVE_OR_IN_PERSON_EN_DEGREE",
                ],
                "unit": "certificate",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 3,
                "section_ref": "1b Necessary language skills (DSAI §32(2)a)",
                "verbatim_excerpt": (
                    "IELTS (academic test): min. 7.0 out of 9; TOEFL (internet based): min. 95 out of 120 "
                    "(2026: 5 out of 6); TOEFL (paper based): min. 600 out of 677 (2026: 5 out of 6); "
                    "Cambridge English Certificate: C1 Advanced (CAE) or C2 Proficiency (CPE); "
                    "PTE Academic: min. 76... A confirmation of your university or a MOI (Medium of "
                    "Instruction) is not a sufficient equivalent."
                ),
                "notes": (
                    "MOI is explicitly NOT accepted. Home editions and expired tests ARE accepted. "
                    "Exemptions apply only to native speakers or in-person studies in Australia, Ireland, "
                    "Canada, New Zealand, UK, or USA."
                ),
            },
            {
                "criterion_id": "aps_certificate",
                "label": "Original Digitally Signed APS Certificate (Required for India/China/Vietnam)",
                "category": "document",
                "operator": "==",
                "threshold": True,
                "unit": "boolean",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 6,
                "section_ref": "2. Required Application Documents -> APS certificate",
                "verbatim_excerpt": (
                    "Applicants who have obtained their university degree in China, India or Vietnam are "
                    "required to submit the original (digitally signed) APS Certificate issued by the "
                    "Academic Evaluation Center (Akademische Prüfstelle) in the corresponding country "
                    "with the application."
                ),
                "notes": "Mandatory for Indian B.Tech applicants.",
            },
            {
                "criterion_id": "gre_or_gate",
                "label": "GRE General Test or Indian GATE Result (No Minimum Score)",
                "category": "standardized_test",
                "operator": "in_set",
                "threshold": [
                    "GRE_GENERAL",
                    "GATE_INDIA",
                    "EXEMPT_EHEA_CH_UK_DEGREE",
                ],
                "unit": "test_type",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 7,
                "section_ref": "2. Required Application Documents -> GRE General Test / GATE test",
                "verbatim_excerpt": (
                    "Applicants for Computer Science, Cybersecurity, DSAI, Embedded Systems and Visual "
                    "Computing who have no degree certificate earned within the European Higher Education "
                    "Area (EHEA) region, Switzerland, or the UK are required to upload the test result "
                    "from the GRE General Test or the Indian GATE test. There is no minimum score "
                    "requirement and we accept home editions of the GRE/GATE tests... The GRE test result "
                    "of one of the subject tests or a prep test does not satisfy this requirement."
                ),
                "notes": (
                    "GRE Subject tests and prep tests do NOT satisfy this requirement. "
                    "Branch campuses outside EHEA/CH/UK are not exempt."
                ),
            },
            {
                "criterion_id": "recommendation_forms",
                "label": "2 Online Review Forms Submitted by Referees (>= 1 Academic)",
                "category": "document",
                "operator": ">=",
                "threshold": 2,
                "unit": "submitted_forms",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 6,
                "section_ref": "1c (p. 4) & Letters of Recommendation (p. 6)",
                "verbatim_excerpt": (
                    "Two complete review forms filled out by recommenders appointed by the applicant in "
                    "the application system... At least one recommender should know the applicant "
                    "academically and have a background from academia... your application is considered "
                    "fully submitted only after both recommenders have filled out the review forms."
                ),
                "notes": "Mailed letters are not accepted; referee submission must happen before the deadline.",
            },
            {
                "criterion_id": "german_proficiency",
                "label": "German Language Proficiency",
                "category": "language",
                "operator": "==",
                "threshold": False,
                "unit": "required_boolean",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 3,
                "section_ref": "1b Necessary language skills",
                "verbatim_excerpt": "Knowledge of proficiency in German is not required.",
                "notes": "Not required for admission.",
            },
        ],
    },
    "tu_darmstadt_aiml_rules.json": {
        "programme_id": "tu_darmstadt_msc_aiml",
        "programme_name": "M.Sc. Artificial Intelligence and Machine Learning (TU Darmstadt, PO 2023)",
        "source_pdf": "SB_2023_IV.pdf (extract ONLY pp. 42-54 for AI&ML PO and pp. 94-97 for Fristensatzung)",
        "companion_pdfs": [
            "Artificial Intelligence and Machine Learning M.Sc. – Computer Science – TU Darmstadt.pdf",
            "Artificial Intelligence and Machine Learning – TU Darmstadt.pdf",
            "Eligibility_check.pdf",
            "ordnung_des_studiengangs_m_sc_artificial_intelligence_and_machine_learning_po_2023_14045082.en.pdf",
        ],
        "source_url": "https://www.informatik.tu-darmstadt.de/studium_fb20/im_studium/studiengaenge_liste/aim_msc.en.jsp",
        "document_date": "2023-06-01",
        "erratum_ref": "Corrected version per Erratum Satzungsbeilage 2025-VI (SB_2023_IV.pdf p. 1)",
        "webpage_retrieved_date": "2026-12-28",
        "amendment_checked": True,
        "disclaimer": (
            "Informational pre-check only — NOT an admission decision. Legally binding text is the "
            "German PO in Satzungsbeilage 2023-IV (pp. 42-54, effective 01.06.2023); the English "
            "translation and Self-Assessment Checklist (Eligibility_check.pdf, p. 1) are for orientation only."
        ),
        "criteria": [
            {
                "criterion_id": "degree_and_credits",
                "label": "Bachelor's Degree (>= 180 CP) Comparable to TU Darmstadt B.Sc. Informatik",
                "category": "degree",
                "operator": "manual",
                "threshold": 180,
                "unit": "CP_ECTS",
                "conversion_required": True,
                "subjective_or_committee": True,
                "source_page": 45,
                "section_ref": "SB 2023-IV PO §17a(2) (p. 45); Dept. Webpage (p. 1, 4)",
                "verbatim_excerpt": (
                    "Zugangsvoraussetzung zum Masterstudiengang Artificial Intelligence and Machine Learning "
                    "(M.Sc.) ist ein Bachelorabschluss im Referenzstudiengang der TU Darmstadt oder ein "
                    "Studienabschluss in einem Studiengang, der Kompetenzen im Umfang von mindestens 180 CP "
                    "vermittelt, von denen mindestens 60 CP im Wesentlichen äquivalent zu den im "
                    "Referenzstudiengang vermittelten Eingangskompetenzen sind (vergleichbarer Studiengang)."
                ),
                "notes": (
                    "Foreign degree equivalence and Indian-credit-to-ECTS conversion are not auto-mapped "
                    "-> always UNVERIFIED. Eligibility_check.pdf (p. 1) explicitly instructs applicants "
                    "NOT to convert credits/units to ECTS themselves."
                ),
            },
            {
                "criterion_id": "core_cs_overlap_60_ects",
                "label": "At Least 60 ECTS Overlap Across 19 B.Sc. Informatik Core Courses (105 ECTS Total Pool)",
                "category": "subject_credits",
                "operator": ">=",
                "threshold": 60,
                "unit": "ECTS",
                "conversion_required": True,
                "subjective_or_committee": True,
                "source_page": 1,
                "section_ref": "Eligibility_check.pdf (pp. 1-7, updated 17.12.2025); SB 2023-IV PO §17a(2) & Anhang II (pp. 45, 50-51)",
                "verbatim_excerpt": (
                    "The study regulations require prior academic coursework amounting to at least 60 ECTS "
                    "credits in areas that are not significantly different from the compulsory core courses "
                    "of the B.Sc. Informatik at TU Darmstadt (reference study program)."
                ),
                "notes": (
                    "19 core courses: 2 x 10 ECTS (FOP, AlgoDat) + 17 x 5 ECTS = 105 ECTS pool. "
                    "Missing <= 30 CP may allow conditional admission (§17a(8), p. 46; must be completed "
                    "within the first 2 semesters, max 2 attempts per condition)."
                ),
            },
            {
                "criterion_id": "gpa_cutoff",
                "label": "Minimum GPA / Numerical Restriction (NC)",
                "category": "gpa",
                "operator": "==",
                "threshold": False,
                "unit": "nc_restriction",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 3,
                "section_ref": "Central Programme Webpage -> Admission procedure (p. 3)",
                "verbatim_excerpt": (
                    "Provided that the admission requirements (content-related evaluation and formal "
                    "prerequisites) are met, there are no numerical admission restrictions."
                ),
                "notes": "No NC/GPA cutoff stated in the uploaded documents.",
            },
            {
                "criterion_id": "english_proficiency_c1",
                "label": "English Proficiency (C1: IELTS >= 7.0, TOEFL iBT >= 95 / Paper >= 550 / CBT >= 213, UNIcert III, CEFR C1)",
                "category": "language",
                "operator": "in_set",
                "threshold": [
                    "IELTS_7.0_OR_HIGHER",
                    "TOEFL_IBT_95_OR_HIGHER",
                    "TOEFL_PAPER_550_OR_HIGHER",
                    "TOEFL_CBT_213_OR_HIGHER",
                    "UNICERT_III",
                    "CEFR_C1_OR_EQUIVALENT",
                ],
                "unit": "certificate",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 1,
                "section_ref": "Dept. Webpage -> Overview (p. 1); SB 2023-IV PO §11(5) (p. 44)",
                "verbatim_excerpt": (
                    "Language requirement: Applicants must provide proof of their English skills: "
                    "UNIcert level III, TOEFL test (Paper 550, CBT 213, iBT 95), IELTS 7.0, CEFR C1 or equivalent."
                ),
                "notes": (
                    "MOI policy is NOT stated in uploaded PDFs. WARNING: Do NOT confuse with "
                    "M.Sc. Mechanics B2/IELTS 6.5/MOI rule on SB 2023-IV p. 83!"
                ),
            },
            {
                "criterion_id": "entrance_exam_or_gre_gate",
                "label": "On-Campus 90-Min Written Entrance Exam OR GRE/GATE Exemption",
                "category": "standardized_test",
                "operator": "manual",
                "threshold": None,
                "unit": "exam_or_exemption",
                "conversion_required": False,
                "subjective_or_committee": True,
                "source_page": 45,
                "section_ref": "SB 2023-IV PO §17a(4)c-(5) (p. 45); Central Webpage (pp. 1, 3); Dept. Webpage (p. 4)",
                "verbatim_excerpt": (
                    "If the required entrance competencies for this programme cannot be verified based on "
                    "the submitted application documents, applicants will be required to take a 90-minute "
                    "written Entrance Exam held on campus at TU Darmstadt (no remote or off-site sittings "
                    "possible)... Submission of valid GRE or GATE scores meeting the specified thresholds "
                    "may qualify applicants for exemption from the Entrance Exam."
                ),
                "notes": "Stays UNVERIFIED until exact GRE/GATE exemption thresholds are added.",
            },
            {
                "criterion_id": "single_cs_application_rule",
                "label": "Only ONE Application Among M.Sc. AI/ML, M.Sc. CS, or M.Sc. IT Security per Period",
                "category": "application_rule",
                "operator": "==",
                "threshold": True,
                "unit": "single_choice_boolean",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 3,
                "section_ref": "Central Programme Webpage -> Application (pp. 3-4)",
                "verbatim_excerpt": (
                    "for the degree programmes listed below, only one programme may be applied for per "
                    "admission period: M.Sc. Artificial Intelligence and Machine Learning, "
                    "M.Sc. Computer Science, M.Sc. IT Security"
                ),
                "notes": "Hard procedural rule for applicants targeting multiple TU Darmstadt CS Master's tracks.",
            },
            {
                "criterion_id": "application_deadline_cutoff",
                "label": "Application Windows & Hard Cut-Offs (Winter: 01.06.-15.07. | Summer: 01.12.-15.01.)",
                "category": "deadline",
                "operator": "manual",
                "threshold": {
                    "winter_window": "06-01 to 07-15",
                    "summer_window": "12-01 to 01-15",
                },
                "unit": "MM-DD",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 1,
                "section_ref": "Dept. Webpage (p. 1); SB 2023-IV PO §17a(1) (p. 44) & Fristensatzung 1.1.1-1.1.2 (pp. 95-96)",
                "verbatim_excerpt": (
                    "Application: Summer term: 01.12.-15.01. | Winter term: 01.06.-15.07... "
                    "Sofern für einen Studiengang eine Ausschlussfrist bestimmt ist, so ist der 15.07. "
                    "eines Jahres für eine Bewerbung zu einem Wintersemester und der 15.01. eines Jahres "
                    "für eine Bewerbung zu einem Sommersemester das Bewerbungsfristende."
                ),
                "notes": "Ausschlussfrist (strict cut-off). Winter semester start recommended.",
            },
            {
                "criterion_id": "aps_certificate",
                "label": "APS Certificate (India/China/Vietnam)",
                "category": "document",
                "operator": "manual",
                "threshold": None,
                "unit": "boolean",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": None,
                "section_ref": "Not stated in uploaded PDFs (check linked International Admission Information page)",
                "verbatim_excerpt": "",
                "notes": "Uploaded PDFs are silent on APS -> stays UNVERIFIED.",
            },
        ],
    },
    "rwth_data_science_rules.json": {
        "programme_id": "rwth_msc_data_science",
        "programme_name": "M.Sc. Data Science (RWTH Aachen University, PO 2018 — 2025/337 Version)",
        "source_pdf": "Data+Science,+Master.pdf (Official Announcement 2025/337, Sept 23, 2025)",
        "companion_pdfs": [
            "2026-085+General+Examination+Regulations+for+Bachelor's+and+Master's+Degree+Programs+at+RWTH.pdf (extract ONLY pp. 1-31; exclude blank templates pp. 32-64)",
            "Application and Enrollment Deadlines _ RWTH Aachen University _ EN.pdf (retrieved 2026-12-28, pp. 1-3)",
        ],
        "document_date": "2025-09-18",
        "ger_document_date": "2026-06-19",
        "deadlines_retrieved_date": "2026-12-28",
        "amendment_checked": True,
        "disclaimer": (
            "Informational pre-check only — NOT an admission decision. Both uploaded RWTH regulation "
            "PDFs are English reference translations; only the German originals published in RWTH's "
            "Amtliche Bekanntmachungen are legally binding. In case of conflict, the GER (2026/085) "
            "takes precedence over Program-Specific POs."
        ),
        "criteria": [
            {
                "criterion_id": "degree_and_profile_equivalence",
                "label": "Recognized Bachelor's in CS, Mathematics, Physics, or Related Field + 1 of 3 Subject Profiles",
                "category": "degree",
                "operator": "manual",
                "threshold": 90,
                "unit": "CP_ECTS_CS_profile",
                "conversion_required": True,
                "subjective_or_committee": True,
                "source_page": 3,
                "section_ref": "DS PO 2025/337 §3(1)-(3) (pp. 3-5); GER 2026/085 §3(4)-(5) (p. 4)",
                "verbatim_excerpt": (
                    "The applicant must have completed a bachelor's degree in mathematics, computer science, "
                    "physics or a related field. In addition, one of the following profiles (computer science, "
                    "mathematics, or physics) must be fulfilled... Credit must be based on coursework "
                    "equivalent to that of the Computer Science, Mathematics, or Physics bachelor's degree "
                    "program at RWTH."
                ),
                "notes": (
                    "CS Profile = 90 CP (14 modules), Math Profile = 57 CP, Physics Profile = 82 CP. "
                    "Foreign degree & Indian-credit-to-ECTS equivalence -> always UNVERIFIED."
                ),
            },
            {
                "criterion_id": "conditional_admission_cap",
                "label": "Maximum Conditional Coursework (Auflagen) Limit: <= 12 CP",
                "category": "subject_credits",
                "operator": "<=",
                "threshold": 12,
                "unit": "CP_ECTS",
                "conversion_required": True,
                "subjective_or_committee": True,
                "source_page": 5,
                "section_ref": "DS PO 2025/337 §3(5) (p. 5); GER 2026/085 §3(6) (pp. 4-5)",
                "verbatim_excerpt": (
                    "Conditional admission to the master's program may be granted in accordance with "
                    "§ 3 (6) GER. Admission to the master's program will be denied if the additional "
                    "requirements exceed 12 credit points."
                ),
                "notes": "Strictest conditional cap among the 3 universities (12 CP vs. 30 CP).",
            },
            {
                "criterion_id": "gre_general_quant_percentile",
                "label": "GRE General Test — Quantitative Reasoning: Top 25% (> 75th Percentile) [Non-EU/EEA Mandatory]",
                "category": "standardized_test",
                "operator": ">=",
                "threshold": 75,
                "unit": "percentile",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 5,
                "section_ref": "DS PO 2025/337 §3(4) (p. 5)",
                "verbatim_excerpt": (
                    "In addition, all applicants must submit proof of successful completion of the Graduate "
                    "Record Examination (GRE) General Test at the time of application. In the Quantitative "
                    "Reasoning (GRE-QR) measure, applicants must be among the top 25% (above 75th percentile)..."
                ),
                "notes": "Mandatory for non-EU/EEA applicants unless Bildungsinländer. GATE is NOT listed as a substitute.",
            },
            {
                "criterion_id": "gre_general_verbal_percentile",
                "label": "GRE General Test — Verbal Reasoning: Top 85% (> 15th Percentile) [Non-EU/EEA Mandatory]",
                "category": "standardized_test",
                "operator": ">=",
                "threshold": 15,
                "unit": "percentile",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 5,
                "section_ref": "DS PO 2025/337 §3(4) (p. 5)",
                "verbatim_excerpt": (
                    "...and in the Verbal Reasoning (GRE-VR) measure, among the top 85% (above 15th "
                    "percentile) of a test cohort."
                ),
                "notes": "Same EU/EEA & Bildungsinländer exemption applies.",
            },
            {
                "criterion_id": "gre_general_aw_score",
                "label": "GRE General Test — Analytical Writing: >= 3.5 [Non-EU/EEA Mandatory]",
                "category": "standardized_test",
                "operator": ">=",
                "threshold": 3.5,
                "unit": "score",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 5,
                "section_ref": "DS PO 2025/337 §3(4) (p. 5)",
                "verbatim_excerpt": "A minimum score of 3.5 must be achieved in the Analytical Writing (GRE-AW) measure.",
                "notes": "Same EU/EEA & Bildungsinländer exemption applies.",
            },
            {
                "criterion_id": "english_proficiency_b2",
                "label": "English Proficiency (B2 per GER §3(9): IELTS >= 6.0, TOEFL iBT >= 90 / 4.5-of-6, PTE >= 60, Cambridge B2 First B+/CAE/CPE, UNIcert II+)",
                "category": "language",
                "operator": "in_set",
                "threshold": [
                    "IELTS_6.0_OR_HIGHER",
                    "TOEFL_IBT_90_OR_HIGHER",
                    "TOEFL_2026_4.5_OF_6",
                    "PTE_ACADEMIC_60_OR_HIGHER",
                    "CAMBRIDGE_B2_FIRST_GRADE_B_OR_HIGHER",
                    "CAMBRIDGE_CAE",
                    "CAMBRIDGE_CPE",
                    "UNICERT_II_OR_HIGHER",
                    "COUNCIL_OF_EUROPE_B2_SECONDARY_CERT",
                    "RWTH_LANGUAGE_CENTER_B2_2_1",
                    "EXEMPT_UK_IE_AU_NZ_CA_US_DEGREE",
                    "EXAM_BOARD_APPROVED_ENGLISH_THESIS_OR_SEMINAR_PAPER",
                ],
                "unit": "certificate",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 6,
                "section_ref": "DS PO 2025/337 §3(6) (p. 5); GER 2026/085 §3(9) & §3(8) (pp. 6-7)",
                "verbatim_excerpt": (
                    "Applicants must demonstrate English language proficiency as outlined in § 3 (9) GER. "
                    "Evidence of English language proficiency may also be provided by submitting a seminar "
                    "paper or bachelor's thesis written in English to the Examination Board... TOEFL iBT "
                    "min. 90 points or overall score of 4.5 on the 1-6 scale; IELTS min. 6.0; Cambridge "
                    "B2 First grade B or higher, C1 Advanced, C2 Proficiency; PTE Academic min. 60; "
                    "UNIcert II or higher."
                ),
                "notes": (
                    "Exempt if entrance qualification or English-taught degree earned in UK, IE, AU, NZ, CA, or US. "
                    "Alternative thesis/paper proof requires Exam Board review -> UNVERIFIED."
                ),
            },
            {
                "criterion_id": "german_proficiency",
                "label": "German Language Proficiency",
                "category": "language",
                "operator": "==",
                "threshold": False,
                "unit": "required_boolean",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 5,
                "section_ref": "DS PO 2025/337 §2(3), §3(6) (pp. 3, 5); GER 2026/085 §3(7a) (p. 5)",
                "verbatim_excerpt": (
                    "The language of instruction is English... Applicants must demonstrate English "
                    "language proficiency as outlined in § 3 (9) GER."
                ),
                "notes": "Not required for standard admission.",
            },
            {
                "criterion_id": "application_deadlines",
                "label": "Master (without NC) Application & Enrollment Deadlines (Non-EU: Dec 1–Mar 1 Winter | Jun 1–Sep 1 Summer)",
                "category": "deadline",
                "operator": "manual",
                "threshold": {
                    "winter_non_eu": "12-01 to 03-01",
                    "winter_eu_de": "05-01 to 07-15",
                    "winter_enrollment": "08-01 to 10-31",
                    "summer_non_eu": "06-01 to 09-01",
                    "summer_eu_de": "12-01 to 01-15",
                    "summer_enrollment": "02-01 to 04-30",
                },
                "unit": "MM-DD",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": 1,
                "section_ref": "Application and Enrollment Deadlines PDF (pp. 1-3, retrieved 2026-12-28); DS PO §4(1) (p. 6)",
                "verbatim_excerpt": (
                    "Winter Semester — Master (without NC-first or higher semesters): Germany and EU: "
                    "May 1 until July 15 (Deadline); Other Countries: December 1 until March 1 (Deadline)... "
                    "Summer Semester — Master (without NC-first or higher semesters): Germany and EU: "
                    "December 1 until January 15 (Deadline); Other Countries: June 1 until September 1 (Deadline)."
                ),
                "notes": "Verified from official RWTH Application & Enrollment Deadlines page.",
            },
            {
                "criterion_id": "aps_certificate",
                "label": "APS Certificate (India/China/Vietnam)",
                "category": "document",
                "operator": "manual",
                "threshold": None,
                "unit": "boolean",
                "conversion_required": False,
                "subjective_or_committee": False,
                "source_page": None,
                "section_ref": "Not stated in uploaded RWTH PDFs (check RWTH 'Application Master for Internationals' page)",
                "verbatim_excerpt": "",
                "notes": "Uploaded RWTH PDFs do not state APS submission timing -> stays UNVERIFIED.",
            },
        ],
    },
}


# ---------------------------------------------------------------------------
# 2. Writer Function
# ---------------------------------------------------------------------------


def write_rules(rules_dir: Path) -> None:
    """Create `rules/` directory and write every verified rule JSON in UTF-8."""
    try:
        rules_dir.mkdir(parents=True, exist_ok=True)
        for filename, payload in RULE_FILES.items():
            out_path = rules_dir / filename
            out_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"  [OK] Created {out_path} ({len(payload['criteria'])} criteria)")
    except OSError as exc:
        print(f"Error writing rule files: {exc}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    rules_dir = Path("rules")
    print(f"Setting up university admission rules in: {rules_dir.resolve()}\n")
    write_rules(rules_dir)
    print("\nAll 3 rule JSON files created successfully!")
    print("Next step -> test them right now with:")
    print("    python rule_checker.py --rules-dir rules/")


if __name__ == "__main__":
    main()