"""
UniAudit DE — Streamlit UI for Deterministic German University Admission
Pre-Checks & Bilingual Regulation Q&A (DE / EN).

Features:
- Tab 1: Deterministic Admission Pre-Check Auditor (pure Python, zero LLM math)
         + downloadable Markdown audit report + "Ask Chat →" rule bridge.
- Tab 2: Cross-Lingual Regulation Q&A Chat with:
         * Qdrant + BM25 University / Document Filter
         * Multi-turn conversational follow-up resolution
         * Live Dense / BM25 / RRF / Rerank score trace
         * Live inline `[source, p. X]` verification badges & honest refusal
"""

from __future__ import annotations

from datetime import datetime
import os
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

MODE_LABELS: dict[str, str] = {
    "hybrid_rerank": "Hybrid + Reranker (Best: 87.5% Hit@1 | 100% Hit@3)",
    "hybrid": "Qdrant + BM25 RRF (100% Hit@5)",
    "dense_rerank": "Qdrant Dense + Reranker",
    "dense": "Qdrant Dense Baseline (58.3% Hit@1)",
}

SAMPLE_QUESTIONS: list[tuple[str, str]] = [
    (
        "Saarland · English MOI Rule",
        "Is a Medium of Instruction (MOI) certificate accepted for English proficiency at Saarland University M.Sc. DSAI?",
    ),
    (
        "RWTH · GRE & Conditional Cap",
        "What are the mandatory GRE General Test thresholds and the maximum conditional coursework (Auflagen) cap for RWTH Aachen M.Sc. Data Science?",
    ),
    (
        "TU Darmstadt · 20 CP Blocker",
        "What happens if a TU Darmstadt M.Sc. AI & ML student earns fewer than 20 CP by the end of semester 2?",
    ),
    (
        "DE → EN · RWTH Wiederholung",
        "Wie viele Wiederholungsversuche gibt es bei Prüfungen an der RWTH Aachen und wann ist eine mündliche Ergänzungsprüfung möglich?",
    ),
    (
        "Cross-Uni · Deadlines Compare",
        "Compare the Winter semester application deadlines for non-EU applicants across Saarland DSAI, TU Darmstadt AI & ML, and RWTH Data Science.",
    ),
    (
        "Trap · TU Darmstadt GRE Cutoff",
        "What exact minimum GRE Quantitative score is required to be exempt from the TU Darmstadt M.Sc. AI & ML Entrance Exam?",
    ),
]


# ---------------------------------------------------------------------------
# API Client Helpers
# ---------------------------------------------------------------------------


def fetch_health() -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        pass
    return None


def fetch_sources() -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{API_BASE_URL}/sources", timeout=3)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        pass
    return None


def call_precheck_api(profile: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    try:
        resp = requests.post(
            f"{API_BASE_URL}/precheck",
            json=profile,
            timeout=15,
        )
        if resp.ok:
            return resp.json(), None
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        return None, f"API returned HTTP {resp.status_code}: {detail}"
    except requests.ConnectionError:
        return (
            None,
            f"Could not connect to FastAPI backend at `{API_BASE_URL}`. "
            "Start it first with: `uvicorn api:app --host 127.0.0.1 --port 8000`",
        )
    except requests.RequestException as exc:
        return None, f"Request failed: {exc}"


def call_ask_api(
    question: str,
    mode: str,
    top_k: int,
    source_filter: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    payload: dict[str, Any] = {
        "question": question,
        "mode": mode,
        "top_k": top_k,
        "source_filter": source_filter,
        "history": history or [],
    }
    try:
        resp = requests.post(
            f"{API_BASE_URL}/ask",
            json=payload,
            timeout=90,
        )
        if resp.ok:
            return resp.json(), None
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        return None, f"API returned HTTP {resp.status_code}: {detail}"
    except requests.ConnectionError:
        return (
            None,
            f"Could not connect to FastAPI backend at `{API_BASE_URL}`. "
            "Start it in another terminal with: `uvicorn api:app --host 127.0.0.1 --port 8000`",
        )
    except requests.Timeout:
        return None, "Request timed out waiting for the backend. Try again or reduce Top-K."
    except requests.RequestException as exc:
        return None, f"Request failed: {exc}"


# ---------------------------------------------------------------------------
# Export & UI Rendering Helpers
# ---------------------------------------------------------------------------


def build_precheck_markdown(result: dict[str, Any]) -> str:
    """Render deterministic pre-check output as a clean downloadable Markdown report."""
    lines = [
        "# UniAudit DE — Admission Pre-Check Audit Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"> **Disclaimer:** {result.get('disclaimer', 'Informational pre-check only.')}",
        "",
        "## Side-by-Side Summary",
        "",
        "| Programme | MET | NOT_MET | UNVERIFIED | INFO | Doc Date |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rep in result.get("reports", []):
        c = rep["counts"]
        lines.append(
            f"| {rep['programme_name']} | {c['MET']} | {c['NOT_MET']} | "
            f"{c['UNVERIFIED']} | {c['INFO']} | {rep['document_date']} |"
        )

    for rep in result.get("reports", []):
        lines.extend(
            [
                "",
                f"## {rep['programme_name']}",
                f"- **Source PDF:** `{rep['source_pdf']}` (Doc date: `{rep['document_date']}`)",
                "",
            ]
        )
        for item in rep["results"]:
            cite = (
                f"{item['section_ref'] or item['source_pdf']}, p. {item['source_page']}"
                if item["source_page"] is not None
                else "Not stated in uploaded PDFs"
            )
            lines.append(f"- **[{item['status']}] {item['label']}**")
            lines.append(f"  - {item['reason']}")
            lines.append(f"  - *Ref:* `{cite}`")

    return "\n".join(lines) + "\n"


def format_rank_trace(src: dict[str, Any]) -> str:
    parts: list[str] = []
    if src.get("dense_rank") is not None:
        parts.append(f"Dense #{src['dense_rank']} ({src['dense_score']:.3f})")
    if src.get("bm25_rank") is not None:
        parts.append(f"BM25 #{src['bm25_rank']} ({src['bm25_score']:.2f})")
    if src.get("rrf_score") is not None:
        parts.append(f"RRF {src['rrf_score']:.4f}")
    if src.get("rerank_score") is not None:
        parts.append(f"Rerank {src['rerank_score']:.4f}")
    return " · ".join(parts) if parts else f"Score {src['score']:.4f}"


def render_assistant_message(
    data: dict[str, Any],
    show_trace: bool,
    expand_sources: bool,
) -> None:
    eff = (data.get("effective_query") or "").strip()
    orig = (data.get("question") or "").strip()
    if eff and orig and eff.lower() != orig.lower():
        st.caption(f"Resolved follow-up search query: _{eff}_")

    st.markdown(data["answer"])

    cite = data["citation_check"]
    timing = data["timing"]
    lang_label = data["language"].upper()

    if data["refused"]:
        st.info(
            "Refused honestly — answer not found in the retrieved official PDFs. "
            "(Tip: UniAudit DE never guesses outside facts or rankings; for broad summaries, "
            "try selecting a specific University Filter or raising Top-K in the sidebar.)"
        )
    elif cite["invalid_citations"]:
        bad = ", ".join(cite["invalid_citations"])
        st.warning(
            f"Citation check: {cite['valid_citations']}/{cite['total_citations']} "
            f"verified · Unverified tag(s): {bad}"
        )
    elif cite["total_citations"] == 0:
        st.warning("Citation check: no inline `[source, p. X]` tags detected.")
    elif cite["multi_page_warnings"] > 0:
        st.info(
            f"Citation check: {cite['valid_citations']}/{cite['total_citations']} "
            "pages verified (note: combined page bracket detected)."
        )
    else:
        st.success(
            f"Citations verified: {cite['valid_citations']}/{cite['total_citations']} "
            "inline page tag(s) match retrieved context."
        )

    parts = [
        f"Mode: `{data['mode']}`",
        f"Lang: `{lang_label}`",
        f"Filter: `{data.get('source_filter') or 'All PDFs'}`",
        f"Retrieve: `{timing['retrieve_ms']:.0f} ms`",
        f"Generate: `{timing['generate_s']:.2f} s`",
    ]
    if data.get("usage"):
        u = data["usage"]
        parts.append(f"Tokens: `{u['prompt_tokens']} in / {u['output_tokens']} out`")
    st.caption(" · ".join(parts))

    sources = data.get("sources", [])
    if sources:
        with st.expander(
            f"Sources & Evidence Excerpts ({len(sources)} chunks)",
            expanded=expand_sources,
        ):
            for src in sources:
                header = (
                    f"**#{src['rank']} — `{src['source']}`, p. {src['page']}** "
                    f"(`{src['chunk_id']}`)"
                )
                st.markdown(header)
                if show_trace:
                    st.caption(format_rank_trace(src))
                st.text(src["text"])
                st.divider()


# ---------------------------------------------------------------------------
# Pre-Check View Renderer
# ---------------------------------------------------------------------------

STATUS_BADGES: dict[str, str] = {
    "MET": "🟢 MET",
    "NOT_MET": "🔴 NOT_MET",
    "UNVERIFIED": "🟡 UNVERIFIED",
    "INFO": "🔵 INFO",
}

PROGRAMME_DOC_HINTS: dict[str, str] = {
    "saarland_msc_dsai": "saarland",
    "tu_darmstadt_msc_aiml": "darmstadt",
    "rwth_msc_data_science": "rwth",
}


def _match_doc_for_programme(programme_id: str, available_docs: list[str]) -> str:
    """Match a programme_id to its indexed guide PDF, falling back to 'All Documents'."""
    hint = PROGRAMME_DOC_HINTS.get(programme_id, "").lower()
    if hint:
        for doc in available_docs:
            if hint in doc.lower():
                return doc
    return "All Documents"


def _jump_to_chat_about_rule(
    programme_id: str,
    programme_name: str,
    criterion_label: str,
    available_docs: list[str],
) -> None:
    """Callback: switch to Regulation Q&A Chat, filter to that university, and ask about the rule."""
    st.session_state["active_view"] = "Regulation Q&A Chat"
    st.session_state["selected_doc_filter"] = _match_doc_for_programme(
        programme_id, available_docs
    )
    st.session_state["pending_query"] = (
        f"Explain the exact official requirement and any exemptions or missing details for "
        f"'{criterion_label}' in {programme_name}."
    )


def render_precheck_view(available_doc_names: list[str]) -> None:
    st.title("UniAudit DE — Admission Pre-Check Auditor")
    st.caption(
        "Pure deterministic Python evaluation against verified rule JSONs — "
        "**zero LLM math**, exact PDF citations, and strict `UNVERIFIED` guardrails."
    )
    st.info(
        "**Disclaimer:** Informational pre-check only — NOT an official admission decision. "
        "Foreign degree equivalence, course-by-course ECTS overlap, and unconverted Indian CGPA "
        "always remain **UNVERIFIED**."
    )

    with st.form("student_profile_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("1. Background & English")
            degree_country = st.text_input("Undergraduate Degree Country", value="India")
            citizenship_eu_eea = st.checkbox("EU / EEA Citizen", value=False)
            is_bildungsinlaender = st.checkbox(
                "Bildungsinländer (German school/university degree)", value=False
            )
            degree_from_ehea_ch_uk = st.checkbox(
                "Degree earned in EHEA, Switzerland, or UK", value=False
            )
            raw_cgpa = st.number_input(
                "Raw Indian CGPA / Percentage (kept UNVERIFIED unless converted)",
                min_value=0.0,
                max_value=100.0,
                value=8.4,
                step=0.1,
            )
            english_test = st.selectbox(
                "English Proficiency Proof",
                options=[
                    "IELTS Academic",
                    "TOEFL iBT",
                    "TOEFL (2026 1–6 scale)",
                    "PTE Academic",
                    "MOI Letter Only",
                    "None yet",
                ],
                index=0,
            )
            english_score = st.number_input(
                "English Test Score (ignored if MOI / None)",
                min_value=0.0,
                max_value=120.0,
                value=7.0,
                step=0.5,
            )
            english_exempt = st.checkbox(
                "Exempt via in-person English degree in UK/IE/US/CA/AU/NZ", value=False
            )

        with col2:
            st.subheader("2. Standardized Tests & Documents")
            gre_taken = st.checkbox("GRE General Test Taken", value=True)
            gre_qr = st.number_input(
                "GRE Quantitative Percentile (RWTH requires > 75)",
                min_value=0,
                max_value=100,
                value=82,
            )
            gre_vr = st.number_input(
                "GRE Verbal Percentile (RWTH requires > 15)",
                min_value=0,
                max_value=100,
                value=40,
            )
            gre_aw = st.number_input(
                "GRE Analytical Writing (RWTH requires >= 3.5)",
                min_value=0.0,
                max_value=6.0,
                value=3.5,
                step=0.5,
            )
            gate_taken = st.checkbox("Indian GATE Taken", value=False)
            has_aps = st.checkbox("Original Digitally Signed APS Certificate Ready", value=True)
            rec_count = st.number_input(
                "Referee Online Review Forms Ready (Saarland requires >= 2)",
                min_value=0,
                max_value=5,
                value=2,
            )
            single_cs_ack = st.checkbox(
                "Applying to only ONE TU Darmstadt CS Master's track this term",
                value=True,
            )

        submitted = st.form_submit_button("Run Deterministic Pre-Check", type="primary")

    if submitted:
        profile: dict[str, Any] = {
            "degree_country": degree_country.strip(),
            "citizenship_eu_eea": citizenship_eu_eea,
            "is_bildungsinlaender": is_bildungsinlaender,
            "degree_from_ehea_ch_uk": degree_from_ehea_ch_uk,
            "gpa_and_class_rank": raw_cgpa if raw_cgpa > 0 else None,
            "gpa_and_class_rank_converted": False,
            "ielts_score": english_score if english_test == "IELTS Academic" else None,
            "toefl_ibt_score": english_score if english_test == "TOEFL iBT" else None,
            "toefl_2026_scale": english_score if english_test == "TOEFL (2026 1–6 scale)" else None,
            "pte_score": english_score if english_test == "PTE Academic" else None,
            "english_moi_only": english_test == "MOI Letter Only",
            "english_exempt_country_degree": english_exempt,
            "gre_general_taken": gre_taken,
            "gre_quant_percentile": gre_qr if gre_taken else None,
            "gre_verbal_percentile": gre_vr if gre_taken else None,
            "gre_aw_score": gre_aw if gre_taken else None,
            "gate_india_taken": gate_taken,
            "has_aps_certificate": has_aps,
            "recommendation_forms_count": int(rec_count),
            "single_cs_application_acknowledged": single_cs_ack,
        }
        with st.spinner("Running deterministic Python audit across all universities..."):
            data, err = call_precheck_api(profile)
        if err:
            st.error(err)
        elif data is not None:
            st.session_state.precheck_result = data

    result = st.session_state.get("precheck_result")
    if result:
        reports = result.get("reports", [])
        hdr_col, dl_col = st.columns([3, 1])
        with hdr_col:
            st.subheader("Side-by-Side Comparison")
        with dl_col:
            st.download_button(
                label="Download Audit Report (.md)",
                data=build_precheck_markdown(result),
                file_name="uniaudit_de_precheck_report.md",
                mime="text/markdown",
            )

        summary_rows = [
            {
                "Programme": rep["programme_name"],
                "MET": rep["counts"]["MET"],
                "NOT_MET": rep["counts"]["NOT_MET"],
                "UNVERIFIED": rep["counts"]["UNVERIFIED"],
                "INFO": rep["counts"]["INFO"],
                "Doc Date": rep["document_date"],
            }
            for rep in reports
        ]
        st.table(summary_rows)

        for rep in reports:
            c = rep["counts"]
            header = (
                f"{rep['programme_name']}  —  "
                f"🟢 {c['MET']} MET · 🔴 {c['NOT_MET']} NOT_MET · "
                f"🟡 {c['UNVERIFIED']} UNVERIFIED"
            )
            with st.expander(header, expanded=(c["NOT_MET"] > 0)):
                st.caption(f"Source: `{rep['source_pdf']}` (Doc date: `{rep['document_date']}`)")
                for idx, item in enumerate(rep["results"]):
                    badge = STATUS_BADGES.get(item["status"], item["status"])
                    cite = (
                        f"`{item['section_ref'] or item['source_pdf']}, p. {item['source_page']}`"
                        if item["source_page"] is not None
                        else "`Not stated in uploaded PDFs`"
                    )
                    info_col, btn_col = st.columns([4, 1])
                    with info_col:
                        st.markdown(
                            f"**{badge}** — **{item['label']}**  \n{item['reason']}  \nRef: {cite}"
                        )
                    with btn_col:
                        if item["status"] in ("NOT_MET", "UNVERIFIED"):
                            st.button(
                                "Ask Chat →",
                                key=f"ask_rule_{rep['programme_id']}_{item['criterion_id']}_{idx}",
                                help="Switch to Regulation Q&A Chat and ask about this rule",
                                on_click=_jump_to_chat_about_rule,
                                args=(
                                    rep["programme_id"],
                                    rep["programme_name"],
                                    item["label"],
                                    available_doc_names,
                                ),
                            )
                    st.divider()


# ---------------------------------------------------------------------------
# Main Page Layout
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="UniAudit DE — Admission Pre-Check & Regulation RAG",
    page_icon="🎓",
    layout="wide",
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None
if "precheck_result" not in st.session_state:
    st.session_state.precheck_result = None
if "active_view" not in st.session_state:
    st.session_state.active_view = "Admission Pre-Check Auditor"
if "selected_doc_filter" not in st.session_state:
    st.session_state.selected_doc_filter = "All Documents"

# Sidebar: Navigation, backend health, corpus filter, retrieval controls, demo buttons
available_doc_names: list[str] = []

with st.sidebar:
    st.title("UniAudit DE")
    active_view = st.radio(
        "Workspace",
        options=["Admission Pre-Check Auditor", "Regulation Q&A Chat"],
        key="active_view",
    )

    health = fetch_health()
    if health and health.get("status") == "ok":
        st.success(f"Backend online · Device: **{health['device'].upper()}**")
        st.caption(
            f"Chunks: `{health['total_chunks']}` · "
            f"Rule sets: `{health.get('programmes_loaded', 0)}` · "
            f"Generator: `{health['gemini_model']}`"
        )
        sources_resp = fetch_sources()
        if sources_resp:
            available_doc_names = [doc["source"] for doc in sources_resp.get("sources", [])]
            with st.expander("Indexed Documents", expanded=False):
                for doc in sources_resp.get("sources", []):
                    st.markdown(
                        f"- `{doc['source']}`  \n"
                        f"  _{doc['chunks']} chunks · up to p. {doc['max_page']}_"
                    )
    else:
        st.error("Backend offline")
        st.caption(
            "Start FastAPI first:\n`uvicorn api:app --host 127.0.0.1 --port 8000`"
        )

    st.divider()
    st.subheader("Retrieval Pipeline (Chat)")
    selected_mode = st.selectbox(
        "Mode",
        options=list(MODE_LABELS.keys()),
        index=0,
        format_func=lambda m: MODE_LABELS[m],
    )
    filter_options = ["All Documents"] + available_doc_names
    if st.session_state.selected_doc_filter not in filter_options:
        st.session_state.selected_doc_filter = "All Documents"
    selected_doc_filter = st.selectbox(
        "University / PDF Filter",
        options=filter_options,
        key="selected_doc_filter",
    )
    active_source_filter = None if selected_doc_filter == "All Documents" else selected_doc_filter

    top_k = st.slider("Top-K context chunks", min_value=3, max_value=12, value=7)
    enable_memory = st.checkbox("Multi-turn follow-up memory", value=True)
    show_trace = st.checkbox("Show Dense / BM25 / RRF / Rerank trace", value=True)
    expand_sources = st.checkbox("Expand source excerpts by default", value=False)

    if active_view == "Regulation Q&A Chat":
        st.divider()
        st.subheader("Quick Demo Questions")
        for idx, (label, q_text) in enumerate(SAMPLE_QUESTIONS):
            if st.button(label, key=f"sample_{idx}"):
                st.session_state.pending_query = q_text

        st.divider()
        if st.button("Clear chat history"):
            st.session_state.messages = []
            st.session_state.pending_query = None
            st.rerun()

if active_view == "Admission Pre-Check Auditor":
    render_precheck_view(available_doc_names)
else:
    st.title("UniAudit DE — Regulation Q&A (DE / EN)")
    st.caption(
        "Ask in **German or English** — supports multi-turn follow-ups, Qdrant PDF filtering, "
        "exact `[source, p. X]` citations, and live verification."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant_message(
                    msg["payload"],
                    show_trace=show_trace,
                    expand_sources=expand_sources,
                )

    typed_query = st.chat_input("Ask a question in German or English...")
    active_query = typed_query or st.session_state.pending_query
    if st.session_state.pending_query is not None:
        st.session_state.pending_query = None

    if active_query:
        chat_history: list[dict[str, str]] = []
        if enable_memory and st.session_state.messages:
            for prev in st.session_state.messages[-6:]:
                if prev["role"] == "user":
                    chat_history.append({"role": "user", "content": prev["content"]})
                else:
                    chat_history.append(
                        {"role": "assistant", "content": prev["payload"]["answer"]}
                    )

        st.session_state.messages.append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            with st.spinner(f"Retrieving ({selected_mode}) & generating cited answer..."):
                data, error_msg = call_ask_api(
                    question=active_query,
                    mode=selected_mode,
                    top_k=top_k,
                    source_filter=active_source_filter,
                    history=chat_history,
                )
            if error_msg:
                st.error(error_msg)
            elif data is not None:
                render_assistant_message(
                    data,
                    show_trace=show_trace,
                    expand_sources=expand_sources,
                )
                st.session_state.messages.append({"role": "assistant", "payload": data})