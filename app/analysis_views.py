"""
app/analysis_views.py

Streamlit tab views for Document Version Management, PDF/DOCX Comparison,
Cross-Document Conflict Detection, and Change Impact Analysis.
All LLM-backed operations run only on explicit button clicks and cache results
in `st.session_state`.
"""

from __future__ import annotations

import streamlit as st

from analysis.conflict_detector import detect_conflicts_in_registry
from analysis.diff_engine import compare_versions
from analysis.impact_analyzer import analyze_version_impact
from versioning.registry import DocumentVersionRegistry


def _format_location(location: str | None, line_number: int | None = None) -> str:
    if not location:
        return "n/a"
    if line_number is not None and location.startswith("page "):
        return f"{location}, line {line_number}"
    return location


def render_versions_tab(registry: DocumentVersionRegistry) -> None:
    st.header("🗂️ Document Version Manager")
    st.caption(
        "Tracks immutable PDF and DOCX versions stored in `data/versions/` "
        "with SHA-256 deduplication."
    )

    docs = registry.list_documents()
    if not docs:
        st.info(
            "No PDF or DOCX versions registered yet. Upload documents in the "
            "**Chat Assistant** tab to register v1 and subsequent versions.",
            icon="ℹ️",
        )
        return

    st.metric("Registered Documents", len(docs))

    for doc in docs:
        versions = registry.list_versions(doc["doc_id"])
        header = f"**{doc['filename']}** — Latest: v{doc['version']} ({len(versions)} version(s))"
        with st.expander(header, expanded=False):
            for ver in reversed(versions):
                st.markdown(
                    f"- **v{ver['version']}** · `{ver['filename']}` · "
                    f"SHA-256: `{ver['sha256_hash'][:12]}…` · "
                    f"Uploaded: `{ver['uploaded_at']}`"
                )
                st.caption(f"Stored path: `{ver['file_path']}`")


def render_compare_tab(registry: DocumentVersionRegistry) -> None:
    st.header("🔍 PDF / DOCX Version Comparison")
    st.caption("Deterministic text-level comparison (no LLM calls).")

    docs = registry.list_documents()
    multi_version_docs = [d for d in docs if d["version"] >= 2]
    if not multi_version_docs:
        st.info(
            "Upload at least two versions of the same PDF or DOCX file to compare changes.",
            icon="ℹ️",
        )
        return

    doc_map = {d["doc_id"]: d for d in multi_version_docs}
    selected_id = st.selectbox(
        "Select document",
        options=list(doc_map.keys()),
        format_func=lambda did: f"{doc_map[did]['filename']} ({doc_map[did]['version']} versions)",
        key="compare_doc_select",
    )

    versions = [v["version"] for v in registry.list_versions(selected_id)]
    col1, col2 = st.columns(2)
    with col1:
        old_ver = st.selectbox("Old version", versions, index=0, key="compare_old_ver")
    with col2:
        new_ver = st.selectbox(
            "New version",
            versions,
            index=len(versions) - 1,
            key="compare_new_ver",
        )

    if st.button("Compare Versions", type="primary", key="run_compare_btn"):
        if old_ver == new_ver:
            st.warning("Select two different versions to compare.", icon="⚠️")
        else:
            with st.spinner(f"Comparing v{old_ver} and v{new_ver}…"):
                try:
                    st.session_state.diff_result = compare_versions(
                        registry, selected_id, old_ver, new_ver
                    )
                except Exception as exc:
                    st.error(f"Comparison failed: {exc}", icon="🚨")

    result = st.session_state.get("diff_result")
    if not result:
        return

    summary = result["summary"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Added", summary["added"])
    m2.metric("Removed", summary["removed"])
    m3.metric("Modified", summary["modified"])
    m4.metric("Unchanged", summary["unchanged"])

    filter_types = st.multiselect(
        "Show change types",
        ["added", "removed", "modified", "unchanged"],
        default=["added", "removed", "modified"],
        key="compare_filter_types",
    )

    filtered = [c for c in result["changes"] if c["change_type"] in filter_types]
    if not filtered:
        st.info("No segments match the selected filter.", icon="ℹ️")
        return

    for item in filtered:
        ctype = item["change_type"].upper()
        old_loc = _format_location(item.get("old_location"), item.get("old_line_number"))
        new_loc = _format_location(item.get("new_location"), item.get("new_line_number"))
        with st.container(border=True):
            st.markdown(f"**[{ctype}]** Old: `{old_loc}` → New: `{new_loc}`")
            if item.get("old_text"):
                st.caption(f"Old: {item['old_text']}")
            if item.get("new_text"):
                st.markdown(f"New: {item['new_text']}")


def render_conflicts_tab(registry: DocumentVersionRegistry, active_model: str) -> None:
    st.header("⚠️ Cross-Document Conflict Detection")
    st.caption(
        "Checks latest registered PDF/DOCX versions for contradictory claims "
        "with evidence from both documents."
    )

    docs = registry.list_documents()
    if len(docs) < 2:
        st.info(
            "Register at least 2 PDF or DOCX documents to run cross-document conflict detection.",
            icon="ℹ️",
        )
        return

    doc_map = {d["doc_id"]: d for d in docs}
    selected_ids = st.multiselect(
        "Documents to check",
        options=list(doc_map.keys()),
        default=list(doc_map.keys()),
        format_func=lambda did: f"{doc_map[did]['filename']} (v{doc_map[did]['version']})",
        key="conflict_doc_select",
    )

    if st.button("Run Conflict Check", type="primary", key="run_conflict_btn"):
        if len(selected_ids) < 2:
            st.warning("Select at least 2 documents.", icon="⚠️")
        else:
            with st.spinner(f"Analyzing pairs with {active_model}…"):
                st.session_state.conflict_result = detect_conflicts_in_registry(
                    registry,
                    doc_ids=selected_ids,
                    model=active_model,
                )

    result = st.session_state.get("conflict_result")
    if not result:
        return

    status = result.get("status", "uncertain")
    if status == "conflict":
        st.error(f"Found {len(result['conflicts'])} conflict(s).", icon="🚨")
    elif status == "no_conflict":
        st.success("No conflicts detected among the checked documents.", icon="✅")
    else:
        st.warning(
            result.get("reason") or "Conflict check completed with uncertain pairs.",
            icon="⚠️",
        )

    for conflict in result.get("conflicts", []):
        with st.container(border=True):
            loc_a = _format_location(conflict.get("location_a"), conflict.get("line_a"))
            loc_b = _format_location(conflict.get("location_b"), conflict.get("line_b"))
            st.markdown(
                f"**{conflict['doc_a']}** (`{loc_a}`) vs. "
                f"**{conflict['doc_b']}** (`{loc_b}`) · "
                f"Confidence: `{conflict.get('confidence', 0.0):.2f}`"
            )
            if conflict.get("explanation"):
                st.write(conflict["explanation"])
            st.caption(f"Evidence ({conflict['doc_a']}, {loc_a}): {conflict['evidence_a']}")
            st.caption(f"Evidence ({conflict['doc_b']}, {loc_b}): {conflict['evidence_b']}")

    uncertain = result.get("uncertain_pairs", [])
    if uncertain:
        with st.expander(f"Uncertain pairs ({len(uncertain)})", expanded=False):
            for item in uncertain:
                st.markdown(
                    f"- **{item['doc_a']}** (`{item.get('location_a')}`) vs. "
                    f"**{item['doc_b']}** (`{item.get('location_b')}`): "
                    f"{item.get('explanation', 'Insufficient evidence.')}"
                )


def render_impact_tab(registry: DocumentVersionRegistry, active_model: str) -> None:
    st.header("📈 Change Impact Analysis")
    st.caption(
        "Identifies other registered documents potentially affected when a "
        "document version changes."
    )

    docs = registry.list_documents()
    multi_version_docs = [d for d in docs if d["version"] >= 2]
    if not multi_version_docs:
        st.info(
            "Upload at least two versions of a PDF or DOCX document to analyze change impact.",
            icon="ℹ️",
        )
        return
    if len(docs) < 2:
        st.info(
            "Register at least one other document to check for downstream impact.",
            icon="ℹ️",
        )
        return

    doc_map = {d["doc_id"]: d for d in multi_version_docs}
    changed_id = st.selectbox(
        "Changed document",
        options=list(doc_map.keys()),
        format_func=lambda did: f"{doc_map[did]['filename']} (v{doc_map[did]['version']})",
        key="impact_doc_select",
    )

    versions = [v["version"] for v in registry.list_versions(changed_id)]
    c1, c2 = st.columns(2)
    with c1:
        old_ver = st.selectbox("From version", versions, index=0, key="impact_old_ver")
    with c2:
        new_ver = st.selectbox(
            "To version",
            versions,
            index=len(versions) - 1,
            key="impact_new_ver",
        )

    other_docs = {d["doc_id"]: d for d in docs if d["doc_id"] != changed_id}
    target_ids = st.multiselect(
        "Target documents to check",
        options=list(other_docs.keys()),
        default=list(other_docs.keys()),
        format_func=lambda did: f"{other_docs[did]['filename']} (v{other_docs[did]['version']})",
        key="impact_target_select",
    )

    if st.button("Analyze Impact", type="primary", key="run_impact_btn"):
        if old_ver == new_ver:
            st.warning("Select two different versions to analyze impact.", icon="⚠️")
        elif not target_ids:
            st.warning("Select at least one target document.", icon="⚠️")
        else:
            with st.spinner(f"Analyzing change impact with {active_model}…"):
                try:
                    st.session_state.impact_result = analyze_version_impact(
                        registry,
                        changed_id,
                        old_ver,
                        new_ver,
                        target_doc_ids=target_ids,
                        model=active_model,
                    )
                except Exception as exc:
                    st.error(f"Impact analysis failed: {exc}", icon="🚨")

    result = st.session_state.get("impact_result")
    if not result:
        return

    diff_sum = result.get("diff_summary", {})
    st.caption(
        f"**{result.get('changed_document', changed_id)}** "
        f"(v{result.get('old_version')} → v{result.get('new_version')}) · "
        f"Added: {diff_sum.get('added', 0)} · "
        f"Removed: {diff_sum.get('removed', 0)} · "
        f"Modified: {diff_sum.get('modified', 0)}"
    )

    affected = result.get("affected_documents", [])
    uncertain = result.get("uncertain_documents", [])
    unaffected = result.get("unaffected_documents", [])

    if affected:
        for doc_entry in affected:
            level = doc_entry["impact_level"].upper()
            with st.container(border=True):
                st.markdown(f"**[{level} IMPACT] {doc_entry['document']}**")
                for finding in doc_entry["findings"]:
                    tgt_loc = _format_location(
                        finding.get("target_location"), finding.get("target_line_number")
                    )
                    chg_loc = _format_location(
                        finding.get("changed_new_location") or finding.get("changed_old_location"),
                        finding.get("changed_new_line_number") or finding.get("changed_old_line_number"),
                    )
                    st.write(f"- **{finding['impact_level'].title()}** (`{chg_loc}` → `{tgt_loc}`): {finding['reason']}")
                    st.caption(f"Changed text ({chg_loc}): {finding['source_evidence']}")
                    st.caption(f"Target evidence ({doc_entry['document']}, {tgt_loc}): {finding['target_evidence']}")
    else:
        st.success("No affected documents detected.", icon="✅")

    if uncertain:
        with st.expander(f"Uncertain documents ({len(uncertain)})", expanded=False):
            for item in uncertain:
                st.markdown(f"- **{item['document']}**: {item.get('reason', 'Uncertain.')}")

    if unaffected:
        with st.expander(f"Unaffected documents ({len(unaffected)})", expanded=False):
            for name in unaffected:
                st.markdown(f"- {name}")
