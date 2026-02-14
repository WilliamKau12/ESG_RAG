"""Interface Streamlit ESG_RAG.

Lancement :
    streamlit run src/ui/app.py
ou via Make :
    make ui

Variable d'environnement utile :
    RAG_API_URL  (défaut : http://localhost:8000)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.ui.api_client import APIClient, APIClientError

st.set_page_config(
    page_title="ESG_RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================== Helpers ==============================


@st.cache_resource
def get_client() -> APIClient:
    return APIClient(base_url=os.environ.get("RAG_API_URL"))


def confidence_color(score: float) -> str:
    if score >= 0.7:
        return "#2e7d32"  # vert
    if score >= 0.4:
        return "#f57c00"  # orange
    return "#c62828"  # rouge


def decision_label(decision: str) -> tuple[str, str]:
    return {
        "accept": ("ACCEPTÉ", "#2e7d32"),
        "warn": ("À VÉRIFIER", "#f57c00"),
        "reject": ("REJETÉ", "#c62828"),
    }.get(decision, (decision.upper(), "#616161"))


def render_confidence_badges(answer: dict[str, Any]) -> None:
    confidence = float(answer.get("confidence") or 0.0)
    halluc = answer.get("hallucination_score")
    report = answer.get("hallucination_report") or {}
    decision = (report.get("decision") or "accept").lower()
    label, color = decision_label(decision)

    cols = st.columns(4)
    cols[0].markdown(
        f"**Confiance**\n\n<span style='color:{confidence_color(confidence)};font-size:1.6em'>"
        f"{confidence:.2f}</span>",
        unsafe_allow_html=True,
    )
    if halluc is not None:
        cols[1].markdown(
            f"**Hallucination**\n\n<span style='color:{confidence_color(1 - halluc)};font-size:1.6em'>"
            f"{halluc:.2f}</span>",
            unsafe_allow_html=True,
        )
    cols[2].markdown(
        f"**Décision**\n\n<span style='background-color:{color};color:white;"
        f"padding:4px 10px;border-radius:6px;font-weight:bold'>{label}</span>",
        unsafe_allow_html=True,
    )
    n_cit = len(answer.get("citations") or [])
    cols[3].markdown(f"**Citations**\n\n<span style='font-size:1.6em'>{n_cit}</span>", unsafe_allow_html=True)

    if report:
        with st.expander("Détails de l'évaluation", expanded=False):
            scol = st.columns(3)
            scol[0].metric("NLI score", f"{report.get('nli_score', 0):.2f}")
            scol[1].metric("Grounding", f"{report.get('grounding_score', 0):.2f}")
            scol[2].metric("Consistency", f"{report.get('consistency_score', 1):.2f}")
            for r in report.get("reasons") or []:
                st.warning(r)
            for s in report.get("suspicious_passages") or []:
                st.error(f"Passage suspect : « {s} »")


def render_citations(answer: dict[str, Any]) -> None:
    citations = answer.get("citations") or []
    if not citations:
        st.info("Aucune citation associée à cette réponse.")
        return
    st.markdown("### Sources citées")
    for c in citations:
        with st.container(border=True):
            cols = st.columns([1, 5])
            cols[0].markdown(f"**[{c['citation_id']}]**")
            cols[0].caption(
                f"p.{c['page_start']}"
                + (f"-{c['page_end']}" if c['page_end'] != c['page_start'] else "")
            )
            with cols[1]:
                st.markdown(f"**{Path(c.get('source_path') or '').name or 'document'}**")
                meta_bits = []
                if c.get("company"):
                    meta_bits.append(c["company"])
                if c.get("fiscal_year"):
                    meta_bits.append(str(c["fiscal_year"]))
                if meta_bits:
                    st.caption(" · ".join(meta_bits))
                st.markdown(f"> {c.get('snippet', '')}")
                if c.get("source_path") and Path(c["source_path"]).exists():
                    if st.toggle(
                        "Voir le PDF à la page",
                        key=f"toggle-pdf-{c['citation_id']}-{c['chunk_id']}",
                    ):
                        try:
                            from streamlit_pdf_viewer import pdf_viewer

                            pdf_viewer(
                                c["source_path"],
                                pages_to_render=[c["page_start"]],
                                width=700,
                                key=f"pdf-{c['citation_id']}-{c['chunk_id']}",
                            )
                        except Exception as exc:
                            st.error(f"Impossible d'afficher le PDF : {exc}")


# ============================== Sidebar ==============================


def render_sidebar() -> dict[str, Any]:
    st.sidebar.title("ESG_RAG")
    st.sidebar.caption("RAG sur rapports financiers et ESG, avec citations.")
    page = st.sidebar.radio("Navigation", ["Chat", "Documents", "Upload", "Dashboard"])

    st.sidebar.divider()
    st.sidebar.subheader("Paramètres de requête")
    top_k = st.sidebar.slider("Nombre d'extraits", 1, 15, 5)
    use_rerank = st.sidebar.checkbox("Reranking (cross-encoder)", value=True)
    use_eval = st.sidebar.checkbox("Détection d'hallucinations", value=True)
    use_consistency = st.sidebar.checkbox(
        "Self-consistency (lent)", value=False, help="Génère N réponses pour mesurer la cohérence"
    )

    st.sidebar.divider()
    st.sidebar.subheader("Filtres")
    company = st.sidebar.text_input("Entreprise (ex: TotalAcme)", value="")
    year = st.sidebar.number_input(
        "Année fiscale", min_value=1990, max_value=2100, value=0, step=1, format="%d"
    )
    doc_type = st.sidebar.selectbox(
        "Type", options=["", "financial", "esg", "unknown"], index=0
    )
    domain = st.sidebar.selectbox("Domaine prompt", ["general", "financial", "esg"], index=0)

    filters: dict[str, Any] = {}
    if company.strip():
        filters["company"] = company.strip()
    if year and year > 0:
        filters["fiscal_year"] = int(year)
    if doc_type:
        filters["document_type"] = doc_type

    st.sidebar.divider()
    try:
        h = get_client().health()
        ok = h.get("status") == "ok"
        color = "#2e7d32" if ok else "#f57c00"
        st.sidebar.markdown(
            f"**API** : <span style='color:{color}'>"
            f"{h.get('status', '?').upper()}</span> · "
            f"{h.get('n_chunks_indexed', 0)} chunks · "
            f"{h.get('n_documents', 0)} docs",
            unsafe_allow_html=True,
        )
    except APIClientError as exc:
        st.sidebar.error(f"API inaccessible : {exc}")

    return {
        "page": page,
        "top_k": top_k,
        "use_rerank": use_rerank,
        "use_evaluation": use_eval,
        "use_self_consistency": use_consistency,
        "filters": filters,
        "domain": domain,
    }


# ============================== Pages ==============================


def page_chat(opts: dict[str, Any]) -> None:
    st.title("Question / Réponse")
    st.caption("Posez une question en français ; les sources sont obligatoires pour toute donnée chiffrée.")

    if "history" not in st.session_state:
        st.session_state.history = []

    for entry in st.session_state.history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            ans = entry["answer"]
            if ans.get("no_answer"):
                st.warning(ans.get("answer") or ans.get("refusal_reason") or "Refus.")
            else:
                st.markdown(ans.get("answer", ""))
                render_confidence_badges(ans)
                render_citations(ans)

    question = st.chat_input("Votre question…")
    if not question:
        return

    st.session_state.history.append({"question": question, "answer": {}})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Génération en cours…"):
            try:
                result = get_client().query(
                    question,
                    top_k=opts["top_k"],
                    use_rerank=opts["use_rerank"],
                    use_evaluation=opts["use_evaluation"],
                    use_self_consistency=opts["use_self_consistency"],
                    filters=opts["filters"],
                    domain=opts["domain"],
                )
            except APIClientError as exc:
                st.error(f"Erreur : {exc}")
                st.session_state.history.pop()
                return

        st.session_state.history[-1]["answer"] = result
        if result.get("no_answer"):
            st.warning(result.get("answer") or result.get("refusal_reason") or "Refus.")
        else:
            st.markdown(result.get("answer", ""))
            render_confidence_badges(result)
            render_citations(result)


def page_documents(_: dict[str, Any]) -> None:
    st.title("Documents indexés")
    try:
        data = get_client().list_documents()
    except APIClientError as exc:
        st.error(f"Erreur : {exc}")
        return

    docs = data.get("documents", [])
    if not docs:
        st.info("Aucun document indexé. Va dans la page **Upload** pour en ajouter.")
        return

    df = pd.DataFrame(docs)
    cols = ["company", "fiscal_year", "document_type", "language", "n_chunks", "title", "source_path", "document_id"]
    df = df[[c for c in cols if c in df.columns]]
    st.metric("Total", f"{data.get('n_documents', 0)} documents · {data.get('n_chunks_total', 0)} chunks")
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Supprimer un document")
    options = {f"{d.get('company') or '?'} ({d.get('fiscal_year') or '?'}) – {d['document_id'][:12]}": d["document_id"] for d in docs}
    label = st.selectbox("Document à supprimer", list(options.keys()))
    if st.button("Supprimer", type="primary"):
        try:
            res = get_client().delete_document(options[label])
            st.success(f"{res.get('n_chunks_deleted', 0)} chunks supprimés.")
            st.rerun()
        except APIClientError as exc:
            st.error(f"Erreur : {exc}")


def page_upload(_: dict[str, Any]) -> None:
    st.title("Ingestion d'un PDF")
    st.caption("Upload un rapport (FR ou EN). Il sera chunké, métadonné et indexé.")
    uploaded = st.file_uploader("Fichier PDF", type=["pdf"], accept_multiple_files=False)
    if not uploaded:
        return

    if st.button("Ingérer", type="primary"):
        with st.spinner(f"Ingestion de {uploaded.name}…"):
            try:
                res = get_client().ingest_bytes(uploaded.name, uploaded.getvalue())
            except APIClientError as exc:
                st.error(f"Erreur : {exc}")
                return
        st.success(
            f"{res.get('filename')} - {res.get('n_chunks')} chunks "
            f"(indexés : {res.get('n_indexed')})"
        )
        meta = res.get("metadata", {})
        st.json(meta)


def page_dashboard(_: dict[str, Any]) -> None:
    st.title("Dashboard")
    try:
        stats = get_client().stats()
    except APIClientError as exc:
        st.error(f"Erreur : {exc}")
        return

    cols = st.columns(2)
    cols[0].metric("Chunks indexés", stats.get("n_chunks", 0))
    cols[1].metric("Documents", stats.get("n_documents", 0))

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Langues")
        langs = stats.get("languages") or {}
        if langs:
            st.bar_chart(pd.DataFrame.from_dict(langs, orient="index", columns=["count"]))
        else:
            st.caption("—")
    with c2:
        st.subheader("Types de document")
        types = stats.get("document_types") or {}
        if types:
            st.bar_chart(pd.DataFrame.from_dict(types, orient="index", columns=["count"]))
        else:
            st.caption("—")

    st.subheader("Top entreprises")
    companies = stats.get("top_companies") or {}
    if companies:
        st.bar_chart(pd.DataFrame.from_dict(companies, orient="index", columns=["count"]))
    else:
        st.caption("—")


# ============================== Entrée ==============================


def main() -> None:
    opts = render_sidebar()
    page = opts["page"]
    if page == "Chat":
        page_chat(opts)
    elif page == "Documents":
        page_documents(opts)
    elif page == "Upload":
        page_upload(opts)
    elif page == "Dashboard":
        page_dashboard(opts)


if __name__ == "__main__":
    main()
else:
    # Streamlit lance le module sans __name__=="__main__"
    main()
