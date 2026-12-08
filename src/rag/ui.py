from __future__ import annotations

import json
import os

import requests
import streamlit as st


API_URL = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="PulmoGuard AI — RAG Lab", page_icon="🫁", layout="wide")
st.title("🫁 PulmoGuard AI — RAG Lab")
st.caption("Exploration des 8 documents BTS 2023 sur le pneumothorax — prototype documentaire, pas un dispositif médical.")

with st.sidebar:
    st.header("Pipeline de recherche")
    mode = st.selectbox("Mode", ["hybrid", "dense", "bm25"], format_func={"hybrid": "Hybride (BGE-M3 + BM25 + RRF)", "dense": "Dense BGE-M3", "bm25": "Lexical BM25"}.get)
    use_query_intelligence = st.toggle("Query intelligence", True)
    use_reranker = st.toggle("Jina reranker", True)
    use_mmr = st.toggle("MMR (diversité)", True)
    candidate_k = st.slider("Candidats", 6, 50, 10)
    top_k = st.slider("Passages finaux", 2, 12, 4)
    st.divider()
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        if health.get("ready"):
            st.success(f"Qdrant prêt — {health.get('points_count', 0)} chunks")
        else:
            st.warning("Collection non indexée")
    except Exception:
        st.error("API indisponible")

examples = [
    "Dans quels cas une prise en charge conservatrice peut-elle être envisagée ?",
    "Que recommande la BTS pour une fuite d'air persistante ?",
    "Quelle différence entre VATS et thoracotomie pour le risque de récidive ?",
    "Quand peut-on reprendre l'avion après un pneumothorax ?",
]
question = st.text_area("Votre question", value=examples[0], height=90)

col1, col2 = st.columns([1, 4])
with col1:
    run = st.button("Rechercher", type="primary", use_container_width=True)
with col2:
    selected = st.selectbox("Exemples", examples, label_visibility="collapsed")
    if selected != question and st.button("Utiliser cet exemple"):
        question = selected
        st.rerun()

if run and question.strip():
    payload = {
        "question": question,
        "mode": mode,
        "candidate_k": candidate_k,
        "top_k": top_k,
        "use_query_intelligence": use_query_intelligence,
        "use_reranker": use_reranker,
        "use_mmr": use_mmr,
        "generate_answer": True,
    }
    st.subheader("Réponse fondée sur les sources")
    answer_placeholder = st.empty()
    answer_text = ""
    result = None
    with st.spinner("Recherche, reranking et génération de la réponse…"):
        response = requests.post(f"{API_URL}/ask/stream", json=payload, timeout=360, stream=True)
    if not response.ok:
        st.error(response.text)
    else:
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            event = json.loads(raw_line)
            if event["type"] == "context":
                result = event["data"]
            elif event["type"] == "token":
                answer_text += event["content"]
                answer_placeholder.markdown(answer_text + "▌")
            elif event["type"] == "done" and result is not None:
                result["timings_ms"].update(event["timings_ms"])
        answer_placeholder.markdown(answer_text or "Réponse non générée")
        if result is None:
            st.error("Le flux s'est terminé sans contexte RAG.")
            st.stop()
        st.info("Information documentaire uniquement. Toute décision clinique doit être validée par un professionnel de santé.")

        query = result["query"]
        with st.expander("Compréhension et manipulation de la requête", expanded=True):
            a, b, c = st.columns(3)
            a.metric("Confiance", f"{query['confidence']:.0%}")
            b.metric("Intention", query["intent"])
            c.metric("LLM utilisé", "Oui" if query["used_llm"] else "Non — fast path")
            st.write("**Requête normalisée :**", query["normalized_query"])
            st.write("**Entités :**", query["entities"])
            st.write("**Reformulations :**", query["reformulations"])

        st.subheader("Passages retenus")
        for index, passage in enumerate(result["passages"], start=1):
            label = f"S{index} · {passage['title']} · p. {passage['page']}"
            score = passage.get("rerank_score")
            with st.expander(f"{label} — score {score if score is not None else passage['score']:.4f}", expanded=index <= 2):
                st.caption(f"Section : {passage['section']} · chunk : {passage['id'][:10]}")
                st.write(passage["text"])
                if passage.get("source_url"):
                    st.link_button("Ouvrir le PDF source", passage["source_url"])

        st.subheader("Étapes réellement appliquées")
        st.json(result["stages"])
        with st.expander("Trace multi-agent et temps d'exécution"):
            st.json({"agents": result.get("agent_trace", {}), "timings_ms": result.get("timings_ms", {})})
