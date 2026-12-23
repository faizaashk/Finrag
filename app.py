"""FinRAG web app.  Run with:  streamlit run app.py"""
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from finrag import config, pipeline
from finrag.indexing import build_index
from finrag.retrieval import Retriever, list_collections
from finrag.structure import parse_pages

st.set_page_config(page_title="FinRAG", page_icon="📊", layout="wide")

MODES = {"Hybrid: meaning + keywords (recommended)": "hybrid",
         "Meaning only (embeddings)": "dense",
         "Keywords only (BM25)": "bm25"}


def slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")[:60] or "doc"


def parsed_path(collection: str) -> Path:
    return config.PARSED_DIR / f"{collection}.json"


def index_stamp() -> float:
    """Changes whenever any index is rebuilt, so cached retrievers are refreshed."""
    f = config.DB_DIR / "chroma.sqlite3"
    return f.stat().st_mtime if f.exists() else 0.0


@st.cache_resource(show_spinner=False)
def load_retriever(collection: str, stamp: float) -> Retriever:
    return Retriever(collection)


def table_frame(rows) -> pd.DataFrame:
    """Rows from the parsed JSON -> a DataFrame with unique, non-empty column names."""
    header, seen, names = rows[0], {}, []
    for i, h in enumerate(header):
        name = h.strip() or f"col {i}"
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    body = [(list(r) + [""] * len(names))[:len(names)] for r in rows[1:]]
    return pd.DataFrame(body, columns=names)


def process_upload(upload, pages_text: str, caption: bool):
    try:
        pages = parse_pages(pages_text.strip() or None)
    except ValueError:
        st.sidebar.error("Pages must look like 160-175 or 12.")
        return
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = config.UPLOADS_DIR / upload.name
    pdf_path.write_bytes(upload.getbuffer())
    collection = slug(Path(upload.name).stem + (f"_p{pages_text.strip()}" if pages_text.strip() else ""))
    with st.sidebar.status("Processing document ...", expanded=True) as status:
        try:
            stats = build_index(pdf_path, collection, pages, caption=caption, progress=status.write)
        except Exception as e:  # noqa: BLE001 - show any failure to the user instead of crashing
            status.update(label="Processing failed", state="error")
            st.sidebar.error(str(e))
            return
        status.update(label="Document ready", state="complete")
    st.session_state["collection"] = collection
    st.session_state["stats"] = stats
    st.session_state.pop("result", None)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("📊 FinRAG")
st.sidebar.caption("Question answering over financial-report PDFs: text, tables and charts.")

collections = list_collections()
with st.sidebar.expander("1 · Add a document", expanded=not collections):
    upload = st.file_uploader("PDF report", type="pdf")
    pages_text = st.text_input("Pages (optional)", placeholder="e.g. 160-175", help="Leave empty to read every page.")
    caption = st.checkbox("Describe charts with a vision model", value=False,
                          help="Makes chart values searchable. Needs GEMINI_API_KEY.")
    if st.button("Process document", disabled=upload is None):
        process_upload(upload, pages_text, caption)
        collections = list_collections()

collection = None
if collections:
    wanted = st.session_state.get("collection")
    index = collections.index(wanted) if wanted in collections else 0
    collection = st.sidebar.selectbox("2 · Document", collections, index=index)

st.sidebar.markdown("**3 · Search settings**")
mode_label = st.sidebar.radio("Search method", list(MODES), index=0)
rewrite = st.sidebar.checkbox("Rewrite question into report wording", value=True,
                              help="An LLM turns everyday wording ('staff costs') into statement wording "
                                   "('employee benefit expenses'). Improved retrieval in our tests.")
k = st.sidebar.slider("Chunks sent to the AI", 3, 10, 5)

key_name = "GROQ_API_KEY" if config.LLM_PROVIDER == "groq" else "GEMINI_API_KEY"
if not os.environ.get(key_name):
    st.sidebar.warning(f"{key_name} is not set, so answers cannot be generated. See .env.example.")

# ------------------------------------------------------------------ main page
st.title("📊 FinRAG")
st.caption("Ask a question about a financial report. Every answer cites its pages and shows the exact "
           "table or chart it was based on.")
tab_ask, tab_doc, tab_eval = st.tabs(["💬 Ask", "📄 Document structure", "📈 Evaluation"])

with tab_ask:
    if not collection:
        st.info("Add a PDF in the sidebar to get started. Tip: for a long report, enter a page range "
                "(for example the financial statements) to keep processing fast.")
    else:
        stats = st.session_state.get("stats")
        if stats and stats.get("collection") == collection:
            st.success(f"Indexed {stats['pages']} pages: {stats['tables']} tables, {stats['figures']} figures, "
                       f"{stats['chunks']} searchable chunks.")
        with st.form("ask_form"):
            question = st.text_input("Your question", placeholder="e.g. What was goodwill as at 31 March 2026?")
            submitted = st.form_submit_button("Ask")
        if submitted and question.strip():
            with st.spinner("Searching and writing the answer ..."):
                try:
                    res = pipeline.answer(question.strip(), load_retriever(collection, index_stamp()),
                                          k=k, mode=MODES[mode_label], rewrite=rewrite)
                    st.session_state["result"] = (question.strip(), collection, res)
                except Exception as e:  # noqa: BLE001
                    st.session_state["result"] = None
                    st.error(f"Could not answer: {e}")
        shown = st.session_state.get("result")
        if shown and shown[1] == collection:
            q, _, res = shown
            st.subheader("Answer")
            st.markdown(res.text)
            if res.warning:
                st.warning(res.warning)
            if len(res.queries) > 1:
                st.caption(f"Also searched for: *{res.queries[1]}*")
            st.subheader("Sources")
            for i, h in enumerate(res.hits, 1):
                label = {"table": "table", "row": "table row", "figure": "chart", "text": "text"}.get(h.type, h.type)
                with st.expander(f"{i} · page {h.page} · {label}", expanded=(i == 1)):
                    if h.type == "figure" and h.image and config.resolve(h.image).exists():
                        st.image(str(config.resolve(h.image)))
                    if h.type in ("table", "row"):
                        st.markdown(h.text)
                    else:
                        st.text(h.text)

with tab_doc:
    if not collection:
        st.info("Process a document to see how it was understood.")
    elif not parsed_path(collection).exists():
        st.info("This index was built from raw page text, so there is no parsed structure to show.")
    else:
        doc = json.loads(parsed_path(collection).read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Sections", len(doc["sections"]))
        c2.metric("Tables", len(doc["tables"]))
        c3.metric("Figures", len(doc["figures"]))
        st.subheader("Tables found")
        st.caption("Extracted as real tables, so each number stays under its column header.")
        for t in doc["tables"][:25]:
            with st.expander(f"Page {t['page']} · {t['section'][:70]} · {len(t['rows'])} rows"):
                st.dataframe(table_frame(t["rows"]))
        if len(doc["tables"]) > 25:
            st.caption(f"… and {len(doc['tables']) - 25} more.")
        if doc["figures"]:
            st.subheader("Figures found")
            for f in doc["figures"]:
                col_img, col_txt = st.columns([1, 2])
                if config.resolve(f["image_path"]).exists():
                    col_img.image(str(config.resolve(f["image_path"])))
                col_txt.markdown(f"**Page {f['page']}** {f['caption_text']}")
                col_txt.text(f["vision_caption"] or "(no vision description yet: tick 'Describe charts' when processing)")

with tab_eval:
    results = config.ROOT / "eval" / "RESULTS.md"
    if results.exists():
        st.markdown(results.read_text(encoding="utf-8"))
    else:
        st.info("eval/RESULTS.md not found.")
