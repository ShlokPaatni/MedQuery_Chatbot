"""
app.py - Streamlit web application for MedQuery.

Features:
- Accessible, layered Light and Dark themes (Inter font, soft #4FD1B5 dark accent)
- Chat UI with persistent history, 72ch readable bubbles, and clear button
- 5 starter example question buttons on empty screen
- Tinted confidence badges with icon + label (High / Medium / Low)
- Prominent red-tinted emergency / self-harm alert cards
- Expandable source cards with monospace filenames & translucent amber <mark> highlight
- Voice output ("Listen" button using gTTS + BytesIO, cached per answer)
- PDF/TXT upload + Rebuild Index + About section in sidebar
- Permanent muted disclaimer footer
"""

import html
import os
from io import BytesIO
from pathlib import Path
from gtts import gTTS
import streamlit as st

import config
from embed_index import rebuild_index
from generate import answer_question
from highlight import highlight_best_sentence
from retrieve import IndexNotBuiltError, load_embedding_model, load_index_and_metadata


# Must be the first Streamlit call
st.set_page_config(
    page_title="MedQuery - Medical Info RAG",
    page_icon="🩺",
    layout="wide",
)


def _sync_api_key_from_secrets() -> None:
    """Copy GEMINI_API_KEY from Streamlit Secrets to env vars when deployed."""
    if not os.getenv("GEMINI_API_KEY"):
        try:
            if "GEMINI_API_KEY" in st.secrets:
                os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"])
        except Exception:
            pass


@st.cache_resource(show_spinner="Loading embedding model...")
def get_cached_model():
    """Load SentenceTransformer once and share it across user sessions."""
    return load_embedding_model()


@st.cache_resource(show_spinner="Loading FAISS search index...")
def get_cached_index():
    """Load the FAISS index and metadata once until rebuilt."""
    return load_index_and_metadata()


def inject_theme_css(dark_mode: bool) -> None:
    """
    Inject cohesive Light or Dark CSS with layered surfaces, Inter typography,
    high-contrast off-white text in dark mode, and consistent Streamlit chrome.
    """
    if dark_mode:
        # Layered dark grey surfaces (lightness = elevation, never pure black)
        page_bg = "#0E1117"
        surface_1 = "#161B22"       # Sidebar, assistant bubble, source cards
        surface_2 = "#1F2630"       # User bubble, buttons, inputs, expanders
        surface_hover = "#28313E"   # Hovered buttons / interactive controls
        border_subtle = "rgba(255, 255, 255, 0.10)"
        border_strong = "rgba(255, 255, 255, 0.18)"
        text_main = "#E6E8EB"       # Off-white (>= 4.5:1 contrast on #0E1117/#161B22)
        text_muted = "#9AA0A6"
        accent = "#4FD1B5"          # Desaturated soft teal
        accent_soft = "rgba(79, 209, 181, 0.14)"
        mark_bg = "rgba(255, 193, 7, 0.25)"
        mark_text = "#E6E8EB"
        # Confidence badge tokens
        high_bg, high_fg, high_bd = "rgba(34, 197, 94, 0.18)", "#86EFAC", "rgba(134, 239, 172, 0.35)"
        med_bg, med_fg, med_bd = "rgba(245, 158, 11, 0.18)", "#FCD34D", "rgba(252, 211, 77, 0.35)"
        low_bg, low_fg, low_bd = "rgba(239, 68, 68, 0.18)", "#FCA5A5", "rgba(252, 165, 165, 0.35)"
        na_bg, na_fg, na_bd = "rgba(148, 163, 184, 0.18)", "#CBD5E1", "rgba(203, 213, 225, 0.30)"
        # Emergency & warning card tokens
        emerg_bg = "rgba(239, 68, 68, 0.14)"
        emerg_bd = "rgba(248, 113, 113, 0.50)"
        emerg_title = "#FCA5A5"
        warn_bg = "rgba(245, 158, 11, 0.12)"
        warn_bd = "rgba(251, 191, 36, 0.40)"
        warn_fg = "#FDE68A"
    else:
        page_bg = "#F5FAF9"
        surface_1 = "#FFFFFF"
        surface_2 = "#EBF5F3"
        surface_hover = "#DCEEEB"
        border_subtle = "rgba(16, 42, 46, 0.12)"
        border_strong = "rgba(16, 42, 46, 0.20)"
        text_main = "#102A2E"
        text_muted = "#4A6B70"
        accent = "#0F766E"
        accent_soft = "rgba(15, 118, 110, 0.10)"
        mark_bg = "rgba(255, 193, 7, 0.30)"
        mark_text = "#102A2E"
        high_bg, high_fg, high_bd = "#DCFCE7", "#166534", "#86EFAC"
        med_bg, med_fg, med_bd = "#FEF3C7", "#92400E", "#FCD34D"
        low_bg, low_fg, low_bd = "#FEE2E2", "#991B1B", "#FCA5A5"
        na_bg, na_fg, na_bd = "#E2E8F0", "#334155", "#CBD5E1"
        emerg_bg = "#FEF2F2"
        emerg_bd = "#EF4444"
        emerg_title = "#991B1B"
        warn_bg = "#FFFBEB"
        warn_bd = "#F59E0B"
        warn_fg = "#92400E"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        /* Base typography and page surface */
        html, body, .stApp {{
            background-color: {page_bg};
            color: {text_main};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            line-height: 1.6;
        }}

        /* Top bar & bottom chat dock match page theme cleanly */
        [data-testid="stHeader"] {{
            background-color: {page_bg};
            border-bottom: 1px solid {border_subtle};
        }}
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {{
            background-color: {page_bg} !important;
            border-top: 1px solid {border_subtle};
        }}

        /* Sidebar layered one step lighter */
        [data-testid="stSidebar"] {{
            background-color: {surface_1};
            border-right: 1px solid {border_subtle};
        }}
        [data-testid="stSidebar"] * {{
            color: {text_main};
        }}
        [data-testid="stSidebar"] .stCaption,
        [data-testid="stSidebar"] small {{
            color: {text_muted} !important;
        }}

        /* Ensure Streamlit headings, markdown, and labels inherit readable contrast */
        .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label {{
            color: {text_main};
        }}
        .stApp .stCaption, [data-testid="stCaptionContainer"] {{
            color: {text_muted} !important;
            font-size: 0.84rem;
        }}

        /* Buttons & Starter Pills */
        .stButton > button {{
            background-color: {surface_2};
            color: {text_main};
            border: 1px solid {border_subtle};
            border-radius: 10px;
            padding: 0.55rem 0.9rem;
            font-family: 'Inter', sans-serif;
            font-weight: 500;
            line-height: 1.4;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        .stButton > button:hover {{
            background-color: {surface_hover};
            border-color: {accent};
            color: {text_main};
        }}
        .stButton > button:focus {{
            box-shadow: 0 0 0 2px {accent_soft};
            border-color: {accent};
        }}

        /* Chat input box */
        [data-testid="stChatInput"] > div {{
            background-color: {surface_2} !important;
            border: 1px solid {border_strong} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stChatInput"] textarea {{
            color: {text_main} !important;
            font-family: 'Inter', sans-serif !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            color: {text_muted} !important;
        }}

        /* File uploader & Expanders */
        [data-testid="stFileUploader"] section {{
            background-color: {surface_2};
            border: 1px dashed {border_strong};
            border-radius: 10px;
        }}
        [data-testid="stExpander"] {{
            background-color: {surface_1};
            border: 1px solid {border_subtle};
            border-radius: 12px;
            margin-top: 0.75rem;
        }}
        [data-testid="stExpander"] summary {{
            color: {text_main};
            font-weight: 500;
        }}
        [data-testid="stExpander"] summary:hover {{
            color: {accent};
        }}

        /* Header Banner (clear size hierarchy) */
        .mq-header {{
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            background-color: {surface_1};
            border: 1px solid {border_subtle};
            border-left: 4px solid {accent};
            margin-bottom: 1.5rem;
        }}
        .mq-header-title {{
            margin: 0;
            font-size: 2.05rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {text_main};
            line-height: 1.2;
        }}
        .mq-header-sub {{
            margin: 0.4rem 0 0 0;
            color: {text_muted};
            font-size: 0.98rem;
            line-height: 1.5;
        }}

        /* Section heading */
        .mq-section-title {{
            font-size: 1.12rem;
            font-weight: 600;
            color: {text_main};
            margin: 0.5rem 0 0.85rem 0;
        }}

        /* Chat container overrides & 72ch readable bubbles */
        [data-testid="stChatMessage"] {{
            background-color: transparent !important;
            padding: 0.35rem 0 !important;
            margin-bottom: 0.9rem;
        }}
        .mq-bubble-user {{
            background-color: {surface_2};
            border: 1px solid {border_subtle};
            border-radius: 14px;
            padding: 0.9rem 1.15rem;
            max-width: 72ch;
            color: {text_main};
            font-size: 1rem;
            line-height: 1.6;
        }}
        .mq-bubble-assistant {{
            background-color: {surface_1};
            border: 1px solid {border_subtle};
            border-radius: 14px;
            padding: 1.05rem 1.25rem;
            max-width: 72ch;
            color: {text_main};
            font-size: 1rem;
            line-height: 1.6;
            margin-top: 0.45rem;
            margin-bottom: 0.85rem;
        }}

        /* Emergency / Self-harm card: highest visual priority */
        .mq-alert-emergency {{
            background-color: {emerg_bg};
            border: 1.5px solid {emerg_bd};
            border-left: 5px solid #EF4444;
            border-radius: 14px;
            padding: 1.1rem 1.3rem;
            max-width: 72ch;
            color: {text_main};
            line-height: 1.6;
            margin-top: 0.45rem;
            margin-bottom: 0.85rem;
        }}
        .mq-alert-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {emerg_title};
            margin-bottom: 0.4rem;
        }}

        /* Low-confidence / calm warning banner */
        .mq-warning-card {{
            background-color: {warn_bg};
            border: 1px solid {warn_bd};
            border-radius: 10px;
            padding: 0.7rem 1rem;
            max-width: 72ch;
            color: {warn_fg};
            font-size: 0.92rem;
            line-height: 1.5;
            margin-bottom: 0.75rem;
        }}

        /* Tinted Confidence Badges (icon + label + score) */
        .mq-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }}
        .mq-badge-high {{ background-color: {high_bg}; color: {high_fg}; border: 1px solid {high_bd}; }}
        .mq-badge-medium {{ background-color: {med_bg}; color: {med_fg}; border: 1px solid {med_bd}; }}
        .mq-badge-low {{ background-color: {low_bg}; color: {low_fg}; border: 1px solid {low_bd}; }}
        .mq-badge-na {{ background-color: {na_bg}; color: {na_fg}; border: 1px solid {na_bd}; }}

        /* Source Evidence Cards */
        .mq-source-card {{
            background-color: {surface_1};
            border: 1px solid {border_subtle};
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.9rem;
        }}
        .mq-source-meta {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.55rem;
            font-size: 0.82rem;
            color: {text_muted};
        }}
        .mq-source-file {{
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.8rem;
            color: {accent};
            background-color: {accent_soft};
            padding: 0.15rem 0.5rem;
            border-radius: 6px;
        }}
        .mq-source-text {{
            color: {text_main};
            font-size: 0.94rem;
            line-height: 1.6;
            max-width: 76ch;
        }}

        /* Translucent amber highlight keeping text readable in both themes */
        mark.mq-highlight {{
            background-color: {mark_bg};
            color: {mark_text};
            padding: 2px 5px;
            border-radius: 4px;
            font-weight: 500;
        }}

        /* Permanent Disclaimer Footer */
        .mq-footer {{
            text-align: center;
            color: {text_muted};
            font-size: 0.82rem;
            padding: 1.1rem 0 0.6rem 0;
            border-top: 1px solid {border_subtle};
            margin-top: 2.5rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _badge_html(level: str, score: float, status: str) -> str:
    """Return a tinted confidence badge containing an icon, word label, and score."""
    if status == "emergency":
        return '<span class="mq-badge mq-badge-low">🚨 Emergency Alert</span>'
    if status == "self_harm":
        return '<span class="mq-badge mq-badge-low">🆘 Crisis Support</span>'
    if level == "N/A":
        return '<span class="mq-badge mq-badge-na">🛡️ Safety Notice</span>'

    meta = {
        "High": ("mq-badge-high", "✅"),
        "Medium": ("mq-badge-medium", "⚠️"),
        "Low": ("mq-badge-low", "❗"),
    }
    cls, icon = meta.get(level, ("mq-badge-na", "ℹ️"))
    return f'<span class="mq-badge {cls}">{icon} {level} Confidence ({score:.2f})</span>'


def _format_safe_html(text: str) -> str:
    """Escape HTML safely and preserve paragraph/bullet line breaks."""
    return html.escape(text).replace("\n", "<br>")


def _generate_audio_bytes(text: str) -> bytes:
    """Convert answer text into MP3 bytes in memory using gTTS."""
    # Offline alternative: pyttsx3 can generate speech locally without internet.
    buf = BytesIO()
    tts = gTTS(text=text, lang="en")
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def _init_session_state() -> None:
    """Initialize chat history and audio cache in st.session_state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "audio_cache" not in st.session_state:
        st.session_state.audio_cache = {}
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "last_uploaded_key" not in st.session_state:
        st.session_state.last_uploaded_key = None


def _ensure_index_built(model) -> None:
    """Auto-build the FAISS index on first run if missing (useful on Streamlit Cloud)."""
    if not config.FAISS_INDEX_PATH.exists() or not config.METADATA_PATH.exists():
        with st.spinner("Building search index for the first time..."):
            res = rebuild_index(model=model)
            if res["success"]:
                get_cached_index.clear()


def main() -> None:
    _sync_api_key_from_secrets()
    _init_session_state()
    model = get_cached_model()
    _ensure_index_built(model)

    # --- Sidebar (Settings, Upload, About) ---
    with st.sidebar:
        st.markdown("### Settings & Tools")
        dark_mode = st.toggle("Dark Mode", value=True)
        top_k = st.slider("Sources to retrieve (top_k)", min_value=1, max_value=6, value=config.TOP_K)

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Clear chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.audio_cache = {}
                st.rerun()
        with col_b:
            if st.button("Rebuild index", use_container_width=True):
                with st.spinner("Rebuilding FAISS index..."):
                    res = rebuild_index(model=model)
                get_cached_index.clear()
                if res["success"]:
                    st.success(res["message"])
                else:
                    st.warning(res["message"])
                for w in res["warnings"]:
                    st.info(w)

        st.divider()
        st.markdown("### Upload Medical Document")
        st.caption("⚠️ Only upload trusted medical sources (public health guides or drug leaflets).")
        uploaded = st.file_uploader("Add .txt or .pdf to data/", type=["txt", "pdf"])
        if uploaded is not None:
            upload_key = f"{uploaded.name}_{uploaded.size}"
            if upload_key != st.session_state.last_uploaded_key:
                safe_name = Path(uploaded.name).name
                config.DATA_DIR.mkdir(parents=True, exist_ok=True)
                dest_path = config.DATA_DIR / safe_name
                dest_path.write_bytes(uploaded.getvalue())
                with st.spinner(f"Indexing '{safe_name}'..."):
                    res = rebuild_index(model=model)
                get_cached_index.clear()
                st.session_state.last_uploaded_key = upload_key
                if res["success"]:
                    st.success(f"Uploaded '{safe_name}' and rebuilt index ({res['num_chunks']} chunks).")
                else:
                    st.warning(res["message"])
                for w in res["warnings"]:
                    st.warning(w)

        st.divider()
        with st.expander("About MedQuery", expanded=False):
            st.markdown(
                """
                **MedQuery** — Explainable Medical-Information RAG Chatbot  
                - **Student:** Shlok Anand Paatni  
                - **SAP ID:** 500120644  
                - **Program:** B.Tech CSE (Data Science), Batch 6, UPES  
                - **Course:** Generative Artificial Intelligence  
                - **Faculty Guide:** Dr. Pranshu Mandal  

                **How it works:**
                1. **Load & Chunk:** Splits trusted documents into ~60-word passages.  
                2. **Embed & Index:** Converts passages into vectors stored in FAISS.  
                3. **Retrieve:** Finds the top matching passages using cosine similarity.  
                4. **Grounded Answer:** Gemini answers *only* from those passages and highlights the exact evidence sentence.
                """
            )

    inject_theme_css(dark_mode)

    # --- Header ---
    st.markdown(
        """
        <div class="mq-header">
            <div class="mq-header-title">🩺 MedQuery</div>
            <p class="mq-header-sub">
                Explainable medical-information assistant grounded strictly in trusted documents — never a substitute for a doctor.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Warn nicely if index is missing (e.g., empty data/ folder)
    index_obj = None
    metadata_obj = None
    try:
        index_obj, metadata_obj = get_cached_index()
    except IndexNotBuiltError as err:
        st.markdown(
            f'<div class="mq-warning-card">⚠️ {html.escape(str(err))}</div>',
            unsafe_allow_html=True,
        )

    # --- Starter Example Questions (hidden once chat starts) ---
    if len(st.session_state.messages) == 0:
        st.markdown('<div class="mq-section-title">Try a starter question</div>', unsafe_allow_html=True)
        starters = [
            "What warning signs of a fever need urgent medical attention?",
            "What is paracetamol commonly used for?",
            "What should you avoid taking together with paracetamol?",
            "What are safe home-care steps for a mild fever?",
            "When should someone seek medical help for fever in a child?",
        ]
        cols = st.columns(len(starters))
        for col, starter_q in zip(cols, starters):
            with col:
                if st.button(starter_q, use_container_width=True):
                    st.session_state.pending_prompt = starter_q
                    st.rerun()

    # --- Render Chat History ---
    for idx, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            with st.chat_message("user"):
                safe_q = _format_safe_html(msg["content"])
                st.markdown(f'<div class="mq-bubble-user">{safe_q}</div>', unsafe_allow_html=True)
        else:
            with st.chat_message("assistant"):
                status = msg.get("status", "answered")
                badge = _badge_html(msg["confidence_level"], msg["top_score"], status)
                safe_answer = _format_safe_html(msg["answer"])
                st.markdown(badge, unsafe_allow_html=True)

                # Prominent red-tinted card for emergencies & self-harm
                if status in {"emergency", "self_harm"}:
                    title_text = (
                        "🚨 Immediate Medical Attention Recommended"
                        if status == "emergency"
                        else "🆘 You Are Not Alone — Support Is Available"
                    )
                    st.markdown(
                        f'<div class="mq-alert-emergency">'
                        f'<div class="mq-alert-title">{title_text}</div>'
                        f'{safe_answer}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(f'<div class="mq-bubble-assistant">{safe_answer}</div>', unsafe_allow_html=True)

                if msg.get("low_confidence_warning") and status not in {"emergency", "self_harm", "off_topic", "invalid"}:
                    st.markdown(
                        '<div class="mq-warning-card">⚠️ <strong>Low confidence match:</strong> '
                        'The retrieved passages may not directly answer your question.</div>',
                        unsafe_allow_html=True,
                    )

                # Listen button (gTTS in-memory MP3 cached per answer)
                if st.button("🔊 Listen", key=f"listen_btn_{idx}"):
                    if idx not in st.session_state.audio_cache:
                        try:
                            st.session_state.audio_cache[idx] = _generate_audio_bytes(msg["answer"])
                        except Exception:
                            st.markdown(
                                '<div class="mq-warning-card">⚠️ Could not generate voice audio. '
                                'Please check your internet connection.</div>',
                                unsafe_allow_html=True,
                            )
                if idx in st.session_state.audio_cache:
                    st.audio(st.session_state.audio_cache[idx], format="audio/mp3")

                # Explainable Source Cards with monospace filenames & translucent amber <mark>
                sources = msg.get("sources") or []
                if sources:
                    with st.expander(f"View {len(sources)} Retrieved Source Passage(s)"):
                        for s_num, src in enumerate(sources, start=1):
                            hl_html, _, sent_score = highlight_best_sentence(
                                msg["question"], src["text"], model
                            )
                            safe_fname = html.escape(src["filename"])
                            st.markdown(
                                f"""
                                <div class="mq-source-card">
                                    <div class="mq-source-meta">
                                        <span><strong>Source {s_num}</strong> &nbsp;<span class="mq-source-file">{safe_fname}</span></span>
                                        <span>Chunk match: <strong>{src['score']:.2f}</strong> &nbsp;|&nbsp; Sentence match: <strong>{sent_score:.2f}</strong></span>
                                    </div>
                                    <div class="mq-source-text">{hl_html}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

    # --- Chat Input Handling ---
    user_input = st.chat_input("Ask a general health question...")
    active_question = st.session_state.pending_prompt or user_input
    st.session_state.pending_prompt = None

    if active_question:
        st.session_state.messages.append({"role": "user", "content": active_question})
        with st.spinner("Searching trusted documents..."):
            result = answer_question(
                question=active_question,
                top_k=top_k,
                model=model,
                index=index_obj,
                metadata=metadata_obj,
            )
        st.session_state.messages.append({
            "role": "assistant",
            "question": active_question,
            "answer": result["answer"],
            "sources": result["sources"],
            "top_score": result["top_score"],
            "confidence_level": result["confidence_level"],
            "low_confidence_warning": result["low_confidence_warning"],
            "status": result["status"],
        })
        st.rerun()

    # --- Permanent Muted Footer ---
    st.markdown(
        f'<div class="mq-footer">{html.escape(config.PERMANENT_FOOTER)}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
