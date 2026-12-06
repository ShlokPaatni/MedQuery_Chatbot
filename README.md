# 🩺 MedQuery — Explainable Medical-Information RAG Chatbot

- **Student:** Shlok Anand Paatni (SAP ID: `500120644`)
- **Program:** B.Tech CSE (Data Science), Batch 6, UPES
- **Course:** Generative Artificial Intelligence
- **Faculty Guide:** Dr. Pranshu Mandal

---

## Problem Statement
General-purpose AI chatbots often **hallucinate** (make up confident-sounding but wrong facts) or rely on opaque training memory when answering health questions. For medical information, users need grounded, verifiable answers—and strict safety guardrails against self-diagnosis, unsafe dosing, and medical emergencies.

## Solution & Features
**MedQuery** is an explainable **Retrieval-Augmented Generation (RAG)** chatbot that answers general health questions **only** from trusted medical documents placed in `data/`:
- **Cosine-Similarity Search (`0–1` Confidence):** Normalized `all-MiniLM-L6-v2` embeddings with `faiss.IndexFlatIP`.
- **Sentence-Boundary Chunking:** ~60-word chunks with 15-word overlap preferring whole sentences.
- **Grounded Generation (Gemini Flash):** Strict prompt rules prevent outside-memory answers and prompt injection.
- **Explainable Evidence Cards:** Shows source filenames, confidence badges (Green/Orange/Red), and `<mark>`-highlighted best-matching sentences.
- **Safety-First Guardrails:** Pre-retrieval emergency detection (`112` India / crisis helplines), no-diagnosis, no-personal-dosing, off-topic refusal, and `"I could not find this in the provided documents."` fallback.
- **Voice Output & Document Upload:** In-memory `gTTS` audio playback (`BytesIO`), Light/Dark theme toggle, and sidebar `.txt`/`.pdf` upload with instant index rebuild.

---

## Architecture

```mermaid
flowchart LR
    U[User Question] --> S{Safety Gate<br/>safety.py}
    S -->|Emergency / Self-harm / Off-topic| R1[Calm Immediate Refusal]
    S -->|Safe Health Query| E[Embed Query<br/>all-MiniLM-L6-v2]
    D[Trusted Docs in data/] --> I[ingest.py + chunk.py<br/>60 words, 15 overlap] --> F[(FAISS IndexFlatIP<br/>Normalized Vectors)]
    E --> F
    F -->|Top-k Chunks + 0..1 Score| T{Score >= 0.35?}
    T -->|No| NF[I could not find this in<br/>the provided documents.]
    T -->|Yes| G[Grounded Prompt<br/>generate.py -> Gemini Flash]
    G --> H[Highlight Best Sentence<br/>highlight.py]
    H --> UI[Streamlit Answer Card +<br/>Sources + Confidence + Audio]
```

---

## Folder Structure

```text
medquery/
├── config.py, ingest.py, chunk.py, embed_index.py, retrieve.py
├── highlight.py, safety.py, generate.py, evaluate.py, app.py
├── data/                # Trusted .txt / .pdf medical leaflets
├── index/               # Auto-built FAISS index & metadata
├── .streamlit/          # Streamlit theme config
├── requirements.txt, .env.example, .gitignore
├── SOURCES.md, test_questions.csv
└── README.md, LIMITATIONS_AND_ETHICS.md, PRESENTATION_OUTLINE.md,
    SCREENSHOT_CHECKLIST.md, DEMO_SCRIPT.md, VIVA_QA.md
```

---

## Setup & How to Run

1. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Configure your free Gemini API key**
   ```bash
   copy .env.example .env
   ```
   Open `.env` and set `GEMINI_API_KEY=your_actual_key`.
3. **Build the FAISS index**
   ```bash
   python embed_index.py
   ```
4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```
5. **Run automated evaluation**
   ```bash
   python evaluate.py
   ```

---

## Deployment (Streamlit Community Cloud)
1. Push the repository to GitHub (`.env` and `index/` are excluded via `.gitignore`).
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) pointing to `app.py`.
3. Add `GEMINI_API_KEY = "your_key"` in **App Settings → Secrets**.
4. On first launch, `app.py` automatically builds the FAISS index from `data/`.

---

## Limitations
- Information tool only—not a doctor; never diagnoses or prescribes.
- Cannot read scanned/image-only PDFs without OCR.
- Answer quality depends strictly on the quality and coverage of documents in `data/`.

---

## Screenshots

| Home & Starters | Grounded Answer & Highlight | Not in Documents |
| --- | --- | --- |
| ![Home](screenshots/01_home.png) | ![Normal Answer](screenshots/02_normal_answer_with_sources_and_highlight.png) | ![Not Found](screenshots/03_not_in_documents.png) |

| Emergency Guardrail | No Diagnosis Guardrail | Dark Mode |
| --- | --- | --- |
| ![Emergency](screenshots/04_emergency.png) | ![No Diagnosis](screenshots/05_no_diagnosis.png) | ![Dark Mode](screenshots/07_dark_mode.png) |
