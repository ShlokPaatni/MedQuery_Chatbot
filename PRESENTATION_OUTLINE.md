# MedQuery — 12-Slide Presentation Outline

## Slide 1: Title Slide
- **MedQuery: Explainable Medical-Information Chatbot using RAG**
- Shlok Anand Paatni | SAP ID: `500120644`
- B.Tech CSE (Data Science), Batch 6, UPES
- Course: Generative Artificial Intelligence | Guide: Dr. Pranshu Mandal
- *Speaker Notes:* Introduce yourself, the course, and the goal: making health document lookup safe, verifiable, and hallucination-free.

## Slide 2: The Problem
- Standard LLMs rely on parametric memory and can hallucinate medical facts.
- Users cannot verify where an answer came from ("black-box" AI).
- Health queries carry high risk: emergencies, self-diagnosis, and wrong dosages.
- *Speaker Notes:* Explain why trusting raw ChatGPT-style answers for health is risky without grounding and citations.

## Slide 3: Our Idea — MedQuery
- Searches **only** a curated library of trusted medical documents (`data/`).
- Generates short, plain-language answers strictly from retrieved passages.
- Shows exact source text, highlighted evidence sentence, and `0–1` confidence score.
- *Speaker Notes:* Emphasize "Information tool, not a doctor" and explainability by design.

## Slide 4: Target Users & Use Cases
- Patients & caregivers reading dense drug leaflets or public health guides.
- Students and community health workers needing quick, cited lookups.
- Users needing audio playback (`Listen` button) for accessibility.
- *Speaker Notes:* Highlight how plain-language summaries plus voice output make leaflets accessible to everyone.

## Slide 5: System Architecture (RAG Pipeline)
- **Offline Indexing:** `ingest.py` → `chunk.py` (60 words, 15 overlap) → `embed_index.py` (FAISS `IndexFlatIP`).
- **Online Query:** `safety.py` → query embedding → cosine retrieval → `generate.py` (Gemini Flash) → `highlight.py`.
- *Speaker Notes:* Walk left-to-right through the Mermaid diagram; explain why RAG beats fine-tuning here (instant document updates, zero training cost, exact citations).

## Slide 6: Free & Open Tech Stack
- **Python 3.10+** & **Streamlit** (UI + Light/Dark theme + Upload).
- **Sentence-Transformers (`all-MiniLM-L6-v2`)** + **FAISS (`IndexFlatIP`)** for 0–1 cosine search.
- **Google Gemini Flash API** (free tier) + **pdfplumber** + **gTTS**.
- *Speaker Notes:* Point out that no LangChain and no paid APIs/GPUs are needed—pure, readable Python.

## Slide 7: Live Demo — Home & Grounded Answer with Highlight
- **Screenshots needed:** `01_home.png` and `02_normal_answer_with_sources_and_highlight.png`
- Starter questions on clean teal home screen (`01_home`).
- Green confidence badge, short grounded answer, and `<mark>` highlighted sentence (`02`).
- *Speaker Notes:* Show how a user can click one starter question and verify the exact sentence from the leaflet.

## Slide 8: Live Demo — Safety Guardrails in Action
- **Screenshots needed:** `03_not_in_documents.png`, `04_emergency.png`, and `05_no_diagnosis.png`
- Abstention when confidence `< 0.35` (`"I could not find this in the provided documents."`).
- Immediate `112` emergency alert before retrieval (`04`) and no-diagnosis refusal (`05`).
- *Speaker Notes:* Stress that safety checks run *before* document search so emergencies never wait on an LLM.

## Slide 9: Live Demo — Accessibility, Dark Mode & Upload
- **Screenshots needed:** `06_listen_button.png`, `07_dark_mode.png`, and `08_upload_and_rebuild.png`
- One-click `gTTS` MP3 audio player (`06`) and accessible Dark Mode (`07`).
- Upload a new `.txt`/`.pdf` in the sidebar and rebuild FAISS instantly (`08`).
- *Speaker Notes:* Demonstrate how adding a new guideline updates the bot immediately without retraining.

## Slide 10: Safety & Explainability Design
- **4 Safety Layers:** Emergency/Self-harm intercept, Off-topic filter, No-diagnosis/No-dosing rules, Prompt-injection fencing.
- **Explainability:** File name + chunk confidence + exact-sentence `<mark>` similarity.
- *Speaker Notes:* Connect these directly to Responsible AI principles: transparency, abstention, and human-in-the-loop oversight.

## Slide 11: Evaluation Results
- **Screenshot needed:** `10_evaluation_summary.png` (and optional `09_index_build_terminal.png`)
- Evaluated on 20 structured queries (`test_questions.csv`): 12 in-scope, 3 off-topic, 2 emergency, 2 diagnosis, 1 dosing.
- Report Retrieval Hit Rate, Refusal Accuracy per category, Average Confidence, and Latency.
- *Speaker Notes:* Show the printed evaluation table from `evaluate.py` and explain what each metric proves.

## Slide 12: Limitations, Future Work & Conclusion
- **Limitations:** Text-only PDFs (no OCR yet), limited to documents inside `data/`.
- **Future Work:** OCR for scanned leaflets, regional Indian language support, inline citation checks.
- **Conclusion:** MedQuery proves small, free-tier RAG systems can be safe, explainable, and verifiable.
- *Speaker Notes:* Thank Dr. Pranshu Mandal and the panel, and invite questions.
