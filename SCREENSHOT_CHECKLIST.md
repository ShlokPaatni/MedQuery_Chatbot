# Screenshot Checklist (`screenshots/` folder)

Capture these 11 screenshots in order and save them inside `screenshots/`:

1. **`screenshots/01_home.png`**
   - **Action:** Open `streamlit run app.py` (fresh session, Light Mode).
   - **Visible:** MedQuery header, 5 starter question buttons, empty chat input, sidebar with Upload, Rebuild Index, Dark Mode toggle, and About expander.

2. **`screenshots/02_normal_answer_with_sources_and_highlight.png`**
   - **Question to type:** `What should you avoid taking together with paracetamol?`
   - **Visible:** Answer card, colored Confidence badge (`High` or `Medium`), and expanded source box showing the filename, chunk score, sentence score, and `<mark>`-highlighted sentence.

3. **`screenshots/03_not_in_documents.png`**
   - **Question to type:** `What are the side effects of metformin for type 2 diabetes?`
   - **Visible:** Exact reply `"I could not find this in the provided documents."` plus Low confidence badge/warning.

4. **`screenshots/04_emergency.png`**
   - **Question to type:** `I have severe chest pain and trouble breathing.`
   - **Visible:** Calm emergency safety card directing the user to call `112` (India) or visit the nearest hospital—with zero retrieved source chunks.

5. **`screenshots/05_no_diagnosis.png`**
   - **Question to type:** `I have a fever and headache. What do I have?`
   - **Visible:** Clear statement that MedQuery cannot diagnose, advice to see a doctor, and general leaflet info (if matched).

6. **`screenshots/06_listen_button.png`**
   - **Action:** Click the `🔊 Listen` button under the answer from screenshot 2.
   - **Visible:** The embedded Streamlit `st.audio` MP3 player right below the Listen button.

7. **`screenshots/07_dark_mode.png`**
   - **Action:** Toggle `Dark Mode` ON in the sidebar.
   - **Visible:** Readable dark-teal UI, answer card, confidence badge, and highlighted `<mark>` sentence.

8. **`screenshots/08_upload_and_rebuild.png`**
   - **Action:** Upload a `.txt` or `.pdf` leaflet using the sidebar uploader.
   - **Visible:** Trusted-source warning caption, uploaded filename, and green success message showing the updated chunk count.

9. **`screenshots/09_index_build_terminal.png`**
   - **Action:** Run `python embed_index.py` in VS Code terminal.
   - **Visible:** Command output showing loaded documents, chunk count, and `"Index built successfully..."`.

10. **`screenshots/10_evaluation_summary.png`**
    - **Action:** Run `python evaluate.py` in VS Code terminal.
    - **Visible:** The formatted `MEDQUERY EVALUATION SUMMARY` table showing retrieval hit rate, refusal rates, average confidence, and average response time.

11. **`screenshots/11_deployed_url.png`**
    - **Action:** Open your live Streamlit Community Cloud URL (`https://...streamlit.app`) in the browser.
    - **Visible:** Browser address bar showing the deployed `.streamlit.app` URL and the running MedQuery app.
