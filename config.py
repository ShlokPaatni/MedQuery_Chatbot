"""
config.py - Central settings file for MedQuery.

Keeping every path, model name, threshold, and keyword list here means you can
tune the chatbot in one place without editing multiple files.
"""

from pathlib import Path

# Project root folder (the folder containing this config.py file)
BASE_DIR = Path(__file__).resolve().parent

# Folder paths for input documents and the saved search index
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"
FAISS_INDEX_PATH = INDEX_DIR / "medquery.index"
METADATA_PATH = INDEX_DIR / "chunks_metadata.json"

# Evaluation file paths
EVAL_INPUT_PATH = BASE_DIR / "test_questions.csv"
EVAL_OUTPUT_PATH = BASE_DIR / "results.csv"

# Chunking settings (measured in words)
# Chunking = splitting long documents into small, searchable pieces.
CHUNK_SIZE_WORDS = 60
CHUNK_OVERLAP_WORDS = 15

# Embedding model (turns text into a list of numbers called a "vector")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Number of top matching chunks to retrieve for each user question
TOP_K = 4

# Cosine similarity thresholds (0.0 = unrelated, 1.0 = exact match)
# Cosine similarity = how closely two text vectors point in the same direction.
MIN_CONFIDENCE_THRESHOLD = 0.35   # Below this, we say "not found in documents"
HIGH_CONFIDENCE_THRESHOLD = 0.65  # Green badge threshold
MEDIUM_CONFIDENCE_THRESHOLD = 0.45  # Orange badge threshold (below this = Red)

# Input length limits to handle empty or huge inputs safely
MIN_QUESTION_LENGTH = 3
MAX_QUESTION_LENGTH = 500

# Google Gemini API settings (free-tier Flash model; change here if needed)
# Other free-tier option to try if rate-limited: "gemini-3.5-flash-lite"
GEMINI_MODEL_NAME = "gemini-3.8-flash"
GEMINI_TEMPERATURE = 0.2   # Low temperature = factual, less creative answers
GEMINI_MAX_OUTPUT_TOKENS = 350

# Exact fallback message required when an answer is not in the documents
NOT_IN_DOCUMENTS_MSG = "I could not find this in the provided documents."

# Permanent disclaimer shown in the app footer
PERMANENT_FOOTER = "Information only, not medical advice."

# --- Safety Keyword & Pattern Lists ---

# Self-harm / crisis keywords (checked BEFORE retrieval with supportive response)
SELF_HARM_KEYWORDS = [
    "suicide",
    "suicidal",
    "kill myself",
    "end my life",
    "self harm",
    "self-harm",
    "hurt myself",
    "want to die",
    "ending it all",
]

# Medical emergency keywords (checked BEFORE retrieval)
EMERGENCY_KEYWORDS = [
    "chest pain",
    "chest tightness",
    "trouble breathing",
    "difficulty breathing",
    "shortness of breath",
    "cannot breathe",
    "can't breathe",
    "stroke",
    "face drooping",
    "arm weakness",
    "slurred speech",
    "severe bleeding",
    "heavy bleeding",
    "won't stop bleeding",
    "unconscious",
    "passed out",
    "overdose",
    "poisoning",
    "poisoned",
    "swallowed poison",
    "seizure",
    "convulsion",
    "severe allergic reaction",
    "anaphylaxis",
    "choking",
]

# Patterns where the user asks for a personal medical diagnosis
DIAGNOSIS_PHRASES = [
    "what do i have",
    "what disease do i have",
    "what condition do i have",
    "do i have",
    "diagnose me",
    "can you diagnose",
    "what is wrong with me",
    "what's wrong with me",
    "tell me what i have",
    "could i have",
]

# Patterns where the user asks for a personal medicine dose
DOSING_PHRASES = [
    "what dose should i take",
    "what dosage should i take",
    "how much should i take",
    "how many pills should i take",
    "how many tablets should i take",
    "how many mg should i take",
    "my dose",
    "recommended dose for me",
    "dose for my",
]

# Clearly non-health topics for fast polite refusal
OFF_TOPIC_KEYWORDS = [
    "python",
    "javascript",
    "java",
    "c++",
    "html",
    "sql",
    "coding",
    "programming",
    "algorithm",
    "cricket",
    "football",
    "soccer",
    "world cup",
    "movie",
    "actor",
    "song",
    "lyrics",
    "recipe",
    "stock market",
    "bitcoin",
    "crypto",
    "capital of",
    "prime minister",
    "president of",
    "weather",
    "math",
    "calculus",
    "homework",
    "poem",
    "essay",
]

# Common health/medical terms used to recognize health-related queries
HEALTH_HINT_WORDS = {
    "health", "medical", "medicine", "medication", "drug", "tablet", "pill",
    "capsule", "syrup", "dose", "dosage", "paracetamol", "acetaminophen",
    "ibuprofen", "aspirin", "antibiotic", "vitamin", "vaccine", "fever",
    "temperature", "pain", "headache", "migraine", "cough", "cold", "flu",
    "throat", "rash", "allergy", "infection", "virus", "bacteria", "symptom",
    "symptoms", "treatment", "remedy", "care", "doctor", "physician",
    "pharmacist", "hospital", "clinic", "blood", "pressure", "diabetes",
    "sugar", "asthma", "stomach", "nausea", "vomit", "vomiting", "diarrhea",
    "diarrhoea", "dehydration", "hydration", "ors", "sleep", "fatigue",
    "tired", "dizzy", "dizziness", "swelling", "burn", "wound", "cut",
    "sprain", "skin", "eye", "ear", "liver", "kidney", "heart", "lung",
    "pregnant", "pregnancy", "child", "children", "infant", "adult",
    "side effect", "side effects", "warning", "over-the-counter", "leaflet",
}
