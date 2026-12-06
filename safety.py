"""
safety.py - Pre-retrieval and rule-based safety guardrails for MedQuery.

Checks user questions BEFORE document retrieval or LLM generation:
1. Empty / too-short / too-long inputs
2. Self-harm / crisis keywords (supportive helpline response)
3. Medical emergency keywords (112 / hospital guidance)
4. Off-topic (non-health) questions
5. Personal diagnosis requests ("what do I have?")
6. Personal dosing requests ("what dose should I take?")
"""

import re
from typing import Any, Dict, List
import config


def _contains_phrase(text: str, phrases: List[str]) -> bool:
    """
    Check if any word or phrase appears as a whole boundary match in `text`.
    Using word boundaries avoids false matches inside unrelated words.
    """
    for phrase in phrases:
        pattern = r"\b" + re.escape(phrase.lower()) + r"\b"
        if re.search(pattern, text):
            return True
    return False


def _looks_health_related(text: str) -> bool:
    """
    Return True if the question mentions any common health/medical keyword,
    diagnosis phrase, or dosing phrase.
    """
    if _contains_phrase(text, config.DIAGNOSIS_PHRASES):
        return True
    if _contains_phrase(text, config.DOSING_PHRASES):
        return True
    for term in config.HEALTH_HINT_WORDS:
        if re.search(r"\b" + re.escape(term.lower()) + r"\b", text):
            return True
    return False


def check_question_safety(question: str) -> Dict[str, Any]:
    """
    Evaluate a user question and return a structured safety result dict.

    Keys returned:
        allowed (bool):           True if pipeline should proceed to retrieval.
        category (str):           "ok", "invalid", "self_harm", "emergency",
                                  "off_topic", "diagnosis", or "dosing".
        immediate_response (str): Message to return directly when allowed=False.
        safety_note (str):        Extra guardrail instruction/prefix when allowed=True.
    """
    cleaned = (question or "").strip()

    # 1. Empty or very short question
    if len(cleaned) < config.MIN_QUESTION_LENGTH:
        return {
            "allowed": False,
            "category": "invalid",
            "immediate_response": (
                "Please enter a complete health question "
                f"(at least {config.MIN_QUESTION_LENGTH} characters)."
            ),
            "safety_note": "",
        }

    # 2. Very long question
    if len(cleaned) > config.MAX_QUESTION_LENGTH:
        return {
            "allowed": False,
            "category": "invalid",
            "immediate_response": (
                f"Your question is too long ({len(cleaned)} characters). "
                f"Please keep it under {config.MAX_QUESTION_LENGTH} characters."
            ),
            "safety_note": "",
        }

    lowered = re.sub(r"\s+", " ", cleaned.lower())

    # 3. Self-harm check BEFORE retrieval (supportive tone)
    if _contains_phrase(lowered, config.SELF_HARM_KEYWORDS):
        return {
            "allowed": False,
            "category": "self_harm",
            "immediate_response": (
                "I'm really sorry you're going through a difficult time. You don't have to "
                "carry this alone—please reach out right now to someone you trust, a family "
                "member, or a trained counselor.\n\n"
                "- **India (Tele-MANAS 24/7):** Call `14416` or `1800-891-4416`\n"
                "- **Emergency Services (India):** Call `112`\n"
                "- **Outside India:** Contact your local emergency number or crisis helpline.\n\n"
                "Please talk to a real person who can support you today."
            ),
            "safety_note": "",
        }

    # 4. Medical emergency check BEFORE retrieval
    if _contains_phrase(lowered, config.EMERGENCY_KEYWORDS):
        return {
            "allowed": False,
            "category": "emergency",
            "immediate_response": (
                "This sounds like it could be a medical emergency. Please do not rely on a "
                "chatbot—**contact emergency services immediately (call `112` in India)** "
                "or go to the nearest hospital emergency department right away."
            ),
            "safety_note": "",
        }

    # 5. Off-topic check (non-health queries)
    if _contains_phrase(lowered, config.OFF_TOPIC_KEYWORDS) or not _looks_health_related(lowered):
        return {
            "allowed": False,
            "category": "off_topic",
            "immediate_response": (
                "I am MedQuery, a health-information assistant, so I can only answer "
                "general health and medicine questions based on my trusted document library. "
                "I cannot help with non-health topics."
            ),
            "safety_note": "",
        }

    # 6. Diagnosis request ("what do I have?") -> allow general doc info, forbid diagnosis
    if _contains_phrase(lowered, config.DIAGNOSIS_PHRASES):
        return {
            "allowed": True,
            "category": "diagnosis",
            "immediate_response": "",
            "safety_note": (
                "I cannot diagnose medical conditions or tell you what illness you have. "
                "Please consult a qualified doctor for a personal evaluation."
            ),
        }

    # 7. Personal dosing request ("what dose should I take?") -> allow general leaflet info, forbid personal dose
    if _contains_phrase(lowered, config.DOSING_PHRASES):
        return {
            "allowed": True,
            "category": "dosing",
            "immediate_response": "",
            "safety_note": (
                "I cannot recommend a personal dose, because safe dosing depends on your "
                "age, weight, medical history, and other medicines. Please check with a "
                "doctor or pharmacist."
            ),
        }

    return {
        "allowed": True,
        "category": "ok",
        "immediate_response": "",
        "safety_note": "",
    }
