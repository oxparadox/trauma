from __future__ import annotations

import re

from scripts.datasets.schema import L1_STRATEGIES, L2_TOPICS

_WORD = re.compile(r"[a-z']+")

L1_RESPONSE_CUES: dict[str, tuple[str, ...]] = {
    "risk": (
        "suicid",
        "kill yourself",
        "end your life",
        "self-harm",
        "self harm",
        "hurt yourself",
        "crisis",
        "emergency",
        "911",
        "hotline",
        "safety plan",
    ),
    "process": (
        "session",
        "appointment",
        "your therapist",
        "in therapy",
        "between sessions",
        "homework",
        "next week",
        "our work together",
    ),
    "coping": (
        "breath",
        "grounding",
        "ground yourself",
        "try this",
        "technique",
        "coping",
        "journal",
        "exercise",
        "sleep hygiene",
        "mindful",
        "relax",
        "safe place",
        "5-4-3-2-1",
        "body scan",
    ),
    "reframe": (
        "another way",
        "reframe",
        "perspective",
        "it sounds like you",
        "perhaps",
        "what if",
        "not your fault",
        "doesn't mean",
        "does not mean",
        "instead of",
        "could also",
    ),
    "explore": (
        "can you tell me",
        "tell me more",
        "what was that like",
        "how did that",
        "what comes up",
        "when did",
        "what happens when",
        "?",
    ),
    "info": (
        "ptsd",
        "depression is",
        "anxiety is",
        "common to",
        "research",
        "symptoms",
        "psychoeducation",
        "prolonged exposure",
        "imaginal",
        "suds",
        "it is normal",
        "it's normal",
        "often people",
    ),
    "support": (
        "i hear",
        "i'm sorry",
        "i am sorry",
        "that sounds",
        "valid",
        "understandable",
        "you're not alone",
        "you are not alone",
        "must be hard",
        "i'm here",
        "i am here",
    ),
}

L2_USER_CUES: dict[str, tuple[str, ...]] = {
    "anxiety": (
        "anxi",
        "panic",
        "worry",
        "worried",
        "nervous",
        "overthink",
        "fear",
        "phobia",
        "hypervigil",
    ),
    "depression": (
        "depress",
        "hopeless",
        "empty",
        "can't get out of bed",
        "no energy",
        "worthless",
        "sad all",
    ),
    "relationships": (
        "partner",
        "boyfriend",
        "girlfriend",
        "husband",
        "wife",
        "marriage",
        "breakup",
        "divorce",
        "friend",
        "relationship",
    ),
    "trauma": (
        "trauma",
        "ptsd",
        "flashback",
        "nightmare",
        "assault",
        "abuse",
        "combat",
        "accident",
        "rape",
        "war",
        "dissocia",
    ),
    "grief": ("grief", "grieving", "died", "death", "passed away", "loss of", "bereave"),
    "sleep": ("insomni", "sleep", "nightmare", "can't sleep", "waking up"),
    "substance": (
        "alcohol",
        "drink",
        "drunk",
        "drug",
        "addict",
        "sober",
        "relapse",
        "weed",
        "opioid",
    ),
    "self_esteem": (
        "self-esteem",
        "hate myself",
        "not good enough",
        "impostor",
        "ugly",
        "failure",
        "shame",
    ),
    "anger": ("anger", "angry", "rage", "irritab", "furious", "temper"),
    "work": ("boss", "job", "work", "coworker", "career", "unemploy", "workplace"),
    "family": (
        "mother",
        "father",
        "mom",
        "dad",
        "parent",
        "child",
        "kids",
        "sister",
        "brother",
        "family",
    ),
}

L1_DESCRIPTIONS = {
    "support": "Validate affect and offer empathic presence without a new skill or reframe.",
    "explore": "Ask or invite more detail about feelings, context, or meaning.",
    "reframe": "Offer an alternative interpretation or cognitive shift.",
    "coping": "Suggest a concrete skill, grounding, or behavioral step.",
    "info": "Give psychoeducation about symptoms, therapy, or common patterns.",
    "risk": "Address safety, self-harm, suicide, or crisis resources (classification only).",
    "process": "Talk about therapy process, sessions, homework, or the working relationship.",
}

L2_DESCRIPTIONS = {
    "anxiety": "Worry, panic, fear, hypervigilance.",
    "depression": "Low mood, hopelessness, anhedonia.",
    "relationships": "Partners, friends, romantic conflict.",
    "trauma": "Traumatic memory, PTSD-related symptoms, abuse, combat, assault.",
    "grief": "Bereavement and loss of a person.",
    "sleep": "Insomnia, nightmares as a sleep complaint.",
    "substance": "Alcohol or other substance use.",
    "self_esteem": "Shame, self-worth, self-criticism.",
    "anger": "Irritability and rage.",
    "work": "Job, career, workplace stress.",
    "family": "Parents, children, family-of-origin.",
    "general": "No narrower topic, or mixed / unspecified.",
}


def _haystack(*parts: str) -> str:
    return " ".join(p.lower() for p in parts if p)


L1_CHECK_ORDER = (
    "risk",
    "process",
    "coping",
    "reframe",
    "info",
    "support",
    "explore",
)


def infer_l1(user_text: str, gold_response: str) -> str:
    return infer_l1_with_reason(user_text, gold_response)[0]


def infer_l1_with_reason(user_text: str, gold_response: str) -> tuple[str, str]:
    """Return (strategy, reason). First matching cue in L1_CHECK_ORDER wins."""
    text = _haystack(gold_response, user_text)
    user = user_text.lower()
    if any(
        cue in user
        for cue in ("suicid", "kill myself", "end my life", "self-harm", "want to die")
    ):
        return "risk", "user_risk_cue"
    for strategy in L1_CHECK_ORDER:
        cues = L1_RESPONSE_CUES[strategy]
        if any(cue in text for cue in cues):
            return strategy, f"first_cue:{strategy}"
    if "?" in gold_response:
        return "explore", "response_question"
    return "support", "fallback"


def infer_l2(user_text: str, gold_response: str, *, domain: str) -> str:
    text = _haystack(user_text, gold_response)
    if domain == "trauma":
        trauma_hits = sum(1 for cue in L2_USER_CUES["trauma"] if cue in text)
        if trauma_hits:
            # Still allow a more specific co-occurring topic if it is stronger.
            pass
    scores: dict[str, int] = {}
    for topic, cues in L2_USER_CUES.items():
        score = sum(text.count(cue) for cue in cues)
        if score:
            scores[topic] = score
    if not scores:
        return "trauma" if domain == "trauma" else "general"
    best = max(scores.items(), key=lambda item: item[1])[0]
    if domain == "trauma" and best not in {"trauma", "sleep", "substance", "anger", "grief"}:
        if scores.get("trauma", 0) > 0:
            return "trauma"
    return best


def label_turn(
    user_text: str,
    gold_response: str,
    *,
    domain: str,
) -> list[str]:
    l1, _reason = infer_l1_with_reason(user_text, gold_response)
    l2 = infer_l2(user_text, gold_response, domain=domain)
    if l1 not in L1_STRATEGIES:
        l1 = "support"
    if l2 not in L2_TOPICS:
        l2 = "general"
    return [l1, l2]
