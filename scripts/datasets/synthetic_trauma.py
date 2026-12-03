"""Schema-compatible synthetic trauma dialogues when HF TIDE/TVT are gated.

These are templates for pipeline debugging, not the published TIDE/TVT files.
Set HF_TOKEN with accepted Hub access to load the real datasets instead.
"""

from __future__ import annotations

from scripts.datasets.labels import label_turn
from scripts.datasets.schema import DialogueTurn, PE_STAGE_BY_CODE

_TRAUMA_TYPES = (
    "car accident",
    "childhood bullying",
    "combat",
    "natural disaster",
    "medical trauma",
    "loss of a loved one",
    "workplace violence",
    "domestic abuse",
)

_BEHAVIORS = (
    "flashbacks",
    "nightmares",
    "avoidance",
    "hypervigilance",
    "dissociation",
    "self-blame",
)

_USER_TEMPLATES = (
    "I still get {behavior} after the {trauma}. I do not know how to talk about it.",
    "Even years later the {trauma} shows up as {behavior}. I feel stuck.",
    "I keep avoiding reminders of the {trauma}. The {behavior} is getting worse.",
    "During the {trauma} I thought I would not make it. Now I have {behavior} at night.",
    "I drink sometimes after {behavior} from the {trauma}. I know it is not helping.",
)

_BOT_TEMPLATES = (
    "Those {behavior} after a {trauma} are a known trauma response. Your feelings are valid. What happens in your body when a reminder shows up?",
    "It makes sense that {behavior} continues after the {trauma}. Would it help to name one safe-enough detail of the present moment?",
    "Avoidance often protects you short-term and keeps the {trauma} stuck. A small grounding step can sit alongside talking about it.",
    "Nighttime {behavior} after {trauma} is common. Monitoring distress without judging it can be a first PE-style step.",
    "Recognizing that substances do not resolve {behavior} matters. Safety and support come before processing the {trauma}.",
)

_PE_USER = {
    "P5": "I am scared to start imaginal exposure about the {trauma}.",
    "P6": "My SUDS jumped when I described the {trauma}. I do not know if that is ok.",
    "P7": "I want to stop in the middle of the memory of the {trauma}.",
    "P8": "When I stay with the {trauma} I feel {behavior} and shame.",
    "P10": "Going through the whole {trauma} memory feels like too much.",
    "P11": "After telling the {trauma} I keep thinking it was my fault.",
}

_PE_BOT = {
    "P5": "Orientation first: imaginal exposure revisits the {trauma} in a structured way, not to re-live it without support. We can pause.",
    "P6": "SUDS going up is expected in this phase. Track the number; it is information, not failure.",
    "P7": "Staying a bit longer with a tolerable slice of the {trauma} memory is the work. You can use a grounding cue and continue.",
    "P8": "What thought sits under the {behavior}? Naming it is part of eliciting thoughts and feelings.",
    "P10": "Full imaginal is paced. Stay with the memory in present tense only as far as we planned.",
    "P11": "Processing after exposure looks at the meaning you attached to the {trauma}, including self-blame, without rushing a reframe.",
}


def _hash_split(key: str) -> str:
    import hashlib

    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "val"
    return "train"


def generate_tide_like(n_personas: int = 200, n_dialogues: int = 8) -> list[DialogueTurn]:
    rows: list[DialogueTurn] = []
    for persona in range(1, n_personas + 1):
        trauma = _TRAUMA_TYPES[persona % len(_TRAUMA_TYPES)]
        behavior = _BEHAVIORS[persona % len(_BEHAVIORS)]
        persona_id = str(persona)
        dialogue_id = f"tide-{persona_id}"
        split = _hash_split(f"tide:{persona_id}")
        for turn in range(n_dialogues):
            user = _USER_TEMPLATES[turn % len(_USER_TEMPLATES)].format(
                trauma=trauma, behavior=behavior
            )
            bot = _BOT_TEMPLATES[turn % len(_BOT_TEMPLATES)].format(
                trauma=trauma, behavior=behavior
            )
            labels = label_turn(user, bot, domain="trauma")
            rows.append(
                DialogueTurn(
                    source="tide",
                    split=split,
                    domain="trauma",
                    dialogue_id=dialogue_id,
                    turn_id=turn,
                    user_text=user,
                    gold_response=bot,
                    synthetic=True,
                    persona_id=persona_id,
                    therapy_stage=None,
                    labels=labels,
                    extra={"placeholder": True, "trauma_type": trauma},
                )
            )
    return rows


def generate_tvt_like(n_clients: int = 80) -> list[DialogueTurn]:
    rows: list[DialogueTurn] = []
    for client in range(1, n_clients + 1):
        trauma = _TRAUMA_TYPES[client % len(_TRAUMA_TYPES)]
        behavior = _BEHAVIORS[client % len(_BEHAVIORS)]
        for code, stage in PE_STAGE_BY_CODE.items():
            persona_id = f"{client}_{code}"
            dialogue_id = f"tvt-{persona_id}"
            split = _hash_split(f"tvt:{client}")
            user = _PE_USER[code].format(trauma=trauma, behavior=behavior)
            bot = _PE_BOT[code].format(trauma=trauma, behavior=behavior)
            labels = label_turn(user, bot, domain="trauma")
            rows.append(
                DialogueTurn(
                    source="tvt",
                    split=split,
                    domain="trauma",
                    dialogue_id=dialogue_id,
                    turn_id=0,
                    user_text=user,
                    gold_response=bot,
                    synthetic=True,
                    persona_id=persona_id,
                    therapy_stage=stage,
                    labels=labels,
                    extra={"placeholder": True, "pe_code": code},
                )
            )
    return rows
