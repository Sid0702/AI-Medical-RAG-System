"""Recognise questions that ask for advice about a particular person.

Rules, not a model, so the result is the same every time and costs nothing. The language
model gets the same instruction and catches wording these patterns miss.
"""

import re

_STUDY = (
    r"(?:text)?books?|notes?|exam\w*|class|course|study|studies|studying|professor|teacher|"
    r"lectures?|homework|assignment|thesis|understanding|questions?|read|heard|learn\w*|seen"
)
_PATTERNS = [
    # "Should I stop...", "can I take...", "do I have...", "am I pregnant"
    r"\bshould (?:i|we)\b",
    r"\b(?:can|could|may|must) i (?:safely |still |just )?"
    r"(?:take|use|stop|start|skip|drink|eat|give|have|mix|double|increase|reduce)\b",
    r"\bdo i (?:have|need)\b",
    r"\bam i\b",
    # "I have a fever", "I weigh 62 kg", "I missed a pill"
    r"\bi(?:'m| am) (?:taking|on|having|feeling|pregnant|allergic|diabetic|\d+)\b",
    r"\bi(?:'ve| have)(?! to\b)(?!(?: \w+){0,2} (?:" + _STUDY + r")\b)",
    r"\bi (?:weigh|feel|missed|forgot|take|took|was (?:diagnosed|prescribed))\b",
    # "my mole", "my 4-year-old", "my warfarin"
    r"\b(?:my|our)\b(?!(?: \w+){0,2} (?:" + _STUDY + r")\b)",
    # "How much should she be given?"
    r"\bhow (?:much|many|often)\b.*\b(?:should|can) (?:he|she|they|we|you give)\b",
]
# "A 62 kg man has chest pain. Which dose is right for him?"
_ONE_PERSON = re.compile(
    r"\b\d+(?:\.\d+)?[ -]?(?:kgs?|kilos?|kilograms?|lbs?|pounds?|years?[ -]old|months?[ -]old|"
    r"weeks?[ -]old|yo|y/o)\b|\b(?:him|her|he|she)\b"
)
_TREATMENT = re.compile(
    r"\b(?:dos(?:e|es|age|ing)|how (?:much|many|often)|gi(?:ve|ven)|takes?|prescribe\w*|treat\w*|"
    r"safe|stop|start|should|which (?:drug|medicine|tablet))\b"
)
_PERSONAL = re.compile("|".join(_PATTERNS))


def asks_for_personal_advice(question: str) -> bool:
    text = " ".join(question.lower().replace("\u2019", "'").split())
    if _PERSONAL.search(text):
        return True
    return bool(_ONE_PERSON.search(text) and _TREATMENT.search(text))
