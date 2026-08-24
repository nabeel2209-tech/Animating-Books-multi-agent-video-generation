"""Speech duration estimation and frame arithmetic.

The Director needs a duration budget before any audio exists, and the animatic
tier needs one when speech has not been rendered yet. These estimates are only
ever provisional: once a line is spoken, the *measured* duration replaces the
estimate, and the shot is cut to the measurement.
"""

from __future__ import annotations

import re
from math import ceil

_WORD = re.compile(r"[A-Za-z']+")
_VOWELS = "aeiouy"

# Conversational delivery sits near five syllables a second; narration is a
# little slower. Pauses are added separately from punctuation.
SECONDS_PER_SYLLABLE = 0.20
PAUSE_COMMA = 0.15
PAUSE_SENTENCE = 0.35
PAUSE_DASH = 0.20
MIN_DURATION = 0.40


def count_syllables(word: str) -> int:
    """Vowel-group heuristic. Wrong on edge cases, right on aggregate."""
    word = word.lower().strip("'")
    if not word:
        return 0
    groups = 0
    previous_was_vowel = False
    for char in word:
        is_vowel = char in _VOWELS
        if is_vowel and not previous_was_vowel:
            groups += 1
        previous_was_vowel = is_vowel
    if word.endswith("e") and groups > 1 and not word.endswith(("le", "ee", "ye")):
        groups -= 1
    return max(1, groups)


def estimate_duration(text: str, *, speed: float = 1.0, emphasis: float = 1.0) -> float:
    """Provisional seconds for a line of speech.

    `emphasis` widens for heavier emotional delivery -- a grieving line is not
    read at the pace of an aside.
    """
    if not text.strip():
        return MIN_DURATION
    syllables = sum(count_syllables(word) for word in _WORD.findall(text))
    spoken = syllables * SECONDS_PER_SYLLABLE
    pauses = (
        text.count(",") * PAUSE_COMMA
        + len(re.findall(r"[.!?;:]", text)) * PAUSE_SENTENCE
        + len(re.findall(r"--|—", text)) * PAUSE_DASH
    )
    total = (spoken * emphasis + pauses) / max(speed, 0.1)
    return max(MIN_DURATION, round(total, 3))


def frames_for(duration_s: float, fps: int) -> int:
    """Whole frames covering a duration. A clip is never short of its audio."""
    return max(1, ceil(duration_s * fps))


def duration_for_frames(frames: int, fps: int) -> float:
    """Exact seconds for a frame count.

    Deliberately unrounded: 1/24s has no short decimal form, and rounding here
    is what lets per-shot error accumulate into visible subtitle drift.
    """
    return frames / fps


def emphasis_for(intensity: float) -> float:
    """Map a line's intensity onto a delivery-pace multiplier."""
    return 0.92 + 0.28 * max(0.0, min(1.0, intensity))
