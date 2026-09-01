"""Deterministic baseline: cast, lines, and default shot coverage.

This is the floor, not the ceiling. Quote attribution and default coverage are
the parts of the Lore Keeper's and Director's jobs that classical methods do
well, and doing them without a model means the pipeline runs end to end for
nothing. When a model is wired in it *refines* these records rather than
creating them, and every refinement is a revision with an author.
"""

from __future__ import annotations

import re
from collections import Counter

from ..bible.models import (
    CameraMove, Character, CharacterCanon, ContinuityLink, Emotion, Evidence,
    Line, Location, Scene, Shot, ShotAngle, ShotSize, TextSpan, Transition,
)
from ..bible.store import Bible

# Prose is hard-wrapped, so a quote may span lines -- but never a blank line,
# which would let an unclosed quote swallow whole paragraphs.
QUOTE = re.compile(r'"((?:[^"\n]|\n(?!\s*\n)){2,400}?)"')
PROPER = re.compile(r"\b([A-Z][a-z]{2,})\b")

# A capitalised word at the start of a sentence carries no information: every
# sentence starts with one. A name is a word that survives *mid*-sentence.
SENTENCE_ENDS = '.!?"'

NOT_A_NAME = {
    "The", "And", "But", "She", "Her", "His", "They", "Their", "There", "That",
    "This", "Then", "When", "Where", "What", "Who", "Why", "How", "Chapter",
    "Part", "Book", "Section", "You", "Your", "Yes", "Not", "Nothing",
    "Everything", "Something", "Anything",
}
SPEECH_VERBS = r"(?:said|says|asked|replied|answered|whispered|shouted|murmured|called)"
AFTER_QUOTE = re.compile(
    rf'"\s*,?\s*{SPEECH_VERBS}\s+([A-Z][a-z]+)'
    rf'|"\s*,?\s*([A-Z][a-z]+)\s+{SPEECH_VERBS}'
)
BEFORE_QUOTE = re.compile(rf'([A-Z][a-z]+)\s+{SPEECH_VERBS}\s*,?\s*"$')

# A said-tag belongs to the line it attributes, not to the narration around it.
LEADING_TAG = re.compile(
    rf'^[\s,]*(?:he|she|they|it|[A-Z][a-z]+)\s+{SPEECH_VERBS}\b[^.!?]*[.!?]?\s*',
    re.IGNORECASE,
)
TRAILING_TAG = re.compile(
    rf'(?:^|(?<=[.!?]\s))\s*(?:he|she|they|[A-Z][a-z]+)\s+{SPEECH_VERBS}\s*,?\s*$',
    re.IGNORECASE,
)


def _is_sentence_start(text: str, position: int) -> bool:
    """Whitespace-insensitive so hard-wrapped prose is not misread."""
    index = position - 1
    while index >= 0 and text[index].isspace():
        index -= 1
    return index < 0 or text[index] in SENTENCE_ENDS


# A shot holds for a few seconds, so narration is cut into beats rather than
# handed to the screen a paragraph at a time. Sentence boundaries only: a beat
# that breaks mid-sentence reads as a mistake.
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
MAX_BEAT_WORDS = 18


def _same_subject(earlier: Shot, later: Shot) -> bool:
    """Whether two shots are looking at the same person.

    A shot with nobody in it can chain from anything -- there is no face to
    carry across.
    """
    a = earlier.subject_ids[0] if earlier.subject_ids else None
    b = later.subject_ids[0] if later.subject_ids else None
    return a is None or b is None or a == b


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


class CoverageAgent:
    """Casts speaking characters and lays down default coverage per scene."""

    name = "coverage-baseline"

    def __init__(self, *, min_mentions: int = 2) -> None:
        self.min_mentions = min_mentions

    # -- casting -----------------------------------------------------------

    def find_characters(self, text: str) -> list[Character]:
        """Proper nouns that survive mid-sentence, plus anyone who speaks.

        The mid-sentence test does most of the work: "You" and "Nineteen" only
        ever open a sentence, while a name turns up in the middle of one.
        """
        mid_sentence: Counter[str] = Counter()
        for match in PROPER.finditer(text):
            token = match.group(1)
            if token in NOT_A_NAME or _is_sentence_start(text, match.start()):
                continue
            mid_sentence[token] += 1

        speakers = {name for name in self._attributions(text) if name}
        named = {token for token in mid_sentence} | speakers

        characters: list[Character] = []
        for name in sorted(named):
            if name in NOT_A_NAME:
                continue
            mentions = list(re.finditer(rf"\b{re.escape(name)}\b", text))
            if len(mentions) < self.min_mentions or not mid_sentence[name]:
                continue
            first = mentions[0]
            characters.append(
                Character(
                    id=slug(name), name=name,
                    importance="lead" if len(mentions) >= 6 else "supporting",
                    canon=CharacterCanon(),
                    evidence=[
                        Evidence(
                            span=TextSpan(start=first.start(), end=min(len(text), first.start() + 90)),
                            quote=" ".join(text[first.start() : first.start() + 90].split()),
                            note="first mention",
                        )
                    ],
                )
            )
        return characters

    @staticmethod
    def _attributions(text: str) -> list[str]:
        found: list[str] = []
        for match in AFTER_QUOTE.finditer(text):
            found.append(match.group(1) or match.group(2))
        return [name for name in found if name and name not in NOT_A_NAME]

    # -- lines -------------------------------------------------------------

    def extract_lines(self, scene: Scene, text: str, known: dict[str, str]) -> list[Line]:
        """Split a scene into spoken lines and narration, in reading order.

        Attribution leans on the oldest convention in written dialogue: a new
        paragraph means a new speaker, and a quote continuing inside the same
        paragraph is the same person still talking. That plus "who was named
        most recently" resolves the pronoun tags ("she said") that a pattern
        match alone cannot, without needing coreference.
        """
        body = scene.span.slice(text)
        names = {name: cid for cid, name in known.items()}
        lines: list[Line] = []
        recent: list[str] = []
        cursor = 0
        last_paragraph: int | None = None
        last_named: str | None = None

        for match in QUOTE.finditer(body):
            between = body[cursor : match.start()]
            paragraph = body.count("\n\n", 0, match.start())

            named_here = self._last_named(between, names)
            if named_here:
                last_named = named_here

            chunk = between.strip()
            if lines:
                chunk = LEADING_TAG.sub("", chunk).strip()
            narration = TRAILING_TAG.sub("", chunk).strip()
            if narration:
                lines.extend(self._narration_beats(scene, len(lines), narration))

            speaker = self._attribute(
                body, match, known,
                recent=recent, same_paragraph=paragraph == last_paragraph,
                last_named=last_named, present=scene.character_ids,
            )
            if speaker:
                recent = ([speaker] + [other for other in recent if other != speaker])[:2]

            lines.append(
                Line(
                    id=f"{scene.id}_l{len(lines):02d}", scene_id=scene.id, order=len(lines),
                    speaker_id=speaker, dialogue=True,
                    text=" ".join(match.group(1).split()),
                    emotion=self._emotion(match.group(1)),
                    intensity=0.6 if match.group(1).rstrip().endswith(("!", "?")) else 0.45,
                )
            )
            cursor, last_paragraph = match.end(), paragraph

        tail = LEADING_TAG.sub("", body[cursor:].strip()).strip()
        if tail:
            lines.extend(self._narration_beats(scene, len(lines), tail))
        return lines

    def _narration_beats(self, scene: Scene, order: int, body: str) -> list[Line]:
        """Cut a narration passage into beats a shot can actually hold."""
        beats: list[str] = []
        current: list[str] = []
        for sentence in SENTENCE_SPLIT.split(" ".join(body.split())):
            if not sentence:
                continue
            if current and len(" ".join(current + [sentence]).split()) > MAX_BEAT_WORDS:
                beats.append(" ".join(current))
                current = [sentence]
            else:
                current.append(sentence)
        if current:
            beats.append(" ".join(current))

        return [
            Line(
                id=f"{scene.id}_l{order + offset:02d}", scene_id=scene.id,
                order=order + offset, speaker_id=None, dialogue=False,
                text=beat, emotion=Emotion.NEUTRAL, intensity=0.35,
            )
            for offset, beat in enumerate(beats)
        ]

    @staticmethod
    def _last_named(fragment: str, names: dict[str, str]) -> str | None:
        """The character named latest in a fragment of narration."""
        best: tuple[int, str] | None = None
        for name, character_id in names.items():
            found = list(re.finditer(rf"\b{re.escape(name)}\b", fragment))
            if found and (best is None or found[-1].start() > best[0]):
                best = (found[-1].start(), character_id)
        return best[1] if best else None

    @staticmethod
    def _attribute(
        body: str,
        match: re.Match,
        known: dict[str, str],
        *,
        recent: list[str],
        same_paragraph: bool,
        last_named: str | None,
        present: list[str],
    ) -> str | None:
        # A said-tag never crosses a paragraph break: past a blank line the
        # next capitalised word is a new sentence's subject, not an attribution.
        trailing = body[match.end() - 1 : match.end() + 60].split("\n\n")[0]
        leading = body[max(0, match.start() - 60) : match.start() + 1].rsplit("\n\n", 1)[-1]

        # An explicit name in the said-tag beats every heuristic.
        for pattern, fragment in ((AFTER_QUOTE, trailing), (BEFORE_QUOTE, leading)):
            found = pattern.search(fragment)
            if found:
                name = next((group for group in found.groups() if group), None)
                if name and slug(name) in known:
                    return slug(name)

        # Still inside the same paragraph: the same person is still talking.
        if same_paragraph and recent:
            return recent[0]

        # A new paragraph naming someone new hands them the line.
        if last_named and (not recent or last_named != recent[0]):
            return last_named

        # Otherwise the turn passes, which is what a new paragraph means.
        if len(recent) >= 2:
            return recent[1]
        if recent:
            others = [cid for cid in present if cid != recent[0]]
            if others:
                return others[0]
            return recent[0]
        return last_named

    @staticmethod
    def _emotion(text: str) -> Emotion:
        stripped = text.strip()
        if stripped.endswith("?"):
            return Emotion.TENSE
        if stripped.endswith("!"):
            return Emotion.URGENT
        return Emotion.NEUTRAL

    # -- coverage ----------------------------------------------------------

    def cover(self, scene: Scene, lines: list[Line], *, new_chapter: bool) -> list[Shot]:
        """Default coverage: an establisher, then one shot per line.

        Dialogue alternates between a clean single on the speaker and an
        over-the-shoulder reverse. The alternation is ordinary grammar, and it
        has a useful side effect: roughly half of dialogue lands in framings
        that need no lip-sync at all.
        """
        shots: list[Shot] = []

        shots.append(
            Shot(
                id=f"{scene.id}_sh00", scene_id=scene.id, index=0,
                size=ShotSize.WIDE, angle=ShotAngle.EYE, move=CameraMove.STATIC,
                transition_in=Transition.DISSOLVE if new_chapter else Transition.CUT,
                location_id=scene.location_id, subject_ids=list(scene.character_ids),
                action=scene.summary[:180], composition="establishing wide",
                line_ids=[],
            )
        )

        clean_single = True
        for line in lines:
            index = len(shots)
            if line.is_narration:
                shot = Shot(
                    id=f"{scene.id}_sh{index:02d}", scene_id=scene.id, index=index,
                    size=ShotSize.MEDIUM_WIDE, angle=ShotAngle.EYE, move=CameraMove.PUSH_IN,
                    transition_in=Transition.CUT, location_id=scene.location_id,
                    subject_ids=list(scene.character_ids),
                    action=line.text[:180], composition="narration cover",
                    line_ids=[line.id], on_camera_speaker=None,
                )
            else:
                on_camera = clean_single
                shot = Shot(
                    id=f"{scene.id}_sh{index:02d}", scene_id=scene.id, index=index,
                    size=ShotSize.MEDIUM_CLOSE if on_camera else ShotSize.MEDIUM,
                    angle=ShotAngle.EYE if on_camera else ShotAngle.OVER_SHOULDER,
                    move=CameraMove.STATIC, transition_in=Transition.CUT,
                    location_id=scene.location_id,
                    subject_ids=[line.speaker_id] if line.speaker_id else list(scene.character_ids),
                    action=line.text[:180],
                    composition="clean single" if on_camera else "over the shoulder",
                    line_ids=[line.id],
                    on_camera_speaker=line.speaker_id if on_camera else None,
                )
                clean_single = not clean_single

            # The chain runs within a scene, and resets both at the cut into it
            # and whenever the subject changes. Chaining a shot of one person
            # off a frame of another carries the wrong face across at low
            # denoise: the previous image dominates and the adapter loses.
            previous = shots[-1] if shots else None
            if previous and _same_subject(previous, shot):
                shot.continuity = ContinuityLink(from_shot_id=previous.id)
            shots.append(shot)

        return shots

    # -- driver ------------------------------------------------------------

    def run(self, bible: Bible, *, by: str | None = None) -> dict[str, int]:
        text = bible.source_text()
        author = by or self.name

        characters = self.find_characters(text)
        bible.put_many(characters, by=author, reason="baseline casting from proper nouns")
        known = {character.id: character.name for character in characters}

        totals = {"characters": len(characters), "lines": 0, "shots": 0, "locations": 0}
        previous_chapter = object()

        for scene in bible.all(Scene):
            present = [
                cid for cid, name in known.items()
                if re.search(rf"\b{re.escape(name)}\b", scene.span.slice(text))
            ]
            location_id = f"loc_{scene.id}"
            bible.put(
                Location(id=location_id, name=f"Location of {scene.id}",
                         description=scene.summary[:160]),
                by=author, reason="placeholder location pending the Lore Keeper",
            )
            totals["locations"] += 1

            scene.character_ids = present
            scene.location_id = location_id
            bible.put(scene, by=author, reason="attached cast and location")

            lines = self.extract_lines(scene, text, known)
            bible.put_many(lines, by=author, reason="split into lines and narration")
            totals["lines"] += len(lines)

            shots = self.cover(scene, lines, new_chapter=scene.chapter != previous_chapter)
            bible.put_many(shots, by=author, reason="default coverage")
            totals["shots"] += len(shots)
            previous_chapter = scene.chapter

        return totals
