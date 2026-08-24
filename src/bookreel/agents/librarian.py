"""The Librarian: where one scene ends and the next begins.

Segmenting at fixed token counts is the easy mistake. A scene is a unit of
place and time, and everything downstream -- the location plate reused across a
scene, the continuity chain that resets at a cut, the character variant that
applies for a stretch of the book -- assumes the boundaries are real.

Structure comes first because it is free and exact: chapter headings and scene
dividers are the author telling you where the breaks are. Only runs with no
internal structure need a model's opinion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..bible.models import Scene, TextSpan
from ..bible.store import Bible

# Author-supplied structure, in the order we trust it.
CHAPTER_PATTERN = re.compile(
    r"^[ \t]*(?:"
    r"(?:CHAPTER|PART|BOOK|SECTION)[ \t]+[A-Za-z0-9]+"
    r"|[IVXLC]{1,6}\.?"
    r"|\d{1,3}\.?"
    r")[ \t]*$",
    re.MULTILINE,
)
DIVIDER_PATTERN = re.compile(
    r"^[ \t]*(?:[*#~•][ \t]*){3,}[ \t]*$|^[ \t]*-{3,}[ \t]*$",
    re.MULTILINE,
)
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


@dataclass(frozen=True)
class SceneDraft:
    """A candidate scene: a span of source text and why it was cut there."""

    span: TextSpan
    chapter: str | None
    boundary_reason: str

    def words(self, text: str) -> int:
        return len(self.span.slice(text).split())


class Librarian:
    """Splits a source text into scenes and writes them to the bible.

    `target_words` is what a scene wants to be; `max_words` is where a run with
    no author structure gets split anyway, because a scene that spans two
    locations cannot share one location plate.
    """

    name = "librarian"

    def __init__(
        self,
        *,
        target_words: int = 320,
        max_words: int = 650,
        min_words: int = 50,
    ) -> None:
        self.target_words = target_words
        self.max_words = max_words
        self.min_words = min_words

    # -- segmentation ------------------------------------------------------

    def segment(self, text: str) -> list[SceneDraft]:
        drafts: list[SceneDraft] = []
        for chapter, start, end in self._chapters(text):
            for run_start, run_end, reason in self._runs(text, start, end):
                drafts.extend(self._split_long(text, run_start, run_end, chapter, reason))
        return self._absorb_fragments(text, drafts)

    def _chapters(self, text: str) -> list[tuple[str | None, int, int]]:
        """Chapter bodies as (title, start, end). Front matter is dropped."""
        headings = [
            match for match in CHAPTER_PATTERN.finditer(text)
            if not self._looks_like_prose(text, match)
        ]
        if not headings:
            return [(None, 0, len(text))]

        chapters: list[tuple[str | None, int, int]] = []
        for index, heading in enumerate(headings):
            body_start = heading.end()
            body_end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            chapters.append((heading.group().strip(), body_start, body_end))
        return chapters

    @staticmethod
    def _looks_like_prose(text: str, match: re.Match) -> bool:
        """Guard against a bare numeral inside a list being read as a chapter."""
        line = match.group().strip()
        if line[:1].isdigit() or line[:1] in "IVXLC":
            following = text[match.end() : match.end() + 200].lstrip()
            return bool(following) and not following[:1].isupper()
        return False

    def _runs(self, text: str, start: int, end: int) -> list[tuple[int, int, str]]:
        """Split a chapter body on author-supplied scene dividers."""
        cuts = [
            (match.start(), match.end())
            for match in DIVIDER_PATTERN.finditer(text, start, end)
        ]
        if not cuts:
            return [(start, end, "chapter opening")]

        runs: list[tuple[int, int, str]] = []
        cursor, reason = start, "chapter opening"
        for cut_start, cut_end in cuts:
            runs.append((cursor, cut_start, reason))
            cursor, reason = cut_end, "scene divider"
        runs.append((cursor, end, reason))
        return runs

    def _split_long(
        self, text: str, start: int, end: int, chapter: str | None, reason: str
    ) -> list[SceneDraft]:
        """Break an over-long run at paragraph boundaries.

        A run this long has no author structure in it, so the paragraph break
        nearest the target is the least-bad cut available without a model.
        """
        start, end = self._trim(text, start, end)
        if start >= end:
            return []

        body = text[start:end]
        if len(body.split()) <= self.max_words:
            return [SceneDraft(TextSpan(start=start, end=end), chapter, reason)]

        drafts: list[SceneDraft] = []
        cursor, current_reason = start, reason
        for break_match in PARAGRAPH_BREAK.finditer(body):
            candidate = start + break_match.start()
            if len(text[cursor:candidate].split()) >= self.target_words:
                trimmed = self._trim(text, cursor, candidate)
                drafts.append(SceneDraft(TextSpan(start=trimmed[0], end=trimmed[1]), chapter, current_reason))
                cursor = start + break_match.end()
                current_reason = "length split"

        if cursor < end:
            trimmed = self._trim(text, cursor, end)
            if trimmed[0] < trimmed[1]:
                drafts.append(
                    SceneDraft(TextSpan(start=trimmed[0], end=trimmed[1]), chapter, current_reason)
                )
        return drafts

    def _absorb_fragments(self, text: str, drafts: list[SceneDraft]) -> list[SceneDraft]:
        """Merge scraps into their neighbour. A four-word scene is not a scene."""
        merged: list[SceneDraft] = []
        for draft in drafts:
            if draft.words(text) >= self.min_words or not merged:
                merged.append(draft)
                continue
            previous = merged[-1]
            merged[-1] = SceneDraft(
                TextSpan(start=previous.span.start, end=draft.span.end),
                previous.chapter,
                previous.boundary_reason,
            )
        # A leading fragment has no earlier neighbour to merge into, so it is
        # dropped -- unless it is all there is, in which case a short scene
        # beats silently losing the text.
        if len(merged) > 1 and merged[0].words(text) < self.min_words:
            merged.pop(0)
        return merged

    @staticmethod
    def _trim(text: str, start: int, end: int) -> tuple[int, int]:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        return start, end

    # -- writing to the bible ---------------------------------------------

    def ingest(self, bible: Bible, *, by: str | None = None) -> list[Scene]:
        """Segment the bible's source text and write the scene records."""
        text = bible.source_text()
        scenes = [
            Scene(
                id=f"s{index:03d}",
                index=index,
                chapter=draft.chapter,
                span=draft.span,
                summary=self._provisional_summary(draft.span.slice(text)),
                boundary_reason=draft.boundary_reason,
            )
            for index, draft in enumerate(self.segment(text))
        ]
        return bible.put_many(scenes, by=by or self.name, reason="segmented source text")

    @staticmethod
    def _provisional_summary(body: str, limit: int = 140) -> str:
        """The opening line, until an agent that has read the scene replaces it."""
        first = " ".join(body.split())
        return first if len(first) <= limit else first[: limit - 1].rsplit(" ", 1)[0] + "…"
