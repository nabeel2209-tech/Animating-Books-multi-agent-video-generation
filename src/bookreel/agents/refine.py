"""Model-backed refinement passes.

These agents never create the bible; the rule-based baseline already did that.
They *refine* it, and every change is a revision with an author and a reason, so
the history log shows exactly what the model touched and a reviewer can undo it.

If no model is available every pass is a no-op and the baseline stands. A
missing model degrades the output; it never stops the run.

Two habits run through all three. Calls are cached by the hash of their inputs,
because a local model is slow and re-running a scene should not re-ask it. And
nothing the model says is trusted on its own: quotes are checked against the
source, ids against the bible, and anything that fails is dropped rather than
written.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from pydantic import BaseModel, Field

from ..bible.models import (
    CameraMove, Character, CharacterCanon, Evidence, Line, Location, Scene,
    Shot, ShotAngle, ShotSize, TextSpan,
)
from ..bible.store import Bible
from ..cache import AssetCache
from ..hashing import content_hash

MAX_WINDOWS = 14
WINDOW_RADIUS = 190


# --------------------------------------------------------------------------
# response schemas
# --------------------------------------------------------------------------

class EvidenceQuote(BaseModel):
    quote: str = Field(description="Exact words from the text, copied verbatim")
    supports: str = Field(default="", description="Which attribute this supports")


class CharacterSheet(BaseModel):
    """Physical description aggregated from the whole book, not one scene."""

    age: int | None = None
    gender_presentation: str | None = None
    build: str | None = None
    hair: str | None = None
    eyes: str | None = None
    skin: str | None = None
    marks: str | None = None
    costume_default: str | None = None
    bearing: str | None = None
    evidence: list[EvidenceQuote] = Field(default_factory=list)


class SceneSetting(BaseModel):
    location_name: str = Field(description="Short name, e.g. 'the lamphouse'")
    location_description: str = ""
    interior: bool = True
    time_of_day: str | None = None
    mood: str | None = None
    summary: str = Field(default="", description="One sentence, what happens")


class BeatRewrite(BaseModel):
    line_id: str
    visual: str = Field(description="What the camera sees. No dialogue, no interiority.")


class SceneScript(BaseModel):
    beats: list[BeatRewrite] = Field(default_factory=list)


class ShotPlan(BaseModel):
    shot_id: str
    size: ShotSize
    angle: ShotAngle
    move: CameraMove
    on_camera_speaker: str | None = None
    composition: str = ""


class SceneCoverage(BaseModel):
    shots: list[ShotPlan] = Field(default_factory=list)


# --------------------------------------------------------------------------
# shared machinery
# --------------------------------------------------------------------------

class RefiningAgent:
    """Base for a pass that improves existing records using a local model."""

    name = "refiner"
    system = "You are a careful assistant. Answer only with JSON matching the schema."

    def __init__(self, llm: Any | None = None, cache: AssetCache | None = None) -> None:
        self.llm = llm
        self.cache = cache
        self.asked = 0

    @property
    def active(self) -> bool:
        return self.llm is not None

    def _ask(
        self, *, kind: str, deps: dict[str, str], user: str, schema: type[BaseModel]
    ) -> BaseModel | None:
        """One cached, validated model call. None means 'leave the baseline alone'.

        `deps` must describe the pass's *inputs*. A pass that keys its cache on
        a record it also writes to invalidates itself on every run, and the
        only symptom is a local model being asked the same question forever.
        """
        if self.llm is None:
            return None

        def build(path):
            answer = self.llm.complete(system=self.system, user=user, schema=schema)
            path.write_text(answer.model_dump_json(), encoding="utf-8")
            return {"agent": self.name}

        if self.cache is None:
            self.asked += 1
            return self.llm.complete(system=self.system, user=user, schema=schema)

        before = len(self.cache)
        entry = self.cache.produce(
            kind=kind, deps=deps, params={"agent": self.name, "model": getattr(self.llm, "model", "?")},
            ext=".json", build=build,
        )
        if len(self.cache) > before:
            self.asked += 1
        try:
            return schema.model_validate_json(entry.file.read_text(encoding="utf-8"))
        except ValueError:
            return None


def mention_windows(text: str, name: str, *, limit: int = MAX_WINDOWS) -> list[str]:
    """Passages where a name appears, spread across the whole book.

    A character's hair is described in chapter one and their limp in chapter
    nine. Sampling evenly rather than taking the first N mentions is what lets
    one pass see both.
    """
    hits = [match.start() for match in re.finditer(rf"\b{re.escape(name)}\b", text)]
    if not hits:
        return []
    if len(hits) > limit:
        step = len(hits) / limit
        hits = [hits[int(index * step)] for index in range(limit)]

    spans: list[tuple[int, int]] = []
    for position in hits:
        start = max(0, position - WINDOW_RADIUS)
        end = min(len(text), position + WINDOW_RADIUS)
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return [" ".join(text[start:end].split()) for start, end in spans]


def _locate(text: str, quote: str) -> TextSpan | None:
    """Find a quote in the source. Absence means the model invented it."""
    cleaned = " ".join(quote.split())
    if not cleaned:
        return None
    index = text.find(cleaned)
    if index >= 0:
        return TextSpan(start=index, end=index + len(cleaned))
    # The source is hard-wrapped, so a verbatim quote may differ only in newlines.
    pattern = r"\s+".join(re.escape(word) for word in cleaned.split())
    match = re.search(pattern, text)
    return TextSpan(start=match.start(), end=match.end()) if match else None


# --------------------------------------------------------------------------
# 1. the Lore Keeper
# --------------------------------------------------------------------------

class LoreKeeper(RefiningAgent):
    """Who these people are, and where the scenes happen."""

    name = "lore-keeper"
    system = (
        "You extract facts from fiction. Report only what the text states or "
        "directly implies. If the text does not say, use null -- never guess, "
        "never invent detail to fill a field. Quote verbatim."
    )

    def refine_characters(self, bible: Bible) -> list[str]:
        text = bible.source_text()
        changed: list[str] = []

        for character in bible.all(Character):
            windows = mention_windows(text, character.name)
            if not windows:
                continue
            passages = "\n\n---\n\n".join(windows)
            sheet = self._ask(
                kind="lore.character",
                # The extraction depends on the name and the book -- not on the
                # canon and evidence it is about to write onto this record.
                deps={"name": character.name, "source": bible.meta.source_hash or ""},
                schema=CharacterSheet,
                user=(
                    f"Every passage mentioning {character.name}, from across the whole book:\n\n"
                    f"{passages}\n\n"
                    f"Build one physical description of {character.name} that holds for the "
                    "whole book. Descriptions are scattered: combine them. Leave a field null "
                    "if no passage states it. For each attribute you do fill, give the exact "
                    "words from the passages that support it."
                ),
            )
            if sheet is None:
                continue

            character.canon = CharacterCanon(
                **sheet.model_dump(exclude={"evidence"})
            )
            character.evidence = self._verified_evidence(text, sheet.evidence)
            bible.put(character, by=self.name, reason="appearance aggregated across the book")
            changed.append(character.name)
        return changed

    @staticmethod
    def _verified_evidence(text: str, quotes: Iterable[EvidenceQuote]) -> list[Evidence]:
        """Keep only quotes that actually occur in the source.

        This is the guard that makes the evidence field worth having: a quote
        the model composed cannot justify anything.
        """
        verified: list[Evidence] = []
        for item in quotes:
            span = _locate(text, item.quote)
            if span is None:
                continue
            verified.append(
                Evidence(span=span, quote=span.slice(text), note=item.supports)
            )
        return verified

    def refine_scenes(self, bible: Bible) -> list[str]:
        """Name the real location of each scene, and merge repeats.

        The kitchen in chapter one and the kitchen in chapter three are the same
        kitchen. Recognising that is what lets one location plate be reused, and
        it is not something the rule-based pass can do.
        """
        text = bible.source_text()
        settings: dict[str, SceneSetting] = {}

        for scene in bible.all(Scene):
            body = scene.span.slice(text)
            setting = self._ask(
                kind="lore.scene",
                deps={"span": f"{scene.span.start}:{scene.span.end}",
                      "source": bible.meta.source_hash or ""},
                schema=SceneSetting,
                user=(
                    f"Scene text:\n\n{body}\n\n"
                    "Name the single place this scene happens, as a reader would refer to it. "
                    "Use the same wording for the same place every time it appears. "
                    "Then give a one-sentence summary, the time of day, and the mood."
                ),
            )
            if setting is not None:
                settings[scene.id] = setting

        if not settings:
            return []

        canonical: dict[str, str] = {}
        for scene_id, setting in settings.items():
            key = re.sub(r"^(the|a|an)\s+", "", setting.location_name.strip().lower())
            location_id = canonical.get(key)
            if location_id is None:
                location_id = re.sub(r"[^a-z0-9]+", "_", key).strip("_")[:40] or f"loc_{scene_id}"
                canonical[key] = location_id
                bible.put(
                    Location(
                        id=location_id, name=setting.location_name.strip(),
                        description=setting.location_description, interior=setting.interior,
                    ),
                    by=self.name, reason="named from scene text",
                )

            scene = bible.get(Scene, scene_id)
            scene.location_id = location_id
            scene.summary = setting.summary or scene.summary
            scene.time_of_day = setting.time_of_day
            scene.mood = setting.mood
            bible.put(scene, by=self.name, reason="setting identified")

            for shot in [s for s in bible.all(Shot) if s.scene_id == scene_id]:
                if shot.location_id != location_id:
                    shot.location_id = location_id
                    bible.put(shot, by=self.name, reason="repointed to the named location")

        self._prune_orphan_locations(bible)
        return sorted(canonical.values())

    @staticmethod
    def _prune_orphan_locations(bible: Bible) -> None:
        """Drop placeholder locations nothing points at any more."""
        referenced = {scene.location_id for scene in bible.all(Scene)}
        referenced |= {shot.location_id for shot in bible.all(Shot)}
        for location in bible.all(Location):
            if location.id not in referenced:
                bible.delete(Location, location.id, by="lore-keeper",
                             reason="placeholder replaced by a named location")

    def run(self, bible: Bible) -> dict[str, Any]:
        if not self.active:
            return {"skipped": "no local model; baseline records kept"}
        characters = self.refine_characters(bible)
        locations = self.refine_scenes(bible)
        return {"characters": characters, "locations": locations, "calls": self.asked}


# --------------------------------------------------------------------------
# 2. the Screenwriter
# --------------------------------------------------------------------------

class Screenwriter(RefiningAgent):
    """Turns prose into something a camera can point at."""

    name = "screenwriter"
    system = (
        "You adapt prose for the screen. A shot shows behaviour and place, not "
        "thought. Convert interiority into what would be visible. Be concrete "
        "and brief. Never invent events the prose does not contain."
    )

    def run(self, bible: Bible) -> dict[str, Any]:
        if not self.active:
            return {"skipped": "no local model; baseline narration kept"}

        rewritten = 0
        for scene in bible.all(Scene):
            narration = [
                line for line in bible.all(Line)
                if line.scene_id == scene.id and line.is_narration
            ]
            if not narration:
                continue
            listing = "\n".join(f"{line.id}: {line.text}" for line in narration)
            script = self._ask(
                kind="script.scene",
                deps={"span": f"{scene.span.start}:{scene.span.end}",
                      "beats": content_hash([[line.id, line.text] for line in narration])},
                schema=SceneScript,
                user=(
                    f"Narration beats from one scene:\n\n{listing}\n\n"
                    "For each beat, describe what the camera sees. Keep the same line_id. "
                    "One sentence each. Physical actions and visible details only."
                ),
            )
            if script is None:
                continue

            known = {line.id for line in narration}
            for beat in script.beats:
                if beat.line_id not in known or not beat.visual.strip():
                    continue
                for shot in bible.all(Shot):
                    if beat.line_id in shot.line_ids:
                        shot.action = beat.visual.strip()[:400]
                        bible.put(shot, by=self.name, reason="beat rewritten for the screen")
                        rewritten += 1
        return {"beats": rewritten, "calls": self.asked}


# --------------------------------------------------------------------------
# 3. the Director
# --------------------------------------------------------------------------

class Director(RefiningAgent):
    """Chooses the coverage the baseline only guessed at."""

    name = "director"
    system = (
        "You are a film director choosing coverage. Vary shot size for rhythm; "
        "hold wide for geography and go close for feeling. Put a speaker on "
        "camera only when their face carries the moment -- reverses and "
        "reactions are usually stronger. Return one entry per shot_id given."
    )

    def run(self, bible: Bible) -> dict[str, Any]:
        if not self.active:
            return {"skipped": "no local model; baseline coverage kept"}

        lines = {line.id: line for line in bible.all(Line)}
        adjusted = 0

        for scene in bible.all(Scene):
            shots = [shot for shot in bible.all(Shot) if shot.scene_id == scene.id]
            if not shots:
                continue

            listing = []
            for shot in shots:
                carried = [lines[lid] for lid in shot.line_ids if lid in lines]
                spoken = "; ".join(
                    f"{line.speaker_id or 'narrator'}: {line.text[:90]}" for line in carried
                )
                listing.append(
                    f"{shot.id} | present: {', '.join(shot.subject_ids) or 'none'} | "
                    f"{spoken or shot.action[:90]}"
                )

            plan = self._ask(
                kind="direct.scene",
                # Structure only: which shots exist and what they carry. The
                # size and angle this pass chooses must stay out of its own key.
                deps={"span": f"{scene.span.start}:{scene.span.end}",
                      "structure": content_hash([
                          [shot.id, shot.subject_ids, shot.line_ids] for shot in shots
                      ]),
                      "dialogue": content_hash([
                          [line.id, line.speaker_id, line.text] for line in lines.values()
                          if line.scene_id == scene.id
                      ])},
                schema=SceneCoverage,
                user=(
                    f"Scene: {scene.summary}\nMood: {scene.mood or 'unstated'}\n\n"
                    "Shots, one per line, as 'shot_id | who is present | what it carries':\n"
                    + "\n".join(listing)
                    + "\n\nChoose size, angle, camera move and composition for each. "
                    "Set on_camera_speaker to a character id from that shot's 'present' "
                    "list only if that person speaks in it and should be seen speaking; "
                    "otherwise null."
                ),
            )
            if plan is None:
                continue

            by_id = {shot.id: shot for shot in shots}
            for entry in plan.shots:
                shot = by_id.get(entry.shot_id)
                if shot is None:
                    continue
                speaker = entry.on_camera_speaker
                # A speaker the model invented, or who is not in this shot, is
                # dropped: an on-camera flag drives lip-sync and must be true.
                if speaker and speaker not in shot.subject_ids:
                    speaker = None
                if speaker and not any(
                    lines[lid].speaker_id == speaker for lid in shot.line_ids if lid in lines
                ):
                    speaker = None

                shot.size = entry.size
                shot.angle = entry.angle
                shot.move = entry.move
                shot.on_camera_speaker = speaker
                shot.composition = entry.composition[:120] or shot.composition
                bible.put(shot, by=self.name, reason="coverage chosen")
                adjusted += 1

        return {"shots": adjusted, "calls": self.asked}
