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
# How far to keep reading past a mention while the subject is still this
# character. Descriptions are usually written in the paragraph *after* the name.
FOLLOW_BUDGET = 900


# --------------------------------------------------------------------------
# response schemas
# --------------------------------------------------------------------------

class EvidenceQuote(BaseModel):
    quote: str = Field(description="Exact words from the text, copied verbatim")
    supports: str = Field(default="", description="The one attribute name this supports")


_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}


# An age is one of the few facts that can be checked rather than believed, so
# it is read out of the verified quotes instead of taken from the model's field.
_RELATIVE_AGE = re.compile(r"\b(younger|older|senior|junior)\b", re.I)
_AGE_PATTERNS = (
    re.compile(r"\b(?:was|is|aged|turned)\s+([a-z]+(?:[- ][a-z]+)?|\d{1,3})\s+years?\s+old\b", re.I),
    re.compile(r"\b(?:was|is)\s+(\d{1,3}|[a-z]+[- ][a-z]+)\s*[,.]", re.I),
)


def age_from_evidence(quotes: Iterable[str]) -> int | None:
    """Read an absolute age out of quotes already verified against the source.

    "Marcus was six years younger" states a difference, not an age, and a model
    reports it as 6 every time. Requiring an absolute phrasing turns that into a
    null, which is the right answer -- a wrong age would go on to steer every
    image of him.
    """
    for quote in quotes:
        if _RELATIVE_AGE.search(quote):
            continue
        for pattern in _AGE_PATTERNS:
            match = pattern.search(quote)
            if match:
                age = parse_age(match.group(1))
                if age is not None:
                    return age
    return None


def parse_age(raw: str | None) -> int | None:
    """Read an age the way the book writes it.

    Prose says "seventy-one", not 71. Typing this field as an integer in the
    response schema made a constrained decoder answer null and then give up on
    the rest of the sheet, so the model is allowed to write what it read and the
    conversion happens here.
    """
    if not raw:
        return None
    text = raw.strip().lower().replace("-", " ").replace("years old", "").strip()
    digits = re.search(r"\d{1,3}", text)
    if digits:
        value = int(digits.group())
        return value if 0 < value < 130 else None

    total = 0
    seen = False
    for word in text.split():
        if word in _TENS:
            total += _TENS[word]
            seen = True
        elif word in _UNITS:
            total += _UNITS[word]
            seen = True
        elif word in {"and", "about", "around", "roughly"}:
            continue
        else:
            break
    return total if seen and 0 < total < 130 else None


class CharacterSheet(BaseModel):
    """Physical description aggregated from the whole book, not one scene.

    Field order is load-bearing. A schema-constrained decoder fills fields in
    the order the schema declares them, so the model must commit to a value
    before it has written anything that would justify one. Asking for the quotes
    first and the attributes second means each attribute is chosen after the
    relevant passage has already been copied out. With the attributes first, the
    model answered null to all of them and then recorded what it had found in
    the evidence notes instead.

    Every field is required rather than defaulted: a field with a default is
    left out of the schema's `required` list, and what is not required is not
    answered.
    """

    evidence: list[EvidenceQuote] = Field(
        description=(
            "First: quote every sentence in the passages that describes this "
            "person's appearance, age, dress or manner. Verbatim."
        ),
    )
    # Deliberately a string: prose writes "seventy-one", and forcing an integer
    # here made the model answer null and abandon the rest of the sheet.
    age: str | None = Field(description="Age as written, e.g. '34' or 'seventy-one'")
    gender_presentation: str | None = Field(description="A word or two")
    build: str | None = Field(description="Short phrase, e.g. 'tall, narrow-shouldered'")
    hair: str | None = Field(description="Short phrase, e.g. 'black, cut at the jaw'")
    eyes: str | None = Field(description="Short phrase, e.g. 'grey'")
    skin: str | None = Field(description="Short phrase")
    marks: str | None = Field(description="Scars, glasses, tattoos. Short phrase.")
    costume_default: str | None = Field(description="What they usually wear")
    bearing: str | None = Field(description="How they carry themselves. Short phrase.")


class SceneSetting(BaseModel):
    """Where and when a scene happens.

    Same two rules as the character sheet: every field is required, because a
    defaulted field is left out of the schema's `required` list and simply does
    not get answered; and the summary comes first, so the place and mood are
    chosen after the model has said what the scene is about rather than before.
    """

    summary: str = Field(description="One sentence: what happens in this scene")
    location_name: str = Field(description="Short name for the place, e.g. 'the lamphouse'")
    location_description: str = Field(description="A phrase describing the place")
    interior: bool = Field(description="True if indoors")
    time_of_day: str | None = Field(description="e.g. 'night', 'just after dawn'")
    mood: str | None = Field(description="A word or two")


class LocationAlias(BaseModel):
    raw: str = Field(description="A name exactly as it was given to you")
    canonical: str = Field(description="The name to use for this place everywhere")


class LocationMap(BaseModel):
    """Folds independently-named settings into one name per real place.

    Each scene is named in its own call, so nothing stops one scene saying "the
    lamphouse" and the next "outside the lamphouse". One pass over the whole
    list is what turns those into a single place -- which is the point, because
    a place is what a reusable location plate is keyed to.
    """

    mapping: list[LocationAlias] = Field(description="One entry per name given")


class BeatRewrite(BaseModel):
    line_id: str
    visual: str = Field(
        description=(
            "The image itself, as a caption. Never write 'the camera' or 'we see'."
        )
    )


class SceneScript(BaseModel):
    beats: list[BeatRewrite] = Field(description="One entry per line_id given")


class ShotPlan(BaseModel):
    shot_id: str
    size: ShotSize
    angle: ShotAngle
    move: CameraMove
    on_camera_speaker: str | None = Field(description="A character id present in this shot, or null")
    composition: str = Field(description="A few words, e.g. 'clean single, profile'")


class SceneCoverage(BaseModel):
    shots: list[ShotPlan] = Field(description="One entry per shot_id given")


# --------------------------------------------------------------------------
# shared machinery
# --------------------------------------------------------------------------

class RefiningAgent:
    """Base for a pass that improves existing records using a local model."""

    name = "refiner"
    # Bump when the prompts change. Without it a cached answer from the old
    # wording is reused forever and editing a prompt appears to do nothing.
    version = 1
    system = "You are a careful assistant. Answer only with JSON matching the schema."

    def __init__(self, llm: Any | None = None, cache: AssetCache | None = None) -> None:
        self.llm = llm
        self.cache = cache
        self.asked = 0
        self.rejected = 0
        self.failures: list[str] = []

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

        # A backend that times out, dies, or answers nonsense must cost this
        # one record its refinement and nothing more. The baseline underneath is
        # always a usable answer, so there is never a reason to end the run.
        try:
            if self.cache is None:
                self.asked += 1
                return self.llm.complete(system=self.system, user=user, schema=schema)

            before = len(self.cache)
            entry = self.cache.produce(
                kind=kind, deps=deps,
                params={"agent": self.name, "version": self.version,
                        "model": getattr(self.llm, "model", "?")},
                ext=".json", build=build,
            )
            if len(self.cache) > before:
                self.asked += 1
            return schema.model_validate_json(entry.file.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 -- degrade on anything
            self.failures.append(f"{kind}: {type(exc).__name__}: {str(exc)[:120]}")
            return None


def _paragraphs(text: str) -> list[tuple[int, int]]:
    bounds, cursor = [], 0
    for match in re.finditer(r"\n[ \t]*\n", text):
        bounds.append((cursor, match.start()))
        cursor = match.end()
    bounds.append((cursor, len(text)))
    return [(start, end) for start, end in bounds if end > start]


def mention_windows(
    text: str, name: str, *, limit: int = MAX_WINDOWS, others: Iterable[str] = ()
) -> list[str]:
    """Passages about a character, spread across the whole book.

    Two things make this more than a keyword search, and both matter because a
    character sheet is only as good as what the model was shown.

    Sampling is spread evenly rather than taking the first N mentions, because a
    character's hair is described in chapter one and their limp in chapter nine.

    And each window follows the subject past the sentence that names them.
    Authors introduce a name and then describe the person in the paragraph
    after, using pronouns -- "She was thirty-four years old, tall and
    narrow-shouldered" never says whose. Reading on until another character is
    named catches those without needing coreference.
    """
    hits = [match.start() for match in re.finditer(rf"\b{re.escape(name)}\b", text)]
    if not hits:
        return []
    if len(hits) > limit:
        step = len(hits) / limit
        hits = [hits[int(index * step)] for index in range(limit)]

    blocks = _paragraphs(text)
    rivals = [other for other in others if other != name]

    spans: list[tuple[int, int]] = []
    for position in hits:
        index = next(
            (i for i, (start, end) in enumerate(blocks) if start <= position < end), None
        )
        if index is None:
            spans.append((max(0, position - WINDOW_RADIUS),
                          min(len(text), position + WINDOW_RADIUS)))
            continue

        start, end = blocks[index]
        # Keep reading while the subject has not changed hands.
        follow = index + 1
        while follow < len(blocks) and (end - start) < FOLLOW_BUDGET:
            body = text[blocks[follow][0] : blocks[follow][1]]
            if any(re.search(rf"\b{re.escape(rival)}\b", body) for rival in rivals):
                break
            end = blocks[follow][1]
            follow += 1

        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    return [" ".join(text[start:end].split()) for start, end in spans]


def _normalise(name: str) -> str:
    return re.sub(r"^(the|a|an)\s+", "", name.strip().lower())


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

        everyone = [person.name for person in bible.all(Character)]
        for character in bible.all(Character):
            windows = mention_windows(text, character.name, others=everyone)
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
                    f"Passages about {character.name}, taken from across the whole book:\n\n"
                    f"{passages}\n\n"
                    "Read every passage above, then work through these attributes one at a "
                    "time, filling each one any passage supports: age, gender_presentation, "
                    "build, hair, eyes, skin, marks (scars, glasses, distinguishing "
                    "features), costume_default, bearing.\n\n"
                    "The text usually describes a person with pronouns in the sentences right "
                    "after naming them, so a sentence beginning 'He was' or 'She was' "
                    "describes whoever that passage is about.\n\n"
                    "Careful with age: a phrase like 'six years younger' is a relative age, "
                    "not an age. Convert it only if the other person's age is also given here; "
                    "otherwise leave age null.\n\n"
                    "Fill the evidence list first, quoting every sentence that describes "
                    "them. Then set each attribute from those quotes, as a short phrase "
                    "rather than a sentence. Leave an attribute null only if no quote "
                    "supports it."
                ),
            )
            if sheet is None:
                continue

            verified = self._verified_evidence(text, sheet.evidence)
            fields = sheet.model_dump(exclude={"evidence"})
            fields["age"] = age_from_evidence(item.quote for item in verified)
            character.canon = CharacterCanon(**fields)
            character.evidence = verified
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
                    "Summarise what happens in one sentence. Then name the single place it "
                    "happens, as a reader would refer to it, and give the time of day and "
                    "the mood. Fill every field."
                ),
            )
            if setting is not None:
                settings[scene.id] = setting

        if not settings:
            return []

        merged = self._consolidate({s.location_name for s in settings.values()})

        canonical: dict[str, str] = {}
        for scene_id, setting in settings.items():
            raw = setting.location_name.strip()
            name = merged.get(_normalise(raw), raw)
            key = _normalise(name)
            location_id = canonical.get(key)
            if location_id is None:
                location_id = re.sub(r"[^a-z0-9]+", "_", key).strip("_")[:40] or f"loc_{scene_id}"
                canonical[key] = location_id
                bible.put(
                    Location(
                        id=location_id, name=name,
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

    def _consolidate(self, names: set[str]) -> dict[str, str]:
        """Map every raw setting name onto one canonical name per real place."""
        listing = sorted(names)
        if len(listing) < 2:
            return {}
        answer = self._ask(
            kind="lore.locations",
            deps={"names": content_hash(listing)},
            schema=LocationMap,
            user=(
                "These are the settings named across one story, one per line:\n\n"
                + "\n".join(listing)
                + "\n\nSeveral of these are the same physical place described differently "
                  "-- for instance a room and 'inside' that room, or a place and just "
                  "outside it. For every name above, give the single canonical name that "
                  "place should be called. Names that are genuinely different places keep "
                  "their own name. Use one of the names above as the canonical form."
            ),
        )
        if answer is None:
            return {}
        allowed = {_normalise(name) for name in listing}
        return {
            _normalise(entry.raw): entry.canonical.strip()
            for entry in answer.mapping
            # Both sides must be names we actually supplied: a canonical name
            # the model invented would point at a place nobody described.
            if _normalise(entry.raw) in allowed and _normalise(entry.canonical) in allowed
        }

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
        return {"characters": characters, "locations": locations, "calls": self.asked, "failed": len(self.failures)}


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
                    "For each beat, write the image it becomes, keeping the same line_id. "
                    "Write it as a caption for a photograph: the subject, what they are "
                    "doing, and the place. One sentence. Never write 'the camera', 'we "
                    "see', 'the shot shows' or 'the scene opens' -- describe the picture "
                    "itself, not the act of filming it."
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
        return {"beats": rewritten, "calls": self.asked, "failed": len(self.failures)}


# --------------------------------------------------------------------------
# 3. the Director
# --------------------------------------------------------------------------

class Director(RefiningAgent):
    """Chooses the coverage the baseline only guessed at.

    Shots are planned in small batches. A long scene asked for in one call makes
    the model emit a very long constrained JSON array, which on a local model is
    slow enough to hit the request timeout -- and a timeout loses the whole
    scene, where a batch loses eight shots.
    """

    name = "director"
    version = 2
    BATCH = 8
    # A batch that repeats itself is worse than the baseline it would replace.
    MAX_RUN = 3
    system = (
        "You are a film director choosing coverage.\n\n"
        "Shot sizes, closest to widest: ecu (an eye, a hand), cu (the whole face), "
        "mcu (head and shoulders), ms (waist up), mws (the whole figure), "
        "ws (the room), ews (the landscape).\n\n"
        "Work to these rules:\n"
        "- Go close for feeling, wide for geography. A decision, a lie, grief or "
        "recognition belongs in cu or mcu. Showing where people are belongs in ws.\n"
        "- Vary the size between neighbouring shots. Several shots running at the "
        "same size reads as flat, and a scene with no close shot has no interior.\n"
        "- Eye level is the default. Choose low or high only when the power between "
        "the people in the scene calls for it.\n"
        "- Move the camera only for a reason: push_in as feeling gathers, track to "
        "follow someone moving, static for stillness.\n"
        "- Put a speaker on camera when their face carries the line; use ots for the "
        "listening side of an exchange.\n\n"
        "Return exactly one entry per shot_id you are given."
    )

    def run(self, bible: Bible) -> dict[str, Any]:
        if not self.active:
            return {"skipped": "no local model; baseline coverage kept"}

        lines = {line.id: line for line in bible.all(Line)}
        adjusted = 0
        self.rejected = 0

        for scene in bible.all(Scene):
            shots = [shot for shot in bible.all(Shot) if shot.scene_id == scene.id]
            for start in range(0, len(shots), self.BATCH):
                batch = shots[start : start + self.BATCH]
                adjusted += self._plan_batch(bible, scene, batch, lines)

        return {"shots": adjusted, "rejected_batches": self.rejected, "calls": self.asked, "failed": len(self.failures)}

    def _plan_batch(self, bible: Bible, scene: Scene, shots: list[Shot], lines: dict) -> int:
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
            kind="direct.batch",
            # Structure only: which shots exist and what they carry. The size
            # and angle this pass chooses must stay out of its own key.
            deps={"span": f"{scene.span.start}:{scene.span.end}",
                  "structure": content_hash([
                      [shot.id, shot.subject_ids, shot.line_ids] for shot in shots
                  ]),
                  "dialogue": content_hash([
                      [lines[lid].speaker_id, lines[lid].text]
                      for shot in shots for lid in shot.line_ids if lid in lines
                  ])},
            schema=SceneCoverage,
            user=(
                f"Scene: {scene.summary}\nMood: {scene.mood or 'unstated'}\n\n"
                "Shots, one per line, as 'shot_id | who is present | what it carries':\n"
                + "\n".join(listing)
                + f"\n\nReturn exactly {len(listing)} entries, one per shot_id above.\n\n"
                  "Choose the size, angle and camera move for each, and write the "
                  "composition as what is actually in the frame -- 'her hands, still in "
                  "the water', 'the doorway behind him' -- not a restatement of the shot "
                  "size.\n\n"
                  "Across these shots, use a range of sizes, and include at least one "
                  "close size (cu or mcu) on whichever moment carries the most feeling.\n\n"
                  "Set on_camera_speaker to a character id from that shot's 'present' list "
                  "only if that person speaks in it and should be seen speaking; otherwise "
                  "null."
            ),
        )
        if plan is None:
            return 0

        by_id = {shot.id: shot for shot in shots}
        ordered = [entry for entry in plan.shots if entry.shot_id in by_id]
        if self._is_degenerate(ordered):
            # Keep the baseline for this batch. Its alternating singles and
            # reverses are ordinary, but ordinary beats six identical wides.
            self.rejected += 1
            return 0

        adjusted = 0
        for entry in ordered:
            shot = by_id[entry.shot_id]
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
        return adjusted

    def _is_degenerate(self, entries: list[ShotPlan]) -> bool:
        """Reject a plan that has stopped choosing and started repeating.

        A local model asked for eight shot plans will sometimes copy its own
        previous entry down the array. The result is grammatically valid and
        cinematically dead, and there is no point applying it over coverage
        that at least alternates.
        """
        if len(entries) < 4:
            return False
        run = 1
        for earlier, later in zip(entries, entries[1:]):
            run = run + 1 if later.size is earlier.size else 1
            if run > self.MAX_RUN:
                return True
        return len({entry.size for entry in entries}) < 2
