"""The Story Bible schema.

This is the shared state every agent reads and writes. Two rules shape it:

1. No agent is ever handed the book. It is handed records. A shot renderer needs
   three character records, one location and one shot -- a few hundred tokens --
   whether the source is eight thousand words or eight hundred thousand.
2. Every canonical fact carries the span of source text that justifies it, so a
   human reviewing a character card can see what the model actually read.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..hashing import content_hash


# --------------------------------------------------------------------------
# shared value objects
# --------------------------------------------------------------------------

class TextSpan(BaseModel):
    """A half-open character range into the source text."""
    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @field_validator("end")
    @classmethod
    def _ordered(cls, end: int, info: Any) -> int:
        start = info.data.get("start")
        if start is not None and end < start:
            raise ValueError(f"span end {end} precedes start {start}")
        return end

    @property
    def length(self) -> int:
        return self.end - self.start

    def slice(self, text: str) -> str:
        return text[self.start : self.end]


class Evidence(BaseModel):
    """Why a canonical fact is believed. Without this, review is impossible."""
    model_config = ConfigDict(extra="forbid")

    span: TextSpan
    quote: str
    note: str = ""


class WordTiming(BaseModel):
    model_config = ConfigDict(extra="forbid")

    word: str
    start: float
    end: float


# --------------------------------------------------------------------------
# shot grammar
# --------------------------------------------------------------------------

class ShotSize(str, Enum):
    EXTREME_CLOSE = "ecu"
    CLOSE = "cu"
    MEDIUM_CLOSE = "mcu"
    MEDIUM = "ms"
    MEDIUM_WIDE = "mws"
    WIDE = "ws"
    EXTREME_WIDE = "ews"

    @property
    def face_fraction(self) -> float:
        """Rough share of frame height a head occupies at this size.

        The Sync agent uses this to decide whether lip-sync is even attemptable
        before a frame exists; the real measurement replaces it once it does.
        """
        return {
            ShotSize.EXTREME_CLOSE: 0.80,
            ShotSize.CLOSE: 0.45,
            ShotSize.MEDIUM_CLOSE: 0.25,
            ShotSize.MEDIUM: 0.12,
            ShotSize.MEDIUM_WIDE: 0.06,
            ShotSize.WIDE: 0.03,
            ShotSize.EXTREME_WIDE: 0.01,
        }[self]


class ShotAngle(str, Enum):
    EYE = "eye"
    LOW = "low"
    HIGH = "high"
    OVER_SHOULDER = "ots"
    POV = "pov"
    PROFILE = "profile"


class CameraMove(str, Enum):
    STATIC = "static"
    PAN = "pan"
    TILT = "tilt"
    PUSH_IN = "push_in"
    PULL_OUT = "pull_out"
    TRACK = "track"
    HANDHELD = "handheld"

    @property
    def motion_budget(self) -> float:
        """How much movement the clip may carry, 0..1.

        Identity drift in image-to-video scales with motion, so this is a cap
        the Animator passes to the backend rather than a stylistic preference.
        """
        return {
            CameraMove.STATIC: 0.15,
            CameraMove.PAN: 0.40,
            CameraMove.TILT: 0.40,
            CameraMove.PUSH_IN: 0.35,
            CameraMove.PULL_OUT: 0.35,
            CameraMove.TRACK: 0.55,
            CameraMove.HANDHELD: 0.65,
        }[self]


class Transition(str, Enum):
    CUT = "cut"
    DISSOLVE = "dissolve"
    FADE_IN = "fade_in"
    FADE_OUT = "fade_out"
    MATCH_CUT = "match_cut"


class Emotion(str, Enum):
    NEUTRAL = "neutral"
    WARM = "warm"
    TENSE = "tense"
    ANGRY = "angry"
    GRIEVING = "grieving"
    AFRAID = "afraid"
    WRY = "wry"
    URGENT = "urgent"


# --------------------------------------------------------------------------
# record base
# --------------------------------------------------------------------------

class Record(BaseModel):
    """Base for every persisted bible entry.

    `rev`, `updated_at` and `updated_by` are bookkeeping: they are written on
    every save but excluded from the content hash, so re-running an idempotent
    agent does not invalidate the assets that record produced.
    """

    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    kind: ClassVar[str] = "record"

    # Fields this record's own generation writes back onto it. They belong in
    # the revision hash (the record really did change) but never in a cache
    # key, or every asset would invalidate itself the moment it was stored.
    DERIVED_FIELDS: ClassVar[frozenset[str]] = frozenset()

    id: str
    rev: int = 0
    updated_at: datetime | None = None
    updated_by: str = ""

    @field_validator("id")
    @classmethod
    def _slug(cls, value: str) -> str:
        if not value or not all(c.isalnum() or c in "-_" for c in value):
            raise ValueError(f"id {value!r} must be a non-empty [A-Za-z0-9-_] slug")
        return value

    def content_hash(self) -> str:
        """Identity of the record as stored. Drives revisions."""
        return content_hash(self.model_dump(mode="json"))

    def input_hash(self) -> str:
        """Identity of the record as an *input*. Drives cache keys."""
        data = self.model_dump(mode="json")
        for field in self.DERIVED_FIELDS:
            data.pop(field, None)
        return content_hash(data)

    def touch(self, by: str) -> None:
        self.rev += 1
        self.updated_by = by
        self.updated_at = datetime.now(timezone.utc)


# --------------------------------------------------------------------------
# the locks -- these ARE the consistency mechanism
# --------------------------------------------------------------------------

class VisualLock(BaseModel):
    """What makes shot 4 and shot 400 the same person.

    A description in a prompt samples a fresh person every time. These artifacts
    condition the sampler instead, and the same face embedding then scores the
    result -- which is what turns consistency from a hope into a measurement.
    """
    model_config = ConfigDict(extra="forbid")

    reference_sheet: str | None = None   # dir of turnaround images
    # The sheet's individual frames. Kept because calibrating the identity
    # floor needs to know what a *rendered* image of someone else scores
    # against this reference, which reference-to-reference cannot tell you.
    sheet_images: list[str] = Field(default_factory=list)
    # The single image the adapter conditions on. `face_embedding` scores the
    # result; this steers it.
    reference_image: str | None = None
    lora_path: str | None = None
    lora_weight: float = Field(default=0.8, ge=0.0, le=1.5)
    face_embedding: str | None = None    # mean over the sheet
    # 0.45, measured rather than guessed. A frame is scored against the *mean*
    # of the turnaround sheet, which is a blend across angles and so scores
    # lower than one frame against another by construction. On a real run the
    # committed frames had a median of 0.570 and a lower quartile of 0.512, so
    # the old 0.55 rejected 41% of them -- the middle of the normal
    # distribution, not the tail -- and paid three retries for each. At 0.45,
    # 41 of 49 pass; going lower gains nothing (0.40 and 0.35 both give 43),
    # so this is the knee rather than a shrug.
    identity_floor: float = Field(default=0.45, ge=0.0, le=1.0)

    @property
    def is_locked(self) -> bool:
        return bool(self.face_embedding or self.lora_path or self.reference_image)


class VoiceLock(BaseModel):
    """A character's voice, fixed once for the whole film."""
    model_config = ConfigDict(extra="forbid")

    voice_id: str | None = None
    reference_audio: str | None = None   # ~10s clip for zero-shot cloning
    speaker_embedding: str | None = None  # for drift verification
    speed: float = Field(default=1.0, gt=0.3, le=2.0)
    pitch_shift: float = 0.0

    @property
    def is_cast(self) -> bool:
        return bool(self.voice_id)


class StyleLock(BaseModel):
    """One look, one sampler, one negative prompt, for the entire film.

    Most "the film looks incoherent" problems are not character problems; they
    are eight different render settings. Style is never written per shot.
    """
    model_config = ConfigDict(extra="forbid")

    look: str = "photoreal, 35mm anamorphic, natural light"
    lora_path: str | None = None
    lora_weight: float = Field(default=0.7, ge=0.0, le=1.5)
    negative_prompt: str = (
        "extra fingers, malformed hands, warped face, text, watermark, "
        "lowres, oversaturated, plastic skin"
    )
    sampler: str = "dpmpp_2m_sde"
    # Part of the lock, not a backend detail: a step-distilled LoRA needs its
    # own scheduler, and the pairing has to be recorded with everything else
    # that must not vary between shots.
    scheduler: str = "karras"
    steps: int = Field(default=30, ge=1)
    cfg: float = Field(default=5.5, ge=0.0)
    width: int = 1344
    height: int = 768
    fps: int = Field(default=24, ge=1)


# --------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------

class CharacterCanon(BaseModel):
    """Aggregated from the whole book, not from one scene.

    A character's hair is described in chapter one and their limp in chapter
    nine; a per-scene extractor would never see both.
    """
    model_config = ConfigDict(extra="forbid")

    age: int | None = None
    gender_presentation: str | None = None
    build: str | None = None
    hair: str | None = None
    eyes: str | None = None
    skin: str | None = None
    marks: str | None = None
    costume_default: str | None = None
    bearing: str | None = None

    # What a renderer can actually draw. `bearing` is excluded on purpose: it
    # is where an extraction puts things a person *does* rather than how they
    # look, and those phrases ("walked the mole without a light of her own",
    # "watched the beam go out and come back") end up in every prompt, crowding
    # out the scene and pulling every frame toward a portrait.
    VISUAL_FIELDS: ClassVar[tuple[str, ...]] = (
        "age", "gender_presentation", "build", "hair", "eyes", "skin",
        "marks", "costume_default",
    )

    def to_prompt(self, limit: int = 140) -> str:
        """A short physical description. Long ones swamp the rest of the prompt."""
        parts = []
        for field in self.VISUAL_FIELDS:
            value = getattr(self, field, None)
            if not value:
                continue
            parts.append(f"{value} years old" if field == "age" else str(value))

        out = ""
        for part in parts:
            candidate = f"{out}, {part}" if out else part
            if len(candidate) > limit:
                break
            out = candidate
        return out


class Character(Record):
    kind: ClassVar[str] = "characters"

    name: str
    aliases: list[str] = Field(default_factory=list)
    importance: Literal["lead", "supporting", "background"] = "supporting"
    canon: CharacterCanon = Field(default_factory=CharacterCanon)
    # State that changes across the book: costume after a death, hair pinned up.
    variants: dict[str, CharacterCanon] = Field(default_factory=dict)
    visual: VisualLock = Field(default_factory=VisualLock)
    voice: VoiceLock = Field(default_factory=VoiceLock)
    evidence: list[Evidence] = Field(default_factory=list)

    def canon_at(self, variant: str | None) -> CharacterCanon:
        """Canon with a named variant's non-null fields laid over it."""
        if not variant or variant not in self.variants:
            return self.canon
        base = self.canon.model_dump()
        for key, value in self.variants[variant].model_dump().items():
            if value is not None:
                base[key] = value
        return CharacterCanon(**base)


class Location(Record):
    kind: ClassVar[str] = "locations"
    DERIVED_FIELDS: ClassVar[frozenset[str]] = frozenset({"plate_image", "plate_depth"})

    name: str
    description: str = ""
    interior: bool = True
    plate_image: str | None = None   # rendered once, reused as a depth source
    plate_depth: str | None = None
    ambience: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class Prop(Record):
    kind: ClassVar[str] = "props"

    name: str
    description: str = ""
    significance: str = ""
    evidence: list[Evidence] = Field(default_factory=list)


class Scene(Record):
    kind: ClassVar[str] = "scenes"

    index: int = Field(ge=0)
    chapter: str | None = None
    span: TextSpan
    summary: str = ""
    location_id: str | None = None
    character_ids: list[str] = Field(default_factory=list)
    prop_ids: list[str] = Field(default_factory=list)
    time_of_day: str | None = None
    mood: str | None = None
    # Which named character variant applies here, e.g. "ch8-12".
    variant: str | None = None
    boundary_reason: str = ""


class Line(Record):
    """One spoken line or one span of narration.

    Audio is rendered before any video, and `duration_s` -- measured, never
    estimated -- is what sets the length of the shot that carries it.
    """
    kind: ClassVar[str] = "lines"
    DERIVED_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"audio_path", "duration_s", "word_timings"}
    )

    scene_id: str
    order: int = Field(ge=0)
    # Dialogue whose speaker could not be attributed is still dialogue; a shot
    # carrying it simply gets no on-camera speaker, which routes it to a
    # cutaway rather than to a lip-sync attempt that would fail.
    dialogue: bool = False
    speaker_id: str | None = None
    text: str
    emotion: Emotion = Emotion.NEUTRAL
    intensity: float = Field(default=0.5, ge=0.0, le=1.0)

    audio_path: str | None = None
    duration_s: float | None = Field(default=None, gt=0)
    word_timings: list[WordTiming] = Field(default_factory=list)

    @property
    def is_narration(self) -> bool:
        return not self.dialogue

    @property
    def is_rendered(self) -> bool:
        return self.audio_path is not None and self.duration_s is not None


class ContinuityLink(BaseModel):
    """Chains one shot's first frame to the previous shot's last frame.

    Deliberately absent across a scene boundary: a hard cut is the one place an
    audience expects everything to change, and chaining across it accumulates
    drift for no benefit.
    """
    model_config = ConfigDict(extra="forbid")

    from_shot_id: str
    denoise: float = Field(default=0.35, ge=0.0, le=1.0)


class Shot(Record):
    kind: ClassVar[str] = "shots"
    DERIVED_FIELDS: ClassVar[frozenset[str]] = frozenset({"keyframe_path", "clip_path"})

    scene_id: str
    index: int = Field(ge=0)

    size: ShotSize = ShotSize.MEDIUM
    angle: ShotAngle = ShotAngle.EYE
    move: CameraMove = CameraMove.STATIC
    transition_in: Transition = Transition.CUT

    location_id: str | None = None
    subject_ids: list[str] = Field(default_factory=list)
    prop_ids: list[str] = Field(default_factory=list)

    action: str = ""              # what happens, in the frame
    composition: str = ""         # how it is framed
    line_ids: list[str] = Field(default_factory=list)

    # Set by the Director. Decides whether the hardest stage runs at all.
    on_camera_speaker: str | None = None

    # Measured from the audio this shot carries -- never guessed.
    duration_s: float | None = Field(default=None, gt=0)
    continuity: ContinuityLink | None = None

    keyframe_path: str | None = None
    clip_path: str | None = None

    def needs_lip_sync(self, floor: float = 0.12) -> bool:
        """Lip-sync is attempted only where it can succeed.

        Sync models degrade badly on small, moving or profile faces, so a shot
        that cannot clear the bar is reframed rather than shipped with a bad
        mouth. Roughly two-thirds of dialogue in real film is covered by
        framings that need no sync at all, and choosing them is free.
        """
        if not self.on_camera_speaker:
            return False
        if self.angle in (ShotAngle.OVER_SHOULDER, ShotAngle.POV):
            return False
        return self.size.face_fraction >= floor


class Meta(Record):
    kind: ClassVar[str] = "meta"

    id: str = "meta"
    title: str = "untitled"
    source_path: str | None = None
    source_hash: str | None = None
    source_words: int = 0
    style: StyleLock = Field(default_factory=StyleLock)
    notes: str = ""


RECORD_TYPES: dict[str, type[Record]] = {
    cls.kind: cls
    for cls in (Meta, Character, Location, Prop, Scene, Line, Shot)
}
