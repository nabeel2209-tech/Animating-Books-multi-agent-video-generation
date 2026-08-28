"""Backend interfaces.

Every generative backend sits behind a narrow protocol, because the video models
will be replaced twice before this project ends. Nothing above this layer names
a vendor; agents ask for a keyframe, not for SDXL.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ..bible.models import StyleLock, WordTiming


# --------------------------------------------------------------------------
# requests
# --------------------------------------------------------------------------

class IdentityRef(BaseModel):
    """One character's locks, resolved for a single generation."""
    model_config = ConfigDict(extra="forbid")

    character_id: str
    lora_path: str | None = None
    lora_weight: float = 0.8
    face_embedding: str | None = None
    # The picture the adapter conditions on -- casting's chosen portrait. The
    # embedding above is what scores the result; this is what steers it.
    reference_image: str | None = None
    # 0.8 is where identity clears the gate while the prompt still controls
    # the frame. At 1.0 the face is stronger (0.766) but the reference's plain
    # background starts replacing the scene, so a kitchen stops being a kitchen.
    adapter_weight: float = Field(default=0.8, ge=0.0, le=1.5)
    appearance: str = ""


class ImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str
    style: StyleLock
    identities: list[IdentityRef] = Field(default_factory=list)
    depth_source: str | None = None      # the location plate
    init_image: str | None = None        # continuity chain from the previous shot
    init_denoise: float = 0.35
    seed: int = 0


class VideoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first_frame: str
    prompt: str
    duration_s: float = Field(gt=0)
    fps: int = 24
    # Identity drift scales with motion, so this is a cap, not a preference.
    motion: float = Field(default=0.3, ge=0.0, le=1.0)
    seed: int = 0


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    voice_id: str
    reference_audio: str | None = None
    emotion: str = "neutral"
    intensity: float = 0.5
    speed: float = 1.0


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------

class ImageResult(BaseModel):
    path: str
    seed: int
    meta: dict[str, Any] = {}


class VideoResult(BaseModel):
    path: str
    duration_s: float
    frames: int
    meta: dict[str, Any] = {}


class SpeechResult(BaseModel):
    path: str
    # Measured, never estimated. This is what sets the length of the shot that
    # carries the line, which is why sync is a schedule rather than a repair.
    duration_s: float
    meta: dict[str, Any] = {}


# --------------------------------------------------------------------------
# protocols
# --------------------------------------------------------------------------

@runtime_checkable
class LLM(Protocol):
    def complete(self, *, system: str, user: str, schema: type[BaseModel] | None = None) -> Any:
        """Return parsed structured output when `schema` is given, else text."""


@runtime_checkable
class TextToImage(Protocol):
    def generate(self, request: ImageRequest, out: Path) -> ImageResult: ...


@runtime_checkable
class ImageToVideo(Protocol):
    def animate(self, request: VideoRequest, out: Path) -> VideoResult: ...


@runtime_checkable
class SpeechSynth(Protocol):
    def speak(self, request: SpeechRequest, out: Path) -> SpeechResult: ...


@runtime_checkable
class Aligner(Protocol):
    def align(self, audio: Path, text: str) -> list[WordTiming]: ...


@runtime_checkable
class FaceEmbedder(Protocol):
    def embed(self, image: Path) -> list[float]: ...
    def similarity(self, a: list[float], b: list[float]) -> float: ...


@runtime_checkable
class LipSync(Protocol):
    def apply(self, video: Path, audio: Path, out: Path) -> VideoResult: ...
    def score(self, video: Path, audio: Path) -> float:
        """SyncNet-style confidence. Higher is better; the gate sits at 6."""


class Backends(BaseModel):
    """The set of backends a run is wired to. Swapped wholesale for a real run."""
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    llm: Any = None
    image: Any = None
    video: Any = None
    speech: Any = None
    aligner: Any = None
    face: Any = None
    lipsync: Any = None
