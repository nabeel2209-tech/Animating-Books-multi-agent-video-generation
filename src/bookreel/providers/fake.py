"""Deterministic local backends.

These are not stubs. They write real files with realistic properties, so the
whole pipeline runs end to end with no API key and no GPU:

* speech comes out as a WAV whose length is a plausible reading of the line,
  which is what the audio-first timing consumes;
* keyframes come out as legible storyboard panels, which is exactly what the
  tier-1 review gate needs to show a human;
* clips come out as real Ken Burns animations at the requested duration;
* face embeddings model identity, including a deterministic minority of bad
  seeds, so the identity gate and its retry path are genuinely exercised rather
  than trivially satisfied.
"""

from __future__ import annotations

import hashlib
import math
import struct
import wave
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo
from pydantic import BaseModel

from ..bible.models import WordTiming
from ..hashing import content_hash
from ..timing import count_syllables, estimate_duration, frames_for
from .base import (
    ImageRequest, ImageResult, SpeechRequest, SpeechResult, VideoRequest, VideoResult,
)

SAMPLE_RATE = 22050
EMBED_DIMS = 64
IDENTITY_KEY = "bookreel:identity"
SEED_KEY = "bookreel:seed"


# --------------------------------------------------------------------------
# deterministic pseudo-randomness
# --------------------------------------------------------------------------

def _stream(seed: str) -> Any:
    """Endless deterministic floats in [-1, 1) derived from a string."""
    counter = 0
    while True:
        block = hashlib.sha256(f"{seed}:{counter}".encode()).digest()
        for index in range(0, 32, 4):
            value = struct.unpack(">I", block[index : index + 4])[0]
            yield value / 2**31 - 1.0
        counter += 1


def _unit_vector(seed: str, dims: int = EMBED_DIMS) -> list[float]:
    source = _stream(seed)
    values = [next(source) for _ in range(dims)]
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _palette(seed: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(seed.encode()).digest()
    hue = digest[0] / 255.0
    red, green, blue = [
        int(70 + 90 * (0.5 + 0.5 * math.sin(2 * math.pi * (hue + phase))))
        for phase in (0.0, 1 / 3, 2 / 3)
    ]
    return red, green, blue


# --------------------------------------------------------------------------
# speech
# --------------------------------------------------------------------------

class FakeSpeech:
    """Renders a WAV whose duration is a plausible reading of the text."""

    name = "fake-tts"

    def speak(self, request: SpeechRequest, out: Path) -> SpeechResult:
        from ..timing import emphasis_for

        duration = estimate_duration(
            request.text, speed=request.speed, emphasis=emphasis_for(request.intensity)
        )
        frames = int(duration * SAMPLE_RATE)
        # A quiet formant-ish tone, so the file is inspectable rather than empty.
        # Keyed on a content hash rather than `hash()`, which Python salts per
        # process: that made this backend write byte-different WAVs for
        # identical input, so one cache key held differing bytes across runs.
        tone = int(content_hash(request.voice_id, strip_volatile=False)[:8], 16)
        base = 110 + (tone % 7) * 18
        samples = bytearray()
        for index in range(frames):
            t = index / SAMPLE_RATE
            envelope = min(1.0, t * 8, (duration - t) * 8) * 0.18
            value = envelope * math.sin(2 * math.pi * base * t)
            samples += struct.pack("<h", int(max(-1.0, min(1.0, value)) * 32767))

        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(SAMPLE_RATE)
            handle.writeframes(bytes(samples))

        return SpeechResult(
            path=str(out),
            duration_s=round(frames / SAMPLE_RATE, 4),
            meta={"voice_id": request.voice_id, "emotion": request.emotion, "backend": self.name},
        )


class ProportionalAligner:
    """Distributes word timings across the measured duration by syllable weight.

    A real run uses WhisperX. This is close enough to drive subtitles and the
    Editor's word-level cut points, and it consumes the same measured duration.
    """

    name = "proportional-aligner"

    def align(self, audio: Path, text: str) -> list[WordTiming]:
        with wave.open(str(audio), "rb") as handle:
            duration = handle.getnframes() / handle.getframerate()

        words = text.split()
        if not words:
            return []
        weights = [max(1, count_syllables(word)) for word in words]
        total = sum(weights)

        timings: list[WordTiming] = []
        cursor = 0.0
        for word, weight in zip(words, weights):
            span = duration * weight / total
            timings.append(
                WordTiming(word=word, start=round(cursor, 4), end=round(cursor + span, 4))
            )
            cursor += span
        return timings


# --------------------------------------------------------------------------
# image
# --------------------------------------------------------------------------

class FakeImage:
    """Renders a legible storyboard panel and stamps identity into the file.

    The stamp is how FakeFace can model identity without a real face model: the
    panel records who it depicts and which seed drew it, and the embedder reads
    that back. A real backend replaces both halves at once.
    """

    name = "fake-t2i"

    # A deterministic minority of seeds render a "bad take" that the identity
    # gate rejects, so the retry path is exercised on every run.
    BAD_SEED_MODULUS = 6

    def __init__(self, font_size: int = 15) -> None:
        self._font = _load_font(font_size)
        self._small = _load_font(max(11, font_size - 3))

    def generate(self, request: ImageRequest, out: Path) -> ImageResult:
        width, height = request.style.width, request.style.height
        subject = request.identities[0].character_id if request.identities else "empty"
        is_bad_take = (request.seed % self.BAD_SEED_MODULUS) == 0 and bool(request.identities)

        canvas = Image.new("RGB", (width, height), _palette(request.depth_source or subject))
        draw = ImageDraw.Draw(canvas)

        # A horizon line and a subject block: enough structure to read as a
        # composition rather than a colour swatch.
        draw.rectangle([0, int(height * 0.62), width, height], fill=_shade(canvas.getpixel((0, 0)), 0.68))
        block = int(height * 0.30)
        centre = width // 2
        draw.rectangle(
            [centre - block // 3, int(height * 0.62) - block, centre + block // 3, int(height * 0.62)],
            fill=_shade(_palette(subject), 1.25),
        )

        _wrapped(draw, (24, 20), request.prompt, self._font, width - 48, (245, 245, 245), max_lines=4)
        footer = f"seed {request.seed}  |  {subject}" + ("  |  BAD TAKE" if is_bad_take else "")
        draw.text((24, height - 30), footer, font=self._small, fill=(235, 235, 235))

        info = PngInfo()
        info.add_text(IDENTITY_KEY, ",".join(i.character_id for i in request.identities))
        info.add_text(SEED_KEY, str(request.seed))
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out, "PNG", pnginfo=info)

        return ImageResult(
            path=str(out), seed=request.seed,
            meta={"backend": self.name, "bad_take": is_bad_take},
        )


class FakeFace:
    """Models identity well enough to make the gate mean something."""

    name = "fake-arcface"

    def reference(self, character_id: str) -> list[float]:
        """The mean embedding a turnaround sheet would produce."""
        return _unit_vector(f"identity:{character_id}")

    def embed(self, image: Path) -> list[float]:
        with Image.open(image) as handle:
            identity = (handle.text or {}).get(IDENTITY_KEY, "")
            seed = (handle.text or {}).get(SEED_KEY, "0")
        if not identity:
            return _unit_vector(f"noface:{image.name}")

        primary = identity.split(",")[0]
        base = self.reference(primary)
        # Bad takes drift far enough to fall under the 0.55 floor.
        is_bad = (int(seed) % FakeImage.BAD_SEED_MODULUS) == 0
        source = _stream(f"jitter:{primary}:{seed}")
        scale = (1.7 + 0.7 * abs(next(source))) if is_bad else (0.30 + 0.40 * abs(next(source)))
        noise = _unit_vector(f"noise:{primary}:{seed}")
        return [b + scale * n for b, n in zip(base, noise)]

    def similarity(self, a: list[float], b: list[float]) -> float:
        return round(_cosine(a, b), 4)


# --------------------------------------------------------------------------
# video
# --------------------------------------------------------------------------

class FakeVideo:
    """Ken Burns over the keyframe: a real animatic, at the requested duration.

    Motion magnitude is honoured because identity drift scales with it, and the
    animatic is where a human judges whether a shot moves too much.
    """

    name = "fake-i2v"
    MAX_FRAMES = 120

    def animate(self, request: VideoRequest, out: Path) -> VideoResult:
        frames_wanted = frames_for(request.duration_s, request.fps)
        frames_drawn = min(frames_wanted, self.MAX_FRAMES)

        with Image.open(request.first_frame) as handle:
            source = handle.convert("RGB")
            info = handle.text or {}
        width, height = source.size

        zoom = 0.06 + 0.10 * request.motion
        drift = 0.04 * request.motion
        frames: list[Image.Image] = []
        for index in range(frames_drawn):
            progress = index / max(1, frames_drawn - 1)
            scale = 1.0 - zoom * progress
            crop_w, crop_h = int(width * scale), int(height * scale)
            left = int((width - crop_w) * (0.5 + drift * (progress - 0.5)))
            top = int((height - crop_h) * 0.5)
            frames.append(
                source.crop((left, top, left + crop_w, top + crop_h)).resize((width, height))
            )

        out.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(
            out, "GIF", save_all=True, append_images=frames[1:],
            duration=int(1000 * request.duration_s / frames_drawn), loop=0, optimize=True,
        )
        return VideoResult(
            path=str(out), duration_s=request.duration_s, frames=frames_wanted,
            meta={"backend": self.name, "motion": request.motion,
                  "rendered_frames": frames_drawn, "identity": info.get(IDENTITY_KEY, "")},
        )


class FakeLipSync:
    """Passes the clip through and scores it the way SyncNet would."""

    name = "fake-latentsync"

    def apply(self, video: Path, audio: Path, out: Path) -> VideoResult:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(video.read_bytes())
        with wave.open(str(audio), "rb") as handle:
            duration = handle.getnframes() / handle.getframerate()
        return VideoResult(
            path=str(out), duration_s=round(duration, 4), frames=0,
            meta={"backend": self.name, "synced": True},
        )

    def score(self, video: Path, audio: Path) -> float:
        """LSE-C style confidence; the gate sits at 6.0."""
        source = _stream(f"sync:{video.name}:{audio.name}")
        return round(5.0 + 3.5 * abs(next(source)), 3)


# --------------------------------------------------------------------------
# language model
# --------------------------------------------------------------------------

class ScriptedLLM:
    """Returns registered answers; raises loudly on an unscripted prompt.

    Tests should never depend on a model's mood, and an unscripted call is a
    test that has drifted from what it claims to check.
    """

    name = "scripted-llm"

    def __init__(self, answers: dict[str, Any] | None = None) -> None:
        self.answers = dict(answers or {})
        self.calls: list[tuple[str, str]] = []

    def register(self, marker: str, answer: Any) -> None:
        self.answers[marker] = answer

    def complete(self, *, system: str, user: str, schema: type[BaseModel] | None = None) -> Any:
        self.calls.append((system, user))
        for marker, answer in self.answers.items():
            if marker in user or marker in system:
                if schema is not None and isinstance(answer, dict):
                    return schema.model_validate(answer)
                return answer
        raise LookupError(
            f"ScriptedLLM has no answer matching this prompt: {user[:160]!r}"
        )


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                      # Pillow < 10.1
        return ImageFont.load_default()


def _shade(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(channel * factor))) for channel in rgb)  # type: ignore[return-value]


def _wrapped(draw, origin, text, font, max_width, fill, max_lines=4) -> None:
    words, lines, current = text.split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
            if len(lines) == max_lines:
                break
    if current and len(lines) < max_lines:
        lines.append(current)
    x, y = origin
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += font.size + 5 if hasattr(font, "size") else 16


def local_backends():
    """The full local stack, wired together."""
    from .base import Backends
    return Backends(
        llm=ScriptedLLM(), image=FakeImage(), video=FakeVideo(), speech=FakeSpeech(),
        aligner=ProportionalAligner(), face=FakeFace(), lipsync=FakeLipSync(),
    )
