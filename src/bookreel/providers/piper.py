"""Local speech synthesis through Piper.

Runs on the user's own machine at no cost, on onnxruntime rather than torch, so
it adds no heavy dependency. Voices are small enough to keep several around.

The multi-speaker VCTK model is the casting bank the design asks for: 109
distinct speakers addressed by id, so a character's voice is chosen once and
then fixed for the whole film by writing that id into the bible.

Duration is always read back off the file that was written. The pipeline sets
shot lengths from measured speech, and an estimate would quietly desynchronise
the cut from the picture.
"""

from __future__ import annotations

import json
import re
import wave
from pathlib import Path
from typing import Any, Sequence

from ..bible.models import WordTiming
from ..hashing import content_hash
from .base import SpeechRequest, SpeechResult

DEFAULT_VOICES_DIR = Path.home() / ".local" / "share" / "piper-voices"
CAST_MODEL = "en_GB-vctk-medium"      # 109 speakers, one per character
NARRATOR_MODEL = "en_GB-cori-high"    # single voice, kept apart from the cast

# A heavier line is read a little slower; an urgent one a little faster.
EMOTION_PACE = {
    "grieving": 1.12, "afraid": 0.95, "tense": 0.97, "urgent": 0.90,
    "angry": 0.94, "warm": 1.05, "wry": 1.03, "neutral": 1.0,
}


class PiperError(RuntimeError):
    pass


class PiperSpeech:
    """A `SpeechSynth` that runs locally."""

    name = "piper"

    def __init__(
        self,
        *,
        voices_dir: Path | str = DEFAULT_VOICES_DIR,
        cast_model: str = CAST_MODEL,
        narrator_model: str = NARRATOR_MODEL,
    ) -> None:
        self.voices_dir = Path(voices_dir)
        self.cast_model = cast_model
        self.narrator_model = narrator_model
        self._voices: dict[str, Any] = {}
        self._speaker_maps: dict[str, dict[str, int]] = {}
        self.spoken = 0

    # -- availability ------------------------------------------------------

    def availability(self) -> tuple[bool, str]:
        missing = [
            name for name in (self.cast_model, self.narrator_model)
            if not (self.voices_dir / f"{name}.onnx").exists()
        ]
        if missing:
            return False, (
                f"piper voices missing: {', '.join(missing)}. Get them with: "
                f"python -m piper.download_voices {' '.join(missing)}"
            )
        try:
            self._load(self.cast_model)
        except Exception as exc:  # noqa: BLE001
            return False, f"piper voice would not load ({type(exc).__name__}: {exc})"
        speakers = len(self._speaker_maps.get(self.cast_model, {}))
        return True, f"Piper ready ({self.cast_model}, {speakers} speakers)"

    def _load(self, model: str):
        if model not in self._voices:
            from piper import PiperVoice

            path = self.voices_dir / f"{model}.onnx"
            if not path.exists():
                raise PiperError(f"voice not found: {path}")
            self._voices[model] = PiperVoice.load(str(path))
            config = json.loads((self.voices_dir / f"{model}.onnx.json").read_text())
            self._speaker_maps[model] = config.get("speaker_id_map") or {}
        return self._voices[model]

    # -- casting -----------------------------------------------------------

    def resolve(self, voice_id: str | None) -> tuple[str, int | None]:
        """Map a bible voice id onto a model and a speaker within it.

        `vctk_p225` picks speaker p225 of the multi-speaker model; anything
        else, including no id at all, is the narrator.
        """
        match = re.fullmatch(r"vctk[_-](p?\d+)", (voice_id or "").strip(), re.I)
        if not match:
            return self.narrator_model, None

        self._load(self.cast_model)
        speakers = self._speaker_maps[self.cast_model]
        name = match.group(1)
        for candidate in (name, f"p{name}", name.lstrip("p")):
            if candidate in speakers:
                return self.cast_model, speakers[candidate]
        # An id that is not in this bank would otherwise silently become the
        # narrator, and two characters would share a voice without anyone
        # noticing. Spread unknown ids deterministically across the bank.
        #
        # Deterministically means across processes, so this cannot use `hash()`:
        # Python salts it per process, which would have given such a character a
        # different voice on every restart -- a casting decision that silently
        # changes between runs of the same film.
        ordered = sorted(speakers)
        index = int(content_hash(name, strip_volatile=False)[:8], 16) % len(ordered)
        return self.cast_model, speakers[ordered[index]]

    def voices(self) -> list[str]:
        self._load(self.cast_model)
        return [f"vctk_{name}" for name in sorted(self._speaker_maps[self.cast_model])]

    # -- synthesis ---------------------------------------------------------

    def speak(self, request: SpeechRequest, out: Path) -> SpeechResult:
        from piper import SynthesisConfig

        model, speaker_id = self.resolve(request.voice_id)
        voice = self._load(model)

        pace = EMOTION_PACE.get(request.emotion, 1.0)
        # Intensity nudges pace in the same direction the emotion already leans.
        pace *= 1.0 + (pace - 1.0) * (request.intensity - 0.5)
        config = SynthesisConfig(
            speaker_id=speaker_id,
            length_scale=max(0.4, pace / max(request.speed, 0.1)),
            normalize_audio=True,
        )

        out.parent.mkdir(parents=True, exist_ok=True)
        alignments = None
        with wave.open(str(out), "wb") as handle:
            try:
                alignments = voice.synthesize_wav(
                    request.text, handle, syn_config=config, include_alignments=True
                )
            except TypeError:
                voice.synthesize_wav(request.text, handle, syn_config=config)

        with wave.open(str(out), "rb") as handle:
            duration = handle.getnframes() / handle.getframerate()

        self.spoken += 1
        return SpeechResult(
            path=str(out), duration_s=round(duration, 4),
            meta={"backend": self.name, "model": model, "speaker_id": speaker_id,
                  "emotion": request.emotion,
                  "aligned": bool(alignments)},
        )


# Piper exposes phoneme alignments for some voices but returned none for these,
# so word timings still come from ProportionalAligner. That is honest: dividing
# the measured clip by syllable weight is an estimate, and calling it anything
# else would be worse than the estimate itself.


def resolve_speech(**kwargs: Any) -> tuple[PiperSpeech | None, str]:
    """Return a local speech backend, or None plus why not."""
    speech = PiperSpeech(**kwargs)
    ok, reason = speech.availability()
    return (speech, reason) if ok else (None, reason)
