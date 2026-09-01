"""Ambience and a music bed, synthesised rather than sourced.

The film had dialogue over silence, which reads as a slideshow however good the
pictures are. Rooms have tone, water has movement, and a scene with none of that
sounds like a recording booth.

Everything here is generated with ffmpeg's own sources, so there is nothing to
download and no licence to honour. That rules out composed music -- what a
drone can do is hold a key and a mood under the narration, which for a story
told at this pace is most of what a score is doing anyway.

The bed is built once for the whole film and ducked under speech, rather than
laid per shot: a bed that restarts at every cut announces the cut.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..bible.models import Location, Scene
from ..bible.store import Bible
from ..cache import AssetCache

AUDIO_RATE = 48000


@dataclass(frozen=True)
class Ambience:
    """One ffmpeg source chain, and how loud it sits."""

    name: str
    chain: str
    gain: float


# Keyword -> the sound a place makes. Matched against the location's name and
# description, so the Lore Keeper's own words choose the ambience.
OUTDOOR_WATER = Ambience(
    "water",
    "anoisesrc=c=brown:a=0.9,lowpass=f=520,highpass=f=60,apulsator=hz=0.09:amount=0.5",
    0.16,
)
OUTDOOR_WIND = Ambience(
    "wind",
    "anoisesrc=c=pink:a=0.9,lowpass=f=900,highpass=f=180,apulsator=hz=0.045:amount=0.65",
    0.11,
)
INTERIOR_ROOM = Ambience(
    "room",
    "anoisesrc=c=brown:a=0.9,lowpass=f=180,highpass=f=40",
    0.05,
)
# Water heard through a wall. A harbourmaster's office is still by the sea.
MUFFLED_WATER = Ambience(
    "muffled water",
    "anoisesrc=c=brown:a=0.9,lowpass=f=220,highpass=f=50,apulsator=hz=0.06:amount=0.35",
    0.06,
)

# Matched on word boundaries: "harbourmaster's office" is a room, not a quay,
# and a substring test puts the sea inside it.
WATER_WORDS = ("harbour", "harbor", "sea", "water", "mole", "quay", "shore",
               "wharf", "dock", "boat", "tide", "lamphouse", "jetty")
# The `interior` flag is set by an extraction and is not always right -- the
# office above the chandlery came back marked exterior -- so the words get a
# say as well.
INTERIOR_WORDS = ("office", "room", "kitchen", "indoors", "inside", "stair",
                  "hall", "cabin", "parlour", "shop")
EXTERIOR_WORDS = ("outside", "outdoors", "open air")

# Mood -> a drone. Minor for grief and tension, open fifths for stillness;
# frequencies are a root, a fifth, and the third that sets the colour.
MOODS: dict[str, tuple[float, ...]] = {
    "minor": (110.00, 164.81, 130.81),   # A2, E3, C3
    "open":  (110.00, 164.81, 220.00),   # A2, E3, A3 -- no third, unresolved
    "warm":  (130.81, 196.00, 164.81),   # C3, G3, E3
}
MINOR_WORDS = ("somber", "sombre", "grief", "grieving", "tense", "cold", "weary",
               "afraid", "dread", "concerned", "distracted")
WARM_WORDS = ("calm", "warm", "quiet", "reflective", "traditional", "still")


class SoundDesigner:
    """Builds one continuous bed for the film."""

    name = "sound"

    def __init__(self, cache: AssetCache, *, binary: str = "ffmpeg",
                 music_gain: float = 0.055) -> None:
        self.cache = cache
        self.binary = binary
        self.music_gain = music_gain

    # -- choices -----------------------------------------------------------

    @staticmethod
    def _mentions(text: str, words: tuple[str, ...]) -> bool:
        return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)

    def ambience_for(self, location: Location | None) -> list[Ambience]:
        """What a place sounds like.

        Inside near water gets room tone with the sea muffled behind it, which
        is a different sound from standing on the mole -- and is the difference
        between a harbourmaster's office and a quay.
        """
        if location is None:
            return [INTERIOR_ROOM]

        text = f"{location.name} {location.description}".lower()
        watery = self._mentions(text, WATER_WORDS)
        indoors = (
            not self._mentions(text, EXTERIOR_WORDS)
            and (location.interior or self._mentions(text, INTERIOR_WORDS))
        )

        if indoors:
            return [INTERIOR_ROOM, MUFFLED_WATER] if watery else [INTERIOR_ROOM]
        if watery:
            return [OUTDOOR_WATER, OUTDOOR_WIND]
        return [OUTDOOR_WIND, INTERIOR_ROOM]

    def key_for(self, mood: str | None) -> str:
        text = (mood or "").lower()
        if any(word in text for word in MINOR_WORDS):
            return "minor"
        if any(word in text for word in WARM_WORDS):
            return "warm"
        return "open"

    # -- building ----------------------------------------------------------

    def plan(self, bible: Bible, durations: dict[str, float]) -> list[dict]:
        """One entry per scene: how long it runs, what it sounds like."""
        plan = []
        for scene in bible.all(Scene):
            seconds = durations.get(scene.id, 0.0)
            if seconds <= 0:
                continue
            location = bible.find(Location, scene.location_id) if scene.location_id else None
            plan.append({
                "scene": scene.id,
                "seconds": round(seconds, 3),
                "ambience": [a.name for a in self.ambience_for(location)],
                "key": self.key_for(scene.mood),
                "location": location.name if location else None,
            })
        return plan

    def build_bed(self, bible: Bible, durations: dict[str, float], out: Path) -> dict:
        """Render the whole bed: ambience and drone, one segment per scene."""
        plan = self.plan(bible, durations)
        if not plan:
            raise ValueError("no scene has a duration, so there is nothing to score")

        entry = self.cache.produce(
            kind="sound.bed",
            deps={"plan": _hash(plan)},
            params={"gain": self.music_gain, "rate": AUDIO_RATE},
            ext=".wav",
            build=lambda path: self._render(plan, path),
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(entry.file.read_bytes())
        return {"scenes": len(plan), "path": str(out),
                "seconds": round(sum(p["seconds"] for p in plan), 2)}

    def _render(self, plan: list[dict], out: Path) -> dict:
        """One ffmpeg invocation: every scene's bed, concatenated."""
        by_name = {a.name: a for a in
                   (OUTDOOR_WATER, OUTDOOR_WIND, INTERIOR_ROOM, MUFFLED_WATER)}
        parts, labels = [], []

        for index, entry in enumerate(plan):
            seconds = entry["seconds"]
            legs = []
            for slot, ambience_name in enumerate(entry["ambience"]):
                ambience = by_name[ambience_name]
                label = f"[a{index}_{slot}]"
                parts.append(
                    f"{ambience.chain.replace('anoisesrc=', f'anoisesrc=d={seconds}:', 1)},"
                    f"volume={ambience.gain}{label}"
                )
                legs.append(label)
            for slot, freq in enumerate(MOODS[entry["key"]]):
                label = f"[m{index}_{slot}]"
                parts.append(
                    f"sine=f={freq}:d={seconds}:r={AUDIO_RATE},"
                    f"volume={self.music_gain}{label}"
                )
                legs.append(label)

            mixed = f"[s{index}]"
            # A slow fade at each end so scene changes breathe instead of click.
            fade = min(1.5, seconds / 3)
            parts.append(
                f"{''.join(legs)}amix=inputs={len(legs)}:normalize=0,"
                f"afade=t=in:st=0:d={fade:.3f},"
                f"afade=t=out:st={max(0.0, seconds - fade):.3f}:d={fade:.3f}{mixed}"
            )
            labels.append(mixed)

        parts.append(f"{''.join(labels)}concat=n={len(labels)}:v=0:a=1[bed]")
        command = [
            self.binary, "-y", "-loglevel", "error",
            "-filter_complex", ";".join(parts),
            "-map", "[bed]", "-ar", str(AUDIO_RATE), "-ac", "2", str(out),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            tail = "\n".join(result.stderr.strip().splitlines()[-8:])
            raise RuntimeError(f"bed synthesis failed:\n{tail}")
        return {"scenes": len(plan)}


def _hash(value) -> str:
    from ..hashing import content_hash
    return content_hash(value, strip_volatile=False)
