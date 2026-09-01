"""The sound bed: ambience and a drone, synthesised rather than sourced."""

from pathlib import Path

import pytest

from bookreel.agents.sound import (
    INTERIOR_ROOM, MUFFLED_WATER, OUTDOOR_WATER, OUTDOOR_WIND, SoundDesigner,
)
from bookreel.bible import Bible, Location, Scene
from bookreel.cache import AssetCache
from bookreel.editor import ffmpeg_available

CORPUS = Path(__file__).resolve().parent / "fixtures" / "tiny.txt"
HAVE_FFMPEG, FFMPEG_DETAIL = ffmpeg_available()
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason=FFMPEG_DETAIL)


@pytest.fixture
def designer(tmp_path):
    return SoundDesigner(AssetCache(tmp_path / "cache"))


def _loc(**kwargs):
    kwargs.setdefault("id", "x")
    kwargs.setdefault("name", "somewhere")
    kwargs.setdefault("description", "")
    return Location(**kwargs)


class TestAmbienceFollowsThePlace:
    def test_open_water_gets_water_and_wind(self, designer):
        got = designer.ambience_for(_loc(name="the harbour", interior=False,
                                         description="net sheds and a stone mole"))
        assert got == [OUTDOOR_WATER, OUTDOOR_WIND]

    def test_a_room_gets_room_tone(self, designer):
        got = designer.ambience_for(_loc(name="the office", interior=True,
                                         description="up a narrow stair"))
        assert got == [INTERIOR_ROOM]

    def test_a_room_by_the_water_hears_it_muffled(self, designer):
        got = designer.ambience_for(_loc(name="the lamphouse", interior=True,
                                         description="by the water's edge"))
        assert got == [INTERIOR_ROOM, MUFFLED_WATER]

    def test_harbourmaster_is_a_room_not_a_quay(self, designer):
        """Substring matching put the sea inside an office."""
        got = designer.ambience_for(_loc(name="the harbourmaster's office",
                                         interior=False,
                                         description="above the chandlery, up a narrow stair"))
        assert got == [INTERIOR_ROOM]

    def test_outside_beats_a_wrong_interior_flag(self, designer):
        got = designer.ambience_for(_loc(name="outside the lamphouse", interior=True,
                                         description="on the cold stone"))
        assert OUTDOOR_WATER in got

    def test_an_unknown_place_still_gets_something(self, designer):
        assert designer.ambience_for(None) == [INTERIOR_ROOM]


class TestKeyFollowsMood:
    def test_grief_and_tension_are_minor(self, designer):
        assert designer.key_for("damp and somber") == "minor"
        assert designer.key_for("concerned and tense") == "minor"

    def test_stillness_is_warm(self, designer):
        assert designer.key_for("calm and traditional") == "warm"

    def test_an_unstated_mood_is_left_open(self, designer):
        assert designer.key_for(None) == "open"
        assert designer.key_for("something else entirely") == "open"


@pytest.fixture
def bible(tmp_path):
    b = Bible.create(tmp_path / "bible", title="t", source_path=CORPUS)
    from bookreel.agents import Librarian

    Librarian().ingest(b)
    b.put(Location(id="harbour", name="the harbour", interior=False,
                   description="net sheds and a stone mole"), by="t")
    for scene in b.all(Scene):
        scene.location_id, scene.mood = "harbour", "damp and somber"
        b.put(scene, by="t")
    return b


class TestThePlan:
    def test_one_entry_per_scene_with_a_duration(self, designer, bible):
        durations = {s.id: 10.0 for s in bible.all(Scene)}
        plan = designer.plan(bible, durations)
        assert len(plan) == bible.count(Scene)
        assert all(entry["seconds"] == 10.0 for entry in plan)

    def test_scenes_with_no_duration_are_skipped(self, designer, bible):
        durations = {bible.all(Scene)[0].id: 10.0}
        assert len(designer.plan(bible, durations)) == 1


@needs_ffmpeg
class TestTheBedIsRealAudio:
    def test_it_renders_a_wav_of_the_right_length(self, designer, bible, tmp_path):
        import wave

        durations = {s.id: 4.0 for s in bible.all(Scene)}
        out = tmp_path / "bed.wav"
        result = designer.build_bed(bible, durations, out)

        assert out.exists()
        with wave.open(str(out), "rb") as handle:
            seconds = handle.getnframes() / handle.getframerate()
        assert seconds == pytest.approx(result["seconds"], abs=0.2)

    def test_it_is_not_silence(self, designer, bible, tmp_path):
        import struct
        import wave

        durations = {s.id: 3.0 for s in bible.all(Scene)}
        out = tmp_path / "bed.wav"
        designer.build_bed(bible, durations, out)
        with wave.open(str(out), "rb") as handle:
            frames = handle.readframes(min(handle.getnframes(), 40000))
        values = struct.unpack(f"<{len(frames)//2}h", frames)
        assert max(abs(v) for v in values) > 200, "the bed is silent"

    def test_a_second_build_is_cached(self, designer, bible, tmp_path):
        durations = {s.id: 3.0 for s in bible.all(Scene)}
        designer.build_bed(bible, durations, tmp_path / "a.wav")
        before = len(designer.cache)
        designer.cache.stats.hits = designer.cache.stats.misses = 0
        designer.build_bed(bible, durations, tmp_path / "b.wav")
        assert len(designer.cache) == before
        assert designer.cache.stats.misses == 0

    def test_nothing_to_score_is_an_error(self, designer, bible, tmp_path):
        with pytest.raises(ValueError, match="nothing to score"):
            designer.build_bed(bible, {}, tmp_path / "x.wav")
