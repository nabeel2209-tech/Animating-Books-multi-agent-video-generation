"""Cutting the film.

Every assertion is against the file ffmpeg actually produced, read back with
ffprobe. A muxer that is only checked against its own intentions is not checked.
"""

import json
import subprocess
from pathlib import Path

import pytest

from bookreel.bible import Bible, Line, Shot, Transition
from bookreel.editor import Editor, FFmpegError, ffmpeg_available, probe_duration
from bookreel.run import Showrunner, Studio, Tier

CORPUS = Path(__file__).resolve().parent / "fixtures" / "tiny.txt"
HAVE_FFMPEG, FFMPEG_DETAIL = ffmpeg_available()
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason=FFMPEG_DETAIL)


def _probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration:stream=codec_type,codec_name,width,height,duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    streams = {item["codec_type"]: item for item in data["streams"]}
    return float(data["format"]["duration"]), streams


def _seconds(stamp: str) -> float:
    hours, minutes, rest = stamp.split(":")
    secs, millis = rest.split(",")
    return int(hours) * 3600 + int(minutes) * 60 + int(secs) + int(millis) / 1000


def _cues(path):
    blocks = Path(path).read_text().strip().split("\n\n")
    out = []
    for block in blocks:
        rows = block.splitlines()
        start, end = rows[1].split(" --> ")
        out.append((_seconds(start), _seconds(end), "\n".join(rows[2:])))
    return out


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    """One full run at final tier, reused by every test in the module."""
    root = tmp_path_factory.mktemp("film")
    bible = Bible.create(root / "bible", title="Tiny", source_path=CORPUS)
    meta = bible.meta
    meta.style.width, meta.style.height, meta.style.fps = 320, 180, 24
    bible.put(meta, by="test", reason="small frames keep the suite quick")

    # Explicit about every backend: this fixture is module-scoped, so it is the
    # kind of place a live engine can sneak in unnoticed.
    studio = Studio(
        root, candidates=2, model=None, auto_approve=True,
        image_backend="fake", face_backend="fake", casting=False,
    )
    Showrunner(studio).start(Tier.FINAL)
    studio.reload()
    return studio


class TestAvailability:
    def test_a_missing_binary_says_how_to_install_it(self):
        ok, detail = ffmpeg_available("definitely-not-a-real-binary")
        assert not ok and "brew install ffmpeg" in detail

    @needs_ffmpeg
    def test_the_real_binary_is_detected(self):
        ok, detail = ffmpeg_available()
        assert ok and "ffmpeg version" in detail


@needs_ffmpeg
class TestTheCut:
    def test_it_produces_a_playable_h264_file(self, rendered, tmp_path):
        report = Editor(rendered.bible, rendered.cache, rendered.run_dir).render(
            tmp_path / "out.mp4"
        )
        duration, streams = _probe(report.path)

        assert streams["video"]["codec_name"] == "h264"
        assert streams["audio"]["codec_name"] == "aac"
        assert duration > 1.0

    def test_the_frame_size_comes_from_the_style_lock(self, rendered, tmp_path):
        report = Editor(rendered.bible, rendered.cache, rendered.run_dir).render(
            tmp_path / "out.mp4"
        )
        _, streams = _probe(report.path)
        style = rendered.bible.meta.style
        assert (streams["video"]["width"], streams["video"]["height"]) == (
            style.width, style.height
        )

    def test_audio_and_video_end_together(self, rendered, tmp_path):
        """Chained acrossfade silently runs the sound late; this catches that."""
        report = Editor(rendered.bible, rendered.cache, rendered.run_dir).render(
            tmp_path / "out.mp4"
        )
        _, streams = _probe(report.path)
        video = float(streams["video"]["duration"])
        audio = float(streams["audio"]["duration"])
        assert abs(video - audio) < 0.10, f"A/V drift {abs(video - audio):.3f}s"

    def test_the_report_states_the_real_duration(self, rendered, tmp_path):
        report = Editor(rendered.bible, rendered.cache, rendered.run_dir).render(
            tmp_path / "out.mp4"
        )
        actual, _ = _probe(report.path)
        assert abs(report.duration_s - actual) < 0.05

    def test_every_rendered_shot_reaches_the_cut(self, rendered, tmp_path):
        report = Editor(rendered.bible, rendered.cache, rendered.run_dir).render(
            tmp_path / "out.mp4"
        )
        renderable = [s for s in rendered.bible.all(Shot) if s.clip_path or s.keyframe_path]
        assert report.shots == len(renderable)
        assert report.warnings == []


@needs_ffmpeg
class TestTransitionsComeFromTheBible:
    def test_a_dissolve_splits_the_film_into_segments(self, rendered, tmp_path):
        bible = rendered.bible
        shots = bible.all(Shot)
        middle = shots[len(shots) // 2]
        middle.transition_in = Transition.DISSOLVE
        bible.put(middle, by="test", reason="force a dissolve")

        report = Editor(bible, rendered.cache, rendered.run_dir).render(tmp_path / "d.mp4")
        assert report.dissolves >= 1
        assert report.segments >= 2

        middle.transition_in = Transition.CUT
        bible.put(middle, by="test", reason="restore")

    def test_straight_cuts_make_one_segment(self, rendered, tmp_path):
        for shot in rendered.bible.all(Shot):
            if shot.transition_in is not Transition.CUT:
                shot.transition_in = Transition.CUT
                rendered.bible.put(shot, by="test", reason="all cuts")

        report = Editor(rendered.bible, rendered.cache, rendered.run_dir).render(
            tmp_path / "c.mp4"
        )
        assert report.segments == 1 and report.dissolves == 0


@needs_ffmpeg
class TestSubtitles:
    def test_cues_are_written_for_every_spoken_line(self, rendered, tmp_path):
        report = Editor(rendered.bible, rendered.cache, rendered.run_dir).render(
            tmp_path / "out.mp4"
        )
        spoken = [line for line in rendered.bible.all(Line) if line.duration_s]
        assert len(_cues(report.subtitles)) == len(spoken)

    def test_cues_are_ordered_and_inside_the_film(self, rendered, tmp_path):
        report = Editor(rendered.bible, rendered.cache, rendered.run_dir).render(
            tmp_path / "out.mp4"
        )
        duration, _ = _probe(report.path)
        cues = _cues(report.subtitles)

        for start, end, _ in cues:
            assert 0 <= start < end <= duration + 0.05
        for earlier, later in zip(cues, cues[1:]):
            assert earlier[0] <= later[0]

    def test_dialogue_is_labelled_with_its_speaker(self, rendered, tmp_path):
        report = Editor(rendered.bible, rendered.cache, rendered.run_dir).render(
            tmp_path / "out.mp4"
        )
        text = Path(report.subtitles).read_text()
        speakers = {
            line.speaker_id.upper() for line in rendered.bible.all(Line)
            if line.dialogue and line.speaker_id
        }
        assert any(f"{name}:" in text for name in speakers)


@needs_ffmpeg
class TestReCuttingIsCheap:
    def test_a_second_cut_re_encodes_nothing(self, rendered, tmp_path):
        editor = Editor(rendered.bible, rendered.cache, rendered.run_dir)
        editor.render(tmp_path / "first.mp4")
        before = len(rendered.cache)

        rendered.cache.stats.hits = rendered.cache.stats.misses = 0
        editor.render(tmp_path / "second.mp4")

        assert len(rendered.cache) == before
        assert rendered.cache.stats.misses == 0


@needs_ffmpeg
class TestStoryboardTierStillCuts:
    def test_stills_become_a_slideshow_with_narration(self, tmp_path):
        """A storyboard run has keyframes but no clips, and is still watchable."""
        root = tmp_path / "sb"
        bible = Bible.create(root / "bible", title="Tiny", source_path=CORPUS)
        meta = bible.meta
        meta.style.width, meta.style.height = 320, 180
        bible.put(meta, by="test", reason="small")

        studio = Studio(root, candidates=1, model=None, auto_approve=True,
                        image_backend="fake", face_backend="fake", casting=False)
        Showrunner(studio).start(Tier.STORYBOARD)
        studio.reload()

        assert not any(shot.clip_path for shot in studio.bible.all(Shot))
        report = Editor(studio.bible, studio.cache, root).render(tmp_path / "sb.mp4")
        duration, streams = _probe(report.path)
        assert streams["video"]["codec_name"] == "h264"
        assert duration > 1.0


class TestFailureIsExplicit:
    def test_nothing_to_cut_is_an_error(self, tmp_path):
        bible = Bible.create(tmp_path / "bible", title="Empty", source_path=CORPUS)
        from bookreel.cache import AssetCache

        with pytest.raises(FFmpegError, match="no shot has a clip"):
            Editor(bible, AssetCache(tmp_path / "cache"), tmp_path).render(tmp_path / "x.mp4")

    def test_probing_a_non_media_file_returns_none(self, tmp_path):
        junk = tmp_path / "junk.mp4"
        junk.write_text("not a video")
        assert probe_duration(junk) is None
