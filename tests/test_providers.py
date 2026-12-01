import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest
from PIL import Image

from bookreel.bible.models import StyleLock
from bookreel.providers.base import (
    Aligner, FaceEmbedder, IdentityRef, ImageRequest, ImageToVideo, SpeechRequest,
    SpeechSynth, TextToImage, VideoRequest,
)
from bookreel.providers.fake import (
    FakeFace, FakeImage, FakeLipSync, FakeSpeech, FakeVideo, ProportionalAligner,
    ScriptedLLM, local_backends,
)
from bookreel.providers.piper import PiperSpeech
from bookreel.timing import frames_for

STYLE = StyleLock(width=512, height=288)


def _image(tmp_path, seed=1, character="elena"):
    request = ImageRequest(
        prompt="Elena at the window, dusk", style=STYLE,
        identities=[IdentityRef(character_id=character)], seed=seed,
    )
    return FakeImage().generate(request, tmp_path / f"{character}-{seed}.png")


class TestProtocolConformance:
    """The fakes must satisfy the same protocols a real backend will."""

    def test_backends_match_their_protocols(self):
        assert isinstance(FakeImage(), TextToImage)
        assert isinstance(FakeVideo(), ImageToVideo)
        assert isinstance(FakeSpeech(), SpeechSynth)
        assert isinstance(ProportionalAligner(), Aligner)
        assert isinstance(FakeFace(), FaceEmbedder)

    def test_local_stack_is_fully_wired(self):
        backends = local_backends()
        assert all(
            getattr(backends, slot) is not None
            for slot in ("llm", "image", "video", "speech", "aligner", "face", "lipsync")
        )


class TestSpeechDrivesTheClock:
    def test_measured_duration_matches_the_written_file(self, tmp_path):
        result = FakeSpeech().speak(
            SpeechRequest(text="I never meant for this to happen.", voice_id="elena_v1"),
            tmp_path / "line.wav",
        )
        with wave.open(str(tmp_path / "line.wav"), "rb") as handle:
            on_disk = handle.getnframes() / handle.getframerate()
        assert result.duration_s == pytest.approx(on_disk, abs=1e-3)

    def test_longer_text_takes_longer(self, tmp_path):
        short = FakeSpeech().speak(SpeechRequest(text="No.", voice_id="v"), tmp_path / "a.wav")
        long = FakeSpeech().speak(
            SpeechRequest(text="No, and I will not say it again, not for you.", voice_id="v"),
            tmp_path / "b.wav",
        )
        assert long.duration_s > short.duration_s * 3

    def test_speed_shortens_delivery(self, tmp_path):
        text = "We should have left when there was still light."
        slow = FakeSpeech().speak(SpeechRequest(text=text, voice_id="v", speed=0.8), tmp_path / "s.wav")
        fast = FakeSpeech().speak(SpeechRequest(text=text, voice_id="v", speed=1.4), tmp_path / "f.wav")
        assert fast.duration_s < slow.duration_s

    def test_rendering_is_deterministic(self, tmp_path):
        request = SpeechRequest(text="Say it once more.", voice_id="v")
        first = FakeSpeech().speak(request, tmp_path / "1.wav")
        second = FakeSpeech().speak(request, tmp_path / "2.wav")
        assert first.duration_s == second.duration_s
        assert (tmp_path / "1.wav").read_bytes() == (tmp_path / "2.wav").read_bytes()


class TestAlignment:
    def test_timings_span_the_whole_measured_duration(self, tmp_path):
        text = "Night fell over the harbour, slow and cold."
        speech = FakeSpeech().speak(SpeechRequest(text=text, voice_id="n"), tmp_path / "n.wav")
        timings = ProportionalAligner().align(Path(speech.path), text)

        assert len(timings) == len(text.split())
        assert timings[0].start == 0.0
        assert timings[-1].end == pytest.approx(speech.duration_s, abs=0.01)

    def test_timings_are_monotonic(self, tmp_path):
        text = "One, two, three, four, five."
        speech = FakeSpeech().speak(SpeechRequest(text=text, voice_id="n"), tmp_path / "n.wav")
        timings = ProportionalAligner().align(Path(speech.path), text)
        for earlier, later in zip(timings, timings[1:]):
            assert earlier.end <= later.start + 1e-6

    def test_empty_text_yields_no_timings(self, tmp_path):
        speech = FakeSpeech().speak(SpeechRequest(text=" ", voice_id="n"), tmp_path / "n.wav")
        assert ProportionalAligner().align(Path(speech.path), "") == []


class TestIdentityIsMeasurable:
    """Consistency is a lock, not an adjective -- so it must be scoreable."""

    def test_a_good_take_clears_the_floor(self, tmp_path):
        face = FakeFace()
        result = _image(tmp_path, seed=1)
        similarity = face.similarity(face.reference("elena"), face.embed(Path(result.path)))
        assert similarity >= 0.55

    def test_a_different_character_is_far_below_the_floor(self, tmp_path):
        face = FakeFace()
        marcus = _image(tmp_path, seed=1, character="marcus")
        similarity = face.similarity(face.reference("elena"), face.embed(Path(marcus.path)))
        assert similarity < 0.55

    def test_some_seeds_fail_so_the_retry_path_is_real(self, tmp_path):
        face = FakeFace()
        reference = face.reference("elena")
        scores = [
            face.similarity(reference, face.embed(Path(_image(tmp_path, seed=s).path)))
            for s in range(12)
        ]
        assert any(score < 0.55 for score in scores), "gate would never fire"
        assert sum(score >= 0.55 for score in scores) >= 8, "gate would reject too much"

    def test_embedding_is_deterministic(self, tmp_path):
        face = FakeFace()
        path = Path(_image(tmp_path, seed=4).path)
        assert face.embed(path) == face.embed(path)


class TestKeyframes:
    def test_panel_has_the_style_dimensions(self, tmp_path):
        with Image.open(_image(tmp_path).path) as handle:
            assert handle.size == (STYLE.width, STYLE.height)

    def test_identity_is_stamped_into_the_file(self, tmp_path):
        with Image.open(_image(tmp_path, character="marcus").path) as handle:
            assert handle.text["bookreel:identity"] == "marcus"


class TestClips:
    def test_clip_runs_for_the_duration_it_was_asked_for(self, tmp_path):
        keyframe = _image(tmp_path)
        result = FakeVideo().animate(
            VideoRequest(first_frame=keyframe.path, prompt="she turns", duration_s=3.42, fps=24),
            tmp_path / "clip.gif",
        )
        assert result.duration_s == 3.42
        assert result.frames == frames_for(3.42, 24)
        assert (tmp_path / "clip.gif").exists()

    def test_motion_budget_is_honoured(self, tmp_path):
        keyframe = _image(tmp_path)
        still = FakeVideo().animate(
            VideoRequest(first_frame=keyframe.path, prompt="x", duration_s=1.0, motion=0.0),
            tmp_path / "a.gif",
        )
        moving = FakeVideo().animate(
            VideoRequest(first_frame=keyframe.path, prompt="x", duration_s=1.0, motion=1.0),
            tmp_path / "b.gif",
        )
        assert still.meta["motion"] == 0.0 and moving.meta["motion"] == 1.0
        assert (tmp_path / "a.gif").read_bytes() != (tmp_path / "b.gif").read_bytes()


class TestLipSyncScoring:
    def test_score_is_deterministic_and_in_range(self, tmp_path):
        keyframe = _image(tmp_path)
        clip = FakeVideo().animate(
            VideoRequest(first_frame=keyframe.path, prompt="x", duration_s=1.0), tmp_path / "c.gif"
        )
        audio = FakeSpeech().speak(SpeechRequest(text="Hello there.", voice_id="v"), tmp_path / "a.wav")
        sync = FakeLipSync()
        first = sync.score(Path(clip.path), Path(audio.path))
        assert first == sync.score(Path(clip.path), Path(audio.path))
        assert 5.0 <= first <= 8.5

    def test_apply_preserves_the_audio_duration(self, tmp_path):
        keyframe = _image(tmp_path)
        clip = FakeVideo().animate(
            VideoRequest(first_frame=keyframe.path, prompt="x", duration_s=2.0), tmp_path / "c.gif"
        )
        audio = FakeSpeech().speak(SpeechRequest(text="A longer line here.", voice_id="v"), tmp_path / "a.wav")
        result = FakeLipSync().apply(Path(clip.path), Path(audio.path), tmp_path / "out.gif")
        assert result.duration_s == pytest.approx(audio.duration_s, abs=1e-3)


class TestScriptedLLM:
    def test_matching_marker_returns_the_answer(self):
        llm = ScriptedLLM({"segment": {"scenes": []}})
        assert llm.complete(system="", user="please segment this") == {"scenes": []}

    def test_unscripted_prompt_fails_loudly(self):
        with pytest.raises(LookupError, match="no answer"):
            ScriptedLLM().complete(system="", user="anything")


# A script that exercises both paths that once used `hash()`, printing one line
# per path. Run under two different hash seeds, the two outputs must match.
_DETERMINISM_PROBE = """
import hashlib, pathlib, sys, tempfile
from bookreel.providers.base import SpeechRequest
from bookreel.providers.fake import FakeSpeech
from bookreel.providers.piper import PiperSpeech

# Prime the caches the way a successful voice load leaves them, so resolve()
# can be reached without the onnx files or the piper package.
synth = PiperSpeech()
synth._voices[synth.cast_model] = object()
synth._speaker_maps[synth.cast_model] = {"p%d" % (225 + i): i for i in range(109)}
print("piper", synth.resolve("vctk_p999")[1])

out = pathlib.Path(tempfile.mkdtemp()) / "probe.wav"
FakeSpeech().speak(SpeechRequest(text="The same line, every run.", voice_id="vctk_p226"), out)
print("fake", hashlib.sha256(out.read_bytes()).hexdigest())
"""


def _probe_under_hash_seed(seed: str) -> dict[str, str]:
    """Run the probe in a fresh interpreter with PYTHONHASHSEED set to `seed`."""
    import bookreel

    env = {
        **os.environ,
        "PYTHONHASHSEED": seed,
        # The suite reaches `bookreel` through pytest's `pythonpath`, which a
        # subprocess does not inherit.
        "PYTHONPATH": os.pathsep.join(
            [str(Path(bookreel.__file__).parent.parent), os.environ.get("PYTHONPATH", "")]
        ),
    }
    done = subprocess.run(
        [sys.executable, "-c", _DETERMINISM_PROBE],
        capture_output=True, text=True, env=env,
    )
    assert done.returncode == 0, f"probe failed under PYTHONHASHSEED={seed}:\n{done.stderr}"
    return dict(line.split(" ", 1) for line in done.stdout.strip().splitlines())


@pytest.fixture(scope="module")
def probes():
    return {seed: _probe_under_hash_seed(seed) for seed in ("1", "2")}


class TestCrossProcessDeterminism:
    """Nothing a character's voice depends on may be salted per process.

    Both assertions below once failed. A single-process check cannot catch
    this class of bug -- `hash()` is stable *within* a run -- so these compare
    two interpreters started with different PYTHONHASHSEED values.
    """

    def test_out_of_bank_voice_id_resolves_to_the_same_speaker(self, probes):
        assert probes["1"]["piper"] == probes["2"]["piper"]

    def test_fake_speech_writes_identical_bytes(self, probes):
        assert probes["1"]["fake"] == probes["2"]["fake"]


class TestUnknownVoiceFallback:
    """The fallback's purpose: an unknown id must not collapse to the narrator."""

    def _bank(self):
        synth = PiperSpeech()
        synth._voices[synth.cast_model] = object()
        synth._speaker_maps[synth.cast_model] = {f"p{225 + i}": i for i in range(109)}
        return synth

    def test_unknown_id_lands_in_the_cast_bank_not_the_narrator(self):
        synth = self._bank()
        model, speaker = synth.resolve("vctk_p999")
        assert model == synth.cast_model
        assert speaker in synth._speaker_maps[synth.cast_model].values()

    def test_unknown_ids_are_spread_rather_than_sharing_one_voice(self):
        synth = self._bank()
        resolved = {synth.resolve(f"vctk_p{900 + n}")[1] for n in range(20)}
        assert len(resolved) > 10

    def test_resolution_is_repeatable_within_a_process(self):
        synth = self._bank()
        assert synth.resolve("vctk_p999") == synth.resolve("vctk_p999")
