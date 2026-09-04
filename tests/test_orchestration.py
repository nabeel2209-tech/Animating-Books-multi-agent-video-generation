from pathlib import Path

import pytest

from bookreel.bible import Bible, Character, Line, Shot
from bookreel.run import (
    ArtifactGate, Budget, Candidate, GenParams, IdentityGate, RetryPolicy,
    Showrunner, Studio, SyncGate, Tier, run_gated,
)
from bookreel.run.state import Charge, GateReport, spend_summary

# The orchestration tests exercise routing, gates, caching and budgets -- none
# of which care how long the book is. A tiny fixture keeps the suite fast; the
# real corpus is exercised by the Librarian and coverage tests.
CORPUS = Path(__file__).resolve().parent / "fixtures" / "tiny.txt"


@pytest.fixture
def run_dir(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    bible = Bible.create(root / "bible", title="Tiny", source_path=CORPUS)
    meta = bible.meta
    meta.style.width, meta.style.height = 128, 72
    bible.put(meta, by="test", reason="small frames keep the suite quick")
    return root


def _show(run_dir, **kwargs):
    return Showrunner(Studio(run_dir, candidates=2, **kwargs))


class TestTierLadder:
    """Nothing expensive runs before its gate. That is the whole point."""

    def test_storyboard_stops_before_any_video(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.STORYBOARD)
        result = show.approve()

        assert result.finished
        assert result.counts.get("keyframe", 0) > 0
        assert "clip" not in result.counts, "a storyboard run must not render video"
        assert result.spend.get("gpu_seconds", 0.0) == 0.0

    def test_animatic_renders_clips_and_stops(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.ANIMATIC)
        result = show.approve()

        assert result.finished
        assert result.counts.get("clip", 0) > 0
        assert "lipsync" not in result.counts
        assert result.final_cut is None

    def test_final_goes_all_the_way_to_a_finished_cut(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.FINAL)
        show.approve()
        result = show.approve()

        assert result.finished
        assert result.final_cut and Path(result.final_cut).exists()

        # The edit list is written either way: it is the readable record of
        # what the Director decided, and what a human diffs when a cut is wrong.
        edl = run_dir / "edit.edl"
        assert edl.exists() and "transition" in edl.read_text()

        from bookreel.editor import ffmpeg_available
        if ffmpeg_available()[0]:
            assert Path(result.final_cut).suffix == ".mp4"
            assert (run_dir / "film.srt").exists()
        else:
            assert Path(result.final_cut).suffix == ".edl"


class TestHumanGates:
    def test_run_halts_at_the_story_gate_before_rendering(self, run_dir):
        result = _show(run_dir).start(Tier.STORYBOARD)

        assert not result.finished
        assert result.awaiting is not None
        assert result.awaiting.gate == "story"
        assert result.awaiting.summary["shots"] > 0
        assert result.counts == {}, "nothing may be rendered before approval"

    def test_final_run_passes_through_two_gates(self, run_dir):
        show = _show(run_dir)
        first = show.start(Tier.FINAL)
        second = show.approve()

        assert first.awaiting.gate == "story"
        assert second.awaiting.gate == "pacing"
        assert second.awaiting.summary["clips"] > 0

    def test_rejecting_a_gate_halts_the_run(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.STORYBOARD)
        result = show.reject(note="wrong face for the brother")

        assert not result.finished
        assert "wrong face for the brother" in (result.halted or "")
        assert result.counts == {}

    def test_auto_approve_skips_the_gates(self, run_dir):
        result = _show(run_dir, auto_approve=True).start(Tier.STORYBOARD)
        assert result.finished
        assert result.counts.get("keyframe", 0) > 0


class TestResumeAcrossProcesses:
    def test_a_fresh_showrunner_continues_from_the_checkpoint(self, run_dir):
        """A crash at hour three must not cost hours one and two."""
        _show(run_dir).start(Tier.STORYBOARD)

        # Everything in memory is gone; only the checkpoint and bible remain.
        revived = _show(run_dir)
        result = revived.approve()

        assert result.finished
        assert result.counts.get("keyframe", 0) > 0


class TestCacheMakesRerunsCheap:
    def test_second_run_regenerates_nothing(self, run_dir):
        first = Studio(run_dir, candidates=2)
        show = Showrunner(first, thread_id="one")
        show.start(Tier.ANIMATIC)
        show.approve()
        objects_after_first = len(first.cache)

        second = Studio(run_dir, candidates=2)
        again = Showrunner(second, thread_id="two")
        again.start(Tier.ANIMATIC)
        again.approve()

        assert len(second.cache) == objects_after_first, "no new objects on a re-run"
        assert second.cache.stats.hit_rate == 1.0
        assert second.cache.stats.misses == 0


class TestBudget:
    def test_a_cap_halts_the_run(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.FINAL, budget=Budget(max_usd=0.0, max_gpu_seconds=30.0))
        result = show.approve()

        assert not result.finished
        assert "budget" in (result.halted or "")

    def test_overshoot_is_bounded_by_work_in_flight(self, run_dir):
        """Parallel branches can each be mid-shot when the cap trips."""
        show = _show(run_dir)
        show.start(Tier.FINAL, budget=Budget(max_usd=0.0, max_gpu_seconds=30.0))
        result = show.approve()
        assert result.spend["gpu_seconds"] < 30.0 * 8

    def test_spend_summary_totals_by_unit(self):
        charges = [
            Charge(node="clip", unit="gpu_seconds", amount=12.0, usd=0.4),
            Charge(node="clip", unit="gpu_seconds", amount=8.0, usd=0.2),
            Charge(node="speech", unit="requests", amount=3.0),
        ]
        assert spend_summary(charges) == {"usd": 0.6, "gpu_seconds": 20.0, "requests": 3.0}

    def test_zero_dollar_cap_is_the_default(self):
        assert Budget().max_usd == 0.0
        assert Budget().exceeded_by([Charge(node="x", unit="requests", amount=1.0, usd=0.01)])


class TestAudioDrivesTheClock:
    def test_every_shot_gets_a_duration_from_its_audio(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.STORYBOARD)
        show.approve()

        bible = Bible(run_dir / "bible")
        shots = bible.all(Shot)
        assert shots and all(shot.duration_s and shot.duration_s > 0 for shot in shots)

    def test_a_shot_is_at_least_as_long_as_the_line_it_carries(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.STORYBOARD)
        show.approve()

        bible = Bible(run_dir / "bible")
        lines = {line.id: line for line in bible.all(Line)}
        checked = 0
        for shot in bible.all(Shot):
            carried = [lines[lid].duration_s for lid in shot.line_ids if lid in lines]
            if carried:
                assert shot.duration_s >= sum(carried)
                checked += 1
        assert checked > 0


class TestFramingAvoidsTheHardCase:
    def test_most_dialogue_is_framed_to_need_no_lip_sync(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.STORYBOARD)
        show.approve()

        bible = Bible(run_dir / "bible")
        speaking = [shot for shot in bible.all(Shot) if shot.on_camera_speaker]
        needing = [shot for shot in bible.all(Shot) if shot.needs_lip_sync()]
        assert speaking, "somebody has to be on camera"
        assert len(needing) < bible.count(Shot) / 2


class TestRetryLadder:
    def _gate_report(self, gate="identity", passed=False):
        return GateReport(
            gate=gate, subject="sh1", metric="face_cosine", value=0.4,
            threshold=0.55, passed=passed, action="reseed",
        )

    def test_each_attempt_turns_a_different_knob(self):
        policy = RetryPolicy()
        params = GenParams(seed=1, adapter_weight=0.7, motion=0.5)
        failed = [self._gate_report()]

        second = policy.mutate(params, failed, 1)
        third = policy.mutate(second, failed, 2)

        assert second.seed != params.seed and third.seed != second.seed
        assert params.adapter_weight < second.adapter_weight < third.adapter_weight
        assert params.motion > second.motion > third.motion

    def test_adapter_weight_has_a_ceiling(self):
        policy = RetryPolicy(adapter_ceiling=0.9)
        params = GenParams(adapter_weight=0.88)
        for attempt in range(1, 6):
            params = policy.mutate(params, [self._gate_report()], attempt)
        assert params.adapter_weight <= 0.9

    def test_a_passing_candidate_short_circuits_the_ladder(self):
        calls = []

        def generate(params):
            calls.append(params.seed)
            return [Candidate(path="x.png", seed=params.seed, meta={})]

        outcome = run_gated(
            subject="sh1", stage="keyframe", generate=generate,
            gates=[ArtifactGate()], params=GenParams(candidates=1),
        )
        assert outcome.passed and outcome.attempts == 1 and len(calls) == 1

    def test_exhausting_the_ladder_escalates_rather_than_looping(self):
        calls = []

        def generate(params):
            calls.append(params.seed)
            return [Candidate(path="x.png", seed=params.seed, meta={"bad_take": True})]

        outcome = run_gated(
            subject="sh1", stage="keyframe", generate=generate,
            gates=[ArtifactGate()], params=GenParams(candidates=1),
            policy=RetryPolicy(max_attempts=3),
        )
        assert not outcome.passed
        assert len(calls) == 3, "the retry cap must be honoured"
        assert outcome.escalation is not None
        assert "reframe" in outcome.escalation.suggestion

    def test_best_of_n_never_prefers_a_pretty_reject(self):
        """A failing candidate must rank below every passing one."""
        def generate(params):
            return [
                Candidate(path="bad.png", seed=1, meta={"bad_take": True}),
                Candidate(path="good.png", seed=2, meta={"bad_take": False}),
            ]

        outcome = run_gated(
            subject="sh1", stage="keyframe", generate=generate,
            gates=[ArtifactGate()], params=GenParams(candidates=2),
        )
        assert outcome.chosen.path == "good.png"

    def test_no_candidates_is_an_error_not_a_silent_pass(self):
        with pytest.raises(RuntimeError, match="no candidates"):
            run_gated(
                subject="sh1", stage="keyframe", generate=lambda p: [],
                gates=[ArtifactGate()], params=GenParams(),
            )


class TestGates:
    def test_sync_gate_floor_is_six(self):
        gate = SyncGate()
        assert gate.evaluate("sh1", Candidate(path="x", meta={"lse_c": 6.1}), {}).passed
        assert not gate.evaluate("sh1", Candidate(path="x", meta={"lse_c": 5.9}), {}).passed

    def test_a_report_states_the_action_on_failure(self):
        report = SyncGate().evaluate("sh1", Candidate(path="x", meta={"lse_c": 2.0}), {})
        assert not report.passed
        assert report.action == "fall back to cutaway framing"
        assert report.margin < 0

    def test_identity_gate_passes_when_nobody_is_on_screen(self):
        gate = IdentityGate(face=None, threshold=0.55)
        assert gate.evaluate("sh1", Candidate(path="x"), {}).passed


class TestRefinementIsOptional:
    def test_a_run_without_a_model_still_finishes(self, run_dir):
        """A missing model degrades the output; it never stops the run."""
        show = _show(run_dir)
        show.start(Tier.STORYBOARD)
        result = show.approve()

        assert result.finished
        assert result.counts.get("keyframe", 0) > 0
        assert any("refinement skipped" in notice for notice in result.notices)

    def test_the_skip_notice_says_what_to_do(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.STORYBOARD)
        result = show.approve()
        skipped = [n for n in result.notices if "refinement skipped" in n]
        assert skipped and len(skipped[0]) > len("refinement skipped -- ")


class TestNoTestReachesALiveBackend:
    """Fixture scope let this slip once; it should not slip again."""

    def test_a_default_studio_resolves_nothing_live(self, run_dir):
        studio = Studio(run_dir)
        assert studio.llm is None
        assert "disabled in tests" in studio.llm_status
        assert "disabled in tests" in studio.image_status
        assert "disabled in tests" in studio.face_status

    def test_the_placeholder_backends_are_what_get_used(self, run_dir):
        studio = Studio(run_dir)
        assert type(studio.backends.image).__name__ == "FakeImage"
        assert type(studio.backends.face).__name__ == "FakeFace"


class TestIdentityFloorIsCalibrated:
    """A frame is scored against the mean of a sheet, not against one frame."""

    def test_the_floor_matches_what_real_frames_score(self):
        from bookreel.bible.models import VisualLock

        # Committed frames on a real run: median 0.570, lower quartile 0.512.
        # A floor above the quartile rejects the middle of the distribution.
        assert VisualLock().identity_floor < 0.512

    def test_the_floor_still_rejects_the_bad_tail(self):
        from bookreel.bible.models import VisualLock

        # The worst committed frame scored 0.105; wrong-character frames ~0.03.
        assert VisualLock().identity_floor > 0.20

    def test_the_gate_default_matches_the_record_default(self):
        from bookreel.bible.models import VisualLock

        assert IdentityGate(face=None).threshold == VisualLock().identity_floor


class TestSeedsSurviveARestart:
    """Python salts hash() per process; a seed built on it defeats the cache."""

    def test_the_same_shot_gets_the_same_seed_every_time(self):
        from bookreel.run.nodes import stable_seed

        assert stable_seed("s000_sh00") == stable_seed("s000_sh00")

    def test_it_matches_across_a_fresh_interpreter(self):
        import subprocess
        import sys

        from bookreel.run.nodes import stable_seed

        out = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, 'src');"
             "from bookreel.run.nodes import stable_seed; print(stable_seed('s000_sh00'))"],
            capture_output=True, text=True, check=True,
        )
        assert int(out.stdout.strip()) == stable_seed("s000_sh00")

    def test_different_shots_get_different_seeds(self):
        from bookreel.run.nodes import stable_seed

        seeds = {stable_seed(f"s000_sh{i:02d}") for i in range(20)}
        assert len(seeds) == 20


class TestTheRetryLadderActuallyEscalates:
    """Raising the adapter weight must change the render, not just the key."""

    def test_the_mutated_weight_reaches_the_image_request(self, run_dir, monkeypatch):
        from bookreel.providers.base import ImageRequest
        from bookreel.run.gates import GenParams

        seen = []

        class Recording:
            name = "recording"

            def generate(self, request: ImageRequest, out):
                seen.append(request.identities[0].adapter_weight if request.identities else None)
                from bookreel.providers.fake import FakeImage

                return FakeImage().generate(request, out)

        studio = Studio(run_dir, candidates=1, model=None, auto_approve=True)
        studio.backends.image = Recording()

        # Force the *identity* gate to fail: that is the one the ladder
        # answers by strengthening the adapter. An artifact failure correctly
        # leaves the weight alone.
        from bookreel.run import gates

        monkeypatch.setattr(
            gates.IdentityGate, "evaluate",
            lambda self, subject, candidate, context: gates.GateReport(
                gate="identity", subject=subject, metric="face_cosine",
                value=0.0, threshold=0.45, passed=False, action="reseed",
            ),
        )
        show = Showrunner(studio, thread_id="ladder")
        show.start(Tier.STORYBOARD)

        weights = [w for w in seen if w is not None]
        assert weights, "no identity-conditioned render happened"
        assert len(set(weights)) > 1, "the ladder never changed the weight"
        assert max(weights) > min(weights)


class TestIdentityScalesWithFaceSize:
    """A wide shot cannot be judged by a close-up's standard."""

    def _gate(self):
        return IdentityGate(face=None, threshold=0.45)

    def test_a_large_face_gets_the_full_threshold(self):
        gate = self._gate()
        assert gate.scaled_threshold(0.20) == gate.threshold
        assert gate.scaled_threshold(0.10) == gate.threshold

    def test_a_small_face_gets_a_lower_bar(self):
        gate = self._gate()
        assert gate.scaled_threshold(0.04) < gate.scaled_threshold(0.10)

    def test_the_bar_never_collapses_to_nothing(self):
        gate = self._gate()
        floor = gate.threshold * gate.MIN_SCALE
        for fraction in (0.02, 0.005, 0.0001):
            assert gate.scaled_threshold(fraction) >= floor - 1e-6

    def test_it_is_monotonic_in_face_size(self):
        gate = self._gate()
        sizes = [0.005, 0.02, 0.04, 0.066, 0.10, 0.20]
        bars = [gate.scaled_threshold(s) for s in sizes]
        assert bars == sorted(bars)

    def test_no_measurement_means_the_plain_threshold(self):
        gate = self._gate()
        assert gate.scaled_threshold(0.0) == gate.threshold

    def test_a_backend_without_measure_still_works(self, tmp_path):
        """The placeholder face model has no bounding boxes to offer."""
        from bookreel.providers.base import IdentityRef, ImageRequest
        from bookreel.providers.fake import FakeFace, FakeImage
        from bookreel.bible.models import StyleLock
        from bookreel.run import Candidate

        out = tmp_path / "f.png"
        FakeImage().generate(
            ImageRequest(prompt="x", style=StyleLock(width=192, height=108),
                         identities=[IdentityRef(character_id="elena")], seed=1),
            out,
        )
        face = FakeFace()
        assert not hasattr(face, "measure")
        report = IdentityGate(face, 0.45).evaluate(
            "sh1", Candidate(path=str(out)),
            {"character_id": "elena", "reference": face.reference("elena")},
        )
        assert report.threshold == 0.45


class TestPromptsDescribeAPlace:
    """Every establishing wide rendered as a portrait because no prompt ever
    mentioned where the scene was."""

    def _bible(self, run_dir):
        from bookreel.agents import CoverageAgent, Librarian
        from bookreel.bible import Bible, Location, Scene

        b = Bible(run_dir / "bible")
        Librarian().ingest(b)
        CoverageAgent().run(b)
        b.put(Location(id="harbour", name="the harbour",
                       description="net sheds and a stone mole"), by="t")
        for scene in b.all(Scene):
            scene.location_id = "harbour"
            scene.time_of_day, scene.mood = "evening", "damp"
            b.put(scene, by="t")
        for shot in b.all(Shot):
            shot.location_id = "harbour"
            b.put(shot, by="t")
        return b

    def _prompt(self, b, size):
        from bookreel.bible import Character, ShotSize
        from bookreel.run.nodes import _shot_prompt

        shot = b.all(Shot)[0]
        shot.size = ShotSize(size)
        character = b.find(Character, shot.subject_ids[0]) if shot.subject_ids else None
        return _shot_prompt(b, shot, character)

    def test_the_location_reaches_the_prompt(self, run_dir):
        b = self._bible(run_dir)
        assert "the harbour" in self._prompt(b, "ws")
        assert "net sheds" in self._prompt(b, "ws")

    def test_a_wide_leads_with_the_place(self, run_dir):
        b = self._bible(run_dir)
        prompt = self._prompt(b, "ws")
        assert prompt.index("harbour") < prompt.index("figure in the frame")

    def test_a_close_shot_leads_with_the_person(self, run_dir):
        from bookreel.bible import Character

        b = self._bible(run_dir)
        prompt = self._prompt(b, "cu")
        name = b.find(Character, b.all(Shot)[0].subject_ids[0]).name
        assert prompt.index(name) < prompt.index("harbour")

    def test_time_and_mood_travel_with_the_place(self, run_dir):
        b = self._bible(run_dir)
        prompt = self._prompt(b, "ws")
        assert "evening" in prompt and "damp" in prompt


class TestTheCanonPromptIsPhysical:
    def test_bearing_is_excluded(self):
        from bookreel.bible import CharacterCanon

        canon = CharacterCanon(
            build="tall", hair="black",
            bearing="walked the mole without a light of her own",
        )
        out = canon.to_prompt()
        assert "tall" in out and "black" in out
        assert "walked the mole" not in out

    def test_it_is_length_bounded(self):
        from bookreel.bible import CharacterCanon

        canon = CharacterCanon(
            build="x" * 90, hair="y" * 90, eyes="z" * 90, marks="w" * 90,
        )
        assert len(canon.to_prompt(limit=140)) <= 140

    def test_age_reads_as_an_age(self):
        from bookreel.bible import CharacterCanon

        assert "34 years old" in CharacterCanon(age=34).to_prompt()


class TestTheCacheKeyCoversThePrompt:
    """The prompt is composed in code from several records, so keying on the
    records alone lets a prompt change reuse frames rendered under old wording."""

    def test_changing_the_prompt_changes_the_key(self):
        from bookreel.cache import AssetCache

        deps = {"shot": "aaa", "character": "bbb", "style": "ccc"}
        base = dict(seed=1, adapter=0.8, chained=False, conditioned=True)
        one = AssetCache.key("keyframe", deps, {**base, "prompt": "WS. a harbour"})
        two = AssetCache.key("keyframe", deps, {**base, "prompt": "WS. a kitchen"})
        assert one != two

    def test_identical_prompts_still_share_a_key(self):
        from bookreel.cache import AssetCache

        deps = {"shot": "aaa"}
        params = dict(seed=1, adapter=0.8, chained=False, conditioned=True,
                      prompt="WS. a harbour")
        assert AssetCache.key("keyframe", deps, params) == AssetCache.key(
            "keyframe", deps, dict(params)
        )

    def test_conditioning_is_part_of_the_key(self):
        from bookreel.cache import AssetCache

        deps = {"shot": "aaa"}
        base = dict(seed=1, adapter=0.8, chained=False, prompt="WS. a harbour")
        assert AssetCache.key("keyframe", deps, {**base, "conditioned": True}) != \
               AssetCache.key("keyframe", deps, {**base, "conditioned": False})


class TestRenderingIsGroupedByConfiguration:
    """Per-scene fan-out made the renderer reload 2.4 GB of models 25 times."""

    def test_the_graph_fans_out_by_configuration(self, run_dir):
        from bookreel.run.graph import _fan_out_batches

        sends = _fan_out_batches({"scene_ids": ["s000", "s001"], "tier": "final"})
        assert [s.node for s in sends] == ["render_batch", "render_batch"]
        assert {s.arg["group"] for s in sends} == {"conditioned", "plain"}

    def test_it_does_not_scale_with_scene_count(self, run_dir):
        from bookreel.run.graph import _fan_out_batches

        many = _fan_out_batches({"scene_ids": [f"s{i:03d}" for i in range(40)]})
        assert len(many) == 2, "branches are per configuration, not per scene"

    def test_no_scenes_means_no_branches(self):
        from bookreel.run.graph import _fan_out_batches

        assert _fan_out_batches({"scene_ids": []}) == "collect"

    def test_a_full_run_still_renders_every_shot(self, run_dir):
        show = _show(run_dir)
        show.start(Tier.STORYBOARD)
        result = show.approve()

        bible = Bible(run_dir / "bible")
        shots = bible.all(Shot)
        assert result.finished
        assert all(s.keyframe_path for s in shots), "grouping must not drop shots"


class TestChainsRespectFraming:
    """A chain across a framing change drags a wide composition into a close-up."""

    def test_same_framing_chains(self):
        from bookreel.bible import ShotSize
        from bookreel.run.nodes import PLACE_LED_BELOW

        close, closer = ShotSize.MEDIUM_CLOSE, ShotSize.CLOSE
        assert (close.face_fraction >= PLACE_LED_BELOW) == (closer.face_fraction >= PLACE_LED_BELOW)

    def test_wide_to_close_is_a_framing_change(self):
        from bookreel.bible import ShotSize
        from bookreel.run.nodes import PLACE_LED_BELOW

        wide, close = ShotSize.WIDE, ShotSize.MEDIUM_CLOSE
        assert (wide.face_fraction >= PLACE_LED_BELOW) != (close.face_fraction >= PLACE_LED_BELOW)
