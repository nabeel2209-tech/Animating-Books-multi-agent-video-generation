"""The model-backed passes, driven by a stand-in that answers by schema.

Every assertion here is about what the pipeline does with what a model says --
including the parts it refuses to believe.
"""

from pathlib import Path

import pytest

from bookreel.agents import CoverageAgent, Director, Librarian, LoreKeeper, Screenwriter
from bookreel.agents.refine import mention_windows
from bookreel.bible import Bible, Character, Line, Location, Scene, Shot, ShotSize
from bookreel.cache import AssetCache

CORPUS = Path(__file__).resolve().parent / "fixtures" / "tiny.txt"


class SchemaLLM:
    """Answers by the schema it was asked for. Records every call."""

    model = "stub"

    def __init__(self, answers: dict[str, dict]):
        self.answers = answers
        self.calls: list[str] = []

    def complete(self, *, system, user, schema=None):
        assert schema is not None, "refinement always asks for a shape"
        self.calls.append(schema.__name__)
        answer = self.answers.get(schema.__name__)
        if answer is None:
            raise AssertionError(f"no stub answer for {schema.__name__}")
        return schema.model_validate(answer)


@pytest.fixture
def bible(tmp_path):
    store = Bible.create(tmp_path / "bible", title="Tiny", source_path=CORPUS)
    Librarian().ingest(store)
    CoverageAgent().run(store)
    return store


@pytest.fixture
def cache(tmp_path):
    return AssetCache(tmp_path / "cache")


class TestWithoutAModelNothingChanges:
    def test_every_pass_is_a_no_op(self, bible):
        before = {c.id: c.content_hash() for c in bible.all(Character)}

        for agent in (LoreKeeper(), Screenwriter(), Director()):
            result = agent.run(bible)
            assert "skipped" in result
            assert "baseline" in result["skipped"], result["skipped"]

        assert {c.id: c.content_hash() for c in bible.all(Character)} == before

    def test_the_baseline_still_produced_usable_records(self, bible):
        assert bible.count(Character) >= 2
        assert bible.count(Shot) > 0
        assert all(line.speaker_id for line in bible.all(Line) if line.dialogue)


def _character_sheet(**overrides):
    """A full CharacterSheet payload. Every field is required by the schema."""
    payload = {
        "evidence": [], "age": None, "gender_presentation": None, "build": None,
        "hair": None, "eyes": None, "skin": None, "marks": None,
        "costume_default": None, "bearing": None,
    }
    payload.update(overrides)
    return {"CharacterSheet": payload}


class TestLoreKeeper:
    def _sheet(self, evidence):
        return _character_sheet(
            age="41", build="small and square", hair="grey, tied back",
            eyes="brown", marks="ink stain on the right hand",
            costume_default="canvas apron", evidence=evidence,
        )

    def test_canon_is_filled_from_the_sheet(self, bible, cache):
        llm = SchemaLLM(self._sheet([]))
        LoreKeeper(llm=llm, cache=cache).refine_characters(bible)

        ada = bible.get(Character, "ada")
        assert ada.canon.hair == "grey, tied back"
        assert "small and square" in ada.canon.to_prompt()

    def test_age_comes_from_a_verified_quote_not_the_field(self, bible, cache):
        """The model's age field is ignored; an age must be pointed at."""
        llm = SchemaLLM(self._sheet([
            {"quote": "Ada waited by the door of the workshop", "supports": "bearing"},
        ]))
        LoreKeeper(llm=llm, cache=cache).refine_characters(bible)
        assert bible.get(Character, "ada").canon.age is None

    def test_a_relative_age_is_refused(self, bible, cache):
        """'six years younger' is a difference, and a wrong age steers every image."""
        llm = SchemaLLM(_character_sheet(age="6", evidence=[
            {"quote": "Blake set the lamp down on the bench", "supports": "bearing"},
        ]))
        LoreKeeper(llm=llm, cache=cache).refine_characters(bible)
        assert bible.get(Character, "blake").canon.age is None

    def test_the_edit_is_recorded_as_a_revision_by_the_agent(self, bible, cache):
        LoreKeeper(llm=SchemaLLM(self._sheet([])), cache=cache).refine_characters(bible)

        entries = bible.history(kind="characters", record_id="ada")
        assert entries[-1].by == "lore-keeper"
        assert "aggregated" in entries[-1].reason
        assert bible.get(Character, "ada").rev > 1

    def test_a_quote_that_is_really_in_the_book_is_kept(self, bible, cache):
        real = "Ada waited by the door of the workshop"
        llm = SchemaLLM(self._sheet([{"quote": real, "supports": "bearing"}]))
        LoreKeeper(llm=llm, cache=cache).refine_characters(bible)

        evidence = bible.get(Character, "ada").evidence
        assert len(evidence) == 1
        assert evidence[0].quote == real
        assert evidence[0].span.slice(CORPUS.read_text()) == real

    def test_an_invented_quote_is_dropped(self, bible, cache):
        """A quote the model composed cannot justify anything."""
        llm = SchemaLLM(self._sheet([
            {"quote": "Ada had a livid scar across her throat", "supports": "marks"},
        ]))
        LoreKeeper(llm=llm, cache=cache).refine_characters(bible)
        assert bible.get(Character, "ada").evidence == []

    def test_hard_wrapped_quotes_still_match(self, bible, cache):
        """The source wraps lines; a verbatim quote may differ only in newlines."""
        wrapped = "Ada waited by the door of the workshop, which was colder than she had expected it to be"
        llm = SchemaLLM(self._sheet([{"quote": wrapped, "supports": "bearing"}]))
        LoreKeeper(llm=llm, cache=cache).refine_characters(bible)
        assert len(bible.get(Character, "ada").evidence) == 1

    def test_scenes_in_the_same_place_share_one_location(self, bible, cache):
        """Recognising a repeated setting is what lets one plate be reused."""
        llm = SchemaLLM({"SceneSetting": {
            "location_name": "The workshop", "location_description": "cold, rain through the roof",
            "interior": True, "time_of_day": "night", "mood": "held breath",
            "summary": "Ada and Blake fail to say the thing.",
        }})
        LoreKeeper(llm=llm, cache=cache).refine_scenes(bible)

        scenes = bible.all(Scene)
        assert len({scene.location_id for scene in scenes}) == 1
        assert bible.count(Location) == 1
        location = bible.all(Location)[0]
        assert location.name == "The workshop"
        assert location.id == "workshop", "the leading article is dropped"

    def test_scene_metadata_is_written_through(self, bible, cache):
        llm = SchemaLLM({"SceneSetting": {
            "location_name": "The workshop", "location_description": "", "interior": True,
            "time_of_day": "night", "mood": "held breath", "summary": "They fail to speak.",
        }})
        LoreKeeper(llm=llm, cache=cache).refine_scenes(bible)

        scene = bible.all(Scene)[0]
        assert scene.time_of_day == "night"
        assert scene.mood == "held breath"
        assert scene.summary == "They fail to speak."

    def test_shots_follow_the_scene_to_the_named_location(self, bible, cache):
        llm = SchemaLLM({"SceneSetting": {
            "location_name": "The workshop", "location_description": "", "interior": True,
            "time_of_day": None, "mood": None, "summary": "x",
        }})
        LoreKeeper(llm=llm, cache=cache).refine_scenes(bible)
        assert {shot.location_id for shot in bible.all(Shot)} == {"workshop"}


class TestScreenwriter:
    def test_beats_become_what_the_camera_sees(self, bible, cache):
        narration = [line for line in bible.all(Line) if line.is_narration]
        llm = SchemaLLM({"SceneScript": {"beats": [
            {"line_id": line.id, "visual": "Rain runs down a black window."}
            for line in narration
        ]}})
        Screenwriter(llm=llm, cache=cache).run(bible)

        touched = [s for s in bible.all(Shot) if s.action == "Rain runs down a black window."]
        assert touched
        assert bible.history(kind="shots", record_id=touched[0].id)[-1].by == "screenwriter"

    def test_a_beat_for_an_unknown_line_is_ignored(self, bible, cache):
        llm = SchemaLLM({"SceneScript": {"beats": [
            {"line_id": "nonsense_l99", "visual": "A dragon lands."},
        ]}})
        Screenwriter(llm=llm, cache=cache).run(bible)
        assert not any("dragon" in shot.action for shot in bible.all(Shot))


class TestDirector:
    def _plan(self, bible, speaker):
        """Sizes must vary or the degenerate-plan gate rejects the batch."""
        rotation = ["cu", "ws", "mcu", "ms"]
        shots = [s for s in bible.all(Shot) if s.scene_id == bible.all(Scene)[0].id]
        return {"SceneCoverage": {"shots": [
            {"shot_id": shot.id, "size": rotation[index % len(rotation)],
             "angle": "eye", "move": "push_in",
             "on_camera_speaker": speaker, "composition": "tight single"}
            for index, shot in enumerate(shots)
        ]}}

    def test_coverage_is_applied(self, bible, cache):
        llm = SchemaLLM(self._plan(bible, None))
        result = Director(llm=llm, cache=cache).run(bible)

        first_scene = bible.all(Scene)[0].id
        shots = [s for s in bible.all(Shot) if s.scene_id == first_scene]
        assert result["rejected_batches"] == 0
        assert any(shot.size is ShotSize.CLOSE for shot in shots)
        assert all(shot.composition == "tight single" for shot in shots)

    def test_a_speaker_who_is_not_in_the_shot_is_dropped(self, bible, cache):
        """on_camera_speaker drives lip-sync, so it has to be true."""
        llm = SchemaLLM(self._plan(bible, "someone_invented"))
        Director(llm=llm, cache=cache).run(bible)

        first_scene = bible.all(Scene)[0].id
        shots = [s for s in bible.all(Shot) if s.scene_id == first_scene]
        assert all(shot.on_camera_speaker is None for shot in shots)
        assert not any(shot.needs_lip_sync() for shot in shots)

    def test_a_speaker_who_does_not_speak_in_the_shot_is_dropped(self, bible, cache):
        llm = SchemaLLM(self._plan(bible, "ada"))
        Director(llm=llm, cache=cache).run(bible)

        lines = {line.id: line for line in bible.all(Line)}
        for shot in bible.all(Shot):
            if shot.on_camera_speaker == "ada":
                assert any(
                    lines[lid].speaker_id == "ada" for lid in shot.line_ids if lid in lines
                )


class TestCallsAreCached:
    def test_a_second_pass_asks_the_model_nothing(self, bible, cache):
        answers = _character_sheet(age="41")

        first = LoreKeeper(llm=SchemaLLM(answers), cache=cache)
        first.refine_characters(bible)
        assert first.asked > 0

        second = LoreKeeper(llm=SchemaLLM(answers), cache=cache)
        second.refine_characters(bible)
        assert second.asked == 0, "a local model is slow; never ask twice"
        assert second.llm.calls == []


class TestMentionWindows:
    def test_windows_span_the_whole_text(self):
        middle = "\n\n".join(["Blake walked on." * 8] * 6)
        text = f"Ada waited.\n\n{middle}\n\nAda again at the end."
        windows = mention_windows(text, "Ada", others=["Ada", "Blake"])
        assert len(windows) >= 2
        assert "again at the end" in windows[-1]

    def test_a_window_follows_the_subject_past_the_name(self):
        """Descriptions arrive in the paragraph after the name, in pronouns."""
        text = (
            "Ada opened the door.\n\n"
            "She was thirty-four years old, with a scar on her wrist.\n\n"
            "Blake said nothing at all."
        )
        windows = mention_windows(text, "Ada", others=["Ada", "Blake"])
        assert any("thirty-four" in window for window in windows)

    def test_a_window_stops_when_another_character_takes_over(self):
        text = (
            "Ada opened the door.\n\n"
            "She was thirty-four years old.\n\n"
            "Blake was entirely bald and very tall."
        )
        windows = mention_windows(text, "Ada", others=["Ada", "Blake"])
        assert not any("bald" in window for window in windows)

    def test_a_name_that_never_appears_yields_nothing(self):
        assert mention_windows("nobody here", "Ada") == []

    def test_sampling_is_capped(self):
        text = " ".join(["Ada walks."] * 500)
        assert len(mention_windows(text, "Ada", limit=5)) <= 5


class TestAgeIsCheckedNotBelieved:
    def test_absolute_ages_are_read(self):
        from bookreel.agents.refine import age_from_evidence
        assert age_from_evidence(["She was thirty-four years old, tall"]) == 34
        assert age_from_evidence(["He was seventy-one, small, entirely bald"]) == 71
        assert age_from_evidence(["Ada was 41 years old"]) == 41

    def test_relative_ages_are_refused(self):
        from bookreel.agents.refine import age_from_evidence
        assert age_from_evidence(["Marcus was six years younger than his sister"]) is None
        assert age_from_evidence(["She was older than the boat"]) is None

    def test_prose_numbers_convert(self):
        from bookreel.agents.refine import parse_age
        assert parse_age("seventy-one") == 71
        assert parse_age("thirty four") == 34
        assert parse_age("ancient") is None
        assert parse_age("200") is None


class TestLocationConsolidation:
    def test_variants_of_one_place_collapse(self, bible, cache):
        """Independent per-scene calls cannot agree; one pass over them can."""
        settings = {"SceneSetting": {
            "location_name": "the lamphouse", "location_description": "cold",
            "interior": True, "time_of_day": "night", "mood": "tense", "summary": "x",
        }}

        class TwoStep:
            model = "stub"

            def __init__(self):
                self.seen = []

            def complete(self, *, system, user, schema=None):
                self.seen.append(schema.__name__)
                if schema.__name__ == "LocationMap":
                    return schema.model_validate({"mapping": [
                        {"raw": "the lamphouse", "canonical": "the lamphouse"},
                    ]})
                return schema.model_validate(settings["SceneSetting"])

        llm = TwoStep()
        LoreKeeper(llm=llm, cache=cache).refine_scenes(bible)
        assert bible.count(Location) == 1
        assert bible.all(Location)[0].name == "the lamphouse"

    def test_an_invented_canonical_name_is_ignored(self, bible, cache):
        from bookreel.agents.refine import LoreKeeper as LK
        keeper = LK(llm=None, cache=cache)
        keeper.llm = type("L", (), {
            "model": "stub",
            "complete": lambda self, *, system, user, schema=None: schema.model_validate(
                {"mapping": [{"raw": "the mole", "canonical": "Atlantis"}]}
            ),
        })()
        merged = keeper._consolidate({"the mole", "the lamphouse"})
        assert merged == {}, "a place nobody described cannot be canonical"


class TestDegeneratePlansAreRejected:
    """A local model asked for eight plans will sometimes copy its own entry."""

    def _entries(self, sizes):
        from bookreel.agents.refine import ShotPlan
        return [
            ShotPlan(shot_id=f"sh{i}", size=s, angle="eye", move="static",
                     on_camera_speaker=None, composition="x")
            for i, s in enumerate(sizes)
        ]

    def test_a_long_run_of_one_size_is_degenerate(self):
        assert Director()._is_degenerate(self._entries(["ws"] * 6))

    def test_a_varied_plan_is_kept(self):
        assert not Director()._is_degenerate(
            self._entries(["ws", "mcu", "cu", "ms", "mcu", "ws"])
        )

    def test_a_short_batch_is_never_judged(self):
        assert not Director()._is_degenerate(self._entries(["ws", "ws", "ws"]))

    def test_a_repetitive_batch_leaves_the_baseline_alone(self, bible, cache):
        shots = [s for s in bible.all(Shot) if s.scene_id == bible.all(Scene)[0].id]
        before = {s.id: s.size for s in shots}
        llm = SchemaLLM({"SceneCoverage": {"shots": [
            {"shot_id": s.id, "size": "ws", "angle": "eye", "move": "static",
             "on_camera_speaker": None, "composition": "flat"} for s in shots
        ]}})
        result = Director(llm=llm, cache=cache).run(bible)

        assert result["rejected_batches"] >= 1
        assert {s.id: s.size for s in bible.all(Shot) if s.id in before} == before


class TestABackendFailureDegradesTheRun:
    """A missing or broken model costs one record its refinement, nothing more."""

    class Exploding:
        model = "stub"

        def complete(self, *, system, user, schema=None):
            raise TimeoutError("timed out after 300.0s")

    def test_a_timeout_leaves_the_baseline_intact(self, bible, cache):
        before = {c.id: c.content_hash() for c in bible.all(Character)}
        keeper = LoreKeeper(llm=self.Exploding(), cache=cache)
        result = keeper.run(bible)

        assert result["failed"] > 0
        assert {c.id: c.content_hash() for c in bible.all(Character)} == before

    def test_the_failure_is_reported_not_swallowed(self, bible, cache):
        keeper = LoreKeeper(llm=self.Exploding(), cache=cache)
        keeper.run(bible)
        assert any("TimeoutError" in failure for failure in keeper.failures)

    def test_the_director_survives_a_dead_backend(self, bible, cache):
        director = Director(llm=self.Exploding(), cache=cache)
        assert director.run(bible)["failed"] > 0

    def test_a_failure_does_not_poison_the_cache(self, bible, cache):
        LoreKeeper(llm=self.Exploding(), cache=cache).run(bible)
        assert len(cache) == 0, "a failed call must leave nothing cached"


class TestContinuityChainBreaksOnASubjectChange:
    """Chaining one person's shot off another's frame carries the wrong face."""

    def _shots(self, bible):
        return [s for s in bible.all(Shot) if s.scene_id == bible.all(Scene)[0].id]

    def test_consecutive_shots_of_one_person_stay_chained(self, bible):
        shots = self._shots(bible)
        chained = [
            s for s in shots
            if s.continuity and s.continuity.from_shot_id
        ]
        by_id = {s.id: s for s in bible.all(Shot)}
        for shot in chained:
            previous = by_id[shot.continuity.from_shot_id]
            a = previous.subject_ids[0] if previous.subject_ids else None
            b = shot.subject_ids[0] if shot.subject_ids else None
            assert a is None or b is None or a == b, (
                f"{shot.id} chains from {previous.id}, a different character"
            )

    def test_no_chain_crosses_a_character_boundary_anywhere(self, bible):
        by_id = {s.id: s for s in bible.all(Shot)}
        crossings = 0
        for shot in bible.all(Shot):
            if not shot.continuity:
                continue
            previous = by_id.get(shot.continuity.from_shot_id)
            if not previous or not previous.subject_ids or not shot.subject_ids:
                continue
            if previous.subject_ids[0] != shot.subject_ids[0]:
                crossings += 1
        assert crossings == 0
