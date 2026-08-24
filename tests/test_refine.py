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


class TestLoreKeeper:
    def _sheet(self, evidence):
        return {
            "CharacterSheet": {
                "age": 41, "build": "small and square", "hair": "grey, tied back",
                "eyes": "brown", "marks": "ink stain on the right hand",
                "costume_default": "canvas apron", "evidence": evidence,
            }
        }

    def test_canon_is_filled_from_the_sheet(self, bible, cache):
        llm = SchemaLLM(self._sheet([]))
        LoreKeeper(llm=llm, cache=cache).refine_characters(bible)

        ada = bible.get(Character, "ada")
        assert ada.canon.age == 41
        assert ada.canon.hair == "grey, tied back"
        assert "small and square" in ada.canon.to_prompt()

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
        shots = [s for s in bible.all(Shot) if s.scene_id == bible.all(Scene)[0].id]
        return {"SceneCoverage": {"shots": [
            {"shot_id": shot.id, "size": "cu", "angle": "eye", "move": "push_in",
             "on_camera_speaker": speaker, "composition": "tight single"}
            for shot in shots
        ]}}

    def test_coverage_is_applied(self, bible, cache):
        llm = SchemaLLM(self._plan(bible, None))
        Director(llm=llm, cache=cache).run(bible)

        first_scene = bible.all(Scene)[0].id
        shots = [s for s in bible.all(Shot) if s.scene_id == first_scene]
        assert all(shot.size is ShotSize.CLOSE for shot in shots)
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
        answers = {"CharacterSheet": {"age": 41, "evidence": []}}

        first = LoreKeeper(llm=SchemaLLM(answers), cache=cache)
        first.refine_characters(bible)
        assert first.asked > 0

        second = LoreKeeper(llm=SchemaLLM(answers), cache=cache)
        second.refine_characters(bible)
        assert second.asked == 0, "a local model is slow; never ask twice"
        assert second.llm.calls == []


class TestMentionWindows:
    def test_windows_span_the_whole_text(self):
        text = "Ada. " + ("filler word " * 400) + "Ada again at the end."
        windows = mention_windows(text, "Ada")
        assert len(windows) >= 2
        assert "again at the end" in windows[-1]

    def test_a_name_that_never_appears_yields_nothing(self):
        assert mention_windows("nobody here", "Ada") == []

    def test_sampling_is_capped(self):
        text = " ".join(["Ada walks."] * 500)
        assert len(mention_windows(text, "Ada", limit=5)) <= 5
