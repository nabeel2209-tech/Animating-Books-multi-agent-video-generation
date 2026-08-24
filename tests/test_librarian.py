from pathlib import Path

import pytest

from bookreel.agents import Librarian
from bookreel.bible import Bible, Scene

CORPUS = Path(__file__).resolve().parents[1] / "corpus" / "lamplighter.txt"


@pytest.fixture
def text():
    return CORPUS.read_text(encoding="utf-8")


class TestStructuralSegmentation:
    def test_finds_the_known_scene_count(self, text):
        """The fixture has three chapters and four dividers: seven scenes."""
        assert len(Librarian().segment(text)) == 7

    def test_attributes_every_scene_to_its_chapter(self, text):
        chapters = [draft.chapter for draft in Librarian().segment(text)]
        assert chapters == [
            "CHAPTER ONE", "CHAPTER ONE",
            "CHAPTER TWO", "CHAPTER TWO", "CHAPTER TWO",
            "CHAPTER THREE", "CHAPTER THREE",
        ]

    def test_records_why_each_cut_was_made(self, text):
        reasons = {draft.boundary_reason for draft in Librarian().segment(text)}
        assert reasons == {"chapter opening", "scene divider"}

    def test_front_matter_is_dropped(self, text):
        first = Librarian().segment(text)[0].span.slice(text)
        assert "LAMPLIGHTER" not in first
        assert first.startswith("The harbour went dark")

    def test_headings_are_not_inside_scene_bodies(self, text):
        for draft in Librarian().segment(text):
            assert "CHAPTER" not in draft.span.slice(text)

    def test_dividers_are_not_inside_scene_bodies(self, text):
        for draft in Librarian().segment(text):
            assert "* * *" not in draft.span.slice(text)


class TestSpansAreWellFormed:
    def test_spans_are_ordered_and_never_overlap(self, text):
        drafts = Librarian().segment(text)
        for earlier, later in zip(drafts, drafts[1:]):
            assert earlier.span.end <= later.span.start

    def test_spans_slice_back_to_the_source(self, text):
        for draft in Librarian().segment(text):
            body = draft.span.slice(text)
            assert body == body.strip(), "spans must not carry surrounding whitespace"
            assert body in text

    def test_no_scene_is_empty(self, text):
        assert all(draft.words(text) > 0 for draft in Librarian().segment(text))


class TestFallbacks:
    def test_text_without_structure_becomes_one_scene(self):
        prose = "She waited by the door. " * 20
        drafts = Librarian().segment(prose)
        assert len(drafts) == 1
        assert drafts[0].chapter is None

    def test_an_unstructured_run_is_split_at_paragraph_breaks(self):
        paragraph = "The tide came in and went out again, and nothing changed. " * 12
        prose = "\n\n".join([paragraph] * 8)
        drafts = Librarian(target_words=200, max_words=400).segment(prose)
        assert len(drafts) > 1
        assert any(draft.boundary_reason == "length split" for draft in drafts)

    def test_a_split_run_still_covers_its_paragraphs(self):
        paragraph = "The tide came in and went out again, and nothing changed. " * 12
        prose = "\n\n".join([paragraph] * 8)
        drafts = Librarian(target_words=200, max_words=400).segment(prose)
        recovered = sum(draft.words(prose) for draft in drafts)
        assert recovered == len(prose.split())

    def test_a_fragment_merges_into_its_neighbour(self):
        prose = "A proper scene with enough words to stand on its own. " * 12
        prose += "\n\n* * *\n\nToo short."
        drafts = Librarian().segment(prose)
        assert len(drafts) == 1
        assert drafts[0].span.slice(prose).endswith("Too short.")


class TestIngest:
    def test_writes_scene_records(self, tmp_path):
        bible = Bible.create(tmp_path / "b", title="Lamplighter", source_path=CORPUS)
        scenes = Librarian().ingest(bible)
        assert len(scenes) == 7
        assert bible.count(Scene) == 7
        assert bible.get(Scene, "s000").chapter == "CHAPTER ONE"

    def test_meta_records_the_source(self, tmp_path):
        bible = Bible.create(tmp_path / "b", title="Lamplighter", source_path=CORPUS)
        assert bible.meta.source_words == 868
        assert bible.meta.source_hash is not None

    def test_re_ingesting_does_not_bump_revisions(self, tmp_path):
        """The claim the whole cache rests on: a retry invalidates nothing."""
        bible = Bible.create(tmp_path / "b", title="Lamplighter", source_path=CORPUS)
        first = Librarian().ingest(bible)
        hashes = [scene.content_hash() for scene in first]

        again = Librarian().ingest(bible)
        assert [scene.rev for scene in again] == [1] * 7
        assert [scene.content_hash() for scene in again] == hashes
        assert len(bible.history(kind="scenes")) == 7

    def test_scene_summaries_are_provisional_but_present(self, tmp_path):
        bible = Bible.create(tmp_path / "b", title="Lamplighter", source_path=CORPUS)
        Librarian().ingest(bible)
        assert bible.get(Scene, "s000").summary.startswith("The harbour went dark")


def test_a_text_shorter_than_one_scene_still_yields_a_scene():
    """Dropping short fragments must never drop the whole book."""
    drafts = Librarian(min_words=50).segment("CHAPTER ONE\n\nToo short to count.")
    assert len(drafts) == 1
    assert "Too short" in drafts[0].span.slice("CHAPTER ONE\n\nToo short to count.")
