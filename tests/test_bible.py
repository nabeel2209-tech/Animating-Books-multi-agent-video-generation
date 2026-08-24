import pytest

from bookreel.bible import (
    Bible, Character, CharacterCanon, Evidence, Line, Location, Meta,
    RecordNotFound, Scene, Shot, ShotAngle, ShotSize, TextSpan,
)


@pytest.fixture
def bible(tmp_path):
    return Bible.create(tmp_path / "bible", title="The Test Story")


def test_create_writes_meta(bible):
    assert bible.meta.title == "The Test Story"
    assert (bible.root / "meta.json").exists()


def test_create_refuses_to_clobber(tmp_path):
    Bible.create(tmp_path / "b", title="one")
    with pytest.raises(FileExistsError):
        Bible.create(tmp_path / "b", title="two")


def test_put_then_get_round_trips(bible):
    bible.put(Character(id="elena", name="Elena"), by="lore_keeper")
    assert bible.get(Character, "elena").name == "Elena"


def test_missing_record_raises(bible):
    with pytest.raises(RecordNotFound):
        bible.get(Character, "nobody")
    assert bible.find(Character, "nobody") is None


def test_identical_content_does_not_bump_the_revision(bible):
    """An idempotent agent retry must not invalidate downstream assets."""
    first = bible.put(Character(id="elena", name="Elena"), by="lore_keeper")
    again = bible.put(Character(id="elena", name="Elena"), by="lore_keeper")
    assert first.rev == 1 and again.rev == 1
    assert len(bible.history(kind="characters", record_id="elena")) == 1


def test_changed_content_bumps_the_revision_and_logs_why(bible):
    bible.put(Character(id="elena", name="Elena"), by="lore_keeper")
    updated = bible.put(
        Character(id="elena", name="Elena", canon=CharacterCanon(hair="black")),
        by="human", reason="reviewer corrected hair",
    )
    assert updated.rev == 2
    entries = bible.history(kind="characters", record_id="elena")
    assert [e.rev for e in entries] == [1, 2]
    assert entries[-1].by == "human"
    assert entries[-1].reason == "reviewer corrected hair"


def test_records_survive_a_reopen(bible, tmp_path):
    bible.put(Character(id="elena", name="Elena"), by="lore_keeper")
    bible.put(Location(id="kitchen", name="The kitchen"), by="lore_keeper")
    reopened = Bible(bible.root)
    assert reopened.get(Character, "elena").name == "Elena"
    assert reopened.count(Location) == 1
    assert reopened.meta.title == "The Test Story"


def test_evidence_is_carried_with_the_claim(bible):
    character = Character(
        id="elena", name="Elena",
        canon=CharacterCanon(marks="burn scar, left forearm"),
        evidence=[Evidence(span=TextSpan(start=120, end=148), quote="the scar on her forearm")],
    )
    bible.put(character, by="lore_keeper")
    assert bible.get(Character, "elena").evidence[0].quote == "the scar on her forearm"


def test_variant_overlays_only_its_own_fields():
    character = Character(
        id="elena", name="Elena",
        canon=CharacterCanon(age=34, hair="black, cut at the jaw", costume_default="grey wool coat"),
        variants={"ch8-12": CharacterCanon(costume_default="black mourning dress", hair="pinned up")},
    )
    later = character.canon_at("ch8-12")
    assert later.costume_default == "black mourning dress"
    assert later.hair == "pinned up"
    assert later.age == 34, "unset variant fields must fall through to canon"
    assert character.canon_at(None).hair == "black, cut at the jaw"


def test_deps_map_uses_named_roles(bible):
    bible.put(Character(id="elena", name="Elena"), by="c")
    bible.put(Location(id="kitchen", name="Kitchen"), by="c")
    deps = bible.deps(
        subject=bible.get(Character, "elena"),
        place=bible.get(Location, "kitchen"),
        style=bible.meta.style,
    )
    assert set(deps) == {"subject", "place", "style"}
    assert deps["subject"] != deps["place"]


def test_scenes_sort_by_index(bible):
    for index in (2, 0, 1):
        bible.put(
            Scene(id=f"s{index}", index=index, span=TextSpan(start=index * 10, end=index * 10 + 5)),
            by="librarian",
        )
    assert [scene.index for scene in bible.all(Scene)] == [0, 1, 2]


def test_span_must_be_ordered():
    with pytest.raises(ValueError):
        TextSpan(start=100, end=50)


def test_id_must_be_a_slug():
    with pytest.raises(ValueError):
        Character(id="not a slug!", name="x")


class TestLipSyncPolicy:
    """Lip-sync is attempted only where it can succeed; otherwise reframe."""

    def _shot(self, **kwargs):
        return Shot(id="sh1", scene_id="s1", index=0, **kwargs)

    def test_no_speaker_means_no_sync(self):
        assert not self._shot(size=ShotSize.CLOSE).needs_lip_sync()

    def test_close_up_on_a_speaker_needs_sync(self):
        assert self._shot(size=ShotSize.CLOSE, on_camera_speaker="elena").needs_lip_sync()

    def test_wide_shot_is_below_the_floor(self):
        assert not self._shot(size=ShotSize.WIDE, on_camera_speaker="elena").needs_lip_sync()

    def test_over_the_shoulder_escapes_sync_entirely(self):
        shot = self._shot(
            size=ShotSize.CLOSE, angle=ShotAngle.OVER_SHOULDER, on_camera_speaker="elena"
        )
        assert not shot.needs_lip_sync()


def test_line_knows_when_it_is_unrendered():
    line = Line(id="l1", scene_id="s1", order=0, text="Hello.")
    assert not line.is_rendered
    line.audio_path, line.duration_s = "/tmp/l1.wav", 1.2
    assert line.is_rendered


def test_narration_has_no_speaker():
    assert Line(id="l1", scene_id="s1", order=0, text="Night fell.").is_narration


class TestRecordsAreOwnedByTheStore:
    """Reading, mutating and putting back must persist -- and be visible."""

    def test_mutating_a_read_record_and_putting_it_back_persists(self, tmp_path):
        bible = Bible.create(tmp_path / "b", title="t")
        bible.put(Shot(id="sh1", scene_id="s1", index=0), by="director")

        shot = bible.get(Shot, "sh1")
        shot.duration_s = 3.42
        saved = bible.put(shot, by="director", reason="duration from measured audio")

        assert saved.rev == 2
        assert Bible(bible.root).get(Shot, "sh1").duration_s == 3.42

    def test_reading_does_not_hand_out_the_stored_object(self, tmp_path):
        bible = Bible.create(tmp_path / "b", title="t")
        bible.put(Shot(id="sh1", scene_id="s1", index=0), by="director")

        stray = bible.get(Shot, "sh1")
        stray.duration_s = 99.0            # never put back

        assert bible.get(Shot, "sh1").duration_s is None
        assert Bible(bible.root).get(Shot, "sh1").duration_s is None

    def test_all_also_returns_copies(self, tmp_path):
        bible = Bible.create(tmp_path / "b", title="t")
        bible.put(Shot(id="sh1", scene_id="s1", index=0), by="director")
        bible.all(Shot)[0].duration_s = 99.0
        assert bible.get(Shot, "sh1").duration_s is None


class TestDelete:
    def test_delete_removes_the_record_and_its_file(self, bible):
        bible.put(Location(id="placeholder", name="tmp"), by="coverage")
        assert bible.delete(Location, "placeholder", by="lore-keeper", reason="replaced")

        assert not bible.exists(Location, "placeholder")
        assert not (bible.root / "locations" / "placeholder.json").exists()
        assert not Bible(bible.root).exists(Location, "placeholder")

    def test_deleting_is_recorded_in_the_history(self, bible):
        bible.put(Location(id="placeholder", name="tmp"), by="coverage")
        bible.delete(Location, "placeholder", by="lore-keeper", reason="replaced")

        entries = bible.history(kind="locations", record_id="placeholder")
        assert entries[-1].by == "lore-keeper"
        assert entries[-1].reason == "replaced"

    def test_deleting_something_absent_is_false_not_an_error(self, bible):
        assert bible.delete(Location, "never-existed", by="x") is False
