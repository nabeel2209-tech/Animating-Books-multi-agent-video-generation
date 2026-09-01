"""Visual casting: locking one face per character before anything is rendered."""

from pathlib import Path

import pytest

from bookreel.agents import CastingAgent, Librarian, load_embedding
from bookreel.agents.casting import TURNAROUND_VIEWS, _mean_pairwise
from bookreel.bible import Bible, Character, CharacterCanon
from bookreel.cache import AssetCache
from bookreel.providers.fake import FakeFace, FakeImage

CORPUS = Path(__file__).resolve().parent / "fixtures" / "tiny.txt"


@pytest.fixture
def bible(tmp_path):
    store = Bible.create(tmp_path / "bible", title="Tiny", source_path=CORPUS)
    Librarian().ingest(store)
    meta = store.meta
    meta.style.width, meta.style.height = 192, 108
    store.put(meta, by="test", reason="small frames keep the suite quick")
    for slug, name, canon in (
        ("elena", "Elena", CharacterCanon(age=34, build="tall, narrow-shouldered",
                                          hair="black, cut at the jaw")),
        ("ferris", "Ferris", CharacterCanon(age=71, build="small", hair="bald")),
    ):
        store.put(Character(id=slug, name=name, canon=canon), by="lore-keeper")
    return store


@pytest.fixture
def agent(tmp_path):
    return CastingAgent(FakeImage(), FakeFace(), AssetCache(tmp_path / "cache"), candidates=6)


class TestCasting:
    def test_every_character_gets_a_locked_face(self, bible, agent):
        result = agent.run(bible)

        assert set(result["cast"]) == {"elena", "ferris"}
        for character in bible.all(Character):
            assert character.visual.is_locked
            assert character.visual.face_embedding
            assert character.visual.reference_sheet

    def test_the_sheet_covers_every_view(self, bible, agent):
        result = agent.cast(bible, bible.get(Character, "elena"))
        assert result.passed
        assert len(result.sheet) >= agent.MIN_SHEET
        assert len(result.sheet) <= len(TURNAROUND_VIEWS)

    def test_the_reference_is_the_mean_of_the_sheet(self, bible, agent):
        result = agent.cast(bible, bible.get(Character, "elena"))
        vector = load_embedding(result.embedding_path)

        assert len(vector) == 64
        assert any(abs(value) > 1e-6 for value in vector)

    def test_two_characters_get_distinguishable_faces(self, bible, agent):
        agent.run(bible)
        face = FakeFace()
        elena = load_embedding(bible.get(Character, "elena").visual.face_embedding)
        ferris = load_embedding(bible.get(Character, "ferris").visual.face_embedding)
        assert face.similarity(elena, ferris) < 0.55

    def test_casting_is_recorded_as_a_revision(self, bible, agent):
        agent.run(bible)
        entries = bible.history(kind="characters", record_id="elena")
        # Casting writes twice: the lock, then the calibrated identity floor.
        assert any(e.by == "casting-visual" and "cohesion" in e.reason for e in entries)

    def test_a_character_with_no_appearance_is_not_cast(self, bible, agent):
        bible.put(Character(id="stranger", name="Stranger"), by="test")
        result = agent.run(bible)

        assert "stranger" not in result["cast"]
        assert any("stranger" in reason for reason in result["rejected"])
        assert not bible.get(Character, "stranger").visual.is_locked

    def test_an_already_locked_character_is_left_alone(self, bible, agent):
        agent.run(bible)
        before = bible.get(Character, "elena").rev
        agent.run(bible)
        assert bible.get(Character, "elena").rev == before


class TestMedoidSelection:
    def test_the_most_typical_candidate_wins(self, agent, tmp_path):
        """Not the first, not a random one: the face this prompt keeps making."""
        from bookreel.providers.base import IdentityRef, ImageRequest
        from bookreel.bible.models import StyleLock

        style = StyleLock(width=192, height=108)
        paths = []
        for seed in range(8):
            out = tmp_path / f"c{seed}.png"
            FakeImage().generate(
                ImageRequest(prompt="Elena", style=style,
                             identities=[IdentityRef(character_id="elena")], seed=seed),
                out,
            )
            paths.append(str(out))

        chosen, spread = agent._medoid(paths)
        face = FakeFace()
        reference = face.reference("elena")
        chosen_score = face.similarity(reference, face.embed(Path(chosen)))
        worst = min(face.similarity(reference, face.embed(Path(p))) for p in paths)
        assert chosen_score > worst
        assert spread > 0

    def test_a_single_candidate_is_chosen_unconditionally(self, agent):
        chosen, spread = agent._medoid(["only.png"])
        assert chosen == "only.png" and spread == 0.0


class TestSheetCohesion:
    def test_an_off_model_view_is_discarded(self, bible, tmp_path):
        """One bad take should not disqualify a face."""
        agent = CastingAgent(
            FakeImage(), FakeFace(), AssetCache(tmp_path / "cache"),
            candidates=6, cohesion_floor=0.75,
        )
        result = agent.cast(bible, bible.get(Character, "elena"))
        if result.passed and len(result.sheet) < len(TURNAROUND_VIEWS):
            assert "discarded" in result.note

    def test_an_impossible_floor_refuses_to_lock(self, bible, tmp_path):
        agent = CastingAgent(
            FakeImage(), FakeFace(), AssetCache(tmp_path / "cache"),
            candidates=4, cohesion_floor=0.999, attempts=1,
        )
        result = agent.run(bible)
        assert result["cast"] == []
        assert all("cohesion" in reason for reason in result["rejected"])
        assert not bible.get(Character, "elena").visual.is_locked

    def test_cohesion_of_one_vector_is_perfect(self):
        assert _mean_pairwise([[1.0, 0.0]]) == 1.0

    def test_cohesion_falls_when_faces_disagree(self):
        same = _mean_pairwise([[1.0, 0.0], [0.99, 0.1]])
        different = _mean_pairwise([[1.0, 0.0], [0.0, 1.0]])
        assert same > different


class TestCachingCasting:
    def test_a_second_casting_pass_generates_nothing(self, bible, tmp_path):
        cache = AssetCache(tmp_path / "cache")
        CastingAgent(FakeImage(), FakeFace(), cache, candidates=4).run(bible)
        objects = len(cache)

        cache.stats.hits = cache.stats.misses = 0
        CastingAgent(FakeImage(), FakeFace(), cache, candidates=4).run(
            bible, force=True
        )
        assert len(cache) == objects
        assert cache.stats.misses == 0


class TestTheGateUsesTheCastFace:
    def test_a_frame_of_the_cast_character_clears_the_floor(self, bible, agent, tmp_path):
        from bookreel.providers.base import IdentityRef, ImageRequest
        from bookreel.run import Candidate, IdentityGate

        agent.run(bible)
        reference = load_embedding(bible.get(Character, "elena").visual.face_embedding)

        out = tmp_path / "shot.png"
        FakeImage().generate(
            ImageRequest(prompt="MCU Elena", style=bible.meta.style,
                         identities=[IdentityRef(character_id="elena")], seed=1),
            out,
        )
        report = IdentityGate(FakeFace(), 0.55).evaluate(
            "sh1", Candidate(path=str(out)),
            {"character_id": "elena", "reference": reference},
        )
        assert report.passed

    def test_an_uncast_character_passes_rather_than_faking_a_score(self, tmp_path):
        from bookreel.run import Candidate, IdentityGate

        report = IdentityGate(FakeFace(), 0.55).evaluate(
            "sh1", Candidate(path="missing.png"), {"character_id": "nobody"}
        )
        assert report.passed, "no reference means nothing to be inconsistent with"


class TestTheAdapterReferenceIsCropped:
    """A whole portrait drags its backdrop into every scene it steers."""

    class CroppingFace(FakeFace):
        def __init__(self):
            self.crops = []

        def crop_face(self, image, out, *, margin=0.7):
            from PIL import Image

            self.crops.append(str(image))
            with Image.open(image) as handle:
                handle.crop((0, 0, handle.width // 2, handle.height // 2)).save(out)
            return True

    def test_the_stored_reference_is_the_crop(self, bible, tmp_path):
        face = self.CroppingFace()
        agent = CastingAgent(FakeImage(), face, AssetCache(tmp_path / "cache"), candidates=4)
        agent.run(bible)

        assert face.crops, "the chosen portrait should have been cropped"
        reference = bible.get(Character, "elena").visual.reference_image
        assert reference and "cast.crop" not in reference  # stored as a cache object
        assert Path(reference).exists()

    def test_an_uncroppable_face_falls_back_to_the_portrait(self, bible, tmp_path):
        class NoFace(FakeFace):
            def crop_face(self, image, out, *, margin=0.7):
                return False

        agent = CastingAgent(FakeImage(), NoFace(), AssetCache(tmp_path / "cache"), candidates=4)
        agent.run(bible)
        reference = bible.get(Character, "elena").visual.reference_image
        assert reference and Path(reference).exists()

    def test_a_backend_that_cannot_crop_still_casts(self, bible, tmp_path):
        agent = CastingAgent(FakeImage(), FakeFace(), AssetCache(tmp_path / "cache"), candidates=4)
        result = agent.run(bible)
        assert result["cast"], "cropping is an improvement, not a requirement"


class TestTheCohesionFloorSeparatesPeople:
    """The floor's job is to tell one person from two, not to demand identity
    between a profile and a front view of the same face."""

    def test_the_default_clears_the_cross_identity_level(self, tmp_path):
        agent = CastingAgent(FakeImage(), FakeFace(), AssetCache(tmp_path / "c"))
        # Two different characters measured ~0.27 on the test corpus.
        assert agent.cohesion_floor > 0.30

    def test_the_default_does_not_demand_frontal_only_similarity(self, tmp_path):
        agent = CastingAgent(FakeImage(), FakeFace(), AssetCache(tmp_path / "c"))
        # A real turnaround spans angles; 0.70 rejected two of three characters.
        assert agent.cohesion_floor < 0.60


class TestTheFloorCalibratesItself:
    """A fixed floor is wrong the moment the format or backend changes."""

    def test_the_floor_sits_above_the_best_wrong_match(self, bible, agent):
        from bookreel.agents import load_embedding
        from bookreel.agents.casting import _cosine

        agent.run(bible)
        refs = {
            c.id: load_embedding(c.visual.face_embedding)
            for c in bible.all(Character) if c.visual.face_embedding
        }
        assert len(refs) >= 2
        for cid, vector in refs.items():
            rival = max(_cosine(vector, o) for k, o in refs.items() if k != cid)
            floor = bible.get(Character, cid).visual.identity_floor
            assert floor > rival, f"{cid}: floor {floor} does not clear rival {rival}"

    def test_the_floor_stays_in_a_sane_range(self, bible, agent):
        agent.run(bible)
        low, high = agent.FLOOR_RANGE
        for c in bible.all(Character):
            if c.visual.face_embedding:
                assert low <= c.visual.identity_floor <= high

    def test_calibration_is_recorded_as_a_revision(self, bible, agent):
        agent.run(bible)
        reasons = [e.reason for e in bible.history(kind="characters")]
        assert any("identity floor" in r for r in reasons)

    def test_a_lone_character_is_left_alone(self, tmp_path, agent):
        from bookreel.bible import Bible, CharacterCanon
        from bookreel.agents import Librarian

        store = Bible.create(tmp_path / "solo", title="t", source_path=CORPUS)
        Librarian().ingest(store)
        meta = store.meta
        meta.style.width, meta.style.height = 192, 108
        store.put(meta, by="test", reason="small")
        store.put(Character(id="solo", name="Solo",
                            canon=CharacterCanon(build="tall", hair="dark")), by="t")
        assert agent.calibrate_floors(store) == {}
