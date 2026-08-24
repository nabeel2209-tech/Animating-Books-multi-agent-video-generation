import pytest

from bookreel.cache import AssetCache


@pytest.fixture
def cache(tmp_path):
    return AssetCache(tmp_path / "cache")


def _writer(text, calls):
    def build(path):
        calls.append(text)
        path.write_text(text)
        return {"note": text}
    return build


def test_miss_builds_then_hit_does_not(cache):
    calls = []
    deps = {"shot": "aaa"}
    first = cache.produce(kind="keyframe", deps=deps, ext=".txt", build=_writer("one", calls))
    second = cache.produce(kind="keyframe", deps=deps, ext=".txt", build=_writer("two", calls))

    assert calls == ["one"], "the builder must not run on a hit"
    assert first.key == second.key
    assert second.file.read_text() == "one"
    assert cache.stats.hits == 1 and cache.stats.misses == 1


def test_changed_dependency_invalidates(cache):
    calls = []
    cache.produce(kind="keyframe", deps={"shot": "aaa"}, ext=".txt", build=_writer("one", calls))
    cache.produce(kind="keyframe", deps={"shot": "bbb"}, ext=".txt", build=_writer("two", calls))
    assert calls == ["one", "two"]
    assert len(cache) == 2


def test_unrelated_dependency_change_does_not_invalidate(cache):
    """The point of naming deps: only what a shot depends on can invalidate it."""
    calls = []
    deps = {"shot": "aaa", "style": "sss"}
    cache.produce(kind="keyframe", deps=deps, ext=".txt", build=_writer("one", calls))
    cache.produce(kind="keyframe", deps=deps, ext=".txt", build=_writer("two", calls))
    assert calls == ["one"]


def test_params_participate_in_the_key(cache):
    calls = []
    deps = {"shot": "aaa"}
    cache.produce(kind="keyframe", deps=deps, params={"seed": 1}, ext=".txt", build=_writer("a", calls))
    cache.produce(kind="keyframe", deps=deps, params={"seed": 2}, ext=".txt", build=_writer("b", calls))
    assert calls == ["a", "b"]


def test_metadata_returned_by_the_builder_is_stored(cache):
    def build(path):
        path.write_text("audio")
        return {"duration_s": 3.42}
    entry = cache.produce(kind="speech", deps={"line": "l1"}, ext=".wav", build=build)
    assert entry.meta["duration_s"] == 3.42


def test_index_survives_a_reopen(cache, tmp_path):
    calls = []
    cache.produce(kind="keyframe", deps={"shot": "aaa"}, ext=".txt", build=_writer("one", calls))
    reopened = AssetCache(tmp_path / "cache")
    reopened.produce(kind="keyframe", deps={"shot": "aaa"}, ext=".txt", build=_writer("two", calls))
    assert calls == ["one"], "a fresh process must still hit the cache"
    assert reopened.stats.hits == 1


def test_deleted_object_falls_back_to_a_rebuild(cache):
    calls = []
    entry = cache.produce(kind="keyframe", deps={"shot": "aaa"}, ext=".txt", build=_writer("one", calls))
    entry.file.unlink()
    cache.produce(kind="keyframe", deps={"shot": "aaa"}, ext=".txt", build=_writer("two", calls))
    assert calls == ["one", "two"]


def test_builder_that_writes_nothing_is_an_error(cache):
    with pytest.raises(RuntimeError, match="wrote nothing"):
        cache.produce(kind="keyframe", deps={"shot": "aaa"}, ext=".txt", build=lambda path: None)


def test_failed_build_leaves_no_staging_behind(cache):
    def explode(path):
        path.write_text("partial")
        raise ValueError("backend died")

    with pytest.raises(ValueError):
        cache.produce(kind="clip", deps={"shot": "aaa"}, ext=".mp4", build=explode)

    assert len(cache) == 0
    assert not list(cache.root.glob("build-*")), "staging dirs must be cleaned up"
