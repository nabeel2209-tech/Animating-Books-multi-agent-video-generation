from bookreel.hashing import canonical_json, combine_hashes, content_hash


def test_key_order_does_not_change_the_hash():
    assert content_hash({"a": 1, "b": 2}) == content_hash({"b": 2, "a": 1})


def test_bookkeeping_fields_are_excluded():
    a = {"id": "elena", "hair": "black", "rev": 1, "updated_by": "lore_keeper"}
    b = {"id": "elena", "hair": "black", "rev": 9, "updated_by": "human"}
    assert content_hash(a) == content_hash(b)


def test_semantic_change_does_change_the_hash():
    a = {"id": "elena", "hair": "black", "rev": 1}
    b = {"id": "elena", "hair": "auburn", "rev": 1}
    assert content_hash(a) != content_hash(b)


def test_nested_bookkeeping_is_stripped_too():
    a = {"outer": {"rev": 1, "value": "x"}}
    b = {"outer": {"rev": 2, "value": "x"}}
    assert content_hash(a) == content_hash(b)


def test_dependency_order_is_irrelevant_but_role_is_not():
    deps_one = {"character": "aaa", "location": "bbb"}
    deps_two = {"location": "bbb", "character": "aaa"}
    swapped = {"character": "bbb", "location": "aaa"}
    assert combine_hashes("keyframe", deps_one, {}) == combine_hashes("keyframe", deps_two, {})
    assert combine_hashes("keyframe", deps_one, {}) != combine_hashes("keyframe", swapped, {})


def test_params_and_kind_participate_in_the_key():
    deps = {"shot": "aaa"}
    base = combine_hashes("keyframe", deps, {"seed": 1})
    assert base != combine_hashes("keyframe", deps, {"seed": 2})
    assert base != combine_hashes("clip", deps, {"seed": 1})


def test_canonical_json_is_compact_and_sorted():
    assert canonical_json({"b": 1, "a": [2, 3]}) == '{"a":[2,3],"b":1}'
