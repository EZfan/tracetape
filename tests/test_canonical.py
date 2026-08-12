from tracetape.canonical import canonical_json, match_key


def test_key_order_independent():
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


def test_nested_key_order_independent():
    a = canonical_json({"x": {"z": 1, "y": 2}})
    b = canonical_json({"x": {"y": 2, "z": 1}})
    assert a == b


def test_drop_keys_ignored_in_hash():
    a = canonical_json({"a": 1, "user": "u1"}, drop_keys=frozenset({"user"}))
    b = canonical_json({"a": 1, "user": "u2"}, drop_keys=frozenset({"user"}))
    assert a == b


def test_match_key_stable_across_key_order():
    k1 = match_key("tool", "add", {"a": 1, "b": 2})
    k2 = match_key("tool", "add", {"b": 2, "a": 1})
    assert k1 == k2
    assert k1.startswith("sha256:")


def test_match_key_changes_with_input():
    assert match_key("tool", "add", {"a": 1}) != match_key("tool", "add", {"a": 2})


def test_match_key_changes_with_name():
    assert match_key("tool", "add", {"a": 1}) != match_key("tool", "sub", {"a": 1})


def test_bytes_do_not_crash():
    # bytes are base64-normalized so binary payloads still hash/store.
    s = canonical_json({"data": b"\x00\x01abc"})
    assert "data" in s
