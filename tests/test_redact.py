from tracetape.redact import DEFAULT_PATTERNS, Redactor


def test_default_redacts_authorization():
    r = Redactor()
    assert r.redact({"authorization": "Bearer s3cret"}) == {"authorization": "<redacted>"}


def test_case_insensitive_substring_match():
    r = Redactor()
    assert r.redact({"X-Api-Key": "k"}) == {"X-Api-Key": "<redacted>"}
    assert r.redact({"OPENAI_API_KEY": "k"}) == {"OPENAI_API_KEY": "<redacted>"}


def test_nested_dict_recurse():
    out = Redactor().redact({"headers": {"cookie": "c", "content-type": "json"}})
    assert out == {"headers": {"cookie": "<redacted>", "content-type": "json"}}


def test_list_recurse():
    out = Redactor().redact([{"token": "t"}, {"ok": 1}])
    assert out == [{"token": "<redacted>"}, {"ok": 1}]


def test_disabled_when_empty():
    r = Redactor([])
    assert r.active is False
    assert r.redact({"api_key": "k"}) == {"api_key": "k"}


def test_custom_patterns_only():
    r = Redactor(["mypass"])
    assert r.redact({"mypass": "x"}) == {"mypass": "<redacted>"}
    assert r.redact({"api_key": "k"}) == {"api_key": "k"}


def test_default_patterns_present():
    for p in ("authorization", "api_key", "token", "secret", "cookie"):
        assert p in DEFAULT_PATTERNS
