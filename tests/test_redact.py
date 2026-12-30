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


def test_llm_token_count_fields_preserved():
    r = Redactor()
    body = {
        "model": "gpt-4o",
        "max_tokens": 1024,
        "max_completion_tokens": 512,
        "messages": [{"role": "user", "content": "hi"}],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "total_tokens": 70,
            "input_tokens": 50,
            "output_tokens": 20,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    }
    out = r.redact(body)
    assert out["max_tokens"] == 1024
    assert out["usage"]["prompt_tokens"] == 50
    assert out["usage"]["completion_tokens"] == 20


def test_credential_token_keys_still_redacted():
    r = Redactor()
    payload = {
        "access_token": "at-live",
        "refresh_token": "rt-live",
        "auth_token": "au-live",
        "api_token": "ap-live",
        "id_token": "id-live",
        "session_token": "st-live",
        "csrf_token": "csrf-live",
        "authorization": "Bearer secret",
        "api_key": "sk-secret",
    }
    out = r.redact(payload)
    assert out == {k: "<redacted>" for k in payload}


def test_bare_token_key_redacted():
    assert Redactor().redact({"token": "credential"}) == {"token": "<redacted>"}
