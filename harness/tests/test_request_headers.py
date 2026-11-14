import json

from msbench.client import USER_AGENT, request_headers


def test_default_headers_use_the_key(monkeypatch):
    monkeypatch.delenv("MS_GROK_AUTH_JSON", raising=False)
    monkeypatch.delenv("MS_EXTRA_HEADERS", raising=False)
    headers = request_headers("k1")
    assert headers == {
        "Authorization": "Bearer k1",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }


def test_extra_headers_are_merged(monkeypatch):
    monkeypatch.delenv("MS_GROK_AUTH_JSON", raising=False)
    monkeypatch.setenv("MS_EXTRA_HEADERS", json.dumps({"X-Route": "a", "X-Version": 2}))
    headers = request_headers("k1")
    assert headers["X-Route"] == "a"
    assert headers["X-Version"] == "2"
    assert headers["Authorization"] == "Bearer k1"


def test_grok_auth_json_replaces_the_key_and_is_reread(tmp_path, monkeypatch):
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"session": {"key": "first"}}), encoding="utf-8")
    monkeypatch.setenv("MS_GROK_AUTH_JSON", str(auth))
    monkeypatch.delenv("MS_EXTRA_HEADERS", raising=False)
    assert request_headers("provider")["Authorization"] == "Bearer first"
    auth.write_text(json.dumps({"session": {"key": "second"}}), encoding="utf-8")
    assert request_headers("provider")["Authorization"] == "Bearer second"


def test_unreadable_grok_auth_json_never_falls_back_to_the_provider_key(tmp_path, monkeypatch):
    monkeypatch.setenv("MS_GROK_AUTH_JSON", str(tmp_path / "missing.json"))
    monkeypatch.delenv("MS_EXTRA_HEADERS", raising=False)
    assert request_headers("provider")["Authorization"] == "Bearer "
