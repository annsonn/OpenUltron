"""tower_status: host resolution and probes, with the network faked."""

from urllib.error import HTTPError, URLError

from ultron.server import pc_control


def _fake_urlopen(monkeypatch, exc=None):
    def urlopen(req, timeout=None):
        if exc:
            raise exc

        class _Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return _Resp()

    monkeypatch.setattr(pc_control, "urlopen", urlopen)


def test_the_host_comes_from_an_override_then_the_brain_then_the_default(monkeypatch):
    monkeypatch.setenv("ULTRON_API_BASE", "http://192.168.2.36:8000/v1")
    monkeypatch.setenv("ULTRON_TOWER_HOST", "10.0.0.9")
    assert pc_control._tower_host() == "10.0.0.9"
    monkeypatch.delenv("ULTRON_TOWER_HOST")
    assert pc_control._tower_host() == "192.168.2.36"  # the brain lives on Tower
    monkeypatch.setenv("ULTRON_API_BASE", "https://brain.example.com/v1")
    assert pc_control._tower_host() == "brain.example.com"
    monkeypatch.delenv("ULTRON_API_BASE")
    assert pc_control._tower_host() == pc_control._TOWER_DEFAULT_HOST


def test_any_http_answer_counts_as_up_but_a_dead_socket_does_not(monkeypatch):
    _fake_urlopen(monkeypatch)
    assert pc_control._http_up("http://tower:8000/health") is True
    # 401 (the vault API without a key) still proves the server is there
    _fake_urlopen(
        monkeypatch, exc=HTTPError("http://tower:27123/", None, 401, "Unauthorized", None)
    )
    assert pc_control._http_up("http://tower:27123/") is True
    _fake_urlopen(monkeypatch, exc=URLError("connection refused"))
    assert pc_control._http_up("http://tower:8000/health") is False


def test_tower_status_probes_the_whole_server_and_is_offered_as_a_tool(monkeypatch):
    assert "tower_status" in pc_control.NAMES
    probed: list[str] = []
    monkeypatch.setattr(pc_control, "_tcp_up", lambda host, port, timeout=2.0: True)
    monkeypatch.setattr(
        pc_control,
        "_http_up",
        lambda url, timeout=2.5: probed.append(url) or url.endswith("/health"),
    )
    monkeypatch.setattr(pc_control, "_tower_host", lambda: "10.0.0.5")

    out = pc_control.run("tower_status", {}, "check on the tower")

    assert out["host"] == "10.0.0.5" and out["reachable"] is True
    assert out["services"] == {
        "brain": True,
        "unraid": False,
        "home_assistant": False,
        "vault_api": False,
    }
    assert out["down"] == ["unraid", "home_assistant", "vault_api"]
    assert sorted(probed) == sorted(
        [
            "http://10.0.0.5:8000/health",
            "http://10.0.0.5/",
            "http://10.0.0.5:8123/",
            "http://10.0.0.5:27123/",
        ]
    )