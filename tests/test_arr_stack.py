"""arr_stack: the LAN media-stack tools, with the HTTP layer faked."""

import types

import httpx
import pytest

from ultron.server import arr_stack

_TV = "ARR_SONARR_TV_KEY"
_ANIME = "ARR_SONARR_ANIME_KEY"
_RADARR = "ARR_RADARR_KEY"
_PROWLAR = "ARR_PROWLAR_KEY"
_ALL_KEYS = {_TV: "t", _ANIME: "a", _RADARR: "r", _PROWLAR: "p"}


class _Resp:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload
        self.reason_phrase = "OK" if status < 400 else "Error"

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def _fake_httpx(routes, post=None):
    """A stand-in httpx module: `routes` maps URL fragments to responses."""

    def get(url, params=None, headers=None, timeout=None):
        for frag, resp in routes:
            if frag in url:
                if isinstance(resp, Exception):
                    raise resp
                return resp
        return _Resp(404, {"error": "not found"})

    return types.SimpleNamespace(HTTPError=httpx.HTTPError, get=get, post=post)


def _keys(monkeypatch, given=_ALL_KEYS):
    monkeypatch.setattr(
        arr_stack, "get_tool_credential", lambda tool, key: given.get(key)
    )


def test_status_reports_every_instance(monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setattr(
        arr_stack,
        "httpx",
        _fake_httpx(
            [
                ("2.4:8989/api/v3/system/status", _Resp(200, {"version": "4.0.15"})),
                ("2.4:8989/api/v3/queue", _Resp(200, {"totalRecords": 3})),
                ("2.4:8989/api/v3/calendar", _Resp(200, [{"a": 1}, {"b": 2}])),
                ("2.3:8989/api/v3/system/status", _Resp(200, {"version": "4.0.15"})),
                ("2.3:8989/api/v3/queue", _Resp(200, {"totalRecords": 0})),
                ("2.3:8989/api/v3/calendar", _Resp(200, [])),
                ("2.6:7878/api/v3/system/status", _Resp(200, {"version": "5.14.0"})),
                ("2.6:7878/api/v3/queue", _Resp(200, {"totalRecords": 1})),
                ("2.6:7878/api/v3/calendar", _Resp(200, [{"c": 3}])),
                ("2.5:9696/api/v1/system/status", _Resp(200, {"version": "1.29.5"})),
            ]
        ),
    )
    out = arr_stack.run("arr_status", {}, "")
    by_label = {i["instance"]: i for i in out["data"]["instances"]}
    assert by_label["Sonarr TV"]["status"] == "up"
    assert by_label["Sonarr TV"]["version"] == "4.0.15"
    assert by_label["Sonarr TV"]["downloading"] == 3
    assert by_label["Sonarr TV"]["upcoming"] == 2
    assert by_label["Radarr"]["downloading"] == 1
    assert by_label["Prowlarr"]["status"] == "up"
    assert "downloading" not in by_label["Prowlarr"]  # indexers have no queue


def test_status_reports_unconfigured_instances(monkeypatch):
    _keys(monkeypatch, {_TV: "t"})  # only the TV key exists
    monkeypatch.setattr(
        arr_stack,
        "httpx",
        _fake_httpx([("2.4:8989/api/v3/system/status", _Resp(200, {"version": "4.0"}))]),
    )
    out = arr_stack.run("arr_status", {}, "")
    by_label = {i["instance"]: i for i in out["data"]["instances"]}
    assert by_label["Sonarr TV"]["status"] == "up"
    assert by_label["Sonarr anime"]["status"] == "no API key configured"
    assert by_label["Radarr"]["status"] == "no API key configured"


def test_safe_maps_auth_and_network_failures(monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setattr(
        arr_stack, "httpx", _fake_httpx([("anything", _Resp(401))])
    )
    data, err = arr_stack._safe("tv", "/anything")
    assert data is None and "401" in err

    monkeypatch.setattr(
        arr_stack,
        "httpx",
        _fake_httpx([("anything", httpx.ConnectError("refused"))]),
    )
    data, err = arr_stack._safe("tv", "/anything")
    assert data is None and "unreachable" in err


def test_queue_normalizes_sonarr_and_radarr(monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setattr(
        arr_stack,
        "httpx",
        _fake_httpx(
            [
                (
                    "2.4:8989/api/v3/queue",
                    _Resp(
                        200,
                        {
                            "records": [
                                {
                                    "title": "Severance S01E01 1080p WEB",
                                    "protocol": "torrent",
                                    "size": 2_000_000_000,
                                    "sizeleft": 500_000_000,
                                    "timeleft": "00:10:00",
                                    "status": "downloading",
                                    "trackedDownloadState": "downloading",
                                    "quality": {"quality": {"name": "WEBDL-1080p"}},
                                    "statusMessages": [
                                        {"title": "t", "messages": ["slow indexer"]}
                                    ],
                                }
                            ]
                        },
                    ),
                ),
                (
                    "2.6:7878/api/v3/queue",
                    _Resp(
                        200,
                        {
                            "records": [
                                {
                                    "title": "Dune",
                                    "size": 0,
                                    "sizeleft": 0,
                                    "timeleft": "00:00:00",
                                    "status": "completed",
                                    "trackedDownloadState": "importPending",
                                }
                            ]
                        },
                    ),
                ),
            ]
        ),
    )
    out = arr_stack.run("arr_queue", {}, "")
    rows = out["data"]["downloading"]
    sev = next(r for r in rows if r["title"].startswith("Severance"))
    assert sev["progress_pct"] == 75
    assert sev["size_left_mb"] == 500.0
    assert sev["time_left_min"] == 10.0  # "HH:MM:SS" string parsed
    assert sev["quality"] == "WEBDL-1080p"
    assert sev["warnings"] == ["slow indexer"]
    dune = next(r for r in rows if r["title"] == "Dune")
    assert dune["status"] == "completed" and dune["state"] == "importPending"


def test_search_finds_across_libraries(monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setattr(
        arr_stack,
        "httpx",
        _fake_httpx(
            [
                (
                    "2.4:8989/api/v3/series",
                    _Resp(
                        200,
                        [
                            {
                                "title": "Severance",
                                "monitored": True,
                                "seasonCount": 1,
                                "statistics": {"previousAired": 9, "totalEpisodeCount": 10},
                                "overview": "Lumon corp.",
                            },
                            {"title": "Something Else", "monitored": False},
                        ],
                    ),
                ),
                ("2.3:8989/api/v3/series", _Resp(200, [])),
                (
                    "2.6:7878/api/v3/movie",
                    _Resp(200, [{"title": "Dune", "year": 2021, "monitored": True}]),
                ),
            ]
        ),
    )
    out = arr_stack.run("arr_search", {"query": "sever"}, "")
    assert out["data"]["count"] == 1
    hit = out["data"]["matches"][0]
    assert hit["instance"] == "Sonarr TV"
    assert hit["episodes_aired"] == 9

    out = arr_stack.run("arr_search", {"query": "DUNE", "instance": "movies"}, "")
    assert out["data"]["matches"][0]["year"] == 2021  # case-insensitive, one library only


def test_add_prefers_exact_match_and_hd_profile(monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setattr(
        arr_stack,
        "httpx",
        _fake_httpx(
            [
                (
                    "2.3:8989/api/v3/series/lookup",
                    _Resp(
                        200,
                        [
                            {"title": "Severance (alt title)", "tvdbId": 1},
                            {"title": "Severance", "tvdbId": 347973, "year": 2022},
                        ],
                    ),
                ),
                (
                    "2.3:8989/api/v3/qualityprofile",
                    _Resp(
                        200,
                        [
                            {"id": 1, "name": "Any"},
                            {"id": 2, "name": "HD-720p"},
                            {"id": 4, "name": "HD-1080p"},
                        ],
                    ),
                ),
                ("2.3:8989/api/v3/rootfolder", _Resp(200, [{"path": "/data/anime"}])),
            ]
        ),
    )
    result = arr_stack.run("arr_add", {"title": "Severance", "instance": "anime"}, "")
    assert "confirm" in result  # held for the user's yes, not executed
    payload = result["args"]["payload"]
    assert payload["title"] == "Severance"  # exact match beats the first candidate
    assert payload["tvdbId"] == 347973
    assert payload["qualityProfileId"] == 4  # HD profile preferred
    assert payload["rootFolderPath"] == "/data/anime"
    assert payload["monitored"] is True
    assert payload["seasonFolder"] is True
    assert "Severance" in result["confirm"] and "HD-1080p" in result["confirm"]


def test_add_guidance_without_instance_or_for_prowlarr(monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setattr(arr_stack, "httpx", _fake_httpx([]))
    assert "Which library" in arr_stack.run("arr_add", {"title": "Severance"}, "")
    out = arr_stack.run("arr_add", {"title": "Severance", "instance": "prowlarr"}, "")
    assert "indexers, not titles" in out


def test_execute_posts_the_prepared_payload(monkeypatch):
    _keys(monkeypatch)
    seen = {}

    def post(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["json"] = json
        seen["headers"] = headers
        return _Resp(201, {"title": "Severance"})

    monkeypatch.setattr(
        arr_stack, "httpx", _fake_httpx([], post=post)
    )
    result = arr_stack.execute(
        "add",
        {"which": "anime", "payload": {"title": "Severance", "tvdbId": 347973}},
    )
    assert result == "Added Severance to Sonarr anime."
    assert seen["url"] == "http://192.168.2.3:8989/api/v3/series"
    assert seen["json"]["tvdbId"] == 347973
    assert seen["headers"]["X-Api-Key"] == "a"


def test_execute_reports_api_failure(monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setattr(
        arr_stack,
        "httpx",
        _fake_httpx([], post=lambda url, **kw: _Resp(400, {"message": "already exists"})),
    )
    result = arr_stack.execute("add", {"which": "tv", "payload": {"title": "X"}})
    assert "failed" in result and "already exists" in result


def test_indexers_lists_and_filters_problems(monkeypatch):
    _keys(monkeypatch)
    monkeypatch.setattr(
        arr_stack,
        "httpx",
        _fake_httpx(
            [
                (
                    "2.5:9696/api/v1/indexer",
                    _Resp(200, [{"name": "TorrentLeech", "protocol": "torrent", "privacy": "private"}]),
                ),
                (
                    "2.5:9696/api/v1/log",
                    _Resp(
                        200,
                        {
                            "records": [
                                {"level": "warning", "message": "timeout on indexer"},
                                {"level": "info", "message": "all good"},
                            ]
                        },
                    ),
                ),
            ]
        ),
    )
    out = arr_stack.run("arr_indexers", {}, "")
    assert out["data"]["indexers"][0]["name"] == "TorrentLeech"
    assert out["data"]["recent_problems"] == ["[warning] timeout on indexer"]


def test_recent_returns_events_with_notes(monkeypatch):
    _keys(monkeypatch, {_TV: "t"})  # only TV configured
    monkeypatch.setattr(
        arr_stack,
        "httpx",
        _fake_httpx(
            [
                (
                    "2.4:8989/api/v3/history",
                    _Resp(
                        200,
                        {
                            "records": [
                                {
                                    "eventType": "failed",
                                    "sourceTitle": "Fake.Release.EXE",
                                    "date": "2027-01-01T00:00:00Z",
                                    "data": {},
                                },
                                {
                                    "eventType": "downloadFolderImported",
                                    "sourceTitle": "Severance S01E01",
                                    "date": "2026-12-30T00:00:00Z",
                                    "data": {"importedPath": "/tv/Severance"},
                                },
                            ]
                        },
                    ),
                ),
            ]
        ),
    )
    out = arr_stack.run("arr_recent", {}, "")
    events = out["data"]["events"]
    assert len(events) == 2
    assert events[0]["event"] == "failed"
    assert events[0]["release"] == "Fake.Release.EXE"
    assert events[1]["detail"] == "/tv/Severance"
    assert out["data"]["notes"]["Sonarr anime"] == "no API key configured"


def test_unknown_tool_and_action():
    assert "Unknown tool" in arr_stack.run("nope", {}, "")
    assert "Unknown action" in arr_stack.execute("nope", {})


def test_keys_declared_optional():
    from ultron.core.credentials import OPTIONAL_TOOL_CREDENTIALS, TOOL_CREDENTIALS

    keys = TOOL_CREDENTIALS["arr_stack"]
    assert keys == [
        "ARR_SONARR_TV_KEY",
        "ARR_SONARR_ANIME_KEY",
        "ARR_RADARR_KEY",
        "ARR_PROWLAR_KEY",
    ]
    assert OPTIONAL_TOOL_CREDENTIALS["arr_stack"] == frozenset(keys)