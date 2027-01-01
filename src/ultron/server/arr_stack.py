"""Jarvis access to the user's *Arr media stack, local LAN only.

Instances (verified up; the IPs come from the user's Chrome bookmarks and are
fixed on the LAN — update _INSTANCES if they ever change):

- Sonarr TV     http://192.168.2.4:8989   key ARR_SONARR_TV_KEY
- Sonarr anime  http://192.168.2.3:8989   key ARR_SONARR_ANIME_KEY
- Radarr        http://192.168.2.6:7878   key ARR_RADARR_KEY
- Prowlarr      http://192.168.2.5:9696   key ARR_PROWLAR_KEY

API keys live in ~/.openjarvis/credentials.toml under tool "arr_stack" (never
in the repo or the vault); an instance without a key is simply reported as
unconfigured and skipped. Read-only tools wrap results as untrusted data;
arr_add is the one write and is held for the user's spoken yes (owner voice
check), like every other risky action.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from typing import Any

import httpx

from ultron.core.credentials import get_tool_credential

_TIMEOUT = 8.0
_MAX_ROWS = 200
_MAX_SEARCH_HITS = 10

_INSTANCES = {
    "tv": {
        "label": "Sonarr TV",
        "url": "http://192.168.2.4:8989",
        "api": "v3",
        "key": "ARR_SONARR_TV_KEY",
        "kind": "series",
    },
    "anime": {
        "label": "Sonarr anime",
        "url": "http://192.168.2.3:8989",
        "api": "v3",
        "key": "ARR_SONARR_ANIME_KEY",
        "kind": "series",
    },
    "movies": {
        "label": "Radarr",
        "url": "http://192.168.2.6:7878",
        "api": "v3",
        "key": "ARR_RADARR_KEY",
        "kind": "movie",
    },
    "indexers": {
        "label": "Prowlarr",
        "url": "http://192.168.2.5:9696",
        "api": "v1",
        "key": "ARR_PROWLAR_KEY",
        "kind": "indexer",
    },
}

# What the user (or the model) says vs. the instance key it maps to.
_ALIASES = {
    "tv": "tv",
    "sonarr": "tv",
    "sonarr tv": "tv",
    "sonarr-tv": "tv",
    "anime": "anime",
    "sonarr anime": "anime",
    "sonarr-anime": "anime",
    "movies": "movies",
    "movie": "movies",
    "radarr": "movies",
    "prowlarr": "indexers",
    "indexers": "indexers",
    "indexer": "indexers",
}

TOOL = "arr_stack"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "arr_status",
            "description": (
                "Health of the user's media stack on the LAN: for Sonarr TV, "
                "Sonarr anime, Radarr and Prowlarr — up or down, app version, "
                "how many items are downloading and how many are upcoming. "
                "Read-only. Use for 'how's the media stack' / 'is everything "
                "running'."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arr_queue",
            "description": (
                "What is downloading right now in Sonarr TV, Sonarr anime and "
                "Radarr: title, progress percent, size left, time left, protocol. "
                "Read-only. Use for 'what's downloading' / 'anything in the queue'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max": {
                        "type": "integer",
                        "description": "Max items per instance (1-100, default 10).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arr_search",
            "description": (
                "Search the user's media libraries by title: Sonarr TV series, "
                "Sonarr anime series and Radarr movies — whether they exist, "
                "monitored status, seasons/episodes or year. Read-only. Use for "
                "'do I have Severance' / 'what anime do I have'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Title words to look for (case-insensitive).",
                    },
                    "instance": {
                        "type": "string",
                        "enum": ["all", "tv", "anime", "movies"],
                        "description": "Library to search; default 'all'.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arr_add",
            "description": (
                "Add a TV series or movie to the user's Sonarr (TV/anime) or "
                "Radarr. This is a WRITE: it prepares the add and asks the user "
                "to confirm before anything happens. Use for 'add Severance to "
                "anime Sonarr' / 'add Dune to Radarr'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Title to add, as the user said it.",
                    },
                    "instance": {
                        "type": "string",
                        "enum": ["tv", "anime", "movies"],
                        "description": (
                            "Which library: 'tv' (TV Sonarr), 'anime' (anime "
                            "Sonarr) or 'movies' (Radarr)."
                        ),
                    },
                },
                "required": ["title", "instance"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arr_indexers",
            "description": (
                "Prowlarr indexer health: which indexers are configured and any "
                "recent warning/error messages from Prowlarr. Read-only. Use for "
                "'are my indexers working' / 'why can't Sonarr find anything'."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arr_recent",
            "description": (
                "Recent activity across Sonarr TV, Sonarr anime and Radarr: "
                "latest imports and failures with titles and times. Read-only. "
                "Use for 'what failed to download' / 'what did I get recently'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max": {
                        "type": "integer",
                        "description": "Max events per instance (1-50, default 10).",
                    },
                },
            },
        },
    },
]

NAMES = {t["function"]["name"] for t in TOOLS}


# -- HTTP ----------------------------------------------------------------------


def _safe(name: str, path: str, params: dict[str, Any] | None = None) -> tuple[Any, str | None]:
    """GET one endpoint of an instance. Returns (data, error); error is None on success."""
    inst = _INSTANCES[name]
    key = get_tool_credential(TOOL, inst["key"])
    if not key:
        return None, "no API key configured"
    url = f"{inst['url']}/api/{inst['api']}{path}"
    try:
        r = httpx.get(url, params=params, headers={"X-Api-Key": key}, timeout=_TIMEOUT)
    except httpx.HTTPError as exc:
        return None, f"unreachable ({type(exc).__name__})"
    if r.status_code == 401:
        return None, "API key rejected (401) — check Settings → General → API Key"
    if r.status_code >= 400:
        return None, f"HTTP {r.status_code}"
    try:
        return r.json(), None
    except ValueError:
        return None, "unexpected response"


def _post(name: str, path: str, payload: dict[str, Any]) -> tuple[Any, str | None]:
    """POST to an instance (write path; only used behind the user's yes)."""
    inst = _INSTANCES[name]
    key = get_tool_credential(TOOL, inst["key"])
    if not key:
        return None, "no API key configured"
    url = f"{inst['url']}/api/{inst['api']}{path}"
    try:
        r = httpx.post(url, json=payload, headers={"X-Api-Key": key}, timeout=15.0)
    except httpx.HTTPError as exc:
        return None, f"unreachable ({type(exc).__name__})"
    if r.status_code >= 400:
        detail = ""
        try:
            body = r.json()
            detail = str(body.get("message") or body.get("error") or "")
        except Exception:
            pass
        return None, f"HTTP {r.status_code}: {detail or r.reason_phrase}".strip()
    try:
        return r.json(), None
    except ValueError:
        return {}, None


# -- shared shapes ---------------------------------------------------------------


def _queue_row(name: str, rec: dict[str, Any]) -> dict[str, Any]:
    """One queue entry in Sonarr v4 / Radarr's real shape: timeleft is a
    'HH:MM:SS' string, problems arrive as statusMessages, and an item waiting
    on import has size 0."""
    size = rec.get("size") or 0
    left = rec.get("sizeleft") or 0
    pct = round(100 * (size - left) / size) if size else None
    parts = str(rec.get("timeleft") or "0:0:0").split(":")
    try:
        seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except (ValueError, IndexError):
        seconds = 0
    warnings = [
        str(m)
        for sm in rec.get("statusMessages") or []
        if isinstance(sm, dict)
        for m in sm.get("messages") or []
    ]
    quality = ((rec.get("quality") or {}).get("quality") or {}).get("name") or ""
    return {
        "instance": _INSTANCES[name]["label"],
        "title": rec.get("title") or "",
        "protocol": rec.get("protocol") or "",
        "quality": quality,
        "status": rec.get("status") or "",
        "state": rec.get("trackedDownloadState") or "",
        "progress_pct": pct,
        "size_left_mb": round(left / 1_000_000, 1),
        "time_left_min": round(seconds / 60, 1),
        "warnings": warnings[:3],
    }


def _history_row(name: str, rec: dict[str, Any]) -> dict[str, Any]:
    """One history entry: grabs carry the indexer in `data`, imports carry paths."""
    data = rec.get("data") if isinstance(rec.get("data"), dict) else {}
    return {
        "instance": _INSTANCES[name]["label"],
        "event": str(rec.get("eventType") or "activity"),
        "release": str(rec.get("sourceTitle") or rec.get("title") or ""),
        "time": str(rec.get("date") or rec.get("eventTime") or ""),
        "detail": str(
            data.get("indexer") or data.get("importedPath") or data.get("droppedPath") or ""
        ),
    }


# -- tools ----------------------------------------------------------------------


def _tool_status() -> Any:
    def one(name: str) -> dict[str, Any]:
        inst = _INSTANCES[name]
        data, err = _safe(name, "/system/status")
        if err:
            return {"instance": inst["label"], "status": err}
        out: dict[str, Any] = {
            "instance": inst["label"],
            "status": "up",
            "version": data.get("version", "?") if isinstance(data, dict) else "?",
        }
        if inst["kind"] in ("series", "movie"):
            queue, _ = _safe(name, "/queue", {"pageSize": 1})
            if isinstance(queue, dict):
                out["downloading"] = queue.get("totalRecords", 0)
            today = date.today()
            cal, _ = _safe(
                name,
                "/calendar",
                {"start": today.isoformat(), "end": (today + timedelta(days=7)).isoformat()},
            )
            if isinstance(cal, list):
                out["upcoming"] = len(cal)
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, list(_INSTANCES)))
    return {"untrusted": "Arr media stack (live)", "data": {"instances": results}}


def _tool_queue(args: dict[str, Any]) -> Any:
    try:
        max_rows = max(1, min(int(args.get("max", 10)), 100))
    except (TypeError, ValueError):
        max_rows = 10
    rows: list[dict[str, Any]] = []
    notes: dict[str, str] = {}
    names = [n for n, i in _INSTANCES.items() if i["kind"] in ("series", "movie")]

    def one(name: str) -> tuple[str, list[dict[str, Any]], str | None]:
        data, err = _safe(name, "/queue", {"pageSize": max_rows})
        if err:
            return name, [], err
        if not isinstance(data, dict):
            return name, [], "unexpected response"
        return name, [_queue_row(name, r) for r in data.get("records", [])[:max_rows]], None

    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, got, err in pool.map(one, names):
            if err:
                notes[_INSTANCES[name]["label"]] = err
            rows.extend(got)
    return {
        "untrusted": "Arr download queues (live)",
        "data": {"downloading": rows, "notes": notes, "total": len(rows)},
    }


def _search_series(name: str, query: str) -> list[dict[str, Any]]:
    data, _ = _safe(name, "/series")
    if not isinstance(data, list):
        return []
    q = query.lower()
    hits = []
    for s in data:
        title = str(s.get("title") or "")
        if q in title.lower():
            stats = s.get("statistics") or {}
            hits.append(
                {
                    "instance": _INSTANCES[name]["label"],
                    "title": title,
                    "monitored": bool(s.get("monitored")),
                    "seasons": s.get("seasonCount"),
                    "episodes_aired": stats.get("previousAired"),
                    "total_episodes": stats.get("totalEpisodeCount"),
                    "overview": str(s.get("overview") or "")[:200],
                }
            )
    return hits[:_MAX_SEARCH_HITS]


def _search_movies(name: str, query: str) -> list[dict[str, Any]]:
    data, _ = _safe(name, "/movie")
    if not isinstance(data, list):
        return []
    q = query.lower()
    hits = []
    for m in data:
        title = str(m.get("title") or "")
        if q in title.lower():
            hits.append(
                {
                    "instance": _INSTANCES[name]["label"],
                    "title": title,
                    "year": m.get("year"),
                    "monitored": bool(m.get("monitored")),
                    "overview": str(m.get("overview") or "")[:200],
                }
            )
    return hits[:_MAX_SEARCH_HITS]


def _tool_search(args: dict[str, Any]) -> Any:
    query = str(args.get("query") or "").strip()
    if not query:
        return "No search words given. Ask what title to look for."
    which = _ALIASES.get(str(args.get("instance") or "all").strip().lower(), "all")
    if which not in ("all", "tv", "anime", "movies"):
        which = "all"
    names = ["tv", "anime", "movies"] if which == "all" else [which]
    hits: list[dict[str, Any]] = []
    for name in names:
        kind = _INSTANCES[name]["kind"]
        if kind == "series":
            hits.extend(_search_series(name, query))
        elif kind == "movie":
            hits.extend(_search_movies(name, query))
    if not hits:
        return {
            "untrusted": "Arr libraries (live)",
            "data": {"matches": [], "note": f"Nothing named like '{query}' in the libraries."},
        }
    return {"untrusted": "Arr libraries (live)", "data": {"matches": hits, "count": len(hits)}}


def _tool_add(args: dict[str, Any]) -> Any:
    title = str(args.get("title") or "").strip()
    which = _ALIASES.get(str(args.get("instance") or "").strip().lower(), "")
    if not title:
        return "No title given. Ask what to add, and which library: TV, anime or movies."
    if not which:
        return (
            "Which library? Ask the user whether it goes to TV Sonarr, anime "
            "Sonarr or Radarr (movies), then call arr_add again with instance."
        )
    inst = _INSTANCES[which]
    if inst["kind"] == "indexer":
        return "Prowlarr holds indexers, not titles. Use instance 'tv', 'anime' or 'movies'."

    lookup_path = "/series/lookup" if inst["kind"] == "series" else "/movie/lookup"
    data, err = _safe(which, lookup_path, {"term": title})
    if err:
        return f"Could not look up '{title}' on {inst['label']}: {err}"
    candidates = data if isinstance(data, list) else []
    if not candidates:
        return f"Nothing found for '{title}' — check the spelling, or add it from the {inst['label']} web UI."
    best = next(
        (c for c in candidates if str(c.get("title") or "").lower() == title.lower()),
        candidates[0],
    )
    id_key = "tvdbId" if inst["kind"] == "series" else "tmdbId"
    if not best.get(id_key):
        return f"The lookup for '{title}' had no {id_key}; add it from the {inst['label']} web UI instead."

    profiles, _ = _safe(which, "/qualityprofile")
    folders, _ = _safe(which, "/rootfolder")
    if not isinstance(profiles, list) or not profiles:
        return f"{inst['label']} has no quality profile yet — set one up in its web UI first."
    if not isinstance(folders, list) or not folders:
        return f"{inst['label']} has no root folder yet — set one up in its web UI first."
    hd = [p for p in profiles if "hd" in str(p.get("name") or "").lower()]
    profile = next(
        (p for p in hd if "1080" in str(p.get("name") or "")),
        hd[0] if hd else profiles[0],
    )
    folder = str((folders[0] or {}).get("path") or folders[0] or "")

    payload: dict[str, Any] = {
        "title": best.get("title") or title,
        id_key: best[id_key],
        "qualityProfileId": profile.get("id"),
        "rootFolderPath": folder,
        "monitored": True,
    }
    if inst["kind"] == "series":
        payload["seasonFolder"] = True
    year = best.get("year")
    say = (
        f"Add {payload['title']}"
        + (f" ({year})" if year else "")
        + f" to {inst['label']}? Profile '{profile.get('name')}', folder '{folder}'. "
        "Say yes to add it, no to cancel."
    )
    return {"confirm": say, "action": "add", "args": {"which": which, "payload": payload}}


def _tool_indexers() -> Any:
    data, err = _safe("indexers", "/indexer")
    if err:
        data, err2 = _safe("indexers", "/indexers")  # newer Prowlarr path
        if err2:
            return f"Could not read Prowlarr: {err2}"
    indexers = [
        {
            "name": i.get("name"),
            "protocol": i.get("protocol"),
            "privacy": i.get("privacy") or "",
        }
        for i in (data if isinstance(data, list) else [])
    ]
    # Recent problems: best effort — the log endpoint varies between versions.
    problems: list[str] = []
    log, _ = _safe("indexers", "/log", {"pageSize": 20})
    if isinstance(log, dict):
        for rec in log.get("records", log.get("logs", []))[:20]:
            level = str(rec.get("level") or "").lower()
            if level in ("warning", "error", "fatal"):
                msg = str(rec.get("message") or "")
                if msg:
                    problems.append(f"[{level}] {msg[:160]}")
    return {
        "untrusted": "Prowlarr indexers (live)",
        "data": {"indexers": indexers, "recent_problems": problems[:10]},
    }


def _tool_recent(args: dict[str, Any]) -> Any:
    try:
        max_rows = max(1, min(int(args.get("max", 10)), 50))
    except (TypeError, ValueError):
        max_rows = 10
    rows: list[dict[str, Any]] = []
    notes: dict[str, str] = {}
    names = [n for n, i in _INSTANCES.items() if i["kind"] in ("series", "movie")]

    def one(name: str) -> tuple[str, list[dict[str, Any]], str | None]:
        data, err = _safe(name, "/history", {"pageSize": max_rows, "sortDirection": "descending"})
        if err:
            return name, [], err
        if not isinstance(data, dict):
            return name, [], "unexpected response"
        return name, [_history_row(name, r) for r in data.get("records", [])[:max_rows]], None

    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, got, err in pool.map(one, names):
            if err:
                notes[_INSTANCES[name]["label"]] = err
            rows.extend(got)
    return {
        "untrusted": "Arr recent activity (live)",
        "data": {"events": rows[:_MAX_ROWS], "notes": notes, "total": len(rows)},
    }


# -- entry points ---------------------------------------------------------------


def run(name: str, args: dict[str, Any], said: str) -> Any:
    """Run an Arr tool. Reads return untrusted data; arr_add returns a confirm draft."""
    if name == "arr_status":
        return _tool_status()
    if name == "arr_queue":
        return _tool_queue(args)
    if name == "arr_search":
        return _tool_search(args)
    if name == "arr_add":
        return _tool_add(args)
    if name == "arr_indexers":
        return _tool_indexers()
    if name == "arr_recent":
        return _tool_recent(args)
    return f"Unknown tool {name}"


def execute(action: str, args: dict[str, Any]) -> str:
    """Run a confirmed Arr write (only after the user's spoken yes)."""
    if action != "add":
        return f"Unknown action {action}"
    which = str(args.get("which") or "")
    inst = _INSTANCES.get(which)
    if inst is None or inst["kind"] == "indexer":
        return "That library is not configured."
    payload = args.get("payload") or {}
    path = "/series" if inst["kind"] == "series" else "/movie"
    data, err = _post(which, path, payload)
    if err:
        return f"Adding to {inst['label']} failed: {err}"
    title = (data or {}).get("title") or payload.get("title") or "it"
    return f"Added {title} to {inst['label']}."


__all__ = ["TOOLS", "NAMES", "run", "execute"]