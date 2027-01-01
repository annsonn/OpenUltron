"""Jarvis eBay store access (goingmerryprinting on eBay.ca), local-only.

Two data routes, no cloud and no eBay developer account:

- Active listings / orders: parsed from the newest eBay Seller Hub HAR
  snapshot in the user's Downloads folder (Chrome -> DevTools -> Network ->
  right-click -> "Save all as HAR with content"). eBay's signed-in Seller Hub
  pages refuse HTTP replay (JS challenge), so a browser snapshot is the
  reliable authenticated read. The tool reports the snapshot age; the user
  refreshes it by exporting a new HAR.
- Sold comps / store reputation: live via the bundled api-anything ebay.com
  ops (signed out, no login needed); api-anything paces its own calls.

Chrome 136+ refuses CDP on the default profile, so attaching to the user's
real Chrome is not an option; this snapshot + live-ops hybrid is the design.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import time
from html import unescape as _unescape
from pathlib import Path
from typing import Any

_SELLER = "goingmerryprinting"
_LISTINGS_MARKERS = ("/sh/lst/active", "/sh/lst")
_ORDERS_MARKERS = ("/sh/orders", "/sh/ord")
_DEFAULT_MAX = 100
_MAX_RESULTS = 200
_STALE_HOURS = 24

# HAR parse cache: (path, mtime_ns, size) -> entries. The file is ~15 MB, so
# repeat calls (listings + orders from the same snapshot) must not re-read it.
_HAR_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ebay_listings",
            "description": (
                "The user's ACTIVE eBay.ca store listings (store goingmerryprinting): "
                "title, price in CAD, quantity, watchers, time left, SKU and "
                "out-of-stock, with summary counts and price range. Read from the "
                "newest Seller Hub snapshot (HAR) in the user's Downloads; reports "
                "the snapshot age. Read-only. Use for 'what's in my eBay store' and "
                "pricing questions about current stock."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max": {
                        "type": "integer",
                        "description": "Max listings to return (1-200, default 100).",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ebay_orders",
            "description": (
                "Orders in the user's eBay.ca store, read from the newest Seller Hub "
                "ORDERS snapshot (HAR) in their Downloads. If no orders snapshot "
                "exists yet, returns the exact steps to export one. Read-only."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ebay_sold",
            "description": (
                "LIVE sold prices: what buyers paid the user's eBay store "
                "(goingmerryprinting) for an item, from eBay feedback, about 5 years "
                "back, currency as shown (e.g. 'C $24.99'). Pass item words "
                "('funko pop batman') or an item number. Read-only. Use for pricing "
                "decisions and comps."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Item words or an item number to look up.",
                    },
                    "page": {
                        "type": "integer",
                        "description": "Result page 1-4 (25 per page). Optional.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ebay_store",
            "description": (
                "LIVE eBay store reputation for goingmerryprinting: feedback score, "
                "positive percent, 1/6/12-month positive/neutral/negative counts, "
                "member since and country. Read-only."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

NAMES = {t["function"]["name"] for t in TOOLS}


# -- HAR snapshots ----------------------------------------------------------------


def _har_paths() -> list[Path]:
    """Newest-first eBay HAR snapshots: one explicit file, else the Downloads folder."""
    explicit = os.environ.get("ULTRON_EBAY_HAR", "").strip()
    if explicit:
        path = Path(explicit)
        return [path] if path.is_file() else []
    directory = Path(
        os.environ.get("ULTRON_EBAY_HAR_DIR", "").strip()
        or Path.home() / "Downloads"
    )
    if not directory.is_dir():
        return []
    candidates = [
        p
        for p in directory.glob("*.har")
        if p.is_file() and "ebay" in p.name.lower()
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates


def _load_har(path: Path) -> list[dict[str, Any]]:
    """Parsed HAR entries, cached by path + mtime + size."""
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _HAR_CACHE.get(key)
    if cached is not None:
        return cached
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    entries = data.get("log", {}).get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise ValueError("HAR has no log.entries")
    if len(_HAR_CACHE) >= 3:
        _HAR_CACHE.pop(next(iter(_HAR_CACHE)))
    _HAR_CACHE[key] = entries
    return entries


def _entry_text(entry: dict[str, Any]) -> str:
    content = entry.get("response", {}).get("content", {})
    text = content.get("text") or ""
    if not text:
        return ""
    if content.get("encoding") == "base64":
        try:
            return base64.b64decode(text).decode("utf-8", errors="replace")
        except (ValueError, TypeError):
            return ""
    return text


def _find_document(
    entries: list[dict[str, Any]], markers: tuple[str, ...]
) -> tuple[str, str] | None:
    """(url, html) of an entry whose URL contains a marker; HTTP 200 preferred."""
    fallback: tuple[str, str] | None = None
    for entry in entries:
        url = str(entry.get("request", {}).get("url", ""))
        if not any(marker in url for marker in markers):
            continue
        text = _entry_text(entry)
        if not text:
            continue
        if entry.get("response", {}).get("status") == 200:
            return url, text
        if fallback is None:
            fallback = (url, text)
    return fallback


def _snapshot(markers: tuple[str, ...]) -> dict[str, Any] | None:
    """Newest HAR that contains a document matching *markers*, or None."""
    for path in _har_paths():
        try:
            entries = _load_har(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        document = _find_document(entries, markers)
        if document is None:
            continue
        url, html = document
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = time.time()
        return {
            "file": path.name,
            "age_hours": round((time.time() - mtime) / 3600, 1),
            "url": url,
            "html": html,
        }
    return None


# -- Seller Hub listings parsing (grid-row markup, proven on a real snapshot) -----

_GRID_ROW = re.compile(r'<tr[^>]*data-id="?(\d+)"?[^>]*class="?[^"]*grid-row[^"]*"?>')
_TITLE_LINK = re.compile(r'<a[^>]*href="?/itm/(\d+)"?[^>]*>([\s\S]*?)</a>')
_PRICE = re.compile(r"C\s?\$\s?([\d,]+(?:\.\d{1,2})?)")
_DIGITS = re.compile(r"\d+")


def _strip_tags(html: str) -> str:
    return re.sub(r"\s+", " ", _unescape(re.sub(r"<[^>]+>", " ", html))).strip()


def _cell(row: str, column: str) -> str:
    """Text of the <td> carrying a Seller Hub column class."""
    marker = f"shui-dt-column__{column}"
    found = row.find(marker)
    if found < 0:
        return ""
    td_start = row.rfind("<td", 0, found)
    segment = row[td_start if td_start >= 0 else found : found + 6000]
    td_end = segment.find("</td>")
    return _strip_tags(segment[:td_end] if td_end > 0 else segment[:1500])


def _parse_listings(html: str) -> list[dict[str, Any]]:
    starts = [(m.group(1), m.start()) for m in _GRID_ROW.finditer(html)]
    rows: list[dict[str, Any]] = []
    for index, (item_id, start) in enumerate(starts):
        stop = starts[index + 1][1] if index + 1 < len(starts) else html.find("</tbody>", start)
        raw = html[start : stop if stop > 0 else start + 20000]
        tr_end = raw.find("</tr>")
        row = raw[:tr_end] if tr_end > 0 else raw

        title = ""
        title_at = row.find("shui-dt-column__title")
        if title_at >= 0:
            match = _TITLE_LINK.search(row[title_at : title_at + 8000])
            if match:
                title = _strip_tags(match.group(2))

        price_text = _cell(row, "price")
        price_match = _PRICE.search(price_text)
        quantity_text = _cell(row, "availableQuantity")
        watch_text = _cell(row, "watchCount")
        quantity = _DIGITS.search(quantity_text)
        watchers = _DIGITS.search(watch_text)
        rows.append(
            {
                "itemId": item_id,
                "title": title[:90],
                "price": price_match.group(0) if price_match else price_text[:30],
                "price_cad": (
                    float(price_match.group(1).replace(",", "")) if price_match else None
                ),
                "qty": int(quantity.group(0)) if quantity else None,
                "watchers": int(watchers.group(0)) if watchers else None,
                "time_left": _cell(row, "timeRemaining")[:50],
                "sku": _cell(row, "listingSKU")[:40],
                "out_of_stock": "out of stock" in row.lower(),
            }
        )

    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique.setdefault(row["itemId"], row)
    return list(unique.values())


_ORDER_ID = re.compile(r"\b(\d{2}-\d{5}-\d{5})\b")


def _orders_summary(html: str) -> dict[str, Any]:
    """Best-effort orders read: Seller Hub order rows use a different table than
    listings, so until a real orders snapshot is parsed, surface order-number
    shaped strings and say so honestly."""
    order_ids = list(dict.fromkeys(_ORDER_ID.findall(html)))
    return {
        "order_ids_found": order_ids[:20],
        "note": (
            "The orders page was found but its table layout is not parsed yet; "
            "the ids above are order-number-shaped strings from the page. Full "
            "order parsing will be added once a real orders snapshot is seen."
        ),
    }


# -- live signed-out eBay ops via api-anything ------------------------------------


def _api_anything(op: str, **params: str) -> Any:
    exe = shutil.which("api-anything")
    if not exe:
        raise RuntimeError("the api-anything CLI is not installed on this PC")
    command = [exe, "call", "ebay", op]
    command += [f"{key}={value}" for key, value in params.items() if value]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=90,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("eBay lookup timed out") from None
    except OSError:
        raise RuntimeError("the api-anything CLI could not be started") from None
    output = (proc.stdout or "").strip()
    if not output:
        raise RuntimeError(f"api-anything returned nothing (exit {proc.returncode})")
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        raise RuntimeError("api-anything returned unexpected output") from None
    if not isinstance(payload, dict) or not payload.get("ok"):
        detail = ""
        if isinstance(payload, dict):
            detail = str(payload.get("error") or payload.get("class") or "")[:200]
        raise RuntimeError(f"eBay lookup failed: {detail or 'unknown error'}")
    return payload.get("data")


_EXPORT_HINT_LISTINGS = (
    "No eBay Seller Hub snapshot in Downloads. To give me listings: open "
    "https://www.ebay.ca/sh/lst/active in Chrome, press F12 -> Network, reload, "
    "right-click the first request -> 'Save all as HAR with content', save it as "
    "www.ebay.ca.har in Downloads, then ask me again."
)
_EXPORT_HINT_ORDERS = (
    "No orders snapshot yet. To give me orders: open https://www.ebay.ca/sh/orders "
    "in Chrome, press F12 -> Network, reload, right-click the first request -> "
    "'Save all as HAR with content', save any *ebay*.har file in Downloads, then "
    "ask me again."
)


# -- tools -------------------------------------------------------------------------


def _tool_listings(args: dict[str, Any]) -> Any:
    max_results = args.get("max", _DEFAULT_MAX)
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        max_results = _DEFAULT_MAX
    max_results = max(1, min(_MAX_RESULTS, max_results))

    snap = _snapshot(_LISTINGS_MARKERS)
    if snap is None:
        return _EXPORT_HINT_LISTINGS

    items = _parse_listings(snap["html"])
    prices = [item["price_cad"] for item in items if item["price_cad"] is not None]
    data: dict[str, Any] = {
        "snapshot": {
            "file": snap["file"],
            "age_hours": snap["age_hours"],
            "page": snap["url"],
        },
        "summary": {
            "count": len(items),
            "out_of_stock": sum(1 for item in items if item["out_of_stock"]),
            "with_watchers": sum(1 for item in items if (item["watchers"] or 0) > 0),
            "price_min_cad": min(prices) if prices else None,
            "price_max_cad": max(prices) if prices else None,
            "price_avg_cad": round(sum(prices) / len(prices), 2) if prices else None,
        },
        "listings": items[:max_results],
    }
    if snap["age_hours"] > _STALE_HOURS:
        data["note"] = (
            f"Snapshot is {snap['age_hours']} hours old; export a fresh HAR for "
            "current numbers."
        )
    return {"untrusted": f"eBay Seller Hub snapshot ({snap['file']})", "data": data}


def _tool_orders(args: dict[str, Any]) -> Any:
    snap = _snapshot(_ORDERS_MARKERS)
    if snap is None:
        return _EXPORT_HINT_ORDERS
    data: dict[str, Any] = {
        "snapshot": {"file": snap["file"], "age_hours": snap["age_hours"]}
    }
    data.update(_orders_summary(snap["html"]))
    return {"untrusted": f"eBay Seller Hub orders snapshot ({snap['file']})", "data": data}


def _tool_sold(args: dict[str, Any]) -> Any:
    query = str(args.get("query", "")).strip()[:120]
    if not query:
        return "What item should I check sold prices for? Give me the item words, e.g. 'funko pop batman'."
    params: dict[str, str] = {"username": _SELLER, "query": query}
    page = args.get("page")
    if isinstance(page, int) and not isinstance(page, bool) and 1 <= page <= 4:
        params["page"] = str(page)
    try:
        data = _api_anything("searchSellerFeedback", **params)
    except RuntimeError as exc:
        return str(exc)
    sales = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
    result = {
        "seller": _SELLER,
        "query": query,
        "count": len(sales[:25]),
        "note": "What buyers actually paid (eBay feedback search, ~5 years); currency is shown per entry.",
        "sales": sales[:25],
    }
    return {"untrusted": "eBay sold prices (live)", "data": result}


def _tool_store() -> Any:
    try:
        data = _api_anything("getSeller", username=_SELLER)
    except RuntimeError as exc:
        return str(exc)
    return {
        "untrusted": "eBay store reputation (live)",
        "data": {"seller": _SELLER, "reputation": data},
    }


def run(name: str, args: dict[str, Any], said: str) -> Any:
    """Run an eBay store tool. Read-only; results are wrapped as untrusted data."""
    if name == "ebay_listings":
        return _tool_listings(args)
    if name == "ebay_orders":
        return _tool_orders(args)
    if name == "ebay_sold":
        return _tool_sold(args)
    if name == "ebay_store":
        return _tool_store()
    return f"Unknown tool {name}"


__all__ = ["TOOLS", "NAMES", "run"]