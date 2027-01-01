"""ebay_store: HAR snapshot parsing and the live api-anything ops, with the network faked."""

import base64
import json

from ultron.server import ebay_store

_ROWS_HTML = """
<html><body><table><tbody>
<tr data-id=111111111111 data-site=2 class="grid-row">
<td class="shui-dt-column shui-dt-column__title"><a href="/itm/111111111111">Funko Pop Batman 1989</a></td>
<td class="shui-dt-column shui-dt-column__price">C $24.99</td>
<td class="shui-dt-column shui-dt-column__availableQuantity">1</td>
<td class="shui-dt-column shui-dt-column__watchCount">3 watchers</td>
<td class="shui-dt-column shui-dt-column__timeRemaining">2 days 4 hours</td>
<td class="shui-dt-column shui-dt-column__listingSKU">FP-BATMAN</td>
</tr>
<tr data-id=222222222222 data-site=2 class="grid-row">
<td class="shui-dt-column shui-dt-column__title"><a href="/itm/222222222222">Card &amp; Pack</a></td>
<td class="shui-dt-column shui-dt-column__price">C $5.00</td>
<td class="shui-dt-column shui-dt-column__availableQuantity">Out of stock</td>
<td class="shui-dt-column shui-dt-column__watchCount">0 watchers</td>
</tr>
<tr data-id=111111111111 data-site=2 class="grid-row">
<td class="shui-dt-column shui-dt-column__title"><a href="/itm/111111111111">Funko Pop Batman 1989</a></td>
<td class="shui-dt-column shui-dt-column__price">C $24.99</td>
</tr>
</tbody></table></body></html>
"""


def _har(entries):
    return {"log": {"entries": entries}}


def _entry(url, html, status=200, b64=False):
    text = base64.b64encode(html.encode("utf-8")).decode("ascii") if b64 else html
    content = {"size": len(text), "mimeType": "text/html", "text": text}
    if b64:
        content["encoding"] = "base64"
    return {
        "request": {"url": url, "method": "GET"},
        "response": {"status": status, "content": content},
    }


def test_parse_listings_extracts_every_field():
    items = ebay_store._parse_listings(_ROWS_HTML)
    assert len(items) == 2  # the duplicate data-id row is deduped
    batman, card = items
    assert batman["itemId"] == "111111111111"
    assert batman["title"] == "Funko Pop Batman 1989"
    assert batman["price"] == "C $24.99"
    assert batman["price_cad"] == 24.99
    assert batman["qty"] == 1
    assert batman["watchers"] == 3
    assert batman["time_left"] == "2 days 4 hours"
    assert batman["sku"] == "FP-BATMAN"
    assert batman["out_of_stock"] is False
    assert card["title"] == "Card & Pack"  # entities decoded
    assert card["price_cad"] == 5.0
    assert card["qty"] is None  # "Out of stock" has no digits
    assert card["watchers"] == 0
    assert card["out_of_stock"] is True


def test_find_document_prefers_200_and_decodes_base64():
    entries = [
        _entry("https://www.ebay.ca/gh/xhr", "noise", status=0),
        _entry("https://www.ebay.ca/sh/lst/active", _ROWS_HTML, status=200, b64=True),
    ]
    url, html = ebay_store._find_document(entries, ebay_store._LISTINGS_MARKERS)
    assert url == "https://www.ebay.ca/sh/lst/active"
    assert "Funko Pop Batman" in html  # base64 decoded


def test_listings_tool_end_to_end_from_a_snapshot(tmp_path, monkeypatch):
    har = tmp_path / "www.ebay.ca.har"
    har.write_text(
        json.dumps(_har([_entry("https://www.ebay.ca/sh/lst/active", _ROWS_HTML)])),
        encoding="utf-8",
    )
    monkeypatch.setenv("ULTRON_EBAY_HAR", str(har))
    result = ebay_store.run("ebay_listings", {}, "")
    assert isinstance(result, dict) and "untrusted" in result
    data = result["data"]
    assert data["summary"]["count"] == 2
    assert data["summary"]["out_of_stock"] == 1
    assert data["summary"]["with_watchers"] == 1
    assert data["summary"]["price_min_cad"] == 5.0
    assert data["summary"]["price_max_cad"] == 24.99
    assert data["listings"][0]["title"] == "Funko Pop Batman 1989"
    assert data["snapshot"]["file"] == "www.ebay.ca.har"


def test_orders_without_a_snapshot_explains_how_to_export(monkeypatch):
    har = tmp_path_har(monkeypatch, "listings-only")
    result = ebay_store.run("ebay_orders", {}, "")
    assert isinstance(result, str)
    assert "/sh/orders" in result  # the export steps name the orders page


def test_orders_snapshot_is_reported_honestly(tmp_path, monkeypatch):
    har = tmp_path / "www.ebay.ca-orders.har"
    html = _ROWS_HTML + "<td>Order 12-34567-89012 paid</td>"
    har.write_text(
        json.dumps(_har([_entry("https://www.ebay.ca/sh/orders", html)])),
        encoding="utf-8",
    )
    monkeypatch.setenv("ULTRON_EBAY_HAR", str(har))
    result = ebay_store.run("ebay_orders", {}, "")
    assert result["data"]["order_ids_found"] == ["12-34567-89012"]
    assert "not parsed yet" in result["data"]["note"]


def tmp_path_har(monkeypatch, name):
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / f"{name}.har"
    path.write_text(
        json.dumps(_har([_entry("https://www.ebay.ca/sh/lst/active", _ROWS_HTML)])),
        encoding="utf-8",
    )
    monkeypatch.setenv("ULTRON_EBAY_HAR", str(path))
    return path


def test_sold_tool_needs_item_words():
    result = ebay_store.run("ebay_sold", {}, "")
    assert isinstance(result, str)
    assert "item words" in result


def test_sold_tool_passes_query_and_caps_sales(monkeypatch):
    calls = []

    def fake_call(op, **params):
        calls.append((op, params))
        return [{"feedbackId": str(i), "item": f"Item {i}", "price": "C $10.00"} for i in range(30)]

    monkeypatch.setattr(ebay_store, "_api_anything", fake_call)
    result = ebay_store.run("ebay_sold", {"query": "funko pop batman", "page": 2}, "")
    op, params = calls[0]
    assert op == "searchSellerFeedback"
    assert params == {
        "username": "goingmerryprinting",
        "query": "funko pop batman",
        "page": "2",
    }
    assert result["data"]["count"] == 25  # capped
    assert len(result["data"]["sales"]) == 25


def test_store_tool_returns_reputation(monkeypatch):
    canned = {"username": "goingmerryprinting", "feedbackScore": "99", "positivePercent": "100"}
    monkeypatch.setattr(ebay_store, "_api_anything", lambda op, **params: canned)
    result = ebay_store.run("ebay_store", {}, "")
    assert result["data"]["reputation"] == canned


def test_missing_cli_is_a_friendly_message(monkeypatch):
    monkeypatch.setattr(ebay_store.shutil, "which", lambda name: None)
    result = ebay_store.run("ebay_store", {}, "")
    assert isinstance(result, str)
    assert "api-anything" in result