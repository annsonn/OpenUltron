"""Kokoro start-up: no Hugging Face round-trips once the model is cached."""

import os

import huggingface_hub
import huggingface_hub.constants

from ultron.speech import kokoro_tts


def _probe(monkeypatch, cached):
    """Run _skip_hub_roundtrips with the cache probe faked; returns nothing."""
    monkeypatch.setattr(kokoro_tts, "_OFFLINE_PROBE", False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)
    calls = []

    def fake_lookup(repo, name):
        calls.append(name)
        return "/cache/file" if cached else None

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake_lookup)
    kokoro_tts._skip_hub_roundtrips()
    return calls


def test_cached_model_skips_the_hub(monkeypatch):
    calls = _probe(monkeypatch, cached=True)
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    # constants read the environment at import time, so the module global is
    # patched too — that is what is_offline_mode() resolves at call time.
    assert huggingface_hub.constants.HF_HUB_OFFLINE is True
    assert calls  # every file was checked, not just the first


def test_missing_files_stay_online(monkeypatch):
    _probe(monkeypatch, cached=False)
    assert not os.environ.get("HF_HUB_OFFLINE")
    assert huggingface_hub.constants.HF_HUB_OFFLINE is False


def test_a_configured_offline_mode_is_respected(monkeypatch):
    monkeypatch.setattr(kokoro_tts, "_OFFLINE_PROBE", False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def boom(*a, **k):
        raise AssertionError("must not probe when offline is already configured")

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", boom)
    kokoro_tts._skip_hub_roundtrips()  # early return, no probe


def test_the_probe_runs_once(monkeypatch):
    monkeypatch.setattr(kokoro_tts, "_OFFLINE_PROBE", False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    count = []

    def counting_lookup(repo, name):
        count.append(name)
        return "/cache/file"

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", counting_lookup)
    kokoro_tts._skip_hub_roundtrips()
    first = len(count)
    kokoro_tts._skip_hub_roundtrips()
    assert len(count) == first  # second call is a no-op


def test_cpu_threads_matches_physical_cores(monkeypatch):
    import torch

    before = torch.get_num_threads()
    try:
        monkeypatch.setattr(kokoro_tts.os, "cpu_count", lambda: 24)
        kokoro_tts._cpu_threads()
        assert torch.get_num_threads() == 12  # 24 logical -> 12 physical
    finally:
        torch.set_num_threads(before)