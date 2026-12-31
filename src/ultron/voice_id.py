"""Voice identification: Ultron answers only its owner's voice.

On first start (or "learn my voice") the owner talks three times; Ultron keeps
every clip's speaker embedding in ~/.openjarvis/voiceid/ as a voiceprint, and
scores each utterance against the best-matching clip — so a voice that shifts
with mood, distance or mic is not rejected for differing from one average.
The bar itself is calibrated from the enrolment: the weakest pair of the
owner's own clips sets it (minus a margin), clamped to a sane range. Other
voices (its own echo, the TV, other people) stay far below and are ignored.
An older voiceprint (one averaged vector) still loads and works.

Model: WeSpeaker ResNet34 trained on VoxCeleb (CC BY 4.0), run with onnxruntime.
Input is 80-band Kaldi-style log-mel filterbanks, computed here with numpy.
Without the model or a voiceprint, everyone is let through (the feature is off).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

import numpy as np

from ultron.core.paths import get_config_dir

log = logging.getLogger("ultron.voice_id")
DIR = get_config_dir() / "voiceid"
MODEL = DIR / "voxceleb_resnet34_LM.onnx"
PRINT = DIR / "owner.npy"  # one row per enrolled clip (older builds: one averaged row)
THRESH = DIR / "owner_threshold.npy"  # the bar calibrated on enrolment
# Owner scored 0.36-0.54 live against one averaged print; other voices ~0.1.
# ULTRON_VOICE_ID overrides the calibrated bar; without one, 0.3 is the fallback.
THRESHOLD = float(os.environ.get("ULTRON_VOICE_ID", "0.3"))
MARGIN = 0.08  # the bar sits this far below the owner's weakest own pair
MIN_SECONDS = 0.8  # shorter clips ("yes", "stop") can't be judged: let them through
SR = 16000
# Read-aloud lines for learning a voice, like phone assistants use.
LINES = [
    "Jarvis, what's the weather like today?",
    "Jarvis, open my email and read the latest message.",
    "Jarvis, set a timer for ten minutes and remind me to stretch.",
]


@lru_cache(maxsize=1)
def _mel_bank() -> np.ndarray:
    """Kaldi's 80 triangular mel filters over 256 FFT bins (20 Hz to 8 kHz)."""

    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)

    edges = np.linspace(mel(20.0), mel(SR / 2), 82)
    bins = mel(np.arange(256) * SR / 512)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (bins - lo) / (mid - lo)
    down = (hi - bins) / (hi - mid)
    return np.maximum(0.0, np.minimum(up, down))  # (80, 256)


def fbank(audio: np.ndarray) -> np.ndarray:
    """(frames, 80) log-mel features, mean-normalized, like Kaldi/WeSpeaker."""
    x = audio.astype(np.float64) * 32768.0
    n = 1 + (len(x) - 400) // 160
    frames = x[np.arange(400)[None, :] + 160 * np.arange(n)[:, None]]
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1].copy()
    frames[:, 0] *= 0.03
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85
    power = np.abs(np.fft.rfft(frames * window, 512)) ** 2
    feats = np.log(np.maximum(power[:, :256] @ _mel_bank().T, 1.19e-7))
    return (feats - feats.mean(axis=0)).astype(np.float32)


URL = (
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM"
    "/resolve/main/voxceleb_resnet34_LM.onnx"
)
SHA256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"


def ensure_model() -> bool:
    """Ensure the cached model matches its pinned checksum, downloading if needed."""
    import hashlib

    import httpx

    try:
        if MODEL.exists():
            if hashlib.sha256(MODEL.read_bytes()).hexdigest() == SHA256:
                return True
            log.warning(
                "Cached voice model didn't match its checksum; downloading again"
            )
            MODEL.unlink()

        DIR.mkdir(parents=True, exist_ok=True)
        tmp = MODEL.with_suffix(".part")
        r = httpx.get(URL, follow_redirects=True, timeout=120)
        r.raise_for_status()
        tmp.write_bytes(r.content)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA256:
            tmp.unlink()
            log.warning("Voice model download didn't match its checksum")
            return False
        tmp.replace(MODEL)
        return True
    except Exception as exc:
        log.warning("Voice model download failed: %s", exc)
        return False


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort

    return ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def embed(audio: np.ndarray) -> np.ndarray:
    """Unit-length 256-number voiceprint of one clip (16 kHz float audio)."""
    out = _session().run(None, {"feats": fbank(audio)[None]})[0][0]
    return out / np.linalg.norm(out)


def enroll(clips: list[np.ndarray]) -> None:
    """Save the owner's voiceprint: one row per clip, and calibrate the bar.

    The bar comes from the enrolment itself: the weakest pair of the owner's own
    clips sets it (minus a margin), clamped so a wildly varying enrolment can't
    open the door to everyone and a rock-steady one can't shut the owner out."""
    probes = np.array([embed(c) for c in clips])
    DIR.mkdir(parents=True, exist_ok=True)
    np.save(PRINT, probes)
    if len(probes) > 1:
        pairs = probes @ probes.T
        np.fill_diagonal(pairs, 1.0)
        off = pairs[pairs < 1.0]
        weakest = float(off.min()) if off.size else 1.0
        np.save(THRESH, min(max(weakest - MARGIN, 0.25), 0.45))
    _owner.cache_clear()
    _bar.cache_clear()


def forget() -> bool:
    """Delete the voiceprint (everyone is heard again). True if there was one."""
    had = PRINT.exists()
    PRINT.unlink(missing_ok=True)
    THRESH.unlink(missing_ok=True)
    _owner.cache_clear()
    _bar.cache_clear()
    return had


@lru_cache(maxsize=1)
def _owner() -> np.ndarray | None:
    """Every enrolled clip's voiceprint, as rows; None when nobody is enrolled."""
    if not PRINT.exists():
        return None
    probes = np.load(PRINT)
    return probes[None, :] if probes.ndim == 1 else probes  # older: one average


@lru_cache(maxsize=1)
def _bar() -> float:
    """The owner bar: an env override wins, else the enrolment-calibrated one."""
    env = os.environ.get("ULTRON_VOICE_ID")
    if env:
        return float(env)
    try:
        return float(np.load(THRESH)) if THRESH.exists() else THRESHOLD
    except (OSError, ValueError):
        return THRESHOLD


def active() -> bool:
    return MODEL.exists() and _owner() is not None


def _speech_seconds(audio: np.ndarray) -> float:
    """Seconds of actual voice: a short "yes" in a 1.5 s clip is mostly silence, and
    judging the silence rejected the owner. ponytail: 20 ms frames above 15% of the
    loudest frame; a VAD model if this misjudges noisy rooms."""
    frames = audio[: len(audio) // 320 * 320].reshape(-1, 320)
    if not len(frames):
        return 0.0
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    return float((rms > 0.15 * rms.max()).sum() * 0.02) if rms.max() > 0 else 0.0


def score(audio: np.ndarray) -> float | None:
    """Similarity to the owner (about -1..1), or None when it can't be judged.

    Scored against the best-matching enrolled clip, not one average: the owner
    varies with mood and mic, another person never matches any of the clips."""
    if not active() or _speech_seconds(audio) < MIN_SECONDS:
        return None
    return float((_owner() @ embed(audio)).max())


def is_owner(audio: np.ndarray) -> bool:
    """True unless voice ID is on and this clearly isn't the owner speaking."""
    try:
        s = score(audio)
    except Exception as exc:  # a broken model must never make Ultron deaf
        log.warning("Voice ID failed: %s", exc)
        return True
    if s is not None:
        log.info("Voice ID score %.2f (threshold %.2f)", s, _bar())
    return s is None or s >= _bar()
