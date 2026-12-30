"""Double-clap wake detector for Jarvis's ears.

A clap is a short, sharp transient: a peak above a low absolute bar and a
crest factor (peak / RMS) high enough that speech and music never qualify —
those last too long. Two such transients a short beat apart are the wake
signal, so a single bump, cough or dropped pen never triggers it.

Webcam mics (the C920 in particular) crush a clap's energy below speech
level while leaving its sharpness, so the bars are low and absolute: crest
separates a clap from a voice, not loudness. The noise floor still adapts to
the room, but it only helps the detector settle — it never gates a candidate.
Everything runs on the caller's audio thread — plain numpy over one frame,
microseconds of work — so there is no thread of its own to fail.
"""

from __future__ import annotations

import numpy as np


class ClapDetector:
    """Wakes on a double clap. Feed it mono int16 frames; :meth:`process`
    returns ``True`` on the frame that completes a valid double clap."""

    def __init__(
        self,
        sample_rate: int = 16000,
        min_peak: float = 0.025,  # a clap quieter than this never counts
        min_rms: float = 0.001,  # absolute energy bar, whatever the floor is
        min_crest: float = 4.5,  # peak / rms: sharp, not sustained
        max_clap_s: float = 0.15,  # longer than this: speech, a knock, a door
        min_gap_s: float = 0.12,  # closer: the echo of the first clap
        max_gap_s: float = 0.6,  # wider: a slower pair is no longer a clap
        cooldown_s: float = 1.5,  # no second wake right after the first
    ) -> None:
        self.sample_rate = sample_rate
        self.min_peak = min_peak
        self.min_rms = min_rms
        self.min_crest = min_crest
        self.max_clap_s = max_clap_s
        self.min_gap_s = min_gap_s
        self.max_gap_s = max_gap_s
        self.cooldown_s = cooldown_s
        self.reset()

    def reset(self) -> None:
        """Forget any pending clap state (e.g. after the mic reopened)."""
        self._floor = 0.01
        self._in_clap = False
        self._clap_start = 0.0
        self._clap_peak = 0.0
        self._first: float | None = None
        self._last_trigger = float("-inf")  # audio time starts at 0; no cooldown yet
        self._t = 0.0  # audio time: what has been fed, not wall time

    def process(self, chunk: np.ndarray) -> bool:
        """One frame of mono int16 audio. True = a double clap completed.

        Timing is the audio's own clock (frame size / sample rate), so a
        stalled or restarted stream never invents or loses a clap gap."""
        if chunk.size == 0:
            return False
        norm = chunk.astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(norm)))
        rms = float(np.sqrt(np.mean(norm * norm)))
        now = self._t
        self._t += chunk.size / self.sample_rate

        spike = (
            peak >= self.min_peak
            and rms >= self.min_rms
            and peak / max(rms, 1e-6) >= self.min_crest
        )
        if not self._in_clap:
            if spike:
                self._in_clap = True
                self._clap_start = now
                self._clap_peak = peak
            else:
                # Adapt to the room while it is quiet; a clap never raises it.
                self._floor = 0.98 * self._floor + 0.02 * rms
            return False

        self._clap_peak = max(self._clap_peak, peak)
        over = now - self._clap_start
        settled = peak < self._clap_peak * 0.35 or rms < self._floor * 2.5
        if settled:
            self._in_clap = False
            if over <= self.max_clap_s:
                return self._register(now)
            return False
        if over > self.max_clap_s:
            self._in_clap = False  # sustained sound: not a clap
        return False

    def _register(self, now: float) -> bool:
        if now - self._last_trigger < self.cooldown_s:
            return False
        if self._first is None:
            self._first = now
            return False
        gap = now - self._first
        self._first = None
        if self.min_gap_s <= gap <= self.max_gap_s:
            self._last_trigger = now
            return True
        if gap > self.max_gap_s:
            self._first = now  # too late to pair: this clap starts over
        return False