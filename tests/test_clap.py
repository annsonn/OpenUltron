"""ClapDetector: a double clap wakes, anything else does not."""

import numpy as np

from ultron.clap import ClapDetector

SR = 16000
FRAME = 1280  # 80 ms, the desktop ears' chunk size


def silence() -> np.ndarray:
    return np.zeros(FRAME, dtype=np.int16)


def clap_frame() -> np.ndarray:
    """A sharp burst: 50 samples near full scale, then silence in the frame.

    peak ~0.9, rms ~0.18 -> crest ~5, well past every bar."""
    f = np.zeros(FRAME, dtype=np.int16)
    f[:50] = int(0.9 * 32767)
    return f


def loud_speech_frame() -> np.ndarray:
    """Sustained loud sound: every sample loud, so it never settles."""
    t = np.arange(FRAME) / SR
    return (np.sin(2 * np.pi * 200 * t) * 0.8 * 32767).astype(np.int16)


def test_double_clap_wakes():
    d = ClapDetector(sample_rate=SR)
    frames = [silence(), clap_frame(), silence(), silence(), clap_frame(), silence()]
    fired = [d.process(f) for f in frames]
    # a clap fires on the frame after its burst, once the transient settles
    assert fired == [False, False, False, False, False, True]


def test_single_clap_does_not_wake():
    d = ClapDetector(sample_rate=SR)
    frames = [silence(), clap_frame(), silence(), silence()]
    assert not any(d.process(f) for f in frames)


def test_speech_does_not_wake():
    d = ClapDetector(sample_rate=SR)
    frames = [loud_speech_frame()] * 6 + [silence()] * 4
    assert not any(d.process(f) for f in frames)


def test_first_clap_alone_expires_then_pairs_with_a_later_one():
    d = ClapDetector(sample_rate=SR)
    # clap, long gap (> max_gap), clap: the second clap starts a new pair,
    # so nothing fires within this window.
    frames = (
        [silence(), clap_frame(), silence()]
        + [silence()] * 20
        + [silence(), clap_frame(), silence()]
    )
    assert not any(d.process(f) for f in frames)


def test_soft_clap_from_a_webcam_mic_wakes():
    """The C920 crushes a clap to ~0.03 peak — quiet, sharp, still a clap."""
    f = np.zeros(FRAME, dtype=np.int16)
    f[:20] = int(0.03 * 32767)
    d = ClapDetector(sample_rate=SR)
    fired = [d.process(x) for x in (silence(), f, silence(), silence(), f, silence())]
    assert fired == [False, False, False, False, False, True]


def test_room_noise_below_the_bar_does_not_wake():
    """A quiet room never counts, whatever the floor says."""
    rng = np.random.default_rng(7)
    noise = (rng.standard_normal(FRAME) * 0.004 * 32767).astype(np.int16)
    d = ClapDetector(sample_rate=SR)
    fired = [d.process(x) for x in (noise, noise, noise, noise, noise, noise)]
    assert not any(fired)


def test_cooldown_blocks_a_second_double_clap():
    d = ClapDetector(sample_rate=SR)
    pair = [silence(), clap_frame(), silence(), silence(), clap_frame(), silence()]
    fired = [d.process(f) for f in pair]
    assert fired[-1] is True  # the pair completes on the last frame
    # immediately again: within the cooldown, nothing fires
    again = [d.process(f) for f in pair]
    assert not any(again)


def test_empty_frame_is_ignored():
    d = ClapDetector(sample_rate=SR)
    assert d.process(np.zeros(0, dtype=np.int16)) is False


def test_reset_clears_a_pending_clap():
    d = ClapDetector(sample_rate=SR)
    d.process(clap_frame())
    d.process(silence())  # first clap pending
    d.reset()  # forget it: a later clap cannot pair with it
    fired = [d.process(f) for f in (clap_frame(), silence())]
    assert fired == [False, False]