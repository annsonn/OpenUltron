/**
 * Double-clap wake detector for the HUD mic — the browser twin of
 * src/ultron/clap.py, same rules: a clap is a short sharp transient (peak above
 * the room floor, crest factor high enough that speech never qualifies), and two
 * of them a short beat apart wake Jarvis. Timing is the audio's own clock (what
 * has been fed, not wall time), so a stalled stream never invents a clap gap.
 */

// Webcam mics (the C920 in particular) crush a clap's energy below speech
// level while leaving its sharpness, so the bars are low and absolute: crest
// separates a clap from a voice, not loudness. The floor only helps settle.
const MIN_PEAK = 0.025; // a clap quieter than this never counts
const MIN_RMS = 0.001; // absolute energy bar, whatever the floor is
const MIN_CREST = 4.5; // peak / rms: sharp, not sustained
const MAX_CLAP_S = 0.15; // longer than this: speech, a knock, a door
const MIN_GAP_S = 0.12; // closer: the echo of the first clap
const MAX_GAP_S = 0.6; // wider: a slower pair is no longer a clap
const COOLDOWN_S = 1.5; // no second wake right after the first

export class ClapDetector {
  private floor = 0.01;
  private inClap = false;
  private clapStart = 0;
  private clapPeak = 0;
  private first: number | null = null;
  private lastTrigger = -Infinity;
  private t = 0; // audio time: what has been fed, not wall time

  /** One frame of float audio in [-1, 1]. True = a double clap completed. */
  process(chunk: Float32Array, sampleRate: number): boolean {
    if (chunk.length === 0) return false;
    let peak = 0;
    let sum = 0;
    for (let i = 0; i < chunk.length; i++) {
      const v = chunk[i];
      const a = v < 0 ? -v : v;
      if (a > peak) peak = a;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / chunk.length);
    const now = this.t;
    this.t += chunk.length / sampleRate;

    const spike =
      peak >= MIN_PEAK && rms >= MIN_RMS && peak / Math.max(rms, 1e-6) >= MIN_CREST;
    if (!this.inClap) {
      if (spike) {
        this.inClap = true;
        this.clapStart = now;
        this.clapPeak = peak;
      } else {
        // Adapt to the room while it is quiet; a clap never raises it.
        this.floor = 0.98 * this.floor + 0.02 * rms;
      }
      return false;
    }

    this.clapPeak = Math.max(this.clapPeak, peak);
    const over = now - this.clapStart;
    const settled = peak < this.clapPeak * 0.35 || rms < this.floor * 2.5;
    if (settled) {
      this.inClap = false;
      if (over <= MAX_CLAP_S) return this.register(now);
      return false;
    }
    if (over > MAX_CLAP_S) this.inClap = false; // sustained sound: not a clap
    return false;
  }

  /** Forget any pending clap state (e.g. after the mic reopened). */
  reset(): void {
    this.floor = 0.01;
    this.inClap = false;
    this.clapStart = 0;
    this.clapPeak = 0;
    this.first = null;
    this.lastTrigger = -Infinity;
    this.t = 0;
  }

  private register(now: number): boolean {
    if (now - this.lastTrigger < COOLDOWN_S) return false;
    if (this.first === null) {
      this.first = now;
      return false;
    }
    const gap = now - this.first;
    this.first = null;
    if (gap >= MIN_GAP_S && gap <= MAX_GAP_S) {
      this.lastTrigger = now;
      return true;
    }
    if (gap > MAX_GAP_S) this.first = now; // too late to pair: this clap starts over
    return false;
  }
}