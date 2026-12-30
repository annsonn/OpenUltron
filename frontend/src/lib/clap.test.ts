import { describe, expect, it } from 'vitest';

import { ClapDetector } from './clap';

const SR = 48000;
const FRAME = 4096; // the HUD mic tap's buffer size

const silence = () => new Float32Array(FRAME);

/** A sharp burst: 50 samples near full scale, then silence in the frame. */
const clap = () => {
  const f = new Float32Array(FRAME);
  f.fill(0.9, 0, 50);
  return f;
};

/** Sustained loud sound: every sample loud, so it never settles. */
const speech = () => {
  const f = new Float32Array(FRAME);
  for (let i = 0; i < FRAME; i++) f[i] = 0.8 * Math.sin((2 * Math.PI * 200 * i) / SR);
  return f;
};

describe('ClapDetector', () => {
  it('wakes on a double clap', () => {
    const d = new ClapDetector();
    const fired = [silence(), clap(), silence(), silence(), clap(), silence()].map((f) =>
      d.process(f, SR),
    );
    // a clap fires on the frame after its burst, once the transient settles
    expect(fired).toEqual([false, false, false, false, false, true]);
  });

  it('does not wake on a single clap', () => {
    const d = new ClapDetector();
    expect([silence(), clap(), silence(), silence()].some((f) => d.process(f, SR))).toBe(false);
  });

  it('does not wake on sustained sound', () => {
    const d = new ClapDetector();
    const fired = [...Array(6).fill(0).map(speech), ...Array(4).fill(0).map(silence)].map((f) =>
      d.process(f, SR),
    );
    expect(fired.some(Boolean)).toBe(false);
  });

  it('blocks a second double clap during the cooldown', () => {
    const d = new ClapDetector();
    const pair = () => [silence(), clap(), silence(), silence(), clap(), silence()];
    const fired1 = pair().map((f) => d.process(f, SR));
    expect(fired1[fired1.length - 1]).toBe(true); // the pair completes on the last frame
    const fired2 = pair().map((f) => d.process(f, SR));
    expect(fired2.some(Boolean)).toBe(false); // immediately again: within the cooldown
  });

  it('wakes on a quiet webcam-mic clap', () => {
    // The C920 crushes a clap to ~0.03 peak — quiet, sharp, still a clap.
    const soft = () => {
      const f = new Float32Array(FRAME);
      f.fill(0.03, 0, 20);
      return f;
    };
    const d = new ClapDetector();
    const fired = [silence(), soft(), silence(), silence(), soft(), silence()].map((f) =>
      d.process(f, SR),
    );
    expect(fired).toEqual([false, false, false, false, false, true]);
  });

  it('reset clears a pending clap', () => {
    const d = new ClapDetector();
    d.process(clap(), SR);
    d.process(silence(), SR); // first clap pending
    d.reset(); // forget it: a later clap cannot pair with it
    expect(d.process(clap(), SR)).toBe(false);
    expect(d.process(silence(), SR)).toBe(false);
  });
});