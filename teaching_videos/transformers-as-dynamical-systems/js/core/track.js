/**
 * track.js — keyframed scalars on the global timeline.
 *
 * Anything that must stay continuous *across* scene boundaries (trail
 * brightness, haze, bloom, the fade to black) is driven from here rather
 * than from the scenes, so a seam can never produce a jump.
 */

import { smootherstep, lerp, clamp } from './math.js';

export class Track {
  /** @param keys [[t, value], ...] in ascending time */
  constructor(keys, { ease = 'smooth' } = {}) {
    this.keys = keys;
    this.ease = ease;
  }

  at(t) {
    const k = this.keys;
    if (t <= k[0][0]) return k[0][1];
    const last = k[k.length - 1];
    if (t >= last[0]) return last[1];
    let i = 0;
    while (i < k.length - 2 && t >= k[i + 1][0]) i++;
    const [t0, v0] = k[i], [t1, v1] = k[i + 1];
    const u = clamp((t - t0) / Math.max(t1 - t0, 1e-6));
    return lerp(v0, v1, this.ease === 'linear' ? u : smootherstep(0, 1, u));
  }
}
