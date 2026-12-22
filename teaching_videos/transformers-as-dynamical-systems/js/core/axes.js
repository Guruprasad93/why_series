/**
 * axes.js — the abstract coordinate frame of scene 3.
 *
 * Three continuous axes that dissolve as they leave the origin, with small
 * ticks for scale — and, set apart from them, a sheaf of faint extra axes
 * leaving in directions that cannot be reconciled with the first three.
 * That second set is the only way the picture can admit that the space it
 * is drawing has hundreds of dimensions it is not showing.
 *
 * Drawn as geometry rather than particles: particles made it read as a
 * scatter of dashes, and the frame has to be the quietest thing on screen.
 */

import { DynamicLines } from './lines.js';
import { hexToLinear } from './world.js';
import { PALETTE } from './config.js';
import { makeRng, norm3 } from './math.js';

const SEGMENTS = 44;

export class AxisFrame {
  constructor({ length = 26, ghosts = 0, axes = true, seed = 777, tint = null } = {}) {
    this.lines = new DynamicLines(2000, { renderOrder: 4, fog: 0.007 });
    this.object = this.lines.object;
    this.length = length;

    const axisCol = tint || hexToLinear(PALETTE.ice);
    const ghostCol = hexToLinear(PALETTE.dust);
    const rng = makeRng(seed);
    const L = this.lines;
    L.begin();

    if (axes) {
      for (const d of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
        for (let sgn = -1; sgn <= 1; sgn += 2) {
          // A continuous line, brightest at the origin, gone by the ends.
          const fade = (u) => Math.pow(1 - u, 1.7) * 0.5 + 0.02;
          for (let s = 0; s < SEGMENTS; s++) {
            const u0 = s / SEGMENTS, u1 = (s + 1) / SEGMENTS;
            L.add(
              d[0] * u0 * length * sgn, d[1] * u0 * length * sgn, d[2] * u0 * length * sgn,
              d[0] * u1 * length * sgn, d[1] * u1 * length * sgn, d[2] * u1 * length * sgn,
              axisCol[0], axisCol[1], axisCol[2],
              fade(u0) * 0.5, fade(u1) * 0.5,
            );
          }
          // Ticks: scale, stated once and quietly.
          const o1 = [d[1], d[2], d[0]], o2 = [d[2], d[0], d[1]];
          for (let k = 1; k <= 3; k++) {
            const u = (k / 3.4) * length * sgn;
            const w = 0.44 * (1 - (k - 1) / 5);
            const a = 0.3 * Math.pow(1 - (k - 1) / 4, 1.4);
            for (const o of [o1, o2]) {
              L.add(
                d[0] * u - o[0] * w, d[1] * u - o[1] * w, d[2] * u - o[2] * w,
                d[0] * u + o[0] * w, d[1] * u + o[1] * w, d[2] * u + o[2] * w,
                axisCol[0], axisCol[1], axisCol[2], a, a,
              );
            }
          }
        }
      }
    }

    // The dimensions we are not showing: no ticks, no ends, barely there.
    for (let i = 0; i < ghosts; i++) {
      const d = norm3([rng() * 2 - 1, rng() * 2 - 1, rng() * 2 - 1]);
      const len = length * (0.55 + rng() * 0.4);
      for (let sgn = -1; sgn <= 1; sgn += 2) {
        for (let s = 0; s < SEGMENTS; s++) {
          const u0 = s / SEGMENTS, u1 = (s + 1) / SEGMENTS;
          const fade = (u) => Math.pow(1 - u, 2.1) * 0.22;
          L.add(
            d[0] * u0 * len * sgn, d[1] * u0 * len * sgn, d[2] * u0 * len * sgn,
            d[0] * u1 * len * sgn, d[1] * u1 * len * sgn, d[2] * u1 * len * sgn,
            ghostCol[0], ghostCol[1], ghostCol[2],
            fade(u0), fade(u1),
          );
        }
      }
    }

    L.end();
    this.lines.strength = 0;
    this.lines.object.visible = false;
  }

  set strength(v) {
    this.lines.strength = v;
    this.lines.object.visible = v > 0.002;
  }
  get strength() { return this.lines.strength; }
}
