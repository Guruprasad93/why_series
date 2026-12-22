/**
 * attention-beams.js — the shared visual grammar for "information moved
 * from this particle to that one".
 *
 * Scenes 4, 5 and 6 all draw attention, so the drawing lives here: a bowed
 * Bezier from key to query, thin at the source and bright where it lands,
 * with a Gaussian pulse running along it. Intensity is the attention
 * weight; nothing is stylised beyond that.
 */

import { bezier } from './lines.js';
import { hexToLinear } from './world.js';
import { PALETTE } from './config.js';
import { lerp } from './math.js';

const CYAN = hexToLinear(PALETTE.cyan);
const SAMPLES = 22;
const _pts = new Float32Array(SAMPLES * 3);

const _off = new Float32Array(64 * 3);

/** Draw a curve several times, displaced across the view direction. */
function offsetStrands(beams, pts, n, camera, width, strands, r, g, b, alphaAt) {
  const cx = camera.position.x, cy = camera.position.y, cz = camera.position.z;
  for (let s = 0; s < strands; s++) {
    const k = strands === 1 ? 0 : (s / (strands - 1)) * 2 - 1;   // -1 .. 1
    const fall = 1 - 0.55 * Math.abs(k);                          // soft edges
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      // Tangent along the curve.
      const j3 = Math.min(i + 1, n - 1) * 3;
      const h3 = Math.max(i - 1, 0) * 3;
      let tx = pts[j3] - pts[h3], ty = pts[j3 + 1] - pts[h3 + 1], tz = pts[j3 + 2] - pts[h3 + 2];
      // Direction to the camera.
      let vx = cx - pts[i3], vy = cy - pts[i3 + 1], vz = cz - pts[i3 + 2];
      // Perpendicular to both: the screen-space normal of the ribbon.
      let nx = ty * vz - tz * vy, ny = tz * vx - tx * vz, nz = tx * vy - ty * vx;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx = (nx / nl) * width * k; ny = (ny / nl) * width * k; nz = (nz / nl) * width * k;
      _off[i3] = pts[i3] + nx;
      _off[i3 + 1] = pts[i3 + 1] + ny;
      _off[i3 + 2] = pts[i3 + 2] + nz;
    }
    beams.addPolyline(_off.subarray(0, n * 3), r, g, b, (i, u) => alphaAt(i, u) * fall / strands * 1.9);
  }
}

/**
 * @param gate  (i, j, weight) => multiplier, for per-beat emphasis
 * @param amp   global intensity
 */
export function drawBeams(beams, world, tokens, A, colors, {
  amp = 1, t = 0, gate = null, threshold = 0.055, bowScale = 1, speed = 0.42,
  camera = null, width = 0.16, strands = 3,
} = {}) {
  if (amp <= 0.003) return;
  const n = tokens.length;

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const a = A[i * n + j];
      if (a < threshold) continue;

      let m = amp * Math.pow(a, 0.72);
      if (gate) m *= gate(i, j, a);
      if (m < 0.006) continue;

      const pj = tokens[j] * 3, pi = tokens[i] * 3;
      const mx = (world.pos[pj] + world.pos[pi]) * 0.5;
      const my = (world.pos[pj + 1] + world.pos[pi + 1]) * 0.5;
      const mz = (world.pos[pj + 2] + world.pos[pi + 2]) * 0.5;
      const sep = Math.abs(i - j);
      const bow = (2.4 + sep * 1.5) * bowScale;
      const side = (i + j) % 2 === 0 ? 1 : -1;

      bezier(_pts,
        world.pos[pj], world.pos[pj + 1], world.pos[pj + 2],
        mx, my + bow * side * 0.72, mz + bow * 0.55 * side,
        world.pos[pi], world.pos[pi + 1], world.pos[pi + 2],
        SAMPLES);

      const phase = (t * speed + (i * 7 + j * 3) * 0.117) % 1;
      const c = colors[j];
      const r = lerp(c[0], CYAN[0], 0.45);
      const g = lerp(c[1], CYAN[1], 0.45);
      const b = lerp(c[2], CYAN[2], 0.45);

      const alphaAt = (_, u) => {
        let s = u - phase;
        s -= Math.round(s);
        const pulse = Math.exp(-(s * s) / 0.0055);
        const shape = 0.2 + 0.8 * Math.pow(u, 1.5);
        return m * (shape * 1.15 + pulse * 2.6);
      };

      // A single GL line is one pixel wide at any resolution. Laying a few
      // strands side by side, offset in the plane facing the camera, gives
      // the beam real width and lets its brightness carry the weight.
      if (camera && strands > 1) {
        offsetStrands(beams, _pts, SAMPLES, camera, width, strands, r, g, b, alphaAt);
      } else {
        beams.addPolyline(_pts, r, g, b, alphaAt);
      }
    }
  }
}
