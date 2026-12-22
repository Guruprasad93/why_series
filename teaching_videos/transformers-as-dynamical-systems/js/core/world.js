/**
 * world.js — the persistent particle state.
 *
 * There is exactly one particle population in the whole film. Scene 1's
 * dust, scene 3's token embeddings and scene 6's trajectories are all the
 * *same* indices with different roles, colours and force laws. Nothing is
 * ever destroyed and recreated; that is what makes the piece continuous.
 */

import { WORLD, SIM, PALETTE, TOKEN_COLORS } from './config.js';
import { makeRng, gaussian, abcFlow, approach, clamp, norm3 } from './math.js';

export const ROLE = { FREE: 0, TOKEN: 1, AXIS: 2, DUST: 3 };

/** sRGB hex -> linear-sRGB triplet (the renderer works in linear space). */
export function hexToLinear(hex) {
  const f = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
  return [
    f(((hex >> 16) & 255) / 255),
    f(((hex >> 8) & 255) / 255),
    f((hex & 255) / 255),
  ];
}

export class World {
  constructor(seed = 20251219) {
    const N = (this.count = WORLD.count);
    this.seed = seed;

    this.pos = new Float32Array(N * 3);
    this.vel = new Float32Array(N * 3);
    this.acc = new Float32Array(N * 3);
    this.home = new Float32Array(N * 3);        // scene 1/2 anchor
    this.target = new Float32Array(N * 3);      // layout anchor (scenes 3+)
    this.targetW = new Float32Array(N);         // pull strength toward target

    this.color = new Float32Array(N * 3);
    this.colorTarget = new Float32Array(N * 3);
    this.alpha = new Float32Array(N);
    this.alphaTarget = new Float32Array(N);
    /**
     * Per-particle trail visibility, separate from the particle's own alpha.
     *
     * Scenes 5 and 6 are about six trajectories; three thousand others
     * behind them are not context, they are noise. Gating the trail rather
     * than the particle lets the dust stay present as a space while its
     * history goes quiet. Reset to 1 every rendered frame by the director,
     * so a scene asserts what it wants and says nothing about the rest.
     */
    this.trailWeight = new Float32Array(N);
    this.size = new Float32Array(N);
    this.sizeTarget = new Float32Array(N);

    this.role = new Uint8Array(N);
    this.phase = new Float32Array(N);
    this.rand = new Float32Array(N);
    this.reveal = new Float32Array(N);          // staggered fade-in delay, seconds

    /* Per-frame simulation knobs written by the active scene. */
    this.flowStrength = SIM.flowStrength;
    this.damping = SIM.damping;
    this.homePull = SIM.homePull;
    this.timeScale = 1;
    this.trailStride = WORLD.trailStride;
    this.simTime = 0;

    this.tokens = [];     // particle indices acting as tokens, sentence order
    this.axisIds = [];
    this.links = null;    // Int32Array pairs — static candidate adjacency

    this._tmp = [0, 0, 0];
    this.reset();
  }

  /* ------------------------------------------------------------- *
   * Deterministic initial condition
   * ------------------------------------------------------------- */
  reset() {
    const rng = makeRng(this.seed);
    const N = this.count;
    const [hx, hy, hz] = WORLD.volume;
    const dust = hexToLinear(PALETTE.dust);
    const cyan = hexToLinear(PALETTE.cyan);
    const teal = hexToLinear(PALETTE.teal);
    const violet = hexToLinear(PALETTE.violet);
    const ice = hexToLinear(PALETTE.ice);
    const palette = [cyan, teal, violet, ice, dust];
    const weights = [0.3, 0.22, 0.2, 0.08, 0.2];

    // A tank filled with particles, so: filled. Uniform through the box,
    // with a mild taper that thins the population toward the glass — a
    // suspension has a soft edge, and a hard one reads as a printed block.
    const taper = (u) => Math.sign(u) * Math.pow(Math.abs(u), 1.3);
    for (let i = 0; i < N; i++) {
      let x = taper(rng() * 2 - 1) * hx;
      let y = taper(rng() * 2 - 1) * hy;
      let z = taper(rng() * 2 - 1) * hz;

      const i3 = i * 3;
      this.pos[i3] = x; this.pos[i3 + 1] = y; this.pos[i3 + 2] = z;
      this.home[i3] = x; this.home[i3 + 1] = y; this.home[i3 + 2] = z;
      this.target[i3] = x; this.target[i3 + 1] = y; this.target[i3 + 2] = z;

      const sp = 0.9;
      this.vel[i3] = gaussian(rng) * sp;
      this.vel[i3 + 1] = gaussian(rng) * sp * 0.6;
      this.vel[i3 + 2] = gaussian(rng) * sp;

      // Colour drawn from the palette by weight, with slight per-particle jitter.
      let u = rng(), k = 0, acc = 0;
      for (; k < weights.length; k++) { acc += weights[k]; if (u <= acc) break; }
      const c = palette[Math.min(k, palette.length - 1)];
      const j = 0.86 + rng() * 0.28;
      this.color[i3] = this.colorTarget[i3] = c[0] * j;
      this.color[i3 + 1] = this.colorTarget[i3 + 1] = c[1] * j;
      this.color[i3 + 2] = this.colorTarget[i3 + 2] = c[2] * j;

      this.alpha[i] = 0;
      this.alphaTarget[i] = 0.55 + rng() * 0.45;
      this.trailWeight[i] = 1;
      this.size[i] = this.sizeTarget[i] = 1.6 + Math.pow(rng(), 2.2) * 3.4;

      this.role[i] = ROLE.FREE;
      this.phase[i] = rng() * Math.PI * 2;
      this.rand[i] = rng();
      this.targetW[i] = 0;
    }

    this._assignTokens();
    this._buildLinks();

    // Reveal order: an expanding wavefront from a point behind the camera.
    const ox = 0, oy = 0, oz = 24;
    let maxd = 0;
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      const d = Math.hypot(this.pos[i3] - ox, this.pos[i3 + 1] - oy, this.pos[i3 + 2] - oz);
      this.reveal[i] = d;
      if (d > maxd) maxd = d;
    }
    for (let i = 0; i < N; i++) this.reveal[i] = (this.reveal[i] / maxd) * 7.0 + this.rand[i] * 1.3;

    this.simTime = 0;
    this.timeScale = 1;
    this.flowStrength = SIM.flowStrength;
    this.damping = SIM.damping;
    this.homePull = SIM.homePull;
    this.trailStride = WORLD.trailStride;
    this.acc.fill(0);
  }

  /** Six particles nearest a gentle arc through the core become the tokens. */
  _assignTokens() {
    const n = WORLD.tokenCount;
    this.tokens = [];
    const taken = new Set();
    for (let k = 0; k < n; k++) {
      const u = (k / (n - 1)) * 2 - 1;
      const ax = u * 13, ay = Math.sin(u * 1.8) * 3.2, az = Math.cos(u * 1.3) * 5;
      let best = -1, bestD = Infinity;
      for (let i = 0; i < this.count; i++) {
        if (taken.has(i)) continue;
        const i3 = i * 3;
        const d = (this.pos[i3] - ax) ** 2 + (this.pos[i3 + 1] - ay) ** 2 + (this.pos[i3 + 2] - az) ** 2;
        if (d < bestD) { bestD = d; best = i; }
      }
      taken.add(best);
      this.tokens.push(best);
    }
    // Tokens keep their dust colour until scene 3 promotes them.
    this.tokenColors = TOKEN_COLORS.map(hexToLinear);
  }

  /**
   * Static candidate adjacency: k-nearest neighbours of the *initial*
   * configuration. Links are drawn only while the pair is currently close,
   * so the graph breathes without ever being recomputed (and stays
   * deterministic and cheap).
   */
  _buildLinks() {
    const N = this.count, K = WORLD.neighborLinks;
    const pairs = new Set();
    const cand = new Float64Array(K);
    const candI = new Int32Array(K);

    // Uniform grid for neighbour queries.
    const cell = 7.0;
    const grid = new Map();
    const key = (a, b, c) => a * 73856093 ^ b * 19349663 ^ c * 83492791;
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      const k = key(
        Math.floor(this.pos[i3] / cell),
        Math.floor(this.pos[i3 + 1] / cell),
        Math.floor(this.pos[i3 + 2] / cell));
      let b = grid.get(k); if (!b) grid.set(k, (b = []));
      b.push(i);
    }

    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      cand.fill(Infinity); candI.fill(-1);
      const cx = Math.floor(this.pos[i3] / cell);
      const cy = Math.floor(this.pos[i3 + 1] / cell);
      const cz = Math.floor(this.pos[i3 + 2] / cell);
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
        const b = grid.get(key(cx + dx, cy + dy, cz + dz));
        if (!b) continue;
        for (let n = 0; n < b.length; n++) {
          const j = b[n]; if (j === i) continue;
          const j3 = j * 3;
          const d = (this.pos[i3] - this.pos[j3]) ** 2 +
                    (this.pos[i3 + 1] - this.pos[j3 + 1]) ** 2 +
                    (this.pos[i3 + 2] - this.pos[j3 + 2]) ** 2;
          if (d < cand[K - 1]) {
            let p = K - 1;
            while (p > 0 && cand[p - 1] > d) { cand[p] = cand[p - 1]; candI[p] = candI[p - 1]; p--; }
            cand[p] = d; candI[p] = j;
          }
        }
      }
      for (let k = 0; k < K; k++) {
        const j = candI[k];
        if (j < 0) continue;
        pairs.add(i < j ? i * 100000 + j : j * 100000 + i);
      }
    }

    const out = new Int32Array(pairs.size * 2);
    let w = 0;
    for (const p of pairs) { out[w++] = Math.floor(p / 100000); out[w++] = p % 100000; }
    this.links = out;
    this.linkCount = pairs.size;
  }

  /* ------------------------------------------------------------- *
   * Per-frame force accumulation API (called by scenes)
   * ------------------------------------------------------------- */

  beginStep() {
    this.acc.fill(0);
    this.flowStrength = SIM.flowStrength;
    this.damping = SIM.damping;
    this.homePull = SIM.homePull;
  }

  /** Divergence-free background flow — the "organic drift" of scene 1. */
  addFlow(strength) {
    if (strength <= 0) return;
    const t = this.simTime, tmp = this._tmp;
    const { flowScale, flowSpeed } = SIM;
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      abcFlow(tmp, this.pos[i3], this.pos[i3 + 1], this.pos[i3 + 2], t, flowScale, flowSpeed);
      this.acc[i3] += tmp[0] * strength;
      this.acc[i3 + 1] += tmp[1] * strength * 0.72;
      this.acc[i3 + 2] += tmp[2] * strength;
    }
  }

  /** Spring pull toward home (scene 1/2) and toward target (scenes 3+). */
  addAnchors(homeStrength, targetStrengthScale = 1) {
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      const tw = this.targetW[i] * targetStrengthScale;
      if (tw > 0) {
        this.acc[i3] += (this.target[i3] - this.pos[i3]) * tw;
        this.acc[i3 + 1] += (this.target[i3 + 1] - this.pos[i3 + 1]) * tw;
        this.acc[i3 + 2] += (this.target[i3 + 2] - this.pos[i3 + 2]) * tw;
      }
      const hs = homeStrength * (1 - Math.min(1, tw * 1.6));
      if (hs > 0) {
        this.acc[i3] += (this.home[i3] - this.pos[i3]) * hs;
        this.acc[i3 + 1] += (this.home[i3 + 1] - this.pos[i3 + 1]) * hs;
        this.acc[i3 + 2] += (this.home[i3 + 2] - this.pos[i3 + 2]) * hs;
      }
    }
  }

  /**
   * Soft ellipsoidal containment.
   *
   * The background flow is divergence-free but not mean-free over a finite
   * cloud, so without this the whole population slowly swims out of frame
   * and spreads. This pushes anything past the boundary back along the
   * surface normal, with a quadratic ramp so the edge is never a wall.
   */
  /**
   * Flat-walled containment, for the scenes that happen inside the tank.
   * The ellipsoid version leaves the corners of a rectangular vessel
   * conspicuously empty; this one lets the fill reach the glass.
   */
  addBoxContainment(hx, hy, hz, k) {
    const h = [hx, hy, hz];
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      for (let a = 0; a < 3; a++) {
        const v = this.pos[i3 + a];
        const over = Math.abs(v) - h[a];
        if (over <= 0) continue;
        this.acc[i3 + a] -= Math.sign(v) * k * over * (1 + over * 0.5);
      }
    }
  }

  addContainment(hx, hy, hz, k) {
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      const nx = this.pos[i3] / hx, ny = this.pos[i3 + 1] / hy, nz = this.pos[i3 + 2] / hz;
      const s = Math.sqrt(nx * nx + ny * ny + nz * nz);
      if (s <= 1) continue;
      const over = s - 1;
      const f = -k * over * (1 + over);
      // Gradient of the ellipsoid, normalised.
      let gx = nx / hx, gy = ny / hy, gz = nz / hz;
      const gl = Math.hypot(gx, gy, gz) || 1;
      this.acc[i3] += (gx / gl) * f;
      this.acc[i3 + 1] += (gy / gl) * f;
      this.acc[i3 + 2] += (gz / gl) * f;
    }
  }

  /** Remove the bulk translation of the population, keeping its internal motion. */
  removeDrift(amount = 1) {
    let ax = 0, ay = 0, az = 0;
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      ax += this.acc[i3]; ay += this.acc[i3 + 1]; az += this.acc[i3 + 2];
    }
    ax = (ax / this.count) * amount;
    ay = (ay / this.count) * amount;
    az = (az / this.count) * amount;
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      this.acc[i3] -= ax; this.acc[i3 + 1] -= ay; this.acc[i3 + 2] -= az;
    }
  }

  /**
   * Short-range repulsion between the token particles.
   *
   * Attention is a mixing operation, so over enough layers it pulls the
   * tokens into one another and the sentence stops being six things. A
   * soft minimum separation keeps them distinguishable without changing
   * where the mixing is taking them.
   */
  addSeparation(ids, minDist, k) {
    const n = ids.length;
    for (let a = 0; a < n; a++) {
      const i3 = ids[a] * 3;
      for (let b = a + 1; b < n; b++) {
        const j3 = ids[b] * 3;
        let dx = this.pos[i3] - this.pos[j3];
        let dy = this.pos[i3 + 1] - this.pos[j3 + 1];
        let dz = this.pos[i3 + 2] - this.pos[j3 + 2];
        const d = Math.hypot(dx, dy, dz) || 1e-4;
        if (d >= minDist) continue;
        const f = (k * (minDist - d)) / d;
        dx *= f; dy *= f; dz *= f;
        this.acc[i3] += dx; this.acc[i3 + 1] += dy; this.acc[i3 + 2] += dz;
        this.acc[j3] -= dx; this.acc[j3 + 1] -= dy; this.acc[j3 + 2] -= dz;
      }
    }
  }

  /** Add a force to one particle. */
  addForce(i, fx, fy, fz) {
    const i3 = i * 3;
    this.acc[i3] += fx; this.acc[i3 + 1] += fy; this.acc[i3 + 2] += fz;
  }

  /* ------------------------------------------------------------- *
   * Integration
   * ------------------------------------------------------------- */
  integrate(dt) {
    const ts = this.timeScale;
    const h = dt * ts;
    if (h <= 0) { this._relaxAppearance(dt); return; }

    const damp = Math.pow(this.damping, ts);
    const maxSq = SIM.maxSpeed * SIM.maxSpeed;

    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      let vx = (this.vel[i3] + this.acc[i3] * h) * damp;
      let vy = (this.vel[i3 + 1] + this.acc[i3 + 1] * h) * damp;
      let vz = (this.vel[i3 + 2] + this.acc[i3 + 2] * h) * damp;

      const sp = vx * vx + vy * vy + vz * vz;
      if (sp > maxSq) {
        const s = SIM.maxSpeed / Math.sqrt(sp);
        vx *= s; vy *= s; vz *= s;
      }

      this.vel[i3] = vx; this.vel[i3 + 1] = vy; this.vel[i3 + 2] = vz;
      this.pos[i3] += vx * h;
      this.pos[i3 + 1] += vy * h;
      this.pos[i3 + 2] += vz * h;
    }

    this.simTime += h;
    this._relaxAppearance(dt);
  }

  /** Colour / alpha / size always ease in *wall* time, even when frozen. */
  _relaxAppearance(dt) {
    const kc = 1 - Math.exp(-3.4 * dt);
    const ka = 1 - Math.exp(-3.0 * dt);
    const ks = 1 - Math.exp(-3.2 * dt);
    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      this.color[i3] += (this.colorTarget[i3] - this.color[i3]) * kc;
      this.color[i3 + 1] += (this.colorTarget[i3 + 1] - this.color[i3 + 1]) * kc;
      this.color[i3 + 2] += (this.colorTarget[i3 + 2] - this.color[i3 + 2]) * kc;
      this.alpha[i] += (this.alphaTarget[i] - this.alpha[i]) * ka;
      this.size[i] += (this.sizeTarget[i] - this.size[i]) * ks;
    }
  }

  /* --------------------------- helpers --------------------------- */

  setColorTarget(i, c, scale = 1) {
    const i3 = i * 3;
    this.colorTarget[i3] = c[0] * scale;
    this.colorTarget[i3 + 1] = c[1] * scale;
    this.colorTarget[i3 + 2] = c[2] * scale;
  }

  setTarget(i, x, y, z, w) {
    const i3 = i * 3;
    this.target[i3] = x; this.target[i3 + 1] = y; this.target[i3 + 2] = z;
    if (w !== undefined) this.targetW[i] = w;
  }

  getPos(i, out = [0, 0, 0]) {
    const i3 = i * 3;
    out[0] = this.pos[i3]; out[1] = this.pos[i3 + 1]; out[2] = this.pos[i3 + 2];
    return out;
  }
}
