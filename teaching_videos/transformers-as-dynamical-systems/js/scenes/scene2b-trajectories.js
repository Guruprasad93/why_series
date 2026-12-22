/**
 * SCENE 3 — The trajectories, and the inverse problem  (68 – 104 s)
 *
 * The held system is released and allowed to evolve under exactly the two
 * forces just named. Nothing new is introduced: the point is that the
 * motion you are watching is entirely *explained* by what was on screen a
 * moment ago.
 *
 * Then the explanation is taken away. The arrows have already gone; the
 * graph goes; gravity eases off; the tank dissolves; time itself comes to
 * rest. The particles recede behind their own paths until all that is left
 * on screen is the record of where everything went — which is the only
 * thing an observer of a real system ever actually has.
 */

import { SIM, PALETTE, WORLD } from '../core/config.js';
import { hexToLinear } from '../core/world.js';
import { smootherstep, clamp } from '../core/math.js';

const CYAN = hexToLinear(PALETTE.cyan);
const GOLD = hexToLinear(PALETTE.gold);

const K_SPRING = 7.4;
const GRAVITY = 2.2;

export class SceneTrajectories {
  constructor() {
    this.id = 'trajectories';
  }

  reset() { this.rest = null; }

  enter(ctx) {
    const w = ctx.world;
    // Re-measure, so the network is relaxed about wherever gravity left it
    // rather than straining back toward a shape from forty seconds ago.
    this.rest = new Float32Array(w.linkCount);
    for (let k = 0; k < w.linkCount; k++) {
      const i = w.links[k * 2] * 3, j = w.links[k * 2 + 1] * 3;
      this.rest[k] = Math.hypot(
        w.pos[j] - w.pos[i], w.pos[j + 1] - w.pos[i + 1], w.pos[j + 2] - w.pos[i + 2]);
    }
  }

  forces(ctx) {
    const { world: w } = ctx;
    const L = ctx.local;

    // Release, run, and come to rest. The release is slower than the
    // freeze: starting is an event, stopping is a settling.
    const release = smootherstep(0, 3.2, L);
    const freeze = smootherstep(17.0, 21.0, L);
    this.freeze = freeze;
    w.timeScale = release * (1 - freeze);

    // Gravity eases off once it has been seen to act; left on, it just
    // piles everything on the floor and the trajectories stop being varied.
    const grav = (1 - smootherstep(2.0, 9.0, L));
    const inter = (1 - smootherstep(11.0, 16.0, L));
    this.inter = inter;

    w.flowStrength = SIM.flowStrength * (0.4 + 0.6 * smootherstep(3, 12, L));
    w.homePull = SIM.homePull * (1 - 0.5 * grav);
    w.damping = 0.955;

    // Order matters. removeDrift subtracts the *mean* acceleration, which is
    // exactly what cancels the background flow's net bias — and also exactly
    // what would cancel a restoring force pulling the whole cloud back, or a
    // uniform external field. So: flow, de-bias, and only then anything that
    // is supposed to act on the population as a whole.
    w.addFlow(w.flowStrength);
    w.removeDrift(1);
    w.addAnchors(w.homePull);
    w.addBoxContainment(WORLD.volume[0], WORLD.volume[1], WORLD.volume[2], 46);

    const kS = K_SPRING * inter;
    if (kS > 0.001) {
      for (let k = 0; k < w.linkCount; k++) {
        const i = w.links[k * 2], j = w.links[k * 2 + 1];
        const i3 = i * 3, j3 = j * 3;
        let dx = w.pos[j3] - w.pos[i3];
        let dy = w.pos[j3 + 1] - w.pos[i3 + 1];
        let dz = w.pos[j3 + 2] - w.pos[i3 + 2];
        const d = Math.hypot(dx, dy, dz) || 1e-5;
        if (d > WORLD.linkMaxDistance * 1.5) continue;
        const f = (kS * (d - this.rest[k])) / d;
        dx *= f; dy *= f; dz *= f;
        w.acc[i3] += dx; w.acc[i3 + 1] += dy; w.acc[i3 + 2] += dz;
        w.acc[j3] -= dx; w.acc[j3 + 1] -= dy; w.acc[j3 + 2] -= dz;
      }
    }

    const g = GRAVITY * grav;
    if (g > 0.002) for (let i = 0; i < w.count; i++) w.acc[i * 3 + 1] -= g;

    for (let i = 0; i < w.count; i++) {
      w.alphaTarget[i] = 0.5 + w.rand[i] * 0.5;
      w.sizeTarget[i] = 1.6 + Math.pow(w.rand[i], 2.2) * 3.4;
    }
  }

  draw(ctx) {
    const { world: w, links, room } = ctx;
    const L = ctx.local;

    // The tank was the boundary of a physical system. Once the question is
    // about trajectories alone, the vessel is no longer part of the answer.
    room.draw({ room: 0, tank: 0.54 * (1 - smootherstep(23, 33, L)) });

    const graph = (this.inter ?? 0) * 0.8;
    links.begin();
    if (graph > 0.002) {
      const maxD2 = WORLD.linkMaxDistance ** 2;
      for (let k = 0; k < w.linkCount; k++) {
        const i = w.links[k * 2], j = w.links[k * 2 + 1];
        const i3 = i * 3, j3 = j * 3;
        const dx = w.pos[j3] - w.pos[i3];
        const dy = w.pos[j3 + 1] - w.pos[i3 + 1];
        const dz = w.pos[j3 + 2] - w.pos[i3 + 2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > maxD2) continue;
        const prox = 1 - d2 / maxD2;
        const strain = clamp(Math.abs(Math.sqrt(d2) - this.rest[k]) * 0.42);
        const a = prox * prox * prox * graph * (0.5 + strain * 1.9)
          * Math.min(w.alpha[i], w.alpha[j]) * 0.42;
        if (a <= 0.004) continue;
        const c = strain > 0.25 ? GOLD : CYAN;
        links.add(w.pos[i3], w.pos[i3 + 1], w.pos[i3 + 2],
          w.pos[j3], w.pos[j3 + 1], w.pos[j3 + 2], c[0], c[1], c[2], a * 0.4, a);
      }
    }
    links.end();
  }
}
