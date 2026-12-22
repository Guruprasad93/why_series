/**
 * SCENE 2 — The two forces  (30 – 68 s)
 *
 * Everything still happens inside the tank. Two mechanisms are named and
 * drawn, one at a time, and then held together:
 *
 *   A. Inter-particle coupling. The neighbour graph becomes a spring
 *      network, so a disturbance genuinely propagates: a particle moves
 *      because the one beside it moved.
 *
 *   B. An external field — gravity. One rule applied to every particle at
 *      once, independent of what its neighbours are doing. The cloud
 *      visibly settles toward the floor of the tank under it.
 *
 * Three particles carry a free-body diagram throughout: the real spring
 * force on them from their neighbours, and the real weight. Only two
 * labels are ever on screen — one per *kind* of force, not one per
 * particle — because the colours carry the rest and a labelled arrow on
 * every sample is a diagram nobody can read.
 *
 * The scene ends held: both forces drawn, the system almost still. The
 * evolution under them is the next scene's subject.
 */

import { SIM, PALETTE, WORLD, RENDER } from '../core/config.js';
import { hexToLinear } from '../core/world.js';
import { smootherstep, clamp, norm3 } from '../core/math.js';

const CYAN = hexToLinear(PALETTE.cyan);
const GOLD = hexToLinear(PALETTE.gold);
const ICE = hexToLinear(PALETTE.ice);

/** Where the three annotated particles are found. Spread in all three axes
 *  so their labels separate on screen from any camera angle in the act. */
const SAMPLE_ANCHORS = [[-17, 9, 11], [2, 6, 18], [16, 11, -6]];
/** Two more driven particles, well away from the samples, to keep the rest
 *  of the network alive without adding anything to read. */
const EXTRA_DRIVERS = [[-8, -6, -16], [20, 1, 4]];

const GRAVITY = 2.2;          // world units / s^2 — enough to see, not enough to pile
const K_SPRING = 7.4;

/** Mix a colour toward white; pure cyan text on black reads as a smudge. */
function tint(c, k = 0.58) {
  return [c[0] + (1 - c[0]) * k, c[1] + (1 - c[1]) * k, c[2] + (1 - c[2]) * k];
}
const CYAN_TXT = tint(CYAN);
const GOLD_TXT = tint(GOLD);

export class SceneForces {
  constructor() {
    this.id = 'forces';
    this._v = [0, 0, 0];
  }

  reset() { this.samples = null; }

  enter(ctx) {
    const w = ctx.world;

    // Rest lengths measured the moment the graph becomes a spring network,
    // so the network starts relaxed rather than snapping into shape.
    this.rest = new Float32Array(w.linkCount);
    for (let k = 0; k < w.linkCount; k++) {
      const i = w.links[k * 2] * 3, j = w.links[k * 2 + 1] * 3;
      this.rest[k] = Math.hypot(
        w.pos[j] - w.pos[i], w.pos[j + 1] - w.pos[i + 1], w.pos[j + 2] - w.pos[i + 2]);
    }

    const taken = new Set();
    const nearest = (a) => {
      let best = -1, bestD = Infinity;
      for (let i = 0; i < w.count; i++) {
        if (taken.has(i)) continue;
        const i3 = i * 3;
        const d = (w.pos[i3] - a[0]) ** 2 + (w.pos[i3 + 1] - a[1]) ** 2 + (w.pos[i3 + 2] - a[2]) ** 2;
        if (d < bestD) { bestD = d; best = i; }
      }
      taken.add(best);
      return best;
    };

    this.samples = SAMPLE_ANCHORS.map(nearest);
    this.extras = EXTRA_DRIVERS.map(nearest);
    this.drivers = [...this.samples, ...this.extras];

    // The graph edges that touch a sample, with the link index kept so the
    // arrow can use that edge's own rest length.
    this.sampleLinks = this.samples.map(() => []);
    for (let k = 0; k < w.linkCount; k++) {
      const i = w.links[k * 2], j = w.links[k * 2 + 1];
      const si = this.samples.indexOf(i), sj = this.samples.indexOf(j);
      if (si >= 0) this.sampleLinks[si].push({ k, other: j });
      if (sj >= 0) this.sampleLinks[sj].push({ k, other: i });
    }
    // At most two per sample: a free-body diagram with six arrows on it is
    // a picture of clutter, not of a force balance.
    this.sampleLinks = this.sampleLinks.map((l) => l.slice(0, 2));

    this.driverAxis = this.drivers.map((_, n) => norm3([
      Math.sin(n * 2.1), Math.cos(n * 1.3) * 0.7, Math.sin(n * 0.7 + 1.1),
    ]));

    // Scratch: the spring force on each sample from each of its neighbours,
    // recomputed every step so the arrows are the forces, not a decoration.
    this.pairF = this.samples.map(() => [[0, 0, 0], [0, 0, 0]]);
  }

  /* --------------------------- envelopes --------------------------- */

  _envelopes(L) {
    return {
      // A: coupling is on from the first moment and never leaves.
      inter: smootherstep(0, 3.0, L),
      // B: gravity arrives once the interactions have been named.
      grav: smootherstep(6.5, 11.5, L),
      // The arrows are the explanation; they come up behind each force.
      interArrow: smootherstep(1.0, 3.6, L) * (1 - smootherstep(36.8, 38.0, L)),
      gravArrow: smootherstep(7.0, 10.0, L) * (1 - smootherstep(36.8, 38.0, L)),
      // The labels appear, hold, and come back together at the end as one
      // complete free-body diagram.
      interLabel: Math.max(
        smootherstep(2.0, 3.6, L) * (1 - smootherstep(8.5, 10.0, L)),
        smootherstep(20.5, 22.2, L) * (1 - smootherstep(36.4, 38.0, L)),
      ),
      gravLabel: Math.max(
        smootherstep(8.0, 9.6, L) * (1 - smootherstep(17.5, 19.0, L)),
        smootherstep(21.5, 23.2, L) * (1 - smootherstep(36.4, 38.0, L)),
      ),
      // Both arrow sets leave inside the final second, so the hand-off to
      // the next scene is a fade rather than a cut.
      leave: 1 - smootherstep(36.8, 38.0, L),
      // The held breath the scene ends on.
      hold: smootherstep(29.0, 36.0, L),
    };
  }

  forces(ctx) {
    const { world: w } = ctx;
    const L = ctx.local;
    const E = this._envelopes(L);
    this.E = E;

    // Comes almost to rest at the end: the evolution is the next scene.
    w.timeScale = 1 - 0.88 * E.hold;
    w.flowStrength = SIM.flowStrength * (1 - 0.6 * smootherstep(1, 8, L));
    // Gravity has to win against the springs that hold each particle home,
    // or it reads as a nudge rather than a field.
    w.homePull = SIM.homePull * (1 - 0.5 * E.grav);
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

    /* ---- A. the graph as a spring network ---- */
    const kS = K_SPRING * E.inter;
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

      // The driven particles. Samples are driven gently — a label on
      // something thrashing is unreadable — and the two extras harder.
      for (let n = 0; n < this.drivers.length; n++) {
        const i = this.drivers[n];
        const a = this.driverAxis[n];
        const soft = n < this.samples.length ? 0.55 : 1;
        const amp = 22 * soft * E.inter * Math.sin(L * (1.05 + n * 0.11) + n * 1.9);
        w.addForce(i, a[0] * amp, a[1] * amp, a[2] * amp);
      }
    }

    /* ---- B. the external field ---- */
    const g = GRAVITY * E.grav;
    this.g = g;
    if (g > 0.002) {
      for (let i = 0; i < w.count; i++) w.acc[i * 3 + 1] -= g;
    }

    // The spring force on each sample, per neighbour, as it actually is.
    for (let s = 0; s < this.samples.length; s++) {
      const i3 = this.samples[s] * 3;
      const ls = this.sampleLinks[s];
      for (let n = 0; n < 2; n++) {
        const out = this.pairF[s][n];
        out[0] = out[1] = out[2] = 0;
        const e = ls[n];
        if (!e) continue;
        const j3 = e.other * 3;
        const dx = w.pos[j3] - w.pos[i3];
        const dy = w.pos[j3 + 1] - w.pos[i3 + 1];
        const dz = w.pos[j3 + 2] - w.pos[i3 + 2];
        const d = Math.hypot(dx, dy, dz) || 1e-5;
        const f = (kS * (d - this.rest[e.k])) / d;
        out[0] = dx * f; out[1] = dy * f; out[2] = dz * f;
      }
    }

    /* ---- appearance ---- */
    for (let i = 0; i < w.count; i++) {
      w.alphaTarget[i] = 0.5 + w.rand[i] * 0.5;
      w.sizeTarget[i] = 1.6 + Math.pow(w.rand[i], 2.2) * 3.4;
    }
    for (let n = 0; n < this.extras.length; n++) {
      const i = this.extras[n];
      w.alphaTarget[i] = 0.95;
      w.sizeTarget[i] = 4.0;
      w.setColorTarget(i, GOLD, 0.45 * E.inter);
    }
    // The three the diagram is about read as the brightest things on screen.
    for (let s = 0; s < this.samples.length; s++) {
      const i = this.samples[s];
      w.alphaTarget[i] = 1.25;
      w.sizeTarget[i] = 6.2;
      w.setColorTarget(i, ICE, 0.75);
      for (const e of this.sampleLinks[s]) {
        w.alphaTarget[e.other] = Math.max(w.alphaTarget[e.other], 0.95);
        w.sizeTarget[e.other] = Math.max(w.sizeTarget[e.other], 3.6);
      }
    }
  }

  draw(ctx) {
    const { world: w, links, shafts, arrows, streaks, room, fbd, camera, t } = ctx;
    const L = ctx.local;
    const E = this.E ?? this._envelopes(L);

    // The tank holds, and brightens a little under gravity: the floor is
    // what the settling is settling *toward*.
    room.draw({ room: 0, tank: 0.54 + 0.2 * E.grav });

    /* -------------------------- the graph -------------------------- */
    links.begin();
    const graph = E.inter * 0.95;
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
        // Links under strain glow, so the disturbance is visible travelling.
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

    /* ------------------- the free-body diagrams ------------------- */
    arrows.begin();
    shafts.begin();
    fbd.hideAll();

    const gLen = 7.0 * E.gravArrow;
    // Candidates, resolved after the loop. Which particle carries a label
    // cannot be fixed in advance: they move, and the one that was clear a
    // moment ago may now be against the floor with nowhere to put text.
    const interCands = [], gravCands = [];

    for (let s = 0; s < this.samples.length; s++) {
      const i3 = this.samples[s] * 3;
      const px = w.pos[i3], py = w.pos[i3 + 1], pz = w.pos[i3 + 2];

      // Inter-particle: the actual spring force, so it flips sign with
      // compression and shrinks when the pair is at rest.
      if (E.interArrow > 0.01) {
        for (let n = 0; n < 2; n++) {
          const f = this.pairF[s][n];
          const m = Math.hypot(f[0], f[1], f[2]);
          if (m < 0.22) continue;   // the network starts relaxed; draw it anyway
          const ux = f[0] / m, uy = f[1] / m, uz = f[2] / m;
          // Comparable in length to the weight arrow, or the balance reads
          // as "gravity, and some negligible other thing".
          const len = clamp(4.6 + m * 0.9, 4.6, 9.0) * E.interArrow;
          const a = E.interArrow;
          shafts.add(px, py, pz, px + ux * len, py + uy * len, pz + uz * len,
            CYAN[0], CYAN[1], CYAN[2], 0.14 * a, 1.5 * a);
          arrows.add(px + ux * len, py + uy * len, pz + uz * len, ux, uy, uz,
            0.6, CYAN[0], CYAN[1], CYAN[2], a * 1.4);
          interCands.push({
            m,
            at: [px + ux * (len + 1.2), py + uy * (len + 1.2) + 2.2, pz + uz * (len + 1.2)],
          });
        }
      }

      // Gravity: the same vector on every one of them, straight down.
      if (gLen > 0.05) {
        const a = E.gravArrow;
        shafts.add(px, py, pz, px, py - gLen, pz,
          GOLD[0], GOLD[1], GOLD[2], 0.1 * a, 0.95 * a);
        arrows.add(px, py - gLen, pz, 0, -1, 0, 0.56, GOLD[0], GOLD[1], GOLD[2], a);
        // Beside the shaft, not under the head: under the head is off the
        // bottom of the frame as soon as the particle settles.
        gravCands.push({ y: py, at: [px + 4.6, py - gLen * 0.55, pz] });
      }
    }

    arrows.end();
    shafts.end();
    arrows.strength = 1;

    // Two labels, one per kind of force — not one per particle. Three
    // identical captions is a crowded diagram, and the colours already say
    // which arrow is which.
    const inView = (p) => {
      const q = ctx.project(p[0], p[1], p[2]);
      return q.x > 180 && q.x < RENDER.width - 180 && q.y > 90 && q.y < RENDER.height - 110;
    };
    if (E.interLabel > 0.01) {
      // The clearest arrow is the longest one that has somewhere to sit.
      const pick = interCands.filter((c) => inView(c.at)).sort((a, b) => b.m - a.m)[0];
      if (pick) {
        fbd.setScreenSized(0, pick.at[0], pick.at[1], pick.at[2],
          23, camera, RENDER.height, E.interLabel * 0.92, CYAN_TXT);
      }
    }
    if (E.gravLabel > 0.01) {
      // The highest one: it has the most room beneath it for an arrow.
      const pick = gravCands.filter((c) => inView(c.at)).sort((a, b) => b.y - a.y)[0];
      if (pick) {
        fbd.setScreenSized(1, pick.at[0], pick.at[1], pick.at[2],
          23, camera, RENDER.height, E.gravLabel * 0.92, GOLD_TXT);
      }
    }

    /* ----------------- the field, made visible ----------------- */
    // Gravity drawn as what it is: one direction, everywhere, at once.
    if (E.grav > 0.01) {
      // Short ticks, not long streaks: a uniform field drawn as full-height
      // lines reads as scratches on the lens. They leave once the field has
      // been seen, so the held ending is the diagram and nothing else.
      streaks.draw((out) => { out[0] = 0; out[1] = -1; out[2] = 0; return out; }, {
        step: 0.95,
        color: GOLD,
        alpha: E.grav * 0.085 * (1 - smootherstep(15, 21.5, L)),
        time: t,
      });
      streaks.strength = 1;
    }
  }
}
