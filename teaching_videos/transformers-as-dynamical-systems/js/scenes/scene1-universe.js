/**
 * SCENE 1 — A tank of particles  (0 – 32 s)
 *
 * The film opens somewhere real: a dark room, a table, a glass tank. The
 * camera crosses the room in one unbroken push, and what looked from the
 * doorway like a faint shimmer inside the glass resolves, as it arrives,
 * into thousands of separate points with thousands of separate positions.
 *
 * The room leaves before the glass does. The tank stays — dimmer, but
 * present — because every force in the next scene acts inside it, and the
 * boundary is what makes "a system" out of a crowd of particles.
 *
 * No connecting lines here. Influence is the subject of scene 2, and
 * showing the graph now would spend it before it has been named.
 */

import { WORLD, SIM } from '../core/config.js';
import { smootherstep } from '../core/math.js';

export class SceneUniverse {
  constructor() {
    this.id = 'universe';
  }

  reset() { this._entered = false; }

  enter() { this._entered = true; }

  forces(ctx) {
    const { world: w, t, camera } = ctx;

    // Suspended, not stirred: the flow is barely on while we are still
    // across the room, and comes up as the camera arrives.
    const spin = smootherstep(4, 20, t);
    w.flowStrength = SIM.flowStrength * (0.16 + 0.84 * spin);
    w.homePull = SIM.homePull * (1 - 0.3 * smootherstep(14, 30, t));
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

    // Per-particle breathing, each on its own phase so the cloud never
    // pulses in unison.
    const breathe = 0.35 + 0.65 * smootherstep(8, 22, t);
    for (let i = 0; i < w.count; i++) {
      const i3 = i * 3;
      const ph = w.phase[i];
      const s = 0.42 * breathe * (0.5 + w.rand[i]);
      w.acc[i3] += Math.sin(t * 0.47 + ph) * s;
      w.acc[i3 + 1] += Math.cos(t * 0.39 + ph * 1.7) * s * 0.8;
      w.acc[i3 + 2] += Math.sin(t * 0.53 + ph * 2.3) * s;
    }

    /* ---------------------------- reveal ---------------------------- */
    // The tank fills in well before the camera gets close, so that the
    // thing being approached is already full. Order is per-particle and
    // deterministic, not a wavefront: from a distance a wavefront reads
    // as a wipe, and we want it to look like something that was always on.
    const cx = camera.position.x, cy = camera.position.y, cz = camera.position.z;
    const crossing = smootherstep(22, 26, t) * (1 - smootherstep(29, 32, t));

    for (let i = 0; i < w.count; i++) {
      const i3 = i * 3;
      const r = w.rand[i];
      const d = 2.4 + r * 4.6;
      const lit = smootherstep(d, d + 1.8, t);
      w.alphaTarget[i] = (0.5 + r * 0.5) * lit;

      // A short flare as each one ignites, then settle.
      const flare = Math.exp(-Math.pow((t - d - 0.8) * 1.3, 2)) * 1.4;
      let size = (1.6 + Math.pow(r, 2.2) * 3.4) * (1 + flare * 0.5);

      // Crossing the glass: whatever the lens passes close to streaks and
      // brightens, which is the only thing that sells the move as physical.
      if (crossing > 0.01) {
        const dx = w.pos[i3] - cx, dy = w.pos[i3 + 1] - cy, dz = w.pos[i3 + 2] - cz;
        const near = 1 - smootherstep(6, 26, Math.hypot(dx, dy, dz));
        if (near > 0.01) {
          size *= 1 + near * crossing * 1.5;
          w.alphaTarget[i] = Math.min(1.3, w.alphaTarget[i] * (1 + near * crossing * 0.9));
        }
      }
      w.sizeTarget[i] = size;
    }
  }

  draw(ctx) {
    const { room, t } = ctx;

    // The room arrives first and leaves before the glass does; by the time
    // the camera is through, there is nothing behind it to look at.
    const roomA = smootherstep(1.0, 5.2, t) * (1 - smootherstep(20.5, 27.0, t));
    // The tank hands over to scene 2 at about half strength and stays there.
    const tankA = smootherstep(2.2, 6.2, t) * (1 - 0.46 * smootherstep(25, 32, t));
    room.draw({ room: roomA, tank: tankA });
  }
}
