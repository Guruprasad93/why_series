/**
 * SCENE 3 — Into a transformer's embedding space  (56 – 81 s)
 *
 * The hinge of the film. Nothing is replaced: the same particles are
 * re-cast. A few hundred of them are recruited to draw a coordinate frame,
 * most retreat into a dim outer shell so the space can breathe, and six —
 * chosen back at initialisation, so they have been on screen since the
 * first second — become the tokens of a sentence.
 *
 * The sentence itself is set as HTML, split into tokens, flown to the
 * projected screen positions of those six particles, and then crossfaded
 * into 3-D sprites whose apparent size is solved for exactly, so the
 * hand-off from page to space has no visible seam.
 */

import { WORLD, SIM, PALETTE, SENTENCE, TOKEN_COLORS } from '../core/config.js';
import { ROLE, hexToLinear } from '../core/world.js';
import { smootherstep, smoothstep, clamp, lerp, makeRng } from '../core/math.js';

const DUST = hexToLinear(PALETTE.dust);
const ICE = hexToLinear(PALETTE.ice);

/* Must match .token in stage.css. */
const TOKEN_FONT_PX = 46;
const HTML_GLYPH = 0.72;          // glyph height as a fraction of font-size
const LABEL_LIFT = 2.5;           // world units above the particle

/** Apparent glyph height of a 3-D token label, in 1080p pixels. */
export const LABEL_PX = 30;

/** Where the six tokens live in the abstract space. */
export function tokenLayout() {
  const out = [];
  for (let k = 0; k < SENTENCE.length; k++) {
    const u = k / (SENTENCE.length - 1);
    out.push([
      lerp(-15.5, 15.5, u),
      Math.sin(u * Math.PI * 1.35 + 0.4) * 5.2,
      Math.cos(u * Math.PI * 0.95) * 6.4 - 1.2,
    ]);
  }
  return out;
}

/** Labels are nearly white with a breath of the token's colour in them. */
export function labelTint(c, mix = 0.62) {
  return [
    c[0] * (1 - mix) + mix,
    c[1] * (1 - mix) + mix,
    c[2] * (1 - mix) + mix,
  ];
}

export class SceneEmbedding {
  constructor() {
    this.id = 'embedding';
    this.tokenColors = TOKEN_COLORS.map(hexToLinear);
  }

  reset() { this.prepared = false; }

  enter(ctx) {
    if (this.prepared) return;
    const w = ctx.world;
    const rng = makeRng(5150);

    const homes = tokenLayout();
    ctx.state.tokenHome = homes;
    ctx.state.tokens = w.tokens;

    /* ---- the coordinate frame, drawn by recruited particles ---- */
    const slots = [];
    const perHalf = Math.max(1, Math.round(WORLD.axisCount / 6));
    const dirs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (const d of dirs) {
      for (let sgn = -1; sgn <= 1; sgn += 2) {
        for (let k = 1; k <= perHalf; k++) {
          // Crowded near the origin and thinning fast, so they read as a
          // graduated scale rather than a dotted line.
          const u = Math.pow(k / perHalf, 2.1) * 23.0;
          const jitter = 0.22;
          slots.push([
            d[0] * u * sgn + (rng() - 0.5) * jitter,
            d[1] * u * sgn + (rng() - 0.5) * jitter,
            d[2] * u * sgn + (rng() - 0.5) * jitter,
          ]);
        }
      }
    }

    const isToken = new Set(w.tokens);
    const used = new Uint8Array(w.count);
    this.axisIds = [];
    // Greedy nearest assignment: particles take the axis seat closest to
    // where they already are, so the morph has no crossing traffic.
    for (const s of slots) {
      let best = -1, bestD = Infinity;
      for (let i = 0; i < w.count; i++) {
        if (used[i] || isToken.has(i)) continue;
        const i3 = i * 3;
        const d = (w.pos[i3] - s[0]) ** 2 + (w.pos[i3 + 1] - s[1]) ** 2 + (w.pos[i3 + 2] - s[2]) ** 2;
        if (d < bestD) { bestD = d; best = i; }
      }
      if (best < 0) continue;
      used[best] = 1;
      w.role[best] = ROLE.AXIS;
      w.setTarget(best, s[0], s[1], s[2]);
      this.axisIds.push(best);
    }

    /* ---- everyone else becomes the dim depth of the space ---- */
    this.dustIds = [];
    for (let i = 0; i < w.count; i++) {
      if (isToken.has(i) || w.role[i] === ROLE.AXIS) continue;
      w.role[i] = ROLE.DUST;
      const i3 = i * 3;
      let dx = w.pos[i3], dy = w.pos[i3 + 1], dz = w.pos[i3 + 2];
      const l = Math.hypot(dx, dy, dz) || 1;
      dx /= l; dy /= l; dz /= l;
      // Two shells: a near haze and a far one, both sparse.
      const far = w.rand[i] > 0.62;
      const r = far ? 34 + rng() * 14 : 15 + rng() * 15;
      w.setTarget(i, dx * r, dy * r * 0.72, dz * r);
      this.dustIds.push(i);
    }

    for (let k = 0; k < w.tokens.length; k++) {
      const i = w.tokens[k];
      w.role[i] = ROLE.TOKEN;
      w.setTarget(i, homes[k][0], homes[k][1], homes[k][2]);
    }

    ctx.state.axisIds = this.axisIds;
    ctx.state.dustIds = this.dustIds;
    this.prepared = true;
  }

  forces(ctx) {
    const { world: w } = ctx;
    const L = ctx.local;

    // Time resumes, but slowly: the space is calmer than the universe was.
    w.timeScale = smootherstep(1.4, 4.8, L) * 0.55;
    w.flowStrength = SIM.flowStrength * 0.16;
    w.damping = 0.945;

    const pull = smootherstep(1.6, 8.5, L);
    for (let i = 0; i < w.count; i++) {
      w.targetW[i] = pull * (w.role[i] === ROLE.TOKEN ? 4.6 : w.role[i] === ROLE.AXIS ? 3.4 : 1.5);
    }
    w.homePull = SIM.homePull * (1 - pull);

    w.addFlow(w.flowStrength);
    w.addAnchors(w.homePull);

    /* ------------------------- appearance ------------------------- */
    const toAbstract = smootherstep(2.0, 9.0, L);
    for (let i = 0; i < w.count; i++) {
      const role = w.role[i];
      if (role === ROLE.DUST) {
        const far = w.rand[i] > 0.62;
        w.alphaTarget[i] = lerp(0.5 + w.rand[i] * 0.5, far ? 0.26 : 0.46, toAbstract);
        w.sizeTarget[i] = lerp(1.6 + Math.pow(w.rand[i], 2.2) * 3.4, far ? 1.7 : 2.4, toAbstract);
        w.setColorTarget(i, DUST, 0.75 + w.rand[i] * 0.5);
      } else if (role === ROLE.AXIS) {
        w.alphaTarget[i] = lerp(0.6, 0.16 + w.rand[i] * 0.12, toAbstract);
        w.sizeTarget[i] = lerp(2.2, 1.15, toAbstract);
        w.setColorTarget(i, ICE, 0.5);
      }
    }

    // The six are promoted: brighter, larger, and finally coloured.
    const promote = smootherstep(4.5, 10.5, L);
    for (let k = 0; k < w.tokens.length; k++) {
      const i = w.tokens[k];
      w.alphaTarget[i] = 0.75 + 0.6 * promote;
      w.sizeTarget[i] = lerp(3.0, 8.6, promote);
      w.setColorTarget(i, this.tokenColors[k], 0.75 + 0.45 * promote);
    }
  }

  draw(ctx) {
    const { world: w, axes, labels, overlay, camera } = ctx;
    const L = ctx.local;

    axes.strength = smootherstep(4.6, 10.0, L) * 1.5;
    if (ctx.d.ghostAxes) ctx.d.ghostAxes.strength = smootherstep(13.0, 20.0, L) * 1.15;

    /* ---------------- the sentence, and its hand-off ---------------- */
    const appear = smootherstep(3.2, 5.6, L);      // the line of text arrives
    const split = smootherstep(5.6, 8.2, L);       // it separates into tokens
    const fly = smootherstep(8.2, 11.6, L);        // tokens find their particles
    const handoff = smootherstep(11.0, 12.8, L);   // HTML dissolves into 3-D

    const gap = lerp(22, 132, split);
    const layout = overlay.sentenceLayout(0.5, gap, 1);

    for (let k = 0; k < SENTENCE.length; k++) {
      const i = w.tokens[k];
      const i3 = i * 3;
      const pr = ctx.project(w.pos[i3], w.pos[i3 + 1] + LABEL_LIFT, w.pos[i3 + 2]);

      // The sprite now holds a constant apparent size, so the HTML token
      // only has to shrink to that same pixel height for the crossfade.
      const matchScale = LABEL_PX / (TOKEN_FONT_PX * HTML_GLYPH);

      const stagger = k * 0.09;
      const a = smootherstep(3.2 + stagger, 5.4 + stagger, L);
      const lift = Math.sin(k * 1.7) * 26 * split * (1 - fly);

      const x = lerp(layout[k].x, pr.x, fly);
      const y = lerp(layout[k].y + lift, pr.y, fly);
      const sc = lerp(1, matchScale, fly);

      overlay.setToken(k, x, y, sc, a * (1 - handoff) * appear, null);

      // The sprite takes over exactly where the HTML left off.
      labels.setScreenSized(k, w.pos[i3], w.pos[i3 + 1] + LABEL_LIFT, w.pos[i3 + 2],
        LABEL_PX, camera, 1080, handoff * 0.85, labelTint(this.tokenColors[k]));
    }
  }

}
