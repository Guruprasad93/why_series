/**
 * SCENE 4 — Attention as inter-particle interaction  (129 – 154 s)
 *
 * The six token particles start exchanging information, and the right
 * margin opens to show exactly how. Both halves of the frame are one
 * computation: `attentionTrace` runs a real scaled dot-product over the
 * tokens' live 3-D positions, the panel draws every intermediate of it,
 * and the arrows on the particles are the Δx from that same trace. Move a
 * particle and the matrix changes; change the matrix and the arrows turn.
 *
 * Beats:
 *   · the beams come up and the panel builds, stage by stage, so the
 *     viewer watches q, k and v become a matrix become a displacement
 *   · the displacement arrows appear on the particles — the panel's last
 *     column, drawn in the space
 *   · one particle ("sat") in isolation, receiving from several others,
 *     with a marker left at the position it held before they reached it,
 *     and its row alone lit in the panel
 *   · the contrast that matters: a particle *moved by others* beside a
 *     particle simply *moving on its own*
 */

import { PALETTE, TOKEN_COLORS, SENTENCE, SIM } from '../core/config.js';
import { hexToLinear } from '../core/world.js';
import { makeAttentionTrace, attentionTrace } from '../core/transformer.js';
import { smootherstep, clamp, lerp } from '../core/math.js';
import { drawBeams } from '../core/attention-beams.js';
import { drawDisplacement } from '../core/displacement.js';
import { drawAttentionDiagram } from '../diagrams/attention.js';
import { rgba } from '../core/panel.js';
import { labelTint, LABEL_PX } from './scene3-embedding.js';

const GOLD = hexToLinear(PALETTE.gold);
const ICE = hexToLinear(PALETTE.ice);

const FOCUS = 2;       // "sat"
const SOLO = 3;        // "on" — the one that moves by itself
const LABEL_LIFT = 2.5;

/**
 * The fraction of the gap to the attention output that counts as one
 * layer's displacement. A real block moves a short way and leaves the rest
 * to the layers after it; at 1 a single layer would drop every token onto
 * the weighted mean of what it attends to and the sentence would collapse
 * into a point. This is also the number the drawn arrows are scaled by, so
 * the panel and the space always agree.
 */
export const DELTA_SCALE = 0.55;

/** Token accents as canvas colour strings, for the panel. */
export const PANEL_COLORS = TOKEN_COLORS.map((c) => rgba(c, 0.9));

export class SceneAttention {
  constructor() {
    this.id = 'attention';
    this.tr = makeAttentionTrace(SENTENCE.length);
    this.tokenColors = TOKEN_COLORS.map(hexToLinear);
  }

  reset() { this.ghostMark = null; }

  enter(ctx) {
    if (!ctx.state.tokenHome) {
      // Defensive: scene 3 normally sets this up.
      ctx.state.tokenHome = ctx.world.tokens.map((i) => [
        ctx.world.pos[i * 3], ctx.world.pos[i * 3 + 1], ctx.world.pos[i * 3 + 2]]);
    }
    this.ghostMark = null;
  }

  /**
   * Envelopes, shared by forces() and draw() so they can never disagree.
   *
   * Note what is *not* here: a fade-out of the beams. Scene 5 opens by
   * taking them away, so this scene hands them over at full strength;
   * fading them here as well would make them pop back on at the seam.
   *
   * `P` is the panel's build. It is laid out to finish just before the
   * spotlight beat begins, so the viewer reads the mechanism once and then
   * watches it run rather than reading and watching at the same time.
   */
  _phases(L) {
    return {
      beam: smootherstep(0.8, 4.2, L),
      att: smootherstep(1.2, 5.2, L),
      spot: smootherstep(11.2, 12.9, L) * (1 - smootherstep(16.3, 17.8, L)),
      // "sat" is briefly cut out of the exchange and allowed to settle, so
      // that when the others reach it again you can see where it was and
      // where they put it.
      focus: clamp((1 - smootherstep(9.3, 10.6, L)) + smootherstep(11.1, 12.8, L)),
      solo: smootherstep(17.9, 19.2, L) * (1 - smootherstep(21.6, 22.9, L)),
      // The arrows in the space arrive with the panel's Δx column.
      disp: smootherstep(8.4, 10.2, L),
      P: {
        head: smootherstep(0.3, 2.2, L),
        qkv: smootherstep(1.6, 3.8, L),
        matrix: smootherstep(3.2, 4.6, L),
        rows: smootherstep(3.4, 7.4, L) * SENTENCE.length,
        read: smootherstep(6.4, 8.0, L),
        out: smootherstep(7.0, 8.8, L),
        delta: smootherstep(8.2, 10.0, L),
        foot: smootherstep(9.4, 11.0, L),
      },
    };
  }

  forces(ctx) {
    const { world: w } = ctx;
    const L = ctx.local;
    const ph = this._phases(L);
    const tokens = w.tokens;
    const homes = ctx.state.tokenHome;

    w.timeScale = 0.62;
    w.flowStrength = SIM.flowStrength * 0.1;
    w.damping = 0.942;

    /*
     * Ease the token tether down from scene 3's tighter spring. The looser
     * it is, the further a token is carried by what it attends to — which
     * is the thing the scene has to make visible.
     *
     * The tether has no counterpart in the attention equation; what it
     * stands for is LayerNorm, the operation that stops the residual
     * stream from collapsing or running away. Without something playing
     * that part, iterating x <- x + a(Av - x) walks every token onto the
     * same point and the sentence becomes a dot. The panel names it.
     */
    const tether = lerp(4.6, 2.0, smootherstep(0, 2.0, L));
    for (let k = 0; k < tokens.length; k++) {
      // During the spotlight, let "sat" travel further than the rest.
      w.targetW[tokens[k]] = tether * (k === FOCUS ? lerp(1, 0.5, ph.spot) : 1);
    }
    for (let i = 0; i < w.count; i++) if (w.role[i] !== 1) w.targetW[i] = 1.5;
    w.homePull = 0;
    w.addFlow(w.flowStrength);
    w.addAnchors(0);
    w.addSeparation(tokens, 5.6, 5.0);

    /* ------------------------- attention ------------------------- */
    // One call, one set of numbers. The panel and the arrows both read
    // this; nothing recomputes attention for drawing.
    attentionTrace(this.tr, w, tokens, {
      temperature: 0.9, biasScale: 1, deltaScale: DELTA_SCALE,
    });

    // Keep each token tethered to its place in the layer, so the mixing
    // shows up as a *displacement* rather than a collapse to the centroid.
    for (let k = 0; k < tokens.length; k++) {
      const i = tokens[k];
      w.setTarget(i, homes[k][0], homes[k][1], homes[k][2]);
    }

    if (ph.att > 0.002) {
      const n = tokens.length;
      for (let i = 0; i < n; i++) {
        // "on" is cut out of the exchange while it demonstrates moving alone.
        let gate = i === SOLO ? 1 - ph.solo : 1;
        if (i === FOCUS) gate *= ph.focus;
        const g = 8.0 * ph.att * gate * (i === FOCUS ? 1 + 0.7 * ph.spot : 1);
        w.addForce(tokens[i],
          this.tr.delta[i * 3] * g,
          this.tr.delta[i * 3 + 1] * g,
          this.tr.delta[i * 3 + 2] * g);
      }

      // The independent mover: one particle, one force, no interaction.
      if (ph.solo > 0.002) {
        const i = tokens[SOLO];
        const s = 9.5 * ph.solo;
        w.addForce(i, Math.cos(L * 0.85) * s, Math.sin(L * 1.15) * s * 0.75, Math.sin(L * 0.6) * s * 0.6);
      }
    }

    // Snapshot "sat" at the bottom of that pause: the position it holds
    // when nothing else is acting on it.
    if (L >= 11.0 && !this.ghostMark) {
      const i3 = w.tokens[FOCUS] * 3;
      this.ghostMark = [w.pos[i3], w.pos[i3 + 1], w.pos[i3 + 2]];
    }

    /* ------------------------- appearance ------------------------- */
    for (let k = 0; k < tokens.length; k++) {
      const i = tokens[k];
      let a = 1.25, size = 8.6;
      if (k !== FOCUS) a *= 1 - 0.62 * ph.spot;
      if (k === FOCUS) { a *= 1 + 0.2 * ph.spot; size += 2.2 * ph.spot; }
      if (k === SOLO) { a *= 1 + 0.25 * ph.solo; size += 1.6 * ph.solo; }
      w.alphaTarget[i] = a;
      w.sizeTarget[i] = size;
      const col = k === SOLO ? [
        lerp(this.tokenColors[k][0], GOLD[0], ph.solo),
        lerp(this.tokenColors[k][1], GOLD[1], ph.solo),
        lerp(this.tokenColors[k][2], GOLD[2], ph.solo),
      ] : this.tokenColors[k];
      w.setColorTarget(i, col, 1.2);
    }
    const dim = 1 - 0.5 * ph.spot;
    for (const i of ctx.state.dustIds || []) w.alphaTarget[i] *= dim;
  }

  draw(ctx) {
    const { world: w, beams, shafts, arrows, labels, axes, panel, t } = ctx;
    const L = ctx.local;
    const ph = this._phases(L);
    const tokens = w.tokens;
    const n = tokens.length;

    /*
     * The background goes quiet.
     *
     * Three thousand trails behind six tokens are not atmosphere, they are
     * a second subject competing with the first. The dust stays — it is
     * what makes the space a space — but its history stops being drawn, so
     * the only trajectories on screen from here are the ones the panel is
     * about. Scene 5 keeps it off; scene 6 hands it back.
     */
    const bg = 1 - smootherstep(0.5, 4.0, L);
    w.trailWeight.fill(bg);
    for (const i of tokens) w.trailWeight[i] = 1;

    axes.strength = 1.5 * (1 - 0.35 * ph.spot);
    if (ctx.d.ghostAxes) ctx.d.ghostAxes.strength = 1.15 * (1 - 0.5 * ph.spot);

    beams.begin();
    shafts.begin();
    arrows.begin();

    /* --------------------------- beams --------------------------- */
    drawBeams(beams, w, tokens, this.tr.A, this.tokenColors, {
      amp: ph.beam,
      t,
      camera: ctx.camera,
      gate: (i, j) => {
        let g = 1;
        if (ph.spot > 0) g *= lerp(1, i === FOCUS ? 1.25 : 0.1, ph.spot);
        if (ph.solo > 0 && (i === SOLO || j === SOLO)) g *= 1 - ph.solo;
        if (i === FOCUS) g *= 0.25 + 0.75 * ph.focus;
        return g;
      },
    });

    /* ------------------- the displacement, in space ------------------- */
    drawDisplacement(shafts, arrows, w, tokens, this.tr.delta, this.tokenColors, {
      amp: ph.disp,
      scale: 1,
      head: 0.52,
      gate: (i) => {
        let g = 1;
        if (ph.spot > 0) g *= lerp(1, i === FOCUS ? 1.3 : 0.14, ph.spot);
        if (ph.solo > 0 && i === SOLO) g *= 1 - ph.solo;
        return g;
      },
    });

    /* ---------- the marker: where "sat" was, where it is now ---------- */
    if (ph.spot > 0.01 && this.ghostMark) {
      const [gx, gy, gz] = this.ghostMark;
      const i3 = tokens[FOCUS] * 3;
      const a = ph.spot * 0.95;
      const s = 1.15;
      for (const d of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
        shafts.add(gx - d[0] * s, gy - d[1] * s, gz - d[2] * s,
          gx + d[0] * s, gy + d[1] * s, gz + d[2] * s,
          ICE[0], ICE[1], ICE[2], a * 0.1, a * 0.85);
      }
      // Dashed connector from the old position to the new one.
      const dx = w.pos[i3] - gx, dy = w.pos[i3 + 1] - gy, dz = w.pos[i3 + 2] - gz;
      const DASH = 11;
      for (let k = 0; k < DASH; k++) {
        if (k % 2 === 1) continue;
        const u0 = k / DASH, u1 = (k + 0.78) / DASH;
        shafts.add(gx + dx * u0, gy + dy * u0, gz + dz * u0,
          gx + dx * u1, gy + dy * u1, gz + dz * u1,
          ICE[0], ICE[1], ICE[2], a * 0.5, a * 0.5);
      }
    }

    beams.end();
    shafts.end();
    arrows.end();
    beams.strength = 1;
    shafts.strength = 1;
    arrows.strength = 1;

    /* --------------------------- labels --------------------------- */
    for (let k = 0; k < SENTENCE.length; k++) {
      const i3 = tokens[k] * 3;
      let a = 0.92;
      if (k !== FOCUS) a *= 1 - 0.7 * ph.spot;
      if (k === SOLO) a = Math.max(a, 0.92 * ph.solo);
      labels.setScreenSized(k, w.pos[i3], w.pos[i3 + 1] + LABEL_LIFT, w.pos[i3 + 2],
        LABEL_PX, ctx.camera, 1080, a * 0.92, labelTint(this.tokenColors[k]));
    }

    /* --------------------------- the panel --------------------------- */
    const master = ctx.panelAlpha;
    if (panel.begin(master)) {
      // Both at full: the master alpha above is already the fade, and a
      // scrim that dips mid-scene lets the coordinate frame stab through.
      panel.scrim(1);
      panel.gutter(1);
      drawAttentionDiagram(panel, {
        trace: this.tr,
        words: SENTENCE,
        colors: PANEL_COLORS,
        focus: FOCUS,
        focusAmt: ph.spot,
        S: ph.P,
      });
      panel.end();
    }
  }
}
