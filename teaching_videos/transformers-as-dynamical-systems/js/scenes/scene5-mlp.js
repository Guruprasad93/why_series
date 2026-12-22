/**
 * SCENE 5 — The MLP as an external field  (154 – 179 s)
 *
 * The beams go out and a field comes up in their place. It is one rule —
 * f(x) = W2 · tanh(W1 x + b) — evaluated at every particle independently,
 * which is exactly the claim being made about an MLP: no particle consults
 * any other, yet each is displaced differently, because the displacement
 * depends on where it already is.
 *
 * The panel carries the same argument in arithmetic. It runs through three
 * states, in step with the space:
 *
 *   1. scene 4's attention diagram, dissolving — the operation is over
 *   2. the MLP diagram, built stage by stage: 3 dimensions projected up to
 *      8, through a nonlinearity, and back down to a displacement. It is
 *      laid out narrow-wide-narrow, and it has no matrix in it, because
 *      there is nothing to mix.
 *   3. the alternation summary, once the two operations start taking turns
 *
 * Then the two operations alternate. At the end of each field phase the
 * tokens' anchors are advanced toward where the field left them, so the
 * sequence of layers walks the representation through the space instead of
 * oscillating in place — which is what gives scene 6 something to record.
 */

import { PALETTE, TOKEN_COLORS, SENTENCE, SIM } from '../core/config.js';
import { hexToLinear } from '../core/world.js';
import {
  makeAttentionTrace, attentionTrace, makeMlpTrace, mlpTrace, mlpField,
} from '../core/transformer.js';
import { drawBeams } from '../core/attention-beams.js';
import { drawDisplacement } from '../core/displacement.js';
import { drawAttentionDiagram } from '../diagrams/attention.js';
import { drawMlpDiagram } from '../diagrams/mlp.js';
import { drawAlternationDiagram } from '../diagrams/alternation.js';
import { DELTA_SCALE, PANEL_COLORS } from './scene4-attention.js';
import { labelTint, LABEL_PX } from './scene3-embedding.js';
import { smootherstep, clamp, lerp } from '../core/math.js';

const VIOLET = hexToLinear(PALETTE.violet);
const CYAN = hexToLinear(PALETTE.cyan);
const LABEL_LIFT = 2.5;

const CYCLE = 5.0;        // seconds per attention+MLP pair
const ALT_START = 8.0;    // local time at which alternation begins

/**
 * Which operation is running, and how strongly. Returns weights rather
 * than a mode, so the crossfade between them is always continuous.
 */
export function operationAt(L) {
  if (L < ALT_START) {
    return {
      att: 1 - smootherstep(0, 2.0, L),
      mlp: smootherstep(2.2, 6.2, L),
      layer: 0,
      u: L,
      intro: true,
    };
  }
  const k = Math.floor((L - ALT_START) / CYCLE);
  const u = (L - ALT_START) - k * CYCLE;
  return {
    att: smootherstep(0, 0.65, u) * (1 - smootherstep(1.9, 2.5, u)),
    mlp: smootherstep(2.5, 3.15, u) * (1 - smootherstep(4.35, 4.95, u)),
    layer: k + 1,
    u,
    intro: false,
  };
}

/** Everything the panel does, as a function of local time. */
function panelState(L) {
  return {
    // Scene 4's diagram, handed over complete and dissolved.
    hand: 1 - smootherstep(0.3, 1.8, L),
    // The MLP's own diagram: built, held through the introduction of the
    // field, and gone before the alternation summary arrives.
    // Overlapping, not sequential: the two diagrams share a grid precisely
    // so they can dissolve through each other. A gap between them leaves a
    // dark empty margin, which reads as the panel having broken.
    mlp: smootherstep(0.9, 2.4, L) * (1 - smootherstep(7.9, 9.0, L)),
    mlpStages: {
      head: smootherstep(1.0, 2.4, L),
      x: smootherstep(1.6, 3.2, L),
      hidden: smootherstep(2.6, 4.4, L),
      delta: smootherstep(4.0, 5.8, L),
      foot: smootherstep(5.2, 6.8, L),
    },
    alt: smootherstep(9.0, 10.4, L),
  };
}

export class SceneMLP {
  constructor() {
    this.id = 'mlp';
    this.trA = makeAttentionTrace(SENTENCE.length);
    this.trM = makeMlpTrace(SENTENCE.length);
    this.tokenColors = TOKEN_COLORS.map(hexToLinear);
    this._f = [0, 0, 0];
    // Hoisted so the per-particle field call allocates nothing.
    this._fieldOpts = { layer: 0 };
    this.ratchetedLayer = -1;
  }

  reset(ctx) {
    this.ratchetedLayer = -1;
    this._fieldOpts.layer = 0;
    ctx?.layerPath?.reset();
  }

  enter(ctx) {
    this.ratchetedLayer = -1;
    ctx.state.operation = 'mlp';
    ctx.layerPath.reset();
  }

  /** The field, as a plain function — used for forces and for the streaks. */
  field(out, x, y, z) { return mlpField(out, x, y, z, this._fieldOpts); }

  forces(ctx) {
    const { world: w } = ctx;
    const L = ctx.local;
    const op = operationAt(L);
    this.op = op;

    w.timeScale = 0.62;
    w.flowStrength = SIM.flowStrength * 0.08;
    w.damping = 0.942;
    w.homePull = 0;

    const homes = ctx.state.tokenHome;
    const tokens = w.tokens;
    for (let k = 0; k < tokens.length; k++) {
      const i = tokens[k];
      w.setTarget(i, homes[k][0], homes[k][1], homes[k][2]);
    }
    for (let i = 0; i < w.count; i++) w.targetW[i] = w.role[i] === 1 ? 2.0 : 1.5;
    w.addFlow(w.flowStrength);
    w.addAnchors(0);
    w.addSeparation(tokens, 5.6, 5.0);

    /* --------------- both operations, computed in full --------------- */
    // Traced whether or not they are currently acting, because the panel
    // shows both: the idle one is dim, not stale.
    // Each layer has its own weights and its own job, so the displacement
    // a token gets this layer is not the one it got last layer.
    this._fieldOpts.layer = op.layer;
    attentionTrace(this.trA, w, tokens, {
      temperature: 0.9, biasScale: 1, deltaScale: DELTA_SCALE, layer: op.layer,
    });
    mlpTrace(this.trM, w, tokens, this._fieldOpts);

    /* ------------------------- attention ------------------------- */
    if (op.att > 0.003) {
      const g = 7.3 * op.att;
      for (let i = 0; i < tokens.length; i++) {
        w.addForce(tokens[i],
          this.trA.delta[i * 3] * g,
          this.trA.delta[i * 3 + 1] * g,
          this.trA.delta[i * 3 + 2] * g);
      }
    }

    /* ---------------------------- MLP ---------------------------- */
    // The tokens' own displacement is in trM, but the claim is about the
    // whole space, so the field is evaluated at every particle here rather
    // than traced: 3000 of these a step, and nothing but the force is
    // wanted from them.
    if (op.mlp > 0.003) {
      const f = this._f;
      const g = 0.62 * op.mlp;
      for (let i = 0; i < w.count; i++) {
        if (w.role[i] === 2) continue;      // the frame is the space, not its contents
        const i3 = i * 3;
        this.field(f, w.pos[i3], w.pos[i3 + 1], w.pos[i3 + 2]);
        w.acc[i3] += f[0] * g;
        w.acc[i3 + 1] += f[1] * g;
        w.acc[i3 + 2] += f[2] * g;
      }
    }

    /*
     * The layer-scale record: one node per operation, not per frame.
     * Keyed, so a replayed step adds nothing and the path stays a pure
     * function of the clock like everything else.
     */
    if (!op.intro) {
      // Only layer one needs an origin node; every later layer already has
      // the previous layer's MLP mark sitting where it starts.
      if (op.layer === 1 && op.u < 0.1) ctx.layerPath.mark(w, tokens, 'att', 0, 'origin');
      else if (op.u > 2.52 && op.u < 4.9) ctx.layerPath.mark(w, tokens, 'att', op.layer, `att:${op.layer}`);
      else if (op.u > 4.95) ctx.layerPath.mark(w, tokens, 'mlp', op.layer, `mlp:${op.layer}`);
    }

    // One layer's worth of progress, committed when the field releases.
    if (!op.intro && op.u > 4.95 && this.ratchetedLayer !== op.layer) {
      this.ratchetedLayer = op.layer;
      /*
       * Advance each anchor toward where the layer left the token — minus
       * the part of that move all six have in common.
       *
       * This is a framing decision, not a claim about transformers. Once
       * every layer has its own weights the stack produces a net
       * translation as well as a rearrangement, and over five layers that
       * walks the sentence a long way out of a frame whose right third is
       * already spoken for. The translation carries no information about
       * the computation; how the tokens move *relative to each other* is
       * the entire subject. So the common part is dropped and the
       * difference is kept.
       */
      const n = tokens.length;
      let mx = 0, my = 0, mz = 0;
      for (let k = 0; k < n; k++) {
        const i3 = tokens[k] * 3;
        mx += w.pos[i3] - homes[k][0];
        my += w.pos[i3 + 1] - homes[k][1];
        mz += w.pos[i3 + 2] - homes[k][2];
      }
      mx /= n; my /= n; mz /= n;
      for (let k = 0; k < n; k++) {
        const i3 = tokens[k] * 3;
        homes[k][0] = lerp(homes[k][0], w.pos[i3] - mx, 0.62);
        homes[k][1] = lerp(homes[k][1], w.pos[i3 + 1] - my, 0.62);
        homes[k][2] = lerp(homes[k][2], w.pos[i3 + 2] - mz, 0.62);
      }
    }

    /* ------------------------- appearance ------------------------- */
    for (let k = 0; k < tokens.length; k++) {
      const i = tokens[k];
      w.alphaTarget[i] = 1.25;
      w.sizeTarget[i] = 8.6;
      w.setColorTarget(i, this.tokenColors[k], 1.2);
    }
    // While the field is on, the dust brightens slightly: the whole space
    // is being acted on, not just the tokens.
    for (const i of ctx.state.dustIds || []) {
      const far = w.rand[i] > 0.62;
      w.alphaTarget[i] = (far ? 0.26 : 0.46) * (1 + 0.85 * op.mlp);
    }
  }

  draw(ctx) {
    const { world: w, beams, shafts, arrows, paths, streaks, wavefront, labels, axes, panel, t } = ctx;
    const L = ctx.local;
    const op = this.op || operationAt(L);

    /*
     * Which record is telling the story.
     *
     * Up to the alternation the live trails are the trajectory, and they
     * run long. Once the layers start, the layer path takes over: it is the
     * same six journeys sampled at the scale the film is now talking about,
     * and leaving both at full strength puts a straight chord on top of
     * every curve it is a summary of, which looks like a mistake rather
     * than two readings. So the trails stand down and come back for scene 6.
     */
    const pathA = smootherstep(8.6, 10.6, L) * (1 - smootherstep(22.5, 25.0, L));
    const bg = smootherstep(22.0, 25.0, L);
    w.trailWeight.fill(bg);
    for (const i of w.tokens) w.trailWeight[i] = Math.max(bg, 1 - 0.8 * pathA);

    // Once the layers are the subject, the apparatus that explained a
    // single layer has to get out of the way. The beams bow right across
    // the frame; at scene 4's strength they are the brightest thing on
    // screen and the six paths have to compete with them.
    const quiet = smootherstep(7.0, 10.5, L);
    axes.strength = 1.5 * (1 - 0.25 * quiet);
    if (ctx.d.ghostAxes) ctx.d.ghostAxes.strength = 1.15 * (1 - 0.6 * quiet);

    beams.begin();
    shafts.begin();
    arrows.begin();

    drawBeams(beams, w, w.tokens, this.trA.A, this.tokenColors, {
      amp: op.att * lerp(0.95, 0.42, quiet), t, camera: ctx.camera,
    });

    /* ------------- each operation's Δ, on the particles ------------- */
    // Same arrows, same grammar, two different mechanisms — which is the
    // one thing this stretch of the film is for.
    drawDisplacement(shafts, arrows, w, w.tokens, this.trA.delta, this.tokenColors, {
      amp: op.att, scale: 1, head: 0.52,
    });
    drawDisplacement(shafts, arrows, w, w.tokens, this.trM.delta, this.tokenColors, {
      amp: op.mlp, scale: 1, head: 0.52,
    });

    beams.end();
    shafts.end();
    arrows.end();
    beams.strength = 1;
    shafts.strength = 1;
    arrows.strength = 1;

    /* ------------- the path, at the scale of the layers ------------- */
    paths.begin();
    ctx.layerPath.draw(paths, this.tokenColors, {
      alpha: pathA,
      attTint: CYAN,
      mlpTint: VIOLET,
      live: { world: w, tokens: w.tokens, op: op.mlp > op.att ? 'mlp' : 'att' },
    });
    paths.end();
    paths.strength = 1;

    /* ------------------- the field made visible ------------------- */
    if (op.mlp > 0.004) {
      // Loud while the field is the subject; much quieter once the layers
      // are, where it would be a third set of trajectories on screen.
      const calm = smootherstep(7.0, 10.5, L);
      streaks.draw((out, x, y, z) => this.field(out, x, y, z), {
        step: lerp(1.8, 0.95, calm),
        color: VIOLET,
        alpha: op.mlp * lerp(0.8, 0.22, calm),
        time: t,
      });
      streaks.strength = 1;
    }

    // One sweep on the introduction, to say "the same rule, everywhere".
    const sweep = smootherstep(2.4, 3.0, L) * (1 - smootherstep(6.4, 7.2, L));
    if (sweep > 0.004) {
      const u = clamp((L - 2.6) / 4.2);
      wavefront.object.position.set(lerp(-46, 46, u), 0, 0);
      wavefront.object.rotation.set(0, Math.PI / 2, 0);
      wavefront.setColor(PALETTE.violet);
      wavefront.ripple = 0.35;
      wavefront.time = t;
      wavefront.alpha = sweep * 0.018;
    }

    for (let k = 0; k < w.tokens.length; k++) {
      const i3 = w.tokens[k] * 3;
      labels.setScreenSized(k, w.pos[i3], w.pos[i3 + 1] + LABEL_LIFT, w.pos[i3 + 2],
        LABEL_PX, ctx.camera, 1080, 0.85, labelTint(this.tokenColors[k]));
    }

    /* --------------------------- the panel --------------------------- */
    const master = ctx.panelAlpha;
    if (panel.begin(master)) {
      const P = panelState(L);
      panel.scrim(1);
      panel.gutter(1);
      if (P.hand > 0.004) {
        drawAttentionDiagram(panel, {
          trace: this.trA, words: SENTENCE, colors: PANEL_COLORS,
          S: { head: P.hand, qkv: P.hand, matrix: P.hand, rows: SENTENCE.length,
               read: 0, out: P.hand, delta: P.hand, foot: P.hand },
        });
      }
      if (P.mlp > 0.004) {
        const S = P.mlpStages;
        drawMlpDiagram(panel, {
          trace: this.trM, words: SENTENCE, colors: PANEL_COLORS,
          S: {
            head: S.head * P.mlp, x: S.x * P.mlp, hidden: S.hidden * P.mlp,
            delta: S.delta * P.mlp, foot: S.foot * P.mlp,
          },
        });
      }
      if (P.alt > 0.004) {
        drawAlternationDiagram(panel, {
          traceA: this.trA, traceM: this.trM, xs: this.trM.x,
          words: SENTENCE, colors: PANEL_COLORS,
          layer: Math.max(1, op.layer),
          S: { head: P.alt, att: op.att, mlp: op.mlp, body: P.alt, foot: P.alt },
        });
      }
      panel.end();
    }
  }
}
