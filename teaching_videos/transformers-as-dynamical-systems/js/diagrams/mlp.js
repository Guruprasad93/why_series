/**
 * diagrams/mlp.js — the MLP, drawn as arithmetic.
 *
 *     h  = tanh(W1 x + b)      3 dimensions up to 8
 *     Δx = W2 h                8 back down to 3
 *     x ← x + Δx               the same residual stream as attention
 *
 * The layout carries the argument: the three row blocks are narrow, wide,
 * narrow, centred on one axis, so the projection up and back down is the
 * literal shape of the panel. And there is no matrix between the blocks,
 * because there is nothing to mix — every row is computed from its own
 * token and nothing else. That absence is the point, and the panel says so
 * at the bottom in as many words.
 *
 * Shares the stage grid and the vertical rhythm of diagrams/attention.js
 * so the two can cross-fade in place during the alternation.
 */

import { PALETTE } from '../core/config.js';
import { COL, INK, rgba, SCALES } from '../core/panel.js';
import { HIDDEN } from '../core/transformer.js';
import { clamp } from '../core/math.js';

const PITCH = 19;
const GLYPH = 15;
/* The one axis all three blocks share. Placed so the wide block's left
 * edge lands exactly on the attention diagram's first vector column: the
 * two panels then cross-fade without a single element sliding sideways. */
const AXIS = 1600;

/** narrow -> wide -> narrow, as widths. */
const W_NARROW = 92;
const W_WIDE = 246;

const LABEL_X = 1455;

const Y = {
  head: 158,
  sub: 182,
  rule: 203,
  s1label: 234,
  s1row: 262,
  flow1: [374, 406],
  s2label: 428,
  s2row: 458,
  flow2: [572, 604],
  s3label: 626,
  s3row: 654,
  foot: 806,
  note: 832,
  note2: 858,
};

/**
 * @param p      Panel
 * @param trace  an MLP trace from transformer.js
 * @param S      stage opacities: { head, x, hidden, delta, foot }
 */
export function drawMlpDiagram(p, {
  trace, words, colors, focus = -1, focusAmt = 1, S = {}, title = 'the MLP',
} = {}) {
  const n = trace.n;
  const lit = (i) => (focus < 0 || focus === i ? 1 : 1 - 0.62 * focusAmt);
  const head = S.head ?? 1;
  const sx = S.x ?? 1;
  const sh = S.hidden ?? 1;
  const sd = S.delta ?? 1;
  const foot = S.foot ?? 1;

  const nx = AXIS - W_NARROW / 2;
  const wx = AXIS - W_WIDE / 2;

  /* ----------------------------- header ----------------------------- */
  p.caps(title, COL.x, Y.head, { size: 16, tracking: 0.34, color: INK(0.74), alpha: head, glow: 0.7 });
  p.text('each token on its own', COL.x, Y.sub, { size: 14, color: INK(0.38), alpha: head });
  p.rule(COL.x, Y.rule, COL.w, { alpha: head });

  /* ------------------------- stage 1: x ------------------------- */
  if (sx > 0.004) {
    p.caps('x', AXIS, Y.s1label, { size: 13, tracking: 0.18, align: 'center', color: INK(0.62), alpha: sx, upper: false });
    p.text('3 dimensions', AXIS + W_NARROW / 2 + 18, Y.s1label,
      { size: 12, color: INK(0.28), alpha: sx });
    for (let i = 0; i < n; i++) {
      const y = Y.s1row + i * PITCH;
      p.text(words[i], LABEL_X, y - GLYPH * 0.18,
        { size: 15, align: 'right', color: colors[i], alpha: sx * lit(i) });
      p.vector(nx, y, W_NARROW, GLYPH, trace.x, 3,
        { offset: i * 3, scale: SCALES.vec, color: INK(0.56), alpha: sx * lit(i) });
    }
  }

  p.flow(COL.x + 22, Y.flow1[0], Y.flow1[1], {
    alpha: Math.min(sx, sh), label: 'W₁ · x + b   →   project up',
  });

  /* --------------------- stage 2: the wide layer --------------------- */
  if (sh > 0.004) {
    p.caps('tanh ( W₁ x + b )', AXIS, Y.s2label,
      { size: 13, tracking: 0.18, align: 'center', color: rgba(PALETTE.violet, 0.8), alpha: sh, upper: false });
    p.text(`${HIDDEN} dimensions`, AXIS + W_WIDE / 2 + 18, Y.s2label,
      { size: 12, color: INK(0.28), alpha: sh });

    for (let i = 0; i < n; i++) {
      const y = Y.s2row + i * PITCH;
      p.text(words[i], LABEL_X, y - GLYPH * 0.18,
        { size: 15, align: 'right', color: colors[i], alpha: sh * lit(i) });
      // tanh lives in (-1, 1), so a unit that has saturated draws a bar
      // that reaches the ceiling and stops. Marking the ceiling is what
      // makes the nonlinearity something you can see rather than read.
      p.rule(wx, y - GLYPH * 0.5, W_WIDE, { color: INK(0.1), alpha: sh * lit(i) * 0.9, soft: false });
      p.rule(wx, y + GLYPH * 0.5, W_WIDE, { color: INK(0.1), alpha: sh * lit(i) * 0.9, soft: false });
      p.vector(wx, y, W_WIDE, GLYPH, trace.h, HIDDEN,
        { offset: i * HIDDEN, scale: SCALES.unit, color: rgba(PALETTE.violet, 0.88), alpha: sh * lit(i), gap: 0.38 });
    }
    // Beside the dimension count, not under the block: under the block is
    // where the next flow label lives.
    p.text('±1 — saturated', AXIS + W_WIDE / 2 + 18, Y.s2label + 19,
      { size: 12, color: INK(0.26), alpha: sh });
  }

  p.flow(COL.x + 22, Y.flow2[0], Y.flow2[1], {
    alpha: Math.min(sh, sd), label: 'W₂ · h   →   project back down',
  });

  /* ------------------------ stage 3: the Δ ------------------------ */
  if (sd > 0.004) {
    p.caps('Δx', AXIS, Y.s3label, { size: 13, tracking: 0.18, align: 'center', color: INK(0.68), alpha: sd, upper: false });
    p.text('3 dimensions again', AXIS + W_NARROW / 2 + 18, Y.s3label,
      { size: 12, color: INK(0.28), alpha: sd });
    for (let i = 0; i < n; i++) {
      const y = Y.s3row + i * PITCH;
      p.text(words[i], LABEL_X, y - GLYPH * 0.18,
        { size: 15, align: 'right', color: colors[i], alpha: sd * lit(i) });
      p.vector(nx, y, W_NARROW, GLYPH, trace.delta, 3,
        { offset: i * 3, scale: SCALES.delta, color: colors[i], alpha: sd * lit(i), glow: 0.9 });
    }
    p.brace(nx + W_NARROW + 14, Y.s3row - GLYPH * 0.6,
      Y.s3row + (n - 1) * PITCH + GLYPH * 0.6, { alpha: sd, arm: 8, flip: true });
  }

  /* ------------------------- the residual ------------------------- */
  p.text('x  ←  x + Δx', COL.x, Y.foot, { size: 20, color: INK(0.82), alpha: foot, glow: 0.5 });
  p.text('the same residual stream attention wrote into', COL.x, Y.note,
    { size: 13, color: INK(0.34), alpha: foot });
  p.text('no row above was computed from any other row', COL.x, Y.note2,
    { size: 13, color: rgba(PALETTE.violet, 0.52), alpha: foot });
}

/** How many rows of a block are showing, for a staggered build. */
export function rowBuild(reveal, i, n) {
  return clamp((reveal * (n + 1.4)) - i);
}
