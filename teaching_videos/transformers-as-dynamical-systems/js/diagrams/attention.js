/**
 * diagrams/attention.js — self-attention, drawn as arithmetic.
 *
 * Read top to bottom it is the whole operation:
 *
 *     q, k, v        three projections of each token
 *     A = softmax(q·kᵀ/√d + mask)      every token against every token
 *     A·v            the attention output: a weighted blend of values
 *     Δx = A·v − x   what that output *does* to the token
 *     x ← x + Δx     the residual stream
 *
 * The last two lines are the ones that matter for this film, and they are
 * only honest because the value projection is near the identity (see
 * transformer.js): with v ≈ x and the attention row summing to one,
 * A·v − x is exactly a weighted average of the displacements toward
 * everything the token attends to. The Δx bars drawn here are the same
 * numbers as the arrows drawn on the particles in the space.
 *
 * All geometry is in 1920x1080 stage pixels and shares one four-column
 * grid with the MLP diagram, so the two can cross-fade in place during
 * the alternation without anything sliding sideways.
 */

import { PALETTE } from '../core/config.js';
import { COL, INK, rgba, SCALES } from '../core/panel.js';
import { clamp, smootherstep } from '../core/math.js';

/* ------------------------- the shared grid ------------------------- */

/** Right edge of the word-label column; everything else hangs off it. */
export const GRID = {
  label: 1455,
  colX: [1477, 1595, 1713],    // three 92-wide vector columns
  colW: 92,
  row0: 270,
  pitch: 19,
  glyph: 15,                   // bar height
};

const Y = {
  head: 158,
  sub: 182,
  rule: 203,
  s1label: 231,
  s1form: 249,
  s1row: 270,
  flow1: [380, 410],
  s2label: 428,
  s2dots: 449,
  s2cell: 460,
  s2read: 666,                 // clear of the grid, not sitting on its last row
  s2note: 690,
  flow2: [708, 738],
  s3label: 756,
  s3row: 782,
  foot: 914,
  note: 940,
  note2: 964,
};

const CELL = 30;
/* Left-aligned to the first vector column, so the whole panel hangs off one
 * edge and one label column. Centring the grid instead put its row labels
 * 96 px right of every other row label on the page, which reads as two
 * drawings that happen to share a margin. */
const MAT_X = GRID.colX[0];

const C = {
  q: PALETTE.cyan,
  k: PALETTE.teal,
  v: PALETTE.gold,
};

/**
 * @param p      Panel
 * @param trace  an attention trace from transformer.js
 * @param S      stage opacities and the row build:
 *               { head, qkv, matrix, rows, read, out, delta, foot }
 */
export function drawAttentionDiagram(p, {
  trace, words, colors, focus = -1, focusAmt = 1, S = {}, title = 'self-attention',
} = {}) {
  const n = trace.n;
  /* How lit a row is. Dimming the other five has to *fade*, not snap, or
   * the spotlight beat lands as a cut in the middle of a continuous take. */
  const lit = (i) => (focus < 0 || focus === i ? 1 : 1 - 0.62 * focusAmt);
  const head = S.head ?? 1;
  const qkv = S.qkv ?? 1;
  const mat = S.matrix ?? 1;
  const rows = S.rows ?? n;
  const read = S.read ?? 1;
  const out = S.out ?? 1;
  const del = S.delta ?? 1;
  const foot = S.foot ?? 1;

  /* ----------------------------- header ----------------------------- */
  p.caps(title, COL.x, Y.head, { size: 16, tracking: 0.34, color: INK(0.74), alpha: head, glow: 0.7 });
  p.text('every token reads from every token', COL.x, Y.sub,
    { size: 14, color: INK(0.38), alpha: head });
  p.rule(COL.x, Y.rule, COL.w, { alpha: head });

  /* --------------------- stage 1: q, k and v --------------------- */
  if (qkv > 0.004) {
    const heads = [['query', C.q, 'Wq · x'], ['key', C.k, 'Wk · x'], ['value', C.v, 'Wv · x']];
    for (let c = 0; c < 3; c++) {
      const cx = GRID.colX[c] + GRID.colW / 2;
      p.caps(heads[c][0], cx, Y.s1label,
        { size: 12, tracking: 0.24, align: 'center', color: rgba(heads[c][1], 0.72), alpha: qkv });
      p.text(heads[c][2], cx, Y.s1form,
        { size: 13, align: 'center', color: rgba(heads[c][1], 0.42), alpha: qkv });
    }
    p.caps('for each', GRID.label, Y.s1label,
      { size: 11, tracking: 0.22, align: 'right', color: INK(0.3), alpha: qkv });

    for (let i = 0; i < n; i++) {
      const y = Y.s1row + i * GRID.pitch;
      p.text(words[i], GRID.label, y - GRID.glyph * 0.18,
        { size: 15, align: 'right', color: colors[i], alpha: qkv * lit(i) });
      p.vector(GRID.colX[0], y, GRID.colW, GRID.glyph, trace.Q, 3,
        { offset: i * 3, scale: SCALES.qk, color: rgba(C.q, 0.85), alpha: qkv * lit(i) });
      p.vector(GRID.colX[1], y, GRID.colW, GRID.glyph, trace.K, 3,
        { offset: i * 3, scale: SCALES.qk, color: rgba(C.k, 0.85), alpha: qkv * lit(i) });
      p.vector(GRID.colX[2], y, GRID.colW, GRID.glyph, trace.V, 3,
        { offset: i * 3, scale: SCALES.vec, color: rgba(C.v, 0.85), alpha: qkv * lit(i) });
    }
  }

  p.flow(COL.x + 22, Y.flow1[0], Y.flow1[1], {
    alpha: Math.min(qkv, mat), label: 'q · kᵀ / √d  →  softmax',
  });

  /* ------------------- stage 2: the N x N matrix ------------------- */
  if (mat > 0.004) {
    p.caps('attention weights', COL.x, Y.s2label,
      { size: 12, tracking: 0.24, color: INK(0.5), alpha: mat });
    p.text(`${n} × ${n}`, COL.x + COL.w, Y.s2label,
      { size: 12, align: 'right', color: INK(0.3), alpha: mat });

    // Column markers: a dot in each token's own colour, because the words
    // themselves will not fit at a 33 px pitch and a legend would be worse.
    for (let j = 0; j < n; j++) {
      p.swatch(MAT_X + j * CELL + CELL / 2, Y.s2dots + 2, 4, colors[j], mat * 0.8);
    }

    for (let i = 0; i < n; i++) {
      const rowIn = clamp(rows - i);
      const y = Y.s2cell + i * CELL + CELL / 2;
      p.text(words[i], GRID.label, y,
        { size: 15, align: 'right', color: colors[i], alpha: mat * rowIn * lit(i) });
    }

    p.matrix(MAT_X, Y.s2cell, CELL, n, (i, j) => trace.A[i * n + j], {
      alpha: mat,
      maxWeight: 1,
      cellAlpha: (i, j) => clamp(rows - i) * lit(i)
        * smootherstep(-0.2, 0.25, rows - i - (j / n) * 0.55),
    });

    // The mask, named where it can be seen: the empty upper triangle.
    p.text('the empty half is the mask — no token sees ahead', COL.x, Y.s2note,
      { size: 12, color: INK(0.26), alpha: mat * clamp(rows - 0.5) });
    p.text('each row sums to 1', COL.x + COL.w, Y.s2note,
      { size: 12, align: 'right', color: INK(0.26), alpha: mat * clamp(rows - 4) });

    /* The one place the panel shows actual digits. One row, the row the
     * film is talking about, where there is room to read them. */
    if (read > 0.004 && focus >= 0) {
      p.text(`${words[focus]} reads`, GRID.label, Y.s2read,
        { size: 14, align: 'right', color: colors[focus], alpha: mat * read });
      for (let j = 0; j < n; j++) {
        const w = trace.A[focus * n + j];
        p.text(w.toFixed(2), MAT_X + j * CELL + CELL / 2, Y.s2read,
          { size: 12, align: 'center', alpha: mat * read * (0.3 + 0.7 * clamp(w * 3)),
            color: w > 0.2 ? colors[j] : INK(0.4) });
      }
    }
  }

  p.flow(COL.x + 22, Y.flow2[0], Y.flow2[1], {
    alpha: Math.min(mat, out), label: 'A · v',
  });

  /* ------------- stage 3: output, position, displacement ------------- */
  if (out > 0.004) {
    const titles = [
      ['A · v', INK(0.62), out],
      ['x', INK(0.44), out],
      ['Δx = A · v − x', INK(0.62), del],
    ];
    for (let c = 0; c < 3; c++) {
      p.caps(titles[c][0], GRID.colX[c] + GRID.colW / 2, Y.s3label, {
        size: 12, tracking: 0.18, align: 'center', upper: false,
        color: titles[c][1], alpha: titles[c][2],
      });
    }
    p.caps('per token', GRID.label, Y.s3label,
      { size: 11, tracking: 0.22, align: 'right', color: INK(0.3), alpha: out });

    for (let i = 0; i < n; i++) {
      const y = Y.s3row + i * GRID.pitch;
      p.text(words[i], GRID.label, y - GRID.glyph * 0.18,
        { size: 15, align: 'right', color: colors[i], alpha: out * lit(i) });
      p.vector(GRID.colX[0], y, GRID.colW, GRID.glyph, trace.ctx, 3,
        { offset: i * 3, scale: SCALES.vec, color: INK(0.66), alpha: out * lit(i) });
      p.vector(GRID.colX[1], y, GRID.colW, GRID.glyph, trace.x, 3,
        { offset: i * 3, scale: SCALES.vec, color: INK(0.46), alpha: out * lit(i) });
      p.vector(GRID.colX[2], y, GRID.colW, GRID.glyph, trace.delta, 3,
        { offset: i * 3, scale: SCALES.delta, color: colors[i], alpha: del * lit(i), glow: 0.9 });
    }
    p.brace(GRID.colX[2] + GRID.colW + 14, Y.s3row - GRID.glyph * 0.6,
      Y.s3row + (n - 1) * GRID.pitch + GRID.glyph * 0.6, { alpha: del, arm: 8, flip: true });
  }

  /* ------------------------- the residual ------------------------- */
  p.text('x  ←  x + Δx', COL.x, Y.foot,
    { size: 20, color: INK(0.82), alpha: foot, glow: 0.5 });
  p.text('the displacement is added to where the token already was',
    COL.x, Y.note, { size: 13, color: INK(0.34), alpha: foot });
  /* The one part of the block the space fakes, admitted here rather than
   * left for someone to notice. See the comment on the tether in
   * scene4-attention.js. */
  p.text('LayerNorm — held to scale here by a spring, not normalised',
    COL.x, Y.note2, { size: 13, color: INK(0.26), alpha: foot });
}

