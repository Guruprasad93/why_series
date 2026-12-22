/**
 * diagrams/alternation.js — the two operations, side by side, in turn.
 *
 * Once both mechanisms have been shown in full there is a different thing
 * to say: that they take turns, and that they write into the same place.
 * Three parallel blocks on one axis say it without a word —
 *
 *     attention   Δx        a blend of all six values
 *     MLP         Δx        this token's value alone
 *     x           the residual stream both of them add to
 *
 * — and whichever operation is running is the one that is lit.
 *
 * This exists because the honest alternative does not work: cross-fading
 * the two full diagrams every two and a half seconds is a strobe, not a
 * dissolve. Dense panels can be built once and then referred to; they
 * cannot be swapped on the beat.
 */

import { PALETTE } from '../core/config.js';
import { COL, INK, rgba, SCALES } from '../core/panel.js';
import { HIDDEN, LAYER_JOB } from '../core/transformer.js';
import { GRID } from './attention.js';

/* Row pitch and mini-cell size are the same number on purpose: the
 * miniature's rows then line up with the words beside them. */
const PITCH = 18;
const GLYPH = 16;
const NOTE_X = 1706;

/* A miniature of each operation's working, in the space left of the rows.
 * Once every layer has its own weights, *that the matrix changes* is the
 * most interesting thing on screen, and a summary that hid it would be
 * summarising the wrong part. */
const MINI_X = 1300;
const MINI_CELL = PITCH;

const Y = {
  head: 158,
  sub: 182,
  rule: 203,
  att: 248,
  attRow: 278,
  mlp: 448,
  mlpRow: 478,
  res: 648,
  resRow: 678,
  foot: 830,
  note: 856,
};

/** Dim, but never dark: the idle operation is waiting, not absent. */
const IDLE = 0.26;

function block(p, {
  yTitle, yRow, title, colHead = 'Δx', note, accent, values, scale,
  words, colors, lit, alpha, glow, mini = null,
}) {
  const n = words.length;
  p.caps(title, COL.x, yTitle, {
    size: 13, tracking: 0.26, color: rgba(accent, 0.45 + 0.45 * lit), alpha, glow: lit * 0.8,
  });
  p.caps(colHead, GRID.colX[1] + GRID.colW / 2, yTitle, {
    size: 12, tracking: 0.18, align: 'center', upper: false,
    color: INK(0.28 + 0.3 * lit), alpha,
  });
  for (let i = 0; i < n; i++) {
    const y = yRow + i * PITCH;
    p.text(words[i], GRID.label, y - GLYPH * 0.18, {
      size: 15, align: 'right', color: colors[i], alpha: alpha * (IDLE + (1 - IDLE) * lit),
    });
    p.vector(GRID.colX[1], y, GRID.colW, GLYPH, values, 3, {
      offset: i * 3, scale, color: colors[i], glow,
      alpha: alpha * (IDLE + (1 - IDLE) * lit),
    });
  }
  p.text(note, NOTE_X, yRow + ((n - 1) * PITCH) / 2, {
    size: 12, color: rgba(accent, 0.24 + 0.3 * lit), alpha,
  });

  // The working, in miniature.
  if (mini && mini.kind === 'matrix') {
    p.matrix(MINI_X, yRow - MINI_CELL * 0.5, MINI_CELL, n, mini.at, {
      alpha: alpha * (IDLE + (1 - IDLE) * lit), color: PALETTE.cyan, grid: 0.07,
    });
  } else if (mini && mini.kind === 'hidden') {
    for (let i = 0; i < n; i++) {
      p.vector(MINI_X, yRow + i * PITCH, MINI_CELL * n, GLYPH * 0.78, mini.values, HIDDEN, {
        offset: i * HIDDEN, scale: SCALES.unit, gap: 0.34, glow: 0.4,
        color: rgba(PALETTE.violet, 0.85), alpha: alpha * (IDLE + (1 - IDLE) * lit),
      });
    }
  }
}

/**
 * @param S  { head, att, mlp, res, foot } — opacities; `att` and `mlp`
 *           double as which operation is lit.
 */
export function drawAlternationDiagram(p, {
  traceA, traceM, xs, words, colors, layer = 1, S = {},
} = {}) {
  const n = words.length;
  const head = S.head ?? 1;
  const att = S.att ?? 0;
  const mlp = S.mlp ?? 0;
  const body = S.body ?? 1;
  const foot = S.foot ?? 1;

  p.caps('one layer', COL.x, Y.head, { size: 16, tracking: 0.34, color: INK(0.74), alpha: head, glow: 0.7 });
  p.text('two operations, one residual stream', COL.x, Y.sub,
    { size: 14, color: INK(0.38), alpha: head });
  // The comparison is the point of this panel, so say that it is a fair one.
  p.text('both Δx to one scale', COL.x + COL.w, Y.sub,
    { size: 12, align: 'right', color: INK(0.26), alpha: head });
  p.rule(COL.x, Y.rule, COL.w, { alpha: head });

  block(p, {
    yTitle: Y.att, yRow: Y.attRow, title: 'attention', note: 'all six values',
    accent: PALETTE.cyan, values: traceA.delta, scale: SCALES.delta,
    words, colors, lit: att, alpha: body, glow: 0.9,
    mini: { kind: 'matrix', at: (i, j) => traceA.A[i * n + j] },
  });
  // What this layer's weights happen to look for. It changes every layer,
  // which is the thing this panel exists to make visible.
  p.text(`this layer: ${LAYER_JOB[layer % LAYER_JOB.length]}`, MINI_X, Y.attRow + n * PITCH + 4,
    { size: 12, color: rgba(PALETTE.cyan, 0.26 + 0.3 * att), alpha: body });

  block(p, {
    yTitle: Y.mlp, yRow: Y.mlpRow, title: 'the MLP', note: 'its own value alone',
    accent: PALETTE.violet, values: traceM.delta, scale: SCALES.delta,
    words, colors, lit: mlp, alpha: body, glow: 0.9,
    mini: { kind: 'hidden', values: traceM.h },
  });
  p.text('a different map each layer, too', MINI_X, Y.mlpRow + n * PITCH + 4,
    { size: 12, color: rgba(PALETTE.violet, 0.26 + 0.3 * mlp), alpha: body });

  block(p, {
    yTitle: Y.res, yRow: Y.resRow, title: 'the residual stream', colHead: 'x',
    note: 'where it is now',
    accent: PALETTE.ice, values: xs, scale: SCALES.vec,
    words, colors, lit: 1, alpha: body, glow: 0.4,
  });

  p.text('x  ←  x + Δx', COL.x, Y.foot, { size: 20, color: INK(0.82), alpha: foot, glow: 0.5 });
  p.text(`layer ${layer} — and then the next one`, COL.x, Y.note,
    { size: 13, color: INK(0.34), alpha: foot });
}
