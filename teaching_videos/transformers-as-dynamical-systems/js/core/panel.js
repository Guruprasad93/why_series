/**
 * panel.js — the instrument panel in the right margin.
 *
 * Scenes 4 and 5 make a claim about what attention and an MLP *are*, and
 * the claim is only worth anything if the arithmetic is on screen next to
 * the motion it causes. This is where that arithmetic is drawn.
 *
 * It is a 2-D canvas rather than geometry in the scene, for three reasons:
 * the content is type, grids and bars, which is what a 2-D context is for;
 * the numbers change every frame, so nothing could be cached as a texture
 * anyway; and it should *not* be touched by the bloom chain — the panel is
 * a reading of the space, not a thing inside it, and keeping it unglowed
 * is what says so.
 *
 * Everything is authored in 1920x1080 stage pixels, the same coordinate
 * system as the typography, so a cue and a panel row can be aligned by eye
 * in the source and stay aligned in the export.
 */

import { RENDER, PALETTE } from './config.js';
import { clamp } from './math.js';

const FONT = '"Inter", "Helvetica Neue", "Segoe UI", system-ui, sans-serif';

/** sRGB hex (as in PALETTE) -> a canvas colour string at alpha a. */
export function rgba(hex, a = 1) {
  return `rgba(${(hex >> 16) & 255}, ${(hex >> 8) & 255}, ${hex & 255}, ${a})`;
}

export const INK = (a) => `rgba(216, 232, 255, ${a})`;

/**
 * The value that fills half a bar's height, by what the bar is showing.
 *
 * Shared by all three diagrams on purpose. Attention displaces a token by
 * about 1.5 units on average here and the MLP by about 4; if each diagram
 * picked a scale that made its own bars look lively, the alternation panel
 * would put them side by side and silently imply they were comparable. One
 * scale, measured against what the system actually produces, is the only
 * version of this panel that is not quietly lying.
 *
 *   qk      q and k, projected from positions scaled to near unit length
 *   vec     anything that lives where the tokens live: v, A·v, x
 *   delta   a displacement from either operation
 *   unit    tanh, which cannot leave (-1, 1)
 */
export const SCALES = { qk: 3.0, vec: 15, delta: 10, unit: 1 };

/** The column the panel occupies, and the gutter rule that opens it. */
export const COL = {
  rule: 1270,          // the hairline that separates panel from space
  x: 1300,             // content left edge
  w: 556,              // content width
  top: 128,
  bottom: 980,
  scrim: [1145, 1268], // where the render is dimmed out under the panel
};

export class Panel {
  constructor(canvas) {
    this.canvas = canvas;
    this.canvas.width = RENDER.width;
    this.canvas.height = RENDER.height;
    this.g = canvas.getContext('2d');
    this.dirty = false;
  }

  /** Called once per rendered frame, before the active scene draws. */
  clear() {
    if (this.dirty) {
      this.g.setTransform(1, 0, 0, 1, 0, 0);
      this.g.clearRect(0, 0, RENDER.width, RENDER.height);
      this.dirty = false;
    }
  }

  /**
   * Open a drawing pass at a given master opacity.
   * @returns false when the panel is invisible, so a caller can skip its
   *          layout work entirely rather than draw at alpha 0.
   */
  begin(alpha) {
    if (!(alpha > 0.004)) return false;
    const g = this.g;
    g.save();
    g.globalAlpha = alpha;
    g.lineCap = 'butt';
    g.lineJoin = 'miter';
    this.dirty = true;
    return true;
  }

  end() { this.g.restore(); }

  /**
   * Dim the render away under the panel.
   *
   * Without this the space's own coordinate frame runs straight through
   * the matrix — the axes are 27 units long and at these focal lengths
   * they cross the whole frame — and any bright particle that drifts right
   * competes with the type. A long horizontal gradient reads as the space
   * falling away rather than as a box drawn around the panel, which is the
   * difference between an instrument in the margin and a user interface.
   */
  scrim(alpha, depth = 0.88) {
    if (!(alpha > 0.004)) return;
    const g = this.g;
    const [x0, x1] = COL.scrim;
    const grad = g.createLinearGradient(x0, 0, x1, 0);
    grad.addColorStop(0, 'rgba(4, 6, 14, 0)');
    grad.addColorStop(1, `rgba(4, 6, 14, ${depth})`);
    g.save();
    g.globalAlpha *= alpha;
    g.fillStyle = grad;
    g.fillRect(x0, 0, x1 - x0, RENDER.height);
    g.fillStyle = `rgba(4, 6, 14, ${depth})`;
    g.fillRect(x1, 0, RENDER.width - x1, RENDER.height);
    g.restore();
  }

  /* ------------------------------------------------------------- *
   * Primitives
   * ------------------------------------------------------------- */

  /**
   * Small tracked capitals — the panel's only voice for naming a thing.
   * `grow` draws it as if it were being typed, by clipping from the left,
   * which is how a stage announces itself without a fade.
   */
  caps(text, x, y, {
    size = 13, color = INK(0.5), align = 'left', tracking = 0.3,
    alpha = 1, weight = 400, upper = true, glow = 0,
  } = {}) {
    if (!(alpha > 0.004)) return;
    const g = this.g;
    g.save();
    g.globalAlpha *= alpha;
    g.font = `${weight} ${size}px ${FONT}`;
    if ('letterSpacing' in g) g.letterSpacing = `${(size * tracking).toFixed(2)}px`;
    g.textBaseline = 'middle';
    g.textAlign = align;
    g.fillStyle = color;
    if (glow > 0) { g.shadowColor = color; g.shadowBlur = size * glow; }
    g.fillText(upper ? text.toUpperCase() : text, x, y);
    g.restore();
  }

  /** Plain text, no tracking — for formulae and read-outs. */
  text(str, x, y, { size = 15, color = INK(0.72), align = 'left', alpha = 1, weight = 300, glow = 0 } = {}) {
    if (!(alpha > 0.004)) return;
    const g = this.g;
    g.save();
    g.globalAlpha *= alpha;
    g.font = `${weight} ${size}px ${FONT}`;
    if ('letterSpacing' in g) g.letterSpacing = '0px';
    g.textBaseline = 'middle';
    g.textAlign = align;
    g.fillStyle = color;
    if (glow > 0) { g.shadowColor = color; g.shadowBlur = size * glow; }
    g.fillText(str, x, y);
    g.restore();
  }

  /** A horizontal hairline, optionally fading out at both ends. */
  rule(x, y, w, { color = INK(0.16), alpha = 1, soft = true } = {}) {
    if (!(alpha > 0.004) || w <= 0) return;
    const g = this.g;
    g.save();
    g.globalAlpha *= alpha;
    if (soft) {
      const grad = g.createLinearGradient(x, 0, x + w, 0);
      grad.addColorStop(0, 'rgba(216,232,255,0)');
      grad.addColorStop(0.08, color);
      grad.addColorStop(0.92, color);
      grad.addColorStop(1, 'rgba(216,232,255,0)');
      g.fillStyle = grad;
    } else {
      g.fillStyle = color;
    }
    g.fillRect(x, y, w, 1);
    g.restore();
  }

  /** The gutter rule, brightest where the panel's content is. */
  gutter(alpha) {
    if (!(alpha > 0.004)) return;
    const g = this.g;
    const grad = g.createLinearGradient(0, COL.top - 60, 0, COL.bottom + 60);
    grad.addColorStop(0, 'rgba(216,232,255,0)');
    grad.addColorStop(0.12, 'rgba(216,232,255,0.13)');
    grad.addColorStop(0.88, 'rgba(216,232,255,0.13)');
    grad.addColorStop(1, 'rgba(216,232,255,0)');
    g.save();
    g.globalAlpha *= alpha;
    g.fillStyle = grad;
    g.fillRect(COL.rule, COL.top - 60, 1, COL.bottom - COL.top + 120);
    g.restore();
  }

  /**
   * A vector, drawn as signed bars from a centre line.
   *
   * Digits would be unreadable at this size and would invite the viewer to
   * read rather than watch; bars are legible as *shape* in a quarter of a
   * second, which is all the time the film gives them. The numbers
   * themselves are shown once, for one row, where they can be read.
   *
   * @param values  the backing array
   * @param n       how many components to draw
   * @param offset  index of the first component
   * @param scale   value that fills half the height
   */
  vector(x, y, w, h, values, n, {
    offset = 0, scale = 1, color = INK(0.8), alpha = 1,
    baseline = 0.13, gap = 0.42, glow = 0.5, min = 1,
  } = {}) {
    if (!(alpha > 0.004) || n <= 0) return;
    const g = this.g;
    g.save();
    g.globalAlpha *= alpha;
    if (baseline > 0) {
      g.fillStyle = INK(baseline);
      g.fillRect(x, Math.round(y), w, 1);
    }
    g.fillStyle = color;
    if (glow > 0) { g.shadowColor = color; g.shadowBlur = h * glow; }
    const pitch = w / n;
    const bw = Math.max(1.5, pitch * (1 - gap));
    for (let c = 0; c < n; c++) {
      const v = clamp(values[offset + c] / scale, -1, 1);
      const len = v * (h * 0.5);
      const bx = x + c * pitch + (pitch - bw) * 0.5;
      if (Math.abs(len) < min) {
        g.fillRect(bx, Math.round(y) - (len >= 0 ? min : 0), bw, min);
      } else if (len >= 0) {
        g.fillRect(bx, y - len, bw, len);
      } else {
        g.fillRect(bx, y, bw, -len);
      }
    }
    g.restore();
  }

  /**
   * An n x n weight matrix as a grid of cells whose fill is the weight.
   *
   * @param at(i, j)  the weight
   * @param cellAlpha(i, j)  per-cell multiplier, for building row by row
   */
  matrix(x, y, cell, n, at, {
    color = PALETTE.cyan, alpha = 1, cellAlpha = null, grid = 0.1, maxWeight = 1,
  } = {}) {
    if (!(alpha > 0.004)) return;
    const g = this.g;
    g.save();
    g.globalAlpha *= alpha;
    const size = cell * n;

    // The cells.
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const ca = cellAlpha ? cellAlpha(i, j) : 1;
        if (!(ca > 0.004)) continue;
        const wgt = clamp(at(i, j) / maxWeight, 0, 1);
        const cx = x + j * cell, cy = y + i * cell;
        if (wgt > 0.004) {
          // Two coats: a flat wash, and a brighter inset so a strong cell
          // has an edge. A single flat fill reads as a printed heat map;
          // the inset keeps it in the same family as the glowing lines.
          g.fillStyle = rgba(color, 0.78 * wgt * ca);
          g.fillRect(cx + 1, cy + 1, cell - 2, cell - 2);
          if (wgt > 0.3) {
            g.fillStyle = rgba(PALETTE.ice, 0.5 * (wgt - 0.3) / 0.7 * ca);
            g.fillRect(cx + cell * 0.3, cy + cell * 0.3, cell * 0.4, cell * 0.4);
          }
        }
      }
    }

    // The grid, last, so it sits on top of the wash.
    if (grid > 0) {
      g.fillStyle = INK(grid);
      for (let k = 0; k <= n; k++) {
        g.fillRect(x, Math.round(y + k * cell), size + 1, 1);
        g.fillRect(Math.round(x + k * cell), y, 1, size + 1);
      }
    }
    g.restore();
  }

  /**
   * The connector between two stages: a short vertical stem with a head.
   * Optionally carries a word, set beside it.
   */
  flow(x, y0, y1, { alpha = 1, color = INK(0.3), label = null, labelColor = INK(0.42) } = {}) {
    if (!(alpha > 0.004)) return;
    const g = this.g;
    g.save();
    g.globalAlpha *= alpha;
    g.fillStyle = color;
    g.fillRect(Math.round(x), y0, 1, y1 - y0 - 5);
    g.beginPath();
    g.moveTo(x - 3.5, y1 - 6);
    g.lineTo(x + 3.5, y1 - 6);
    g.lineTo(x, y1);
    g.closePath();
    g.fill();
    g.restore();
    // Not capitals: these labels carry formulae, and "W1 · x + b" set as
    // "W1 · X + B" is a different statement.
    if (label) this.caps(label, x + 13, (y0 + y1) / 2 - 1,
      { size: 12, color: labelColor, tracking: 0.08, alpha, upper: false });
  }

  /** A small square marker — a column's token colour, where a word won't fit. */
  swatch(cx, cy, size, color, alpha = 1) {
    if (!(alpha > 0.004)) return;
    const g = this.g;
    g.save();
    g.globalAlpha *= alpha;
    g.fillStyle = color;
    g.shadowColor = color;
    g.shadowBlur = size * 1.6;
    g.fillRect(cx - size / 2, cy - size / 2, size, size);
    g.restore();
  }

  /** A bracket that gathers several rows into one statement. */
  brace(x, y0, y1, { alpha = 1, color = INK(0.26), arm = 7, flip = false } = {}) {
    if (!(alpha > 0.004)) return;
    const g = this.g;
    g.save();
    g.globalAlpha *= alpha;
    g.fillStyle = color;
    const s = flip ? -1 : 1;
    g.fillRect(Math.round(x), y0, 1, y1 - y0);
    g.fillRect(Math.round(x), y0, s * arm, 1);
    g.fillRect(Math.round(x), y1 - 1, s * arm, 1);
    g.restore();
  }
}

/* ------------------------------------------------------------------ *
 * Export compositing
 * ------------------------------------------------------------------ */

/** Flatten the panel onto an export context. */
Panel.prototype.drawToCanvas = function drawToCanvas(ctx2d) {
  if (!this.dirty) return;
  ctx2d.save();
  ctx2d.filter = 'none';
  ctx2d.globalAlpha = 1;
  ctx2d.drawImage(this.canvas, 0, 0, RENDER.width, RENDER.height);
  ctx2d.restore();
};
