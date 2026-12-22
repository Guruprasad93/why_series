/**
 * layer-path.js — where each token was after each operation.
 *
 * The live trails show motion at the scale of a frame, which during the
 * alternation is the wrong scale: a layer takes five seconds, and what the
 * viewer needs to see is not the wobble inside one but the step from one
 * to the next. So this keeps a second record at the scale of the
 * computation — one position per token per operation — and draws it as a
 * polyline whose legs are coloured by *which* operation made them.
 *
 * Read along one token's path, the result is the film's claim in a single
 * object: a cyan leg, then a violet leg, then a cyan leg, each one a
 * displacement that some arithmetic in the margin produced, and the whole
 * chain a trajectory through the representation space.
 *
 * Marks are keyed, so re-running a step is a no-op and the record is a
 * pure function of the clock like everything else here.
 */

const MAX_MARKS = 14;

export class LayerPath {
  constructor(n) {
    this.n = n;
    this.marks = [];
    this.lastKey = null;
  }

  reset() {
    this.marks.length = 0;
    this.lastKey = null;
  }

  get length() { return this.marks.length; }

  /**
   * Record the tokens' positions, tagged with the operation that just
   * finished. `key` makes the call idempotent within a step.
   */
  mark(world, tokens, kind, layer, key) {
    if (key === this.lastKey) return false;
    this.lastKey = key;
    const pos = new Float64Array(this.n * 3);
    for (let i = 0; i < this.n; i++) {
      const p = tokens[i] * 3;
      pos[i * 3] = world.pos[p];
      pos[i * 3 + 1] = world.pos[p + 1];
      pos[i * 3 + 2] = world.pos[p + 2];
    }
    this.marks.push({ kind, layer, pos });
    if (this.marks.length > MAX_MARKS) this.marks.shift();
    return true;
  }

  /**
   * @param lines   a DynamicLines batch, already begun
   * @param colors  linear RGB per token
   * @param attTint / mlpTint  what each leg is mixed toward
   * @param live    world + current operation, to draw the leg in progress
   */
  draw(lines, colors, {
    alpha = 1, attTint, mlpTint, mix = 0.45, node = 0.34, live = null, gate = null,
  } = {}) {
    if (!(alpha > 0.004) || this.marks.length === 0) return;
    const n = this.n;

    const legColor = (base, kind) => {
      const tint = kind === 'mlp' ? mlpTint : attTint;
      return [
        base[0] * (1 - mix) + tint[0] * mix,
        base[1] * (1 - mix) + tint[1] * mix,
        base[2] * (1 - mix) + tint[2] * mix,
      ];
    };

    for (let i = 0; i < n; i++) {
      const g = alpha * (gate ? gate(i) : 1);
      if (!(g > 0.004)) continue;
      const base = colors[i];

      for (let m = 1; m < this.marks.length; m++) {
        const a = this.marks[m - 1].pos, b = this.marks[m].pos;
        const c = legColor(base, this.marks[m].kind);
        // A touch brighter toward the newest leg, so the path has a
        // direction without the older steps fading out of the argument.
        const w = g * (0.68 + 0.32 * (m / Math.max(this.marks.length - 1, 1)));
        lines.add(a[i * 3], a[i * 3 + 1], a[i * 3 + 2],
          b[i * 3], b[i * 3 + 1], b[i * 3 + 2],
          c[0], c[1], c[2], w * 0.9, w * 1.3);
      }

      // The step in progress, from the last mark to where the token is now.
      if (live && live.op) {
        const last = this.marks[this.marks.length - 1].pos;
        const p = live.tokens[i] * 3;
        const c = legColor(base, live.op);
        lines.add(last[i * 3], last[i * 3 + 1], last[i * 3 + 2],
          live.world.pos[p], live.world.pos[p + 1], live.world.pos[p + 2],
          c[0], c[1], c[2], g * 0.6, g * 1.45);
      }

      // A small node where each operation left it.
      if (node > 0) {
        for (let m = 0; m < this.marks.length; m++) {
          const q = this.marks[m].pos;
          const c = legColor(base, this.marks[m].kind);
          const s = node;
          for (const d of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
            lines.add(q[i * 3] - d[0] * s, q[i * 3 + 1] - d[1] * s, q[i * 3 + 2] - d[2] * s,
              q[i * 3] + d[0] * s, q[i * 3 + 1] + d[1] * s, q[i * 3 + 2] + d[2] * s,
              c[0], c[1], c[2], g * 0.9, g * 0.9);
          }
        }
      }
    }
  }
}
