/**
 * transformer.js — the actual mechanics the film is about.
 *
 * Attention is computed as a real scaled dot-product over the token
 * particles' live 3-D positions, and the MLP is a real two-layer map with
 * a nonlinearity. The matrices are small and seeded rather than trained,
 * but the *shape* of both computations is honest: attention mixes across
 * tokens, the MLP acts on each token alone.
 *
 * Both operations also expose a *trace* — every intermediate, kept in
 * reusable buffers — because the film draws the computation beside the
 * motion it causes, and the two must be the same numbers or the whole
 * exercise is a lie.
 */

import { makeRng, gaussian, softmax } from './math.js';

const D = 3;          // the three dimensions we can draw
const H = 8;          // MLP hidden width

export { D as DIM, H as HIDDEN };

/** Fixed "weights". Seeded so every replay produces the same field. */
function makeWeights(seed) {
  const rng = makeRng(seed);
  const rand = (n, s) => {
    const a = new Float64Array(n);
    for (let i = 0; i < n; i++) a[i] = gaussian(rng) * s;
    return a;
  };
  /* Same number of draws as rand(D*D, s), so the weights that follow are
   * unaffected by how this one is built. */
  const nearIdentity = (s) => {
    const a = new Float64Array(D * D);
    for (let i = 0; i < D; i++) {
      for (let j = 0; j < D; j++) a[i * D + j] = (i === j ? 1 : 0) + gaussian(rng) * s;
    }
    return a;
  };
  return {
    Wq: rand(D * D, 0.85),
    Wk: rand(D * D, 0.85),
    /*
     * The value projection is deliberately close to the identity.
     *
     * With Wv ~ I the value of a token is essentially *where it is*, and
     * because each attention row sums to one,
     *
     *     sum_j A_ij v_j  -  x_i   =   sum_j A_ij (x_j - x_i)
     *
     * — the attention output, minus where you started, is a weighted
     * average of the displacements toward everything you attend to. That
     * identity is the whole metaphor: it is why the film can say attention
     * *is* an inter-particle interaction rather than merely resembles one.
     * Pull Wv away from the identity and the panel still reads, but the
     * arrows in the space stop meaning what the panel says they mean.
     */
    Wv: nearIdentity(0.12),
    W1: rand(H * D, 0.95),
    b1: rand(H, 0.35),
    W2: rand(D * H, 0.62),
  };
}

/**
 * One set of weights per layer.
 *
 * This is not a flourish: a block that reuses the same W everywhere applies
 * the same displacement to the same token every time, so the stack becomes
 * a steady drift and the tokens' positions *relative to each other* never
 * change. That is not what a transformer does, and it is not what the film
 * should show. Different weights per layer is the actual reason a real
 * stack rearranges a sentence rather than translating it.
 *
 * Layer 0 is generated first and from the original seed, so everything
 * before the alternation is unchanged.
 */
const LAYERS = 6;
const LAYER_WEIGHTS = [];
for (let l = 0; l < LAYERS; l++) LAYER_WEIGHTS.push(makeWeights(31415926 + l * 7919));

/** The layer-0 weights, which most of the film uses. */
export const WEIGHTS = LAYER_WEIGHTS[0];

export function weightsAt(layer = 0) {
  return LAYER_WEIGHTS[((layer % LAYERS) + LAYERS) % LAYERS];
}

/**
 * A hand-set bias on top of the learned scores.
 *
 * Real attention heads are messy; a film needs one legible story. These
 * biases nudge the pattern toward the reading a narrator will describe —
 * "sat" looking back at "cat", "mat" looking back at "the" — without
 * replacing the computation, which still runs on the live positions.
 */
export const BIAS = [
  //        The    cat    sat     on    the    mat     (keys)
  /* The */ [0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
  /* cat */ [1.1, 0.8, 0.0, 0.0, 0.0, 0.0],
  /* sat */ [0.2, 2.1, 0.5, 0.0, 0.0, 0.0],
  /* on  */ [0.0, 0.5, 1.7, 0.4, 0.0, 0.0],
  /* the */ [0.1, 0.3, 0.6, 1.3, 0.3, 0.0],
  /* mat */ [0.0, 1.6, 1.1, 0.9, 1.4, 0.4],
];

/**
 * A different job for each layer.
 *
 * Successive layers of a real model attend to different things — a local
 * window, the first token, the verb, themselves — and that is what makes
 * the representation rearrange rather than merely drift. These are the
 * same device as BIAS above: hand-set, legible, and laid on top of a score
 * that still comes from the live positions. Layer 0 is BIAS itself, so the
 * narrated scene is untouched.
 *
 * All of them are lower-triangular because the mask is, and the panel
 * draws whichever one is running, so the change is visible rather than
 * asserted.
 */
export const LAYER_BIAS = [
  BIAS,
  /* 1 — the token just before you: a local window */ [
    [1.6, 0.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, 0.3, 0.0, 0.0, 0.0, 0.0],
    [0.1, 2.0, 0.3, 0.0, 0.0, 0.0],
    [0.1, 0.1, 2.0, 0.3, 0.0, 0.0],
    [0.1, 0.1, 0.1, 2.0, 0.3, 0.0],
    [0.1, 0.1, 0.1, 0.1, 2.0, 0.3],
  ],
  /* 2 — the first token: the attention sink every decoder grows */ [
    [1.6, 0.0, 0.0, 0.0, 0.0, 0.0],
    [2.1, 0.4, 0.0, 0.0, 0.0, 0.0],
    [2.1, 0.3, 0.4, 0.0, 0.0, 0.0],
    [2.1, 0.2, 0.3, 0.4, 0.0, 0.0],
    [2.1, 0.2, 0.2, 0.3, 0.4, 0.0],
    [2.1, 0.2, 0.2, 0.2, 0.3, 0.4],
  ],
  /* 3 — the verb */ [
    [1.4, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.6, 0.9, 0.0, 0.0, 0.0, 0.0],
    [0.3, 1.0, 0.8, 0.0, 0.0, 0.0],
    [0.1, 0.3, 2.2, 0.4, 0.0, 0.0],
    [0.1, 0.2, 2.0, 0.5, 0.3, 0.0],
    [0.1, 0.4, 2.1, 0.6, 0.4, 0.3],
  ],
  /* 4 — yourself: attention nearly idles and the MLP does the work */ [
    [1.6, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.2, 1.9, 0.0, 0.0, 0.0, 0.0],
    [0.2, 0.2, 1.9, 0.0, 0.0, 0.0],
    [0.2, 0.2, 0.2, 1.9, 0.0, 0.0],
    [0.2, 0.2, 0.2, 0.2, 1.9, 0.0],
    [0.2, 0.2, 0.2, 0.2, 0.2, 1.9],
  ],
  /* 5 — the nouns */ [
    [1.4, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.4, 1.3, 0.0, 0.0, 0.0, 0.0],
    [0.2, 1.6, 0.5, 0.0, 0.0, 0.0],
    [0.2, 1.5, 0.5, 0.4, 0.0, 0.0],
    [0.2, 1.5, 0.4, 0.4, 0.4, 0.0],
    [0.2, 1.8, 0.5, 0.4, 0.5, 1.0],
  ],
];

/** What this layer attends to, for the panel to print. */
export const LAYER_JOB = [
  'the noun it belongs to',
  'the token just before it',
  'the first token',
  'the verb',
  'itself',
  'the nouns',
];

export function biasAt(layer = 0) {
  return LAYER_BIAS[((layer % LAYER_BIAS.length) + LAYER_BIAS.length) % LAYER_BIAS.length];
}

const CAUSAL_MASK = -14;   // a decoder cannot look forward

/** Positions are metres-ish; q and k want to live near unit scale. */
const QK_INPUT_SCALE = 0.1;

/* ------------------------------------------------------------------ *
 * Attention
 * ------------------------------------------------------------------ */

/**
 * Reusable storage for every intermediate of one attention step.
 *
 *   x      n x 3   the token positions it was computed from
 *   Q,K,V  n x 3   the three projections
 *   S      n x n   scores, after the bias and the causal mask
 *   A      n x n   row-wise softmax of S — the weights
 *   ctx    n x 3   sum_j A_ij v_j, the attention output
 *   delta  n x 3   ctx - x, scaled: what gets added to the position
 */
export function makeAttentionTrace(n) {
  return {
    n,
    x: new Float64Array(n * D),
    Q: new Float64Array(n * D),
    K: new Float64Array(n * D),
    V: new Float64Array(n * D),
    S: new Float64Array(n * n),
    A: new Float64Array(n * n),
    ctx: new Float64Array(n * D),
    delta: new Float64Array(n * D),
    _row: new Float64Array(n),
  };
}

function project3(M, x, y, z, dst, o) {
  dst[o] = M[0] * x + M[1] * y + M[2] * z;
  dst[o + 1] = M[3] * x + M[4] * y + M[5] * z;
  dst[o + 2] = M[6] * x + M[7] * y + M[8] * z;
}

/**
 * One full attention step over the live token positions, with every
 * intermediate written into `tr`.
 *
 * @param deltaScale  how much of (ctx - x) counts as this layer's
 *                    displacement. 1 would teleport each token onto the
 *                    weighted mean of what it attends to in a single
 *                    layer; a real block moves a short way and leaves the
 *                    rest to the layers after it.
 */
export function attentionTrace(tr, world, tokens, {
  temperature = 1, biasScale = 1, causal = true, deltaScale = 1, layer = 0,
} = {}) {
  const n = tr.n;
  const { Wq, Wk, Wv } = weightsAt(layer);
  const bias = biasAt(layer);
  tr.layer = layer;
  const scale = 1 / Math.sqrt(D);
  const row = tr._row;

  for (let i = 0; i < n; i++) {
    const p = tokens[i] * 3;
    const x = world.pos[p], y = world.pos[p + 1], z = world.pos[p + 2];
    tr.x[i * D] = x; tr.x[i * D + 1] = y; tr.x[i * D + 2] = z;
    project3(Wq, x * QK_INPUT_SCALE, y * QK_INPUT_SCALE, z * QK_INPUT_SCALE, tr.Q, i * D);
    project3(Wk, x * QK_INPUT_SCALE, y * QK_INPUT_SCALE, z * QK_INPUT_SCALE, tr.K, i * D);
    project3(Wv, x, y, z, tr.V, i * D);
  }

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let s = (tr.Q[i * D] * tr.K[j * D]
             + tr.Q[i * D + 1] * tr.K[j * D + 1]
             + tr.Q[i * D + 2] * tr.K[j * D + 2]) * scale;
      s += bias[i][j] * biasScale;
      if (causal && j > i) s += CAUSAL_MASK;
      tr.S[i * n + j] = s;
      row[j] = s;
    }
    softmax(row, n, temperature);
    for (let j = 0; j < n; j++) tr.A[i * n + j] = row[j];
  }

  for (let i = 0; i < n; i++) {
    let cx = 0, cy = 0, cz = 0;
    for (let j = 0; j < n; j++) {
      const a = tr.A[i * n + j];
      cx += a * tr.V[j * D];
      cy += a * tr.V[j * D + 1];
      cz += a * tr.V[j * D + 2];
    }
    tr.ctx[i * D] = cx; tr.ctx[i * D + 1] = cy; tr.ctx[i * D + 2] = cz;
    tr.delta[i * D] = (cx - tr.x[i * D]) * deltaScale;
    tr.delta[i * D + 1] = (cy - tr.x[i * D + 1]) * deltaScale;
    tr.delta[i * D + 2] = (cz - tr.x[i * D + 2]) * deltaScale;
  }
  return tr;
}

let _sharedTrace = null;

/**
 * Scaled dot-product attention over token particle positions.
 * @param out  Float64Array(n*n) — row i is the distribution token i reads with
 * @returns out
 */
export function attention(out, world, tokens, opts = {}) {
  const n = tokens.length;
  if (!_sharedTrace || _sharedTrace.n !== n) _sharedTrace = makeAttentionTrace(n);
  attentionTrace(_sharedTrace, world, tokens, opts);
  out.set(_sharedTrace.A.subarray(0, n * n));
  return out;
}

/** Value projection of token j, written into `out`. */
export function valueOf(out, world, j, layer = 0) {
  const { Wv } = weightsAt(layer);
  const i3 = j * 3;
  project3(Wv, world.pos[i3], world.pos[i3 + 1], world.pos[i3 + 2], out, 0);
  return out;
}

/* ------------------------------------------------------------------ *
 * The MLP
 * ------------------------------------------------------------------ */

/**
 * The MLP as a vector field: one rule, applied to every position
 * independently, whose output depends on where you are.
 *
 *     f(x) = W2 · tanh(W1 x + b)
 */
const _h = new Float64Array(H);
export function mlpField(out, x, y, z, { inScale = 0.055, outScale = 10.5, layer = 0 } = {}) {
  const { W1, b1, W2 } = weightsAt(layer);
  const xs = x * inScale, ys = y * inScale, zs = z * inScale;
  for (let i = 0; i < H; i++) {
    _h[i] = Math.tanh(W1[i * D] * xs + W1[i * D + 1] * ys + W1[i * D + 2] * zs + b1[i]);
  }
  let ox = 0, oy = 0, oz = 0;
  for (let i = 0; i < H; i++) {
    ox += W2[i] * _h[i];
    oy += W2[H + i] * _h[i];
    oz += W2[2 * H + i] * _h[i];
  }
  out[0] = ox * outScale;
  out[1] = oy * outScale;
  out[2] = oz * outScale;
  return out;
}

/** Reusable storage for the same map, with its middle kept. */
export function makeMlpTrace(n) {
  return {
    n,
    x: new Float64Array(n * D),
    pre: new Float64Array(n * H),      // W1 x + b, before the nonlinearity
    h: new Float64Array(n * H),        // tanh of it — the wide representation
    delta: new Float64Array(n * D),    // W2 h — what gets added to the position
  };
}

/**
 * The MLP on one token, every intermediate kept.
 *
 * Note what this signature cannot express: there is no way to pass it a
 * second token. That is the point the film is making about an MLP, and it
 * is enforced here by the shape of the function rather than asserted in a
 * caption.
 */
export function mlpTraceOne(tr, i, x, y, z, { inScale = 0.055, outScale = 10.5, layer = 0 } = {}) {
  const { W1, b1, W2 } = weightsAt(layer);
  const xs = x * inScale, ys = y * inScale, zs = z * inScale;
  tr.x[i * D] = x; tr.x[i * D + 1] = y; tr.x[i * D + 2] = z;
  for (let k = 0; k < H; k++) {
    const p = W1[k * D] * xs + W1[k * D + 1] * ys + W1[k * D + 2] * zs + b1[k];
    tr.pre[i * H + k] = p;
    tr.h[i * H + k] = Math.tanh(p);
  }
  let ox = 0, oy = 0, oz = 0;
  for (let k = 0; k < H; k++) {
    const hv = tr.h[i * H + k];
    ox += W2[k] * hv;
    oy += W2[H + k] * hv;
    oz += W2[2 * H + k] * hv;
  }
  tr.delta[i * D] = ox * outScale;
  tr.delta[i * D + 1] = oy * outScale;
  tr.delta[i * D + 2] = oz * outScale;
  return tr;
}

/** The same, over a list of token particles. */
export function mlpTrace(tr, world, tokens, opts) {
  tr.layer = opts?.layer ?? 0;
  for (let i = 0; i < tr.n; i++) {
    const p = tokens[i] * 3;
    mlpTraceOne(tr, i, world.pos[p], world.pos[p + 1], world.pos[p + 2], opts);
  }
  return tr;
}

/**
 * The "simpler architecture" of scene 6: a handful of components with a
 * single fixed circulant mixing rule and one shared radial field. Far less
 * machinery, qualitatively similar motion — which is the whole point.
 */
export function simpleMix(out, positions, n, strength) {
  // Each component is pulled toward a weighted blend of itself and its
  // neighbours on a ring: one rule, no per-pair parameters.
  for (let i = 0; i < n; i++) {
    const a = ((i - 1) + n) % n, b = (i + 1) % n;
    for (let c = 0; c < 3; c++) {
      const mixed = 0.5 * positions[i * 3 + c] + 0.25 * positions[a * 3 + c] + 0.25 * positions[b * 3 + c];
      out[i * 3 + c] = (mixed - positions[i * 3 + c]) * strength;
    }
  }
  return out;
}
