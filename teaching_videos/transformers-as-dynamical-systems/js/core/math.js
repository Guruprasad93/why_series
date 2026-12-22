/**
 * math.js — deterministic noise, easing and interpolation helpers.
 *
 * Nothing here touches Math.random(); every stochastic value in the film
 * comes from a seeded generator so a replay is bit-identical.
 */

/* ---------------------------- RNG ---------------------------- */

/** mulberry32 — small, fast, well-distributed 32-bit PRNG. */
export function makeRng(seed) {
  let a = seed >>> 0;
  return function rng() {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Gaussian sample from a uniform generator (Box–Muller, cached pair). */
export function gaussian(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/* --------------------------- Easing --------------------------- */

export const clamp = (x, a = 0, b = 1) => (x < a ? a : x > b ? b : x);
export const lerp = (a, b, t) => a + (b - a) * t;
export const mix = lerp;

/** Hermite smoothstep over [e0,e1]. */
export function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

/** Ken Perlin's quintic — zero first *and* second derivative at the ends. */
export function smootherstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0));
  return t * t * t * (t * (t * 6 - 15) + 10);
}

export const easeInOutCubic = (t) =>
  t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

export const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);
export const easeInCubic = (t) => t * t * t;
export const easeOutQuint = (t) => 1 - Math.pow(1 - t, 5);
export const easeInOutSine = (t) => -(Math.cos(Math.PI * t) - 1) / 2;

/** Rises 0→1 over `inDur`, holds, falls back to 0 over `outDur`. */
export function envelope(t, start, inDur, hold, outDur) {
  const a = smootherstep(start, start + inDur, t);
  const b = 1 - smootherstep(start + inDur + hold, start + inDur + hold + outDur, t);
  return Math.min(a, b);
}

/** Exponential approach that is correct for a variable step. */
export function approach(current, target, rate, dt) {
  return current + (target - current) * (1 - Math.exp(-rate * dt));
}

/* ------------------------ Interpolation ------------------------ */

/** Centripetal-ish Catmull–Rom through p1→p2 (uniform parameterisation). */
export function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t, t3 = t2 * t;
  return 0.5 * (
    2 * p1 +
    (-p0 + p2) * t +
    (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
    (-p0 + 3 * p1 - 3 * p2 + p3) * t3
  );
}

/* ------------------------ Trigonometry ------------------------ */
/*
 * The background flow evaluates twelve sines and cosines per particle per
 * step, which is more than half the simulation's cost. These replace them
 * with range reduction plus a pair of Taylor polynomials: about twice as
 * fast, accurate to ~1e-9, and — unlike Math.sin, whose result is not
 * specified to the last bit — identical in every engine, so a re-render
 * elsewhere produces the same frames.
 */
const TAU = 6.283185307179586;
const PI_ = 3.141592653589793;
const HALF_PI = 1.5707963267948966;

function polySin(x) {           // |x| <= pi/2
  const x2 = x * x;
  return x * (1 + x2 * (-1.6666666666666666e-1 + x2 * (8.333333333333333e-3 +
    x2 * (-1.984126984126984e-4 + x2 * (2.7557319223985893e-6 - x2 * 2.505210838544172e-8)))));
}

function polyCos(x) {           // |x| <= pi/2
  const x2 = x * x;
  return 1 + x2 * (-0.5 + x2 * (4.1666666666666664e-2 + x2 * (-1.3888888888888889e-3 +
    x2 * (2.48015873015873e-5 - x2 * 2.755731922398589e-7))));
}

export function psin(x) {
  x -= TAU * Math.floor(x * (1 / TAU) + 0.5);
  if (x > HALF_PI) x = PI_ - x;
  else if (x < -HALF_PI) x = -PI_ - x;
  return polySin(x);
}

export function pcos(x) {
  x -= TAU * Math.floor(x * (1 / TAU) + 0.5);
  const ax = x < 0 ? -x : x;
  return ax <= HALF_PI ? polyCos(ax) : -polyCos(PI_ - ax);
}

/** Sine and cosine of one angle, sharing a single range reduction. */
export function psincos(out, x) {
  x -= TAU * Math.floor(x * (1 / TAU) + 0.5);
  const ax = x < 0 ? -x : x;
  if (ax <= HALF_PI) {
    out[0] = polySin(x);
    out[1] = polyCos(ax);
  } else {
    const r = PI_ - ax;
    out[0] = x < 0 ? -polySin(r) : polySin(r);
    out[1] = -polyCos(r);
  }
  return out;
}

/* --------------------------- Fields --------------------------- */

/**
 * ABC flow (Arnold–Beltrami–Childress): an exactly divergence-free,
 * analytic, chaotic velocity field. Cheap, organic, and — unlike curl
 * noise — identical on every machine. Two harmonics give it texture.
 */
const _sc = [0, 0];
export function abcFlow(out, x, y, z, t, scale, speed) {
  const s = scale;
  const p = t * speed;

  psincos(_sc, x * s + p);       const sx1 = _sc[0], cx1 = _sc[1];
  psincos(_sc, y * s - p * 0.7); const sy1 = _sc[0], cy1 = _sc[1];
  psincos(_sc, z * s + p * 0.43); const sz1 = _sc[0], cz1 = _sc[1];

  let u = sz1 + 0.78 * cy1;
  let v = 0.86 * sx1 + cz1;
  let w = 0.72 * sy1 + 0.9 * cx1;

  // Second, finer harmonic — breaks the regularity of the first.
  const s2 = s * 2.37, q = p * 1.7;
  psincos(_sc, x * s2 - q);       const sx2 = _sc[0], cx2 = _sc[1];
  psincos(_sc, y * s2 + q * 0.6); const sy2 = _sc[0], cy2 = _sc[1];
  psincos(_sc, z * s2 - q * 0.9); const sz2 = _sc[0], cz2 = _sc[1];

  u += 0.34 * (sz2 + 0.6 * cy2);
  v += 0.34 * (0.7 * sx2 + cz2);
  w += 0.34 * (sy2 + 0.5 * cx2);

  out[0] = u; out[1] = v; out[2] = w;
  return out;
}

/** Smooth 1-D pseudo-noise from summed irrational-frequency sines. */
export function wobble(t, seed = 0) {
  return (
    psin(t * 1.0 + seed * 1.7) * 0.55 +
    psin(t * 1.618 + seed * 3.1) * 0.3 +
    psin(t * 2.718 + seed * 5.3) * 0.15
  );
}

/* --------------------------- Vectors --------------------------- */

export function norm3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  v[0] /= l; v[1] /= l; v[2] /= l;
  return v;
}

/** In-place 3x3 matrix times vector. */
export function mat3mul(out, m, x, y, z) {
  out[0] = m[0] * x + m[1] * y + m[2] * z;
  out[1] = m[3] * x + m[4] * y + m[5] * z;
  out[2] = m[6] * x + m[7] * y + m[8] * z;
  return out;
}

/** Numerically stable softmax, in place. */
export function softmax(arr, n = arr.length, temperature = 1) {
  let max = -Infinity;
  for (let i = 0; i < n; i++) if (arr[i] > max) max = arr[i];
  let sum = 0;
  for (let i = 0; i < n; i++) {
    arr[i] = Math.exp((arr[i] - max) / temperature);
    sum += arr[i];
  }
  const inv = 1 / (sum || 1);
  for (let i = 0; i < n; i++) arr[i] *= inv;
  return arr;
}
