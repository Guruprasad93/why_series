/**
 * displacement.js — Δx, drawn on the particle it belongs to.
 *
 * This is the hinge between the panel and the space. The panel shows the
 * arithmetic that produces a displacement for each token; this draws that
 * same vector, the same numbers, starting at the token it was computed
 * for. If the two ever disagree the film is making a claim it does not
 * keep, so both read from the same trace and neither is allowed its own
 * copy of the maths.
 *
 * Drawn in the beams' grammar — dim at the tail, bright at the head —
 * because a displacement is information arriving somewhere, which is what
 * that grammar already means in this film.
 */

/**
 * @param shafts  a DynamicLines batch, already begun
 * @param arrows  an Arrows batch, already begun
 * @param delta   Float64Array(n*3), the displacement per token
 * @param colors  linear RGB triplet per token
 * @param amp     master opacity
 * @param scale   world units per unit of delta
 * @param minLen  below this the arrow is skipped — a token that is not
 *                being moved should not be decorated with a stub claiming
 *                it is. ("The" attends only to itself: its Δ is zero, and
 *                that zero is worth seeing.)
 */
export function drawDisplacement(shafts, arrows, world, tokens, delta, colors, {
  amp = 1, scale = 1, minLen = 0.45, head = 0.44, gate = null,
} = {}) {
  if (!(amp > 0.004)) return;
  const n = tokens.length;
  for (let i = 0; i < n; i++) {
    const a = amp * (gate ? gate(i) : 1);
    if (!(a > 0.004)) continue;
    const p = tokens[i] * 3;
    const dx = delta[i * 3] * scale;
    const dy = delta[i * 3 + 1] * scale;
    const dz = delta[i * 3 + 2] * scale;
    const len = Math.hypot(dx, dy, dz);
    if (len < minLen) continue;

    const px = world.pos[p], py = world.pos[p + 1], pz = world.pos[p + 2];
    // Stop the shaft short of the tip so the cone is the end of the line,
    // not a bead threaded onto it.
    const back = Math.min(head * 0.95, len * 0.4) / len;
    const c = colors[i];
    shafts.add(px, py, pz,
      px + dx * (1 - back), py + dy * (1 - back), pz + dz * (1 - back),
      c[0], c[1], c[2], a * 0.34, a * 1.25);
    arrows.add(px + dx, py + dy, pz + dz, dx / len, dy / len, dz / len,
      head, c[0], c[1], c[2], a * 1.3);
  }
}
