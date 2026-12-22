/**
 * camera-rig.js — one continuous camera track for the whole film.
 *
 * The camera is never cut or re-parented; it is a single Catmull–Rom
 * spline through position, look-at target and field of view, sampled by
 * absolute timeline seconds. That is what makes six scenes feel like one
 * take. A small deterministic drift is layered on top so static moments
 * still breathe.
 */

import * as THREE from '../../vendor/three.module.js';
import { CAMERA, RENDER } from './config.js';
import { catmullRom, smootherstep, clamp, wobble } from './math.js';

/* t, position, look-at, fov, and how the segment that *starts* here eases. */
const KEYS = [
  // Act I — a room, a table, a tank. The move is one long push from across
  // the room to inside the glass, decelerating the whole way, so arriving
  // among the particles feels like the end of a breath rather than a cut.
  { t:   0, pos: [ 85,  34, 560], look: [105,  56,   0], fov: 42, ease: 'smooth' },
  { t:   7, pos: [ 74,  29, 455], look: [ 96,  50,   0], fov: 41, ease: 'linear' },
  { t:  13, pos: [ 58,  22, 340], look: [ 76,  40,   0], fov: 40, ease: 'linear' },
  { t:  18, pos: [ 42,  15, 236], look: [ 52,  26,   0], fov: 39, ease: 'linear' },
  { t:  22, pos: [ 28,   9, 152], look: [ 28,  12,   0], fov: 40, ease: 'linear' },
  { t:  26, pos: [ 15,   4,  80], look: [  8,   2,   0], fov: 44, ease: 'linear' },
  { t:  29, pos: [  6,   1,  38], look: [ -2,   0,  -4], fov: 48, ease: 'linear' },
  { t:  32, pos: [  0,   0,  13], look: [ -6,   0, -10], fov: 52, ease: 'smooth' },

  // Act II — the two forces. Close for the coupling, then out through the
  // glass and level for gravity: "down" has to be down on screen.
  { t:  38, pos: [-14,   2,  30], look: [ -2,  0,   0], fov: 48, ease: 'linear' },
  { t:  45, pos: [-34,   4,  34], look: [  0,  0,   0], fov: 44, ease: 'linear' },
  { t:  52, pos: [-30,   2,  58], look: [  0, -2,   0], fov: 40, ease: 'linear' },
  { t:  60, pos: [-10,   1,  74], look: [  0, -4,   0], fov: 38, ease: 'linear' },
  { t:  68, pos: [  2,   2,  80], look: [  0, -3,   0], fov: 38, ease: 'smooth' },

  // Act III — the trajectories, and the question about them.
  { t:  78, pos: [ 14,   4,  78], look: [  0, -2,   0], fov: 38, ease: 'linear' },
  { t:  88, pos: [ 10,   7,  72], look: [  0,  0,   0], fov: 38, ease: 'linear' },
  { t:  96, pos: [  2,   8,  70], look: [  0,  0,   0], fov: 38, ease: 'smooth' },
  { t: 104, pos: [  0,   6,  66], look: [  0,  0,   0], fov: 38, ease: 'smooth' },

  // Act IV — settling into the abstract space.
  { t: 111, pos: [  1,   5,  60], look: [  0,  0,   0], fov: 38, ease: 'smooth' },
  { t: 119, pos: [ 17,   8,  50], look: [  0,  0,   0], fov: 40, ease: 'linear' },
  { t: 129, pos: [ 27,   9,  41], look: [  0,  1,   0], fov: 42, ease: 'smooth' },
  // Arrive at the panel composition before the panel does, rather than
  // still travelling while it builds: at t129 the sentence is a third of
  // the way into the right margin, and a token dissolving behind the scrim
  // is the one thing the margin must never do.
  { t: 133, pos: [ 24,   8,  42], look: [  0,  0.6, 0], fov: 44, ease: 'smooth' },

  // Acts V and VI run with the right margin open for the instrument panel,
  // so the sentence has to fit the left band of the frame. Two degrees of
  // extra fov buys about five per cent of width without restaging the shot;
  // the rest is done by CameraRig.shift, which crops rather than moves.
  { t: 137, pos: [ 11,   5,  30], look: [  0,  0,   0], fov: 40, ease: 'smooth' },
  { t: 145, pos: [ -7,   4,  25], look: [ -4.8, 0,  0], fov: 42, ease: 'smooth' },
  { t: 154, pos: [  5,   9,  32], look: [ -0.2, 0,  0], fov: 40, ease: 'smooth' },

  // Wider through the layers: the sentence spreads as it rearranges, and
  // its right-hand end is the edge nearest the panel.
  { t: 162, pos: [  0,  10,  41], look: [  2.0, 0,  0], fov: 45, ease: 'smooth' },
  // The sentence does not just drift through the layers, it rearranges,
  // so its centre of mass moves and the frame has to follow it.
  { t: 166, pos: [ -8,   9,  38], look: [ -0.6, 0,  0], fov: 45, ease: 'smooth' },
  { t: 171, pos: [-19,   6,  34], look: [  0.0, 0,  0], fov: 45, ease: 'linear' },
  { t: 179, pos: [  0,   7,  45], look: [  0,  0,   0], fov: 42, ease: 'smooth' },

  // Act VII — back away until both systems fit in one frame.
  { t: 189, pos: [  0,   9,  56], look: [  0,  0,   0], fov: 42, ease: 'smooth' },
  { t: 195, pos: [  0,   7,  60], look: [  0,  0,   0], fov: 44, ease: 'smooth' },
  { t: 202, pos: [  0,   4,  68], look: [  0,  0,   0], fov: 42, ease: 'smooth' },
  { t: 214, pos: [  0,   3,  74], look: [  0,  0,   0], fov: 40, ease: 'smooth' },
];

export class CameraRig {
  constructor(aspect = RENDER.width / RENDER.height) {
    this.camera = new THREE.PerspectiveCamera(CAMERA.fov, aspect, CAMERA.near, CAMERA.far);
    this.keys = KEYS;
    this.target = new THREE.Vector3();
    this._p = new THREE.Vector3();
    this._l = new THREE.Vector3();
    this._right = new THREE.Vector3();
    this._up = new THREE.Vector3();
    this._fwd = new THREE.Vector3();
    /**
     * Horizontal composition shift, in fractions of the frame width.
     * Positive slides the rendered world left, opening the right margin
     * for the instrument panel. Applied as a skew on the projection
     * matrix rather than by moving the camera, so the view direction,
     * the depth sort and the perspective are all untouched — only where
     * the frame is cropped from the frustum changes.
     *
     * `filmOffset` would be the three.js way, but it shifts by a constant
     * at the near plane while the frustum's width tracks the fov, so a
     * panel opened at fov 36 would be a different width at fov 44.
     */
    this.shift = 0;
    /** Scenes may add a transient offset (e.g. a nudge on an impact). */
    this.offset = new THREE.Vector3();
    this.lookOffset = new THREE.Vector3();
    this.driftScale = 1;
  }

  _segment(t) {
    const k = this.keys;
    let i = 0;
    while (i < k.length - 2 && t >= k[i + 1].t) i++;
    return i;
  }

  sample(t) {
    const k = this.keys;
    const i = this._segment(clamp(t, k[0].t, k[k.length - 1].t));
    const a = k[i], b = k[i + 1];
    const span = Math.max(b.t - a.t, 1e-6);
    let u = clamp((t - a.t) / span);
    if (a.ease !== 'linear') u = smootherstep(0, 1, u);

    const p0 = k[Math.max(i - 1, 0)], p3 = k[Math.min(i + 2, k.length - 1)];
    const comp = (key, field, c) => key[field][c];
    for (let c = 0; c < 3; c++) {
      this._p.setComponent(c, catmullRom(comp(p0, 'pos', c), comp(a, 'pos', c), comp(b, 'pos', c), comp(p3, 'pos', c), u));
      this._l.setComponent(c, catmullRom(comp(p0, 'look', c), comp(a, 'look', c), comp(b, 'look', c), comp(p3, 'look', c), u));
    }
    const fov = catmullRom(p0.fov, a.fov, b.fov, p3.fov, u);
    return { pos: this._p, look: this._l, fov };
  }

  update(t) {
    const { pos, look, fov } = this.sample(t);
    const cam = this.camera;

    cam.position.copy(pos).add(this.offset);
    this.target.copy(look).add(this.lookOffset);

    // Handheld micro-motion in camera space: translation, aim and a hair of roll.
    const A = CAMERA.driftAmplitude * this.driftScale;
    const s = CAMERA.driftSpeed;
    this._fwd.subVectors(this.target, cam.position).normalize();
    this._right.crossVectors(this._fwd, new THREE.Vector3(0, 1, 0)).normalize();
    this._up.crossVectors(this._right, this._fwd).normalize();

    const dx = wobble(t * s * 6.1, 1.0) * A;
    const dy = wobble(t * s * 5.3, 2.0) * A * 0.7;
    const ax = wobble(t * s * 4.1, 3.0) * A * 0.5;
    const ay = wobble(t * s * 3.7, 4.0) * A * 0.4;

    cam.position.addScaledVector(this._right, dx).addScaledVector(this._up, dy);
    this.target.addScaledVector(this._right, ax).addScaledVector(this._up, ay);

    cam.up.set(0, 1, 0).applyAxisAngle(this._fwd, wobble(t * s * 2.3, 5.0) * 0.006 * this.driftScale);
    cam.lookAt(this.target);

    const breath = 1 + wobble(t * s * 2.9, 6.0) * 0.004 * this.driftScale;
    cam.fov = fov * breath;
    cam.updateProjectionMatrix();
    // ndc.x = m11·x/(-z) - m13, so +2f on m13 moves the image left by the
    // fraction f of the frame. projectionMatrixInverse is left alone: the
    // film projects points but never unprojects them.
    if (this.shift !== 0) cam.projectionMatrix.elements[8] += 2 * this.shift;
    return cam;
  }

  setAspect(aspect) {
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
  }
}
