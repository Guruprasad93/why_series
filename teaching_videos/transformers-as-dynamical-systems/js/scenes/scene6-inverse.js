/**
 * SCENE 6 — The inverse problem, and a simpler architecture  (131 – 163 s)
 *
 * The payoff. Several more layers run, writing long trails through
 * representation space. Then time stops, the trails are copied into a
 * frozen record, the particles that drew them dim away, and a scan plane
 * sweeps the record as if reading it off an instrument: the trajectories
 * are all we actually observe.
 *
 * The whole system then slides aside and a second, much smaller one is set
 * beside it — five components, one circulant mixing rule, one sinusoidal
 * field. Both evolve in parallel and the shapes rhyme.
 *
 * The claim being made is deliberately weak: not that these computations
 * are the same, but that behaviour like this one's may be reproducible by
 * something much smaller. Model-agnostic distillation as a picture, not a
 * proof.
 */

import * as THREE from '../../vendor/three.module.js';
import { PALETTE, TOKEN_COLORS, SIM, WORLD } from '../core/config.js';
import { hexToLinear } from '../core/world.js';
import { attention, mlpField, simpleMix } from '../core/transformer.js';
import { drawBeams } from '../core/attention-beams.js';
import { operationAt } from './scene5-mlp.js';
import { labelTint, LABEL_PX } from './scene3-embedding.js';
import { PointCloud } from '../core/points.js';
import { Trails } from '../core/trails.js';
import { DynamicLines } from '../core/lines.js';
import { smootherstep, clamp, lerp, makeRng } from '../core/math.js';

const VIOLET = hexToLinear(PALETTE.violet);
const GOLD = hexToLinear(PALETTE.gold);
const TEAL = hexToLinear(PALETTE.teal);
const CYAN = hexToLinear(PALETTE.cyan);

const SPLIT_X = 22;
const SPLIT_SCALE = 0.6;   // system A is scaled down so both fit one frame
const FREEZE_AT = 9.5;
const CAPTURE_AT = 10.7;
const SCAN_FROM = 11.6, SCAN_TO = 16.6;
const SPLIT_FROM = 16.6, SPLIT_TO = 21.4;
const SIMPLE_N = 5;

/**
 * The second system. Five components, a single ring-mixing rule and one
 * shared field — written against the same interface as the main world so
 * it can reuse the point and trail renderers unchanged.
 */
class SimpleWorld {
  constructor(seed = 8282) {
    const n = (this.count = SIMPLE_N);
    this.pos = new Float32Array(n * 3);
    this.vel = new Float32Array(n * 3);
    this.home = new Float32Array(n * 3);
    this.color = new Float32Array(n * 3);
    this.alpha = new Float32Array(n);
    this.size = new Float32Array(n);
    this.simTime = 0;
    this.trailStride = 3;
    this._mix = new Float32Array(n * 3);

    const rng = makeRng(seed);
    const cols = [CYAN, TEAL, GOLD, VIOLET, CYAN];
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2;
      const r = 11.5;
      const i3 = i * 3;
      this.pos[i3] = Math.cos(a) * r;
      this.pos[i3 + 1] = Math.sin(a * 2) * 3.4;
      this.pos[i3 + 2] = Math.sin(a) * r;
      this.home.set(this.pos.subarray(i3, i3 + 3), i3);
      this.color.set(cols[i % cols.length], i3);
      this.alpha[i] = 0;
      this.size[i] = 11.5;
    }
  }

  /** One rule for interaction, one rule for the field. That is the whole model. */
  step(dt, { mix, field, timeScale }) {
    const h = dt * timeScale;
    if (h <= 0) return;
    const n = this.count;
    simpleMix(this._mix, this.pos, n, 9.0 * mix);

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      let ax = this._mix[i3], ay = this._mix[i3 + 1], az = this._mix[i3 + 2];

      // The field: one sinusoidal fold, the same for every component.
      if (field > 0.002) {
        const k = 0.085, A = 19.0 * field;
        ax += Math.sin(this.pos[i3 + 2] * k) * A;
        ay += Math.sin(this.pos[i3] * k) * A * 0.7;
        az += Math.sin(this.pos[i3 + 1] * k) * A;
      }

      // A slow shared rotation, so the components trace arcs rather than
      // rattling in place — the behaviour being compared is motion.
      ax += -this.pos[i3 + 2] * 0.55;
      az += this.pos[i3] * 0.55;

      ax += (this.home[i3] - this.pos[i3]) * 1.5;
      ay += (this.home[i3 + 1] - this.pos[i3 + 1]) * 1.5;
      az += (this.home[i3 + 2] - this.pos[i3 + 2]) * 1.5;

      const d = Math.pow(0.942, timeScale);
      this.vel[i3] = (this.vel[i3] + ax * h) * d;
      this.vel[i3 + 1] = (this.vel[i3 + 1] + ay * h) * d;
      this.vel[i3 + 2] = (this.vel[i3 + 2] + az * h) * d;
      this.pos[i3] += this.vel[i3] * h;
      this.pos[i3 + 1] += this.vel[i3 + 1] * h;
      this.pos[i3 + 2] += this.vel[i3 + 2] * h;
    }
    this.simTime += h;
  }

  ratchet(amount = 0.6) {
    for (let i = 0; i < this.count * 3; i++) {
      this.home[i] = lerp(this.home[i], this.pos[i], amount);
    }
  }
}

export class SceneInverse {
  constructor() {
    this.id = 'inverse';
    this.A = new Float64Array(36);
    this.tokenColors = TOKEN_COLORS.map(hexToLinear);
    this._f = [0, 0, 0];
    this._fieldOpts = { layer: 0 };   // hoisted: the field runs per particle
    this.built = false;
  }

  reset(ctx) {
    this.captured = false;
    this.ratchetedLayer = -1;
    this.simpleRatchet = -1;
    if (this.simple) {
      this.simple = new SimpleWorld();
      this.simplePoints.world = this.simple;
      this.simpleTrails.world = this.simple;
      this.simplePoints.geometry.attributes.position.array.set(this.simple.pos);
      this.simplePoints.geometry.attributes.aColor.array.set(this.simple.color);
      this.simpleTrails.resetToCurrent();
    }
    if (this.groupB) { this.groupB.visible = false; this.simpleLinks.begin(); this.simpleLinks.end(); }
    if (ctx?.d) { ctx.d.groupMain.position.set(0, 0, 0); ctx.d.groupMain.scale.setScalar(1); }
  }

  /** Build the second system lazily: it only exists in the last third. */
  _build(ctx) {
    if (this.built) return;
    this.built = true;
    const simple = (this.simple = new SimpleWorld());

    this.simplePoints = new PointCloud(simple);
    this.simpleTrails = new Trails(simple);
    this.simpleLinks = new DynamicLines(SIMPLE_N * 2 + 4, { renderOrder: 6 });

    this.groupB = new THREE.Group();
    this.groupB.position.set(SPLIT_X, 0, 0);
    this.groupB.add(this.simpleTrails.object);
    this.groupB.add(this.simpleLinks.object);
    this.groupB.add(this.simplePoints.object);
    this.groupB.visible = false;
    ctx.scene3d.add(this.groupB);
  }

  enter(ctx) {
    this._build(ctx);
    this.captured = false;
    this.ratchetedLayer = -1;
    this.simpleRatchet = -1;
  }

  /** Continue scene 5's alternation without a seam, then stop it at the freeze. */
  _operation(L) {
    const active = 1 - smootherstep(FREEZE_AT - 2.0, FREEZE_AT, L);
    const restart = smootherstep(SPLIT_TO - 2.0, SPLIT_TO + 1.0, L);
    if (restart > 0.001) {
      // Second act: the system runs again, beside its smaller counterpart.
      const op = operationAt((L - SPLIT_TO) + 8.0);
      return { att: op.att * restart, mlp: op.mlp * restart, layer: op.layer, u: op.u, phase: 'parallel' };
    }
    const op = operationAt(L + 25.0);
    return { att: op.att * active, mlp: op.mlp * active, layer: op.layer, u: op.u, phase: 'layers' };
  }

  forces(ctx) {
    const { world: w } = ctx;
    const L = ctx.local;
    const op = this._operation(L);
    this.op = op;

    const frozen = smootherstep(FREEZE_AT - 1.5, FREEZE_AT + 1.0, L);
    const revived = smootherstep(SPLIT_TO - 1.5, SPLIT_TO + 1.5, L);
    w.timeScale = lerp(0.62, 0.0, frozen) + revived * 0.52;
    w.flowStrength = SIM.flowStrength * 0.06;
    w.damping = 0.942;
    w.homePull = 0;
    w.trailStride = w.trailStride; // set by the global track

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

    // Same per-layer weights the alternation has been using.
    this._fieldOpts.layer = op.layer;
    attention(this.A, w, tokens, { temperature: 0.9, biasScale: 1, layer: op.layer });

    if (op.att > 0.003) {
      const n = tokens.length;
      for (let i = 0; i < n; i++) {
        const pi = tokens[i] * 3;
        let fx = 0, fy = 0, fz = 0;
        for (let j = 0; j < n; j++) {
          const a = this.A[i * n + j];
          if (a < 0.01) continue;
          const pj = tokens[j] * 3;
          fx += a * (w.pos[pj] - w.pos[pi]);
          fy += a * (w.pos[pj + 1] - w.pos[pi + 1]);
          fz += a * (w.pos[pj + 2] - w.pos[pi + 2]);
        }
        const g = 4.0 * op.att;
        w.addForce(tokens[i], fx * g, fy * g, fz * g);
      }
    }

    if (op.mlp > 0.003) {
      const f = this._f;
      const g = 0.62 * op.mlp;
      for (let i = 0; i < w.count; i++) {
        if (w.role[i] === 2) continue;
        const i3 = i * 3;
        mlpField(f, w.pos[i3], w.pos[i3 + 1], w.pos[i3 + 2], this._fieldOpts);
        w.acc[i3] += f[0] * g;
        w.acc[i3 + 1] += f[1] * g;
        w.acc[i3 + 2] += f[2] * g;
      }
    }

    if (op.u > 4.95 && this.ratchetedLayer !== op.layer + (op.phase === 'parallel' ? 100 : 0)) {
      this.ratchetedLayer = op.layer + (op.phase === 'parallel' ? 100 : 0);
      for (let k = 0; k < tokens.length; k++) {
        const i3 = tokens[k] * 3;
        homes[k][0] = lerp(homes[k][0], w.pos[i3], 0.62);
        homes[k][1] = lerp(homes[k][1], w.pos[i3 + 1], 0.62);
        homes[k][2] = lerp(homes[k][2], w.pos[i3 + 2], 0.62);
      }
    }

    /* --------------------- the second system --------------------- */
    const bAlive = smootherstep(SPLIT_FROM + 1.0, SPLIT_TO, L);
    if (this.simple && bAlive > 0.001) {
      // Driven on the same rhythm, so the comparison is like for like.
      const opB = operationAt(Math.max(0, (L - SPLIT_TO) + 8.0));
      this.simple.step(ctx.dt, {
        mix: opB.att * bAlive,
        field: opB.mlp * bAlive,
        timeScale: 0.52 * bAlive,
      });
      if (opB.u > 4.95 && this.simpleRatchet !== opB.layer) {
        this.simpleRatchet = opB.layer;
        this.simple.ratchet(0.6);
      }
      for (let i = 0; i < this.simple.count; i++) this.simple.alpha[i] = 1.45 * bAlive;
    }

    /* ------------------------- appearance ------------------------- */
    // The drawing hand withdraws; the drawing stays.
    const dim = 1 - 0.74 * smootherstep(CAPTURE_AT - 0.6, CAPTURE_AT + 2.2, L) * (1 - revived * 0.75);
    for (let k = 0; k < tokens.length; k++) {
      const i = tokens[k];
      w.alphaTarget[i] = 1.25 * dim;
      w.sizeTarget[i] = 8.6 * lerp(1, 0.72, 1 - dim);
      w.setColorTarget(i, this.tokenColors[k], 1.2);
    }
    for (const i of ctx.state.dustIds || []) {
      const far = w.rand[i] > 0.62;
      w.alphaTarget[i] = (far ? 0.26 : 0.46) * (1 + 0.8 * op.mlp) * dim;
    }
    for (const i of ctx.state.axisIds || []) {
      w.alphaTarget[i] = (0.16 + w.rand[i] * 0.12) * lerp(1, 0.4, smootherstep(SPLIT_FROM, SPLIT_TO, L));
    }
  }

  draw(ctx) {
    const { world: w, beams, streaks, labels, axes, ghost, scanPlane, t, d } = ctx;
    const L = ctx.local;
    const op = this.op || this._operation(L);

    const split = smootherstep(SPLIT_FROM, SPLIT_TO, L);

    /* ------------------------ the record ------------------------ */
    if (!this.captured && L >= CAPTURE_AT) {
      // Two passes: the six token paths are the subject, and a thin sample
      // of the surrounding space is context. One pass at a single brightness
      // buried the subject in its own background.
      const context = [];
      for (let i = 0; i < w.count; i += 14) if (w.role[i] !== 2) context.push(i);
      ghost.capture(ctx.trails, w, context, 0.85, CYAN, 0.55, false);
      ghost.capture(ctx.trails, w, [...w.tokens], 4.2, CYAN, 0.2, true);
      this.captured = true;
    }

    const ghostEnv = smootherstep(CAPTURE_AT, CAPTURE_AT + 1.4, L);
    const ghostFade = 1 - 0.62 * smootherstep(SPLIT_FROM + 2.0, SPLIT_TO + 1.5, L);
    ghost.strength = ghostEnv * 1.15 * ghostFade;

    /* ------------------------- the scan ------------------------- */
    const scanEnv = smootherstep(SCAN_FROM, SCAN_FROM + 0.8, L) * (1 - smootherstep(SCAN_TO - 0.8, SCAN_TO, L));
    if (scanEnv > 0.004) {
      const u = clamp((L - SCAN_FROM) / (SCAN_TO - SCAN_FROM));
      const x = lerp(-44, 44, u);
      ghost.u.uScan.value = x;
      ghost.u.uScanWidth.value = 5.5;
      ghost.u.uScanGain.value = 2.6 * scanEnv;
      ghost.u.uScanAxis.value = 0;
      this.scanX = x;
      this.scanEnv = scanEnv;
      scanPlane.alpha = 0;
    } else {
      ghost.u.uScanGain.value = 0;
      scanPlane.alpha = 0;
      this.scanEnv = 0;
    }

    /* ------------------------- the split ------------------------- */
    d.groupMain.position.x = -SPLIT_X * split;
    d.groupMain.scale.setScalar(lerp(1, SPLIT_SCALE, split));
    if (this.groupB) {
      const bAlive = smootherstep(SPLIT_FROM + 1.0, SPLIT_TO, L);
      this.groupB.visible = bAlive > 0.004;
      this.groupB.position.x = SPLIT_X * split;
      this.simpleTrails.strength = ctx.trails.strength * 1.35 * bAlive;
      this.simpleTrails.maybeSample(true);
      this.simpleTrails.syncParticleData();
      this.simplePoints.sync();
      this.simplePoints.setProjection(1080, ctx.camera.fov, 0.088);
      this.simplePoints.fog = ctx.points.material.uniforms.uFog.value;
      this.simpleTrails.fog = ctx.points.material.uniforms.uFog.value;

      // The one interaction rule, drawn: a ring, nothing else.
      const sl = this.simpleLinks;
      sl.begin();
      const n = this.simple.count;
      const mixNow = operationAt(Math.max(0, (L - SPLIT_TO) + 8.0)).att;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const i3 = i * 3, j3 = j * 3;
        const a = bAlive * (0.22 + 0.85 * mixNow);
        sl.add(
          this.simple.pos[i3], this.simple.pos[i3 + 1], this.simple.pos[i3 + 2],
          this.simple.pos[j3], this.simple.pos[j3 + 1], this.simple.pos[j3 + 2],
          CYAN[0], CYAN[1], CYAN[2], a, a,
        );
      }
      sl.end();
      sl.strength = 1;
    }

    /* ----------------------- system A layers ----------------------- */
    axes.strength = 1.5 * (1 - 0.55 * split);
    if (d.ghostAxes) d.ghostAxes.strength = 1.15 * (1 - 0.8 * split);

    beams.begin();
    drawBeams(beams, w, w.tokens, this.A, this.tokenColors, { amp: op.att * 0.95, t, camera: ctx.camera });
    beams.end();
    beams.strength = 1;

    if (op.mlp > 0.004) {
      streaks.draw((out, x, y, z) => mlpField(out, x, y, z, this._fieldOpts), {
        step: 1.8, color: VIOLET, alpha: op.mlp * 0.7 * (1 - 0.6 * split), time: t,
      });
      streaks.strength = 1;
    }

    const labelFade = 1 - smootherstep(FREEZE_AT - 1.0, FREEZE_AT + 2.0, L);
    for (let k = 0; k < w.tokens.length; k++) {
      const i3 = w.tokens[k] * 3;
      labels.setScreenSized(k, w.pos[i3], w.pos[i3 + 1] + 2.5, w.pos[i3 + 2],
        LABEL_PX, ctx.camera, 1080, 0.85 * labelFade, labelTint(this.tokenColors[k]));
    }


    // The reading head: a few hairlines standing in the plane being scanned.
    const sh = ctx.shafts;
    sh.begin();
    if ((this.scanEnv || 0) > 0.01) {
      // One hairline standing in the plane being read. The scan itself is
      // the record lighting up as the plane passes through it.
      const x = this.scanX, a = this.scanEnv * 0.42;
      sh.add(x, -26, 0, x, 0, 0, GOLD[0], GOLD[1], GOLD[2], 0.0, a);
      sh.add(x, 26, 0, x, 0, 0, GOLD[0], GOLD[1], GOLD[2], 0.0, a);
    }
    sh.end();
    sh.strength = 1;
    ctx.wavefront.alpha = 0;
  }
}
