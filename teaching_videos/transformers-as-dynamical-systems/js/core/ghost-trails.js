/**
 * ghost-trails.js — a frozen copy of the trajectories.
 *
 * Scene 6 needs the paths to survive after the particles that drew them
 * have stopped and dimmed: the record outlasts the motion. This snapshots
 * the live ring buffer into a static batch that can then be swept by a
 * scan line, as if it were being read off an instrument.
 */

import * as THREE from '../../vendor/three.module.js';

const VERT = /* glsl */`
  attribute vec3 aColor;
  attribute float aU;          // 0 at the oldest sample, 1 at the newest
  uniform float uReveal;       // 0..1 wipe along the path
  uniform float uScan;         // world-space position of the scan plane
  uniform float uScanWidth;
  uniform float uScanGain;
  uniform int   uScanAxis;     // 0 = x, 1 = y, 2 = z
  varying vec3 vColor;

  void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    vec4 mv = viewMatrix * world;
    gl_Position = projectionMatrix * mv;

    float coord = uScanAxis == 0 ? world.x : (uScanAxis == 1 ? world.y : world.z);
    float band = exp(-pow((coord - uScan) / max(uScanWidth, 0.001), 2.0));
    float wipe = smoothstep(uReveal - 0.22, uReveal, aU);
    wipe = 1.0 - wipe;        // reveal from the oldest end forward

    vColor = aColor * (wipe + band * uScanGain);
  }
`;

const FRAG = /* glsl */`
  precision highp float;
  uniform float uStrength;
  varying vec3 vColor;
  void main() {
    vec3 c = vColor * uStrength;
    if (c.r + c.g + c.b <= 0.0015) discard;
    gl_FragColor = vec4(c, 1.0);
  }
`;

export class GhostTrails {
  constructor(capacity) {
    this.capacity = capacity;
    this.positions = new Float32Array(capacity * 2 * 3);
    this.colors = new Float32Array(capacity * 2 * 3);
    this.us = new Float32Array(capacity * 2);
    this.count = 0;

    const g = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.positions, 3);
    this.colAttr = new THREE.BufferAttribute(this.colors, 3);
    this.uAttr = new THREE.BufferAttribute(this.us, 1);
    for (const a of [this.posAttr, this.colAttr, this.uAttr]) a.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', this.posAttr);
    g.setAttribute('aColor', this.colAttr);
    g.setAttribute('aU', this.uAttr);
    g.setDrawRange(0, 0);
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 4000);
    this.geometry = g;

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uStrength: { value: 0 },
        uReveal: { value: 2 },   // > 1 means "no wipe"; animate down to reveal
        uScan: { value: -1e4 },
        uScanWidth: { value: 3.0 },
        uScanGain: { value: 0 },
        uScanAxis: { value: 0 },
      },
      vertexShader: VERT,
      fragmentShader: FRAG,
      transparent: true,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneFactor,
      depthTest: false,
      depthWrite: false,
    });

    this.object = new THREE.LineSegments(g, this.material);
    this.object.frustumCulled = false;
    this.object.renderOrder = 6;
    this.object.visible = false;
  }

  clear() { this.count = 0; this.geometry.setDrawRange(0, 0); }

  /**
   * Copy the live trails of `ids` out of a Trails instance.
   * @param brightness scales the baked colour
   * @param append     keep what is already captured (lets one record mix
   *                   bright subjects with a faint background)
   */
  capture(trails, world, ids, brightness = 1, tint = null, tintMix = 0, append = false) {
    if (!append) this.clear();
    const N = trails.N, SL = trails.slots, head = trails.head;
    const src = trails.positions;
    const p = this.positions, c = this.colors, us = this.us;
    let w = this.count;

    for (const i of ids) {
      for (let k = 0; k < SL - 1; k++) {
        // Walk chronologically: oldest valid segment first.
        const s = (head + 1 + k) % SL;
        if (s === head) continue;
        if (w >= this.capacity) break;
        const a = ((s * 2 + 0) * N + i) * 3;
        const b = ((s * 2 + 1) * N + i) * 3;
        const k6 = w * 6, k2 = w * 2;
        p[k6] = src[a]; p[k6 + 1] = src[a + 1]; p[k6 + 2] = src[a + 2];
        p[k6 + 3] = src[b]; p[k6 + 4] = src[b + 1]; p[k6 + 5] = src[b + 2];

        const u = k / (SL - 2);
        // A record reads evenly, with just a little emphasis at the head.
        const amp = (0.35 + 0.65 * u) * brightness * (world.alpha[i] * 0.5 + 0.5);
        const i3 = i * 3;
        // Dust is nearly black on its own; lift the record toward a common
        // tint so a faint particle's path is still a legible path.
        const cr = tint ? world.color[i3] * (1 - tintMix) + tint[0] * tintMix : world.color[i3];
        const cg = tint ? world.color[i3 + 1] * (1 - tintMix) + tint[1] * tintMix : world.color[i3 + 1];
        const cb = tint ? world.color[i3 + 2] * (1 - tintMix) + tint[2] * tintMix : world.color[i3 + 2];
        for (let e = 0; e < 2; e++) {
          c[k6 + e * 3] = cr * amp;
          c[k6 + e * 3 + 1] = cg * amp;
          c[k6 + e * 3 + 2] = cb * amp;
          us[k2 + e] = u;
        }
        w++;
      }
    }

    this.count = w;
    this.geometry.setDrawRange(0, w * 2);
    this.posAttr.needsUpdate = true;
    this.colAttr.needsUpdate = true;
    this.uAttr.needsUpdate = true;
  }

  get u() { return this.material.uniforms; }
  set strength(v) {
    this.material.uniforms.uStrength.value = v;
    this.object.visible = v > 0.002 && this.count > 0;
  }
  get strength() { return this.material.uniforms.uStrength.value; }
}
