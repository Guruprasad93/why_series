/**
 * lines.js — a reusable, capacity-bounded line batch.
 *
 * Used for three different things in the film: the neighbourhood graph of
 * scene 1/2, the attention beams of scene 4, and the scan read-out of
 * scene 6. Colours are written premultiplied so straight additive
 * blending gives a correct per-vertex fade with no sorting.
 */

import * as THREE from '../../vendor/three.module.js';

const VERT = /* glsl */`
  attribute vec3 aColor;      // premultiplied by alpha on the CPU
  uniform float uFog;
  uniform float uNearFade;
  varying vec3 vColor;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    float dist = -mv.z;
    float haze = exp(-pow(max(dist - 12.0, 0.0) * uFog, 1.55));
    float near = smoothstep(0.0, uNearFade, dist);
    vColor = aColor * haze * near;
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

export class DynamicLines {
  /** @param capacity maximum number of *segments* in one frame */
  constructor(capacity, { renderOrder = 6, fog = 0.0135, nearFade = 4.0 } = {}) {
    this.capacity = capacity;
    this.positions = new Float32Array(capacity * 2 * 3);
    this.colors = new Float32Array(capacity * 2 * 3);
    this.count = 0;

    const g = new THREE.BufferGeometry();
    const pa = new THREE.BufferAttribute(this.positions, 3);
    const ca = new THREE.BufferAttribute(this.colors, 3);
    pa.setUsage(THREE.DynamicDrawUsage);
    ca.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', pa);
    g.setAttribute('aColor', ca);
    g.setDrawRange(0, 0);
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 4000);

    this.material = new THREE.ShaderMaterial({
      uniforms: { uStrength: { value: 1 }, uFog: { value: fog }, uNearFade: { value: nearFade } },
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
    this.object.renderOrder = renderOrder;
    this.geometry = g;
    this.posAttr = pa;
    this.colAttr = ca;
  }

  begin() { this.count = 0; }

  /** Add one segment. Colours are plain linear RGB; alpha is folded in here. */
  add(ax, ay, az, bx, by, bz, cr, cg, cb, a0, a1 = a0) {
    if (this.count >= this.capacity) return false;
    const k = this.count * 6;
    const p = this.positions, c = this.colors;
    p[k] = ax; p[k + 1] = ay; p[k + 2] = az;
    p[k + 3] = bx; p[k + 4] = by; p[k + 5] = bz;
    c[k] = cr * a0; c[k + 1] = cg * a0; c[k + 2] = cb * a0;
    c[k + 3] = cr * a1; c[k + 4] = cg * a1; c[k + 5] = cb * a1;
    this.count++;
    return true;
  }

  /**
   * Add a polyline. `alphaAt(i, u)` returns the alpha at sample i (u in 0..1),
   * letting callers animate a pulse travelling along the curve.
   */
  addPolyline(pts, cr, cg, cb, alphaAt) {
    const n = pts.length / 3;
    for (let i = 0; i < n - 1; i++) {
      const u0 = i / (n - 1), u1 = (i + 1) / (n - 1);
      this.add(
        pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2],
        pts[i * 3 + 3], pts[i * 3 + 4], pts[i * 3 + 5],
        cr, cg, cb,
        alphaAt(i, u0), alphaAt(i + 1, u1),
      );
    }
  }

  end() {
    this.geometry.setDrawRange(0, this.count * 2);
    if (this.count > 0) {
      this.posAttr.clearUpdateRanges();
      this.colAttr.clearUpdateRanges();
      this.posAttr.addUpdateRange(0, this.count * 6);
      this.colAttr.addUpdateRange(0, this.count * 6);
      this.posAttr.needsUpdate = true;
      this.colAttr.needsUpdate = true;
    }
  }

  set strength(v) { this.material.uniforms.uStrength.value = v; }
  get strength() { return this.material.uniforms.uStrength.value; }
}

/** Quadratic Bezier sampled into a flat Float32Array (reused buffer). */
export function bezier(out, ax, ay, az, bx, by, bz, cx, cy, cz, samples) {
  for (let i = 0; i < samples; i++) {
    const t = i / (samples - 1), s = 1 - t;
    const w0 = s * s, w1 = 2 * s * t, w2 = t * t;
    out[i * 3] = w0 * ax + w1 * bx + w2 * cx;
    out[i * 3 + 1] = w0 * ay + w1 * by + w2 * cy;
    out[i * 3 + 2] = w0 * az + w1 * bz + w2 * cz;
  }
  return out;
}
