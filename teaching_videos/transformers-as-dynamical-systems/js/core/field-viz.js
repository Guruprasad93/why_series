/**
 * field-viz.js — ways of drawing a force field you cannot see.
 *
 *   Streaks    short flow lines integrated through an arbitrary vector field
 *   Wavefront  a soft luminous slab travelling through the volume
 *   Haze       large, slow sprites that give the void some atmosphere
 */

import * as THREE from '../../vendor/three.module.js';
import { DynamicLines } from './lines.js';
import { makeRng } from './math.js';

/* ------------------------------------------------------------------ *
 * Streaks
 * ------------------------------------------------------------------ */
export class Streaks {
  /**
   * @param extent half-extents of the lattice
   * @param counts  lattice resolution [nx, ny, nz]
   */
  constructor(extent = [36, 20, 36], counts = [9, 5, 9], samples = 5, seed = 9123) {
    this.samples = samples;
    const rng = makeRng(seed);
    const [nx, ny, nz] = counts;
    const n = nx * ny * nz;
    this.origins = new Float32Array(n * 3);
    this.phase = new Float32Array(n);
    this.weight = new Float32Array(n);

    let w = 0;
    for (let ix = 0; ix < nx; ix++) {
      for (let iy = 0; iy < ny; iy++) {
        for (let iz = 0; iz < nz; iz++) {
          const fx = nx > 1 ? ix / (nx - 1) : 0.5;
          const fy = ny > 1 ? iy / (ny - 1) : 0.5;
          const fz = nz > 1 ? iz / (nz - 1) : 0.5;
          // Jittered lattice: regular enough to read as a field, irregular
          // enough not to look like graph paper.
          this.origins[w * 3] = (fx * 2 - 1) * extent[0] + (rng() - 0.5) * extent[0] * 0.38;
          this.origins[w * 3 + 1] = (fy * 2 - 1) * extent[1] + (rng() - 0.5) * extent[1] * 0.42;
          this.origins[w * 3 + 2] = (fz * 2 - 1) * extent[2] + (rng() - 0.5) * extent[2] * 0.38;
          this.phase[w] = rng() * Math.PI * 2;
          this.weight[w] = 0.55 + rng() * 0.45;
          w++;
        }
      }
    }
    this.count = n;
    // Field streaks belong in the middle distance. One that passes close to
    // the lens projects into a frame-wide stripe, so they fade out early.
    this.lines = new DynamicLines(n * (samples - 1) + 8, { renderOrder: 4, nearFade: 22 });
    this.object = this.lines.object;
    this._pts = new Float32Array(samples * 3);
    this._v = [0, 0, 0];
  }

  /**
   * @param field   (out, x, y, z) => out   the field being visualised
   * @param opts    { step, color, alpha, time, fade } where fade(x,y,z) scales
   *                a streak's brightness by position (used for the wavefront)
   */
  draw(field, { step = 2.1, color = [0.3, 0.8, 1], alpha = 1, time = 0, fade = null } = {}) {
    const L = this.lines;
    L.begin();
    if (alpha <= 0.002) { L.end(); return; }

    const S = this.samples, pts = this._pts, v = this._v;
    for (let i = 0; i < this.count; i++) {
      let x = this.origins[i * 3], y = this.origins[i * 3 + 1], z = this.origins[i * 3 + 2];
      let a = alpha * this.weight[i];
      if (fade) a *= fade(x, y, z);
      if (a <= 0.004) continue;

      // Travelling brightness so the field feels alive rather than printed.
      a *= 0.55 + 0.45 * Math.sin(time * 1.6 + this.phase[i]);
      if (a <= 0.004) continue;

      for (let s = 0; s < S; s++) {
        pts[s * 3] = x; pts[s * 3 + 1] = y; pts[s * 3 + 2] = z;
        field(v, x, y, z);
        const len = Math.hypot(v[0], v[1], v[2]) || 1;
        const sc = step / len;
        x += v[0] * sc; y += v[1] * sc; z += v[2] * sc;
      }
      // Fade in at the tail, brightest at the head — reads as direction.
      L.addPolyline(pts, color[0], color[1], color[2], (_, u) => a * (0.12 + 0.88 * u * u));
    }
    L.end();
  }

  set strength(v) { this.lines.strength = v; }
}

/* ------------------------------------------------------------------ *
 * Wavefront — a soft slab of light sweeping through the volume
 * ------------------------------------------------------------------ */
const WAVE_VERT = /* glsl */`
  varying vec2 vUv;
  varying float vLayer;
  varying float vFacing;
  attribute float aLayer;
  void main() {
    vUv = uv;
    vLayer = aLayer;
    vec4 world = modelMatrix * vec4(position, 1.0);
    // Seen edge-on, a flat card collapses into a hard-edged bar. Fading it
    // out as it turns away keeps it a presence rather than a wall.
    vec3 n = normalize(mat3(modelMatrix) * vec3(0.0, 0.0, 1.0));
    vec3 v = normalize(cameraPosition - world.xyz);
    vFacing = pow(abs(dot(n, v)), 0.7);
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

const WAVE_FRAG = /* glsl */`
  precision highp float;
  uniform vec3  uColor;
  uniform float uAlpha;
  uniform float uTime;
  uniform float uRipple;
  varying vec2 vUv;
  varying float vLayer;
  varying float vFacing;

  void main() {
    vec2 p = (vUv - 0.5) * 2.0;
    float r = length(p);

    // Gaussian falloff, not a disc: a disc has an edge, and an edge seen at
    // an angle reads as a glowing ring floating in empty space.
    float body = exp(-r * r * 6.0);
    float depth = pow(max(1.0 - abs(vLayer), 0.0), 1.8);   // across the slab

    // A whisper of structure so it is a wavefront, not a fog card.
    float ring = 1.0 + 0.22 * sin(r * 7.0 - uTime * 2.2) * exp(-r * r * 2.0);
    ring = mix(1.0, ring, uRipple);

    float a = body * depth * ring * uAlpha * vFacing;
    if (a <= 0.0008) discard;
    gl_FragColor = vec4(uColor * a, a);
  }
`;

export class Wavefront {
  constructor({ size = 92, layers = 5, thickness = 5.2, color = 0x6fd8ff } = {}) {
    const geos = [];
    const g = new THREE.PlaneGeometry(size, size, 1, 1);
    const merged = new THREE.BufferGeometry();

    // Build a slab by stacking a few parallel quads along local Z.
    const pos = [], uv = [], idx = [], layer = [];
    const base = g.attributes.position.array;
    const buv = g.attributes.uv.array;
    const bidx = g.index.array;
    for (let l = 0; l < layers; l++) {
      const f = layers > 1 ? (l / (layers - 1)) * 2 - 1 : 0;
      const z = f * thickness * 0.5;
      const off = (pos.length / 3);
      for (let i = 0; i < base.length / 3; i++) {
        pos.push(base[i * 3], base[i * 3 + 1], z);
        uv.push(buv[i * 2], buv[i * 2 + 1]);
        layer.push(f);
      }
      for (let i = 0; i < bidx.length; i++) idx.push(bidx[i] + off);
    }
    merged.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    merged.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    merged.setAttribute('aLayer', new THREE.Float32BufferAttribute(layer, 1));
    merged.setIndex(idx);
    g.dispose();
    geos.push(merged);

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uColor: { value: new THREE.Color().setHex(color, THREE.SRGBColorSpace) },
        uAlpha: { value: 0 },
        uTime: { value: 0 },
        uRipple: { value: 1 },
      },
      vertexShader: WAVE_VERT,
      fragmentShader: WAVE_FRAG,
      transparent: true,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneFactor,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    this.object = new THREE.Mesh(merged, this.material);
    this.object.frustumCulled = false;
    this.object.renderOrder = 3;
    this.object.visible = false;
  }

  set alpha(v) {
    this.material.uniforms.uAlpha.value = v;
    this.object.visible = v > 0.002;
  }
  get alpha() { return this.material.uniforms.uAlpha.value; }
  set time(v) { this.material.uniforms.uTime.value = v; }
  set ripple(v) { this.material.uniforms.uRipple.value = v; }
  setColor(hex) { this.material.uniforms.uColor.value.setHex(hex, THREE.SRGBColorSpace); }
}

/* ------------------------------------------------------------------ *
 * Haze — cheap volumetric atmosphere
 * ------------------------------------------------------------------ */
function radialTexture(size = 128) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0.0, 'rgba(255,255,255,1)');
  g.addColorStop(0.25, 'rgba(255,255,255,0.42)');
  g.addColorStop(0.55, 'rgba(255,255,255,0.11)');
  g.addColorStop(1.0, 'rgba(255,255,255,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class Haze {
  constructor({ count = 16, extent = [44, 24, 44], seed = 4411 } = {}) {
    const tex = radialTexture();
    this.group = new THREE.Group();
    this.object = this.group;
    this.items = [];
    const rng = makeRng(seed);
    const tints = [0x143c5e, 0x0f3a42, 0x2a2259, 0x163049];

    for (let i = 0; i < count; i++) {
      const mat = new THREE.SpriteMaterial({
        map: tex,
        color: new THREE.Color().setHex(tints[i % tints.length], THREE.SRGBColorSpace),
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthTest: false,
        depthWrite: false,
        opacity: 0,
      });
      const s = new THREE.Sprite(mat);
      const r = 0.45 + rng() * 0.55;
      s.position.set(
        (rng() * 2 - 1) * extent[0] * r,
        (rng() * 2 - 1) * extent[1] * r,
        (rng() * 2 - 1) * extent[2] * r,
      );
      const scale = 26 + rng() * 46;
      s.scale.setScalar(scale);
      s.renderOrder = 1;
      s.frustumCulled = false;
      this.group.add(s);
      this.items.push({
        sprite: s,
        base: s.position.clone(),
        amp: 2.5 + rng() * 5.5,
        speed: 0.045 + rng() * 0.08,
        phase: rng() * Math.PI * 2,
        weight: 0.35 + rng() * 0.65,
      });
    }
    this._alpha = 0;
  }

  update(t, alpha) {
    this._alpha = alpha;
    for (const it of this.items) {
      it.sprite.material.opacity = alpha * it.weight;
      it.sprite.visible = alpha * it.weight > 0.0015;
      it.sprite.position.set(
        it.base.x + Math.sin(t * it.speed + it.phase) * it.amp,
        it.base.y + Math.cos(t * it.speed * 0.8 + it.phase * 1.3) * it.amp * 0.6,
        it.base.z + Math.sin(t * it.speed * 1.2 + it.phase * 0.7) * it.amp,
      );
    }
  }
}
