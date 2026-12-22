/**
 * trails.js — persistent motion trails as a GPU ring buffer.
 *
 * Memory is laid out *slot-major* so that recording one new sample for
 * every particle writes two contiguous blocks instead of 1180 scattered
 * strides: at 60 fps that is the difference between a 3 MB upload per
 * frame and a 28 KB one.
 *
 *   vertex index  v = (s * 2 + e) * N + i      s = segment, e = end, i = particle
 *   segment s connects sample slot s to slot (s + 1) mod SLOTS
 *
 * The one segment that would jump across the ring (s == head) is hidden by
 * the shader, so the trail reads as a clean, fading tail with no seam.
 */

import * as THREE from '../../vendor/three.module.js';
import { WORLD } from './config.js';

const VERT = /* glsl */`
  attribute float aSeg;
  attribute float aPid;
  attribute float aEnd;

  uniform sampler2D uParticles;  // rgb = colour, a = alpha
  uniform float uCount;
  uniform float uHead;
  uniform float uSlots;
  uniform float uFog;
  uniform float uNearFade;       // a trail passing through the lens would
                                 // otherwise smear right across the frame
  uniform float uTaper;          // how fast the tail fades out

  varying vec3  vColor;
  varying float vAlpha;

  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    float dist = -mv.z;
    gl_Position = projectionMatrix * mv;

    // Age in segments: 0 is the freshest, uSlots-1 is the invalid wrap segment.
    float age = mod(uHead - 1.0 - aSeg + uSlots, uSlots);
    float valid = step(age, uSlots - 2.0);
    float tail = pow(max(1.0 - age / max(uSlots - 2.0, 1.0), 0.0), uTaper);

    vec4 pd = texture2D(uParticles, vec2((aPid + 0.5) / uCount, 0.5));
    float haze = exp(-pow(max(dist - 12.0, 0.0) * uFog, 1.55));
    float near = smoothstep(0.0, uNearFade, dist);

    vColor = pd.rgb;
    vAlpha = pd.a * tail * valid * haze * near;
  }
`;

const FRAG = /* glsl */`
  precision highp float;
  uniform float uStrength;
  varying vec3  vColor;
  varying float vAlpha;
  void main() {
    float a = vAlpha * uStrength;
    if (a <= 0.0008) discard;
    gl_FragColor = vec4(vColor * a, a);
  }
`;

export class Trails {
  constructor(world) {
    this.world = world;
    const N = (this.N = world.count);
    const SL = (this.slots = WORLD.trailSlots);

    this.positions = new Float32Array(SL * 2 * N * 3);
    const seg = new Float32Array(SL * 2 * N);
    const pid = new Float32Array(SL * 2 * N);
    const end = new Float32Array(SL * 2 * N);
    const index = new Uint32Array(SL * N * 2);

    for (let s = 0; s < SL; s++) {
      for (let e = 0; e < 2; e++) {
        const base = (s * 2 + e) * N;
        for (let i = 0; i < N; i++) {
          seg[base + i] = s;
          pid[base + i] = i;
          end[base + i] = e;
        }
      }
      for (let i = 0; i < N; i++) {
        const k = (s * N + i) * 2;
        index[k] = (s * 2 + 0) * N + i;
        index[k + 1] = (s * 2 + 1) * N + i;
      }
    }

    // Start every sample collapsed onto the particle's current position so
    // the first frames show a point, not a streak from the origin.
    this.resetToCurrent();

    const g = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(this.positions, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', posAttr);
    g.setAttribute('aSeg', new THREE.BufferAttribute(seg, 1));
    g.setAttribute('aPid', new THREE.BufferAttribute(pid, 1));
    g.setAttribute('aEnd', new THREE.BufferAttribute(end, 1));
    g.setIndex(new THREE.BufferAttribute(index, 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 4000);
    this.geometry = g;
    this.posAttr = posAttr;

    // Per-particle colour + alpha, shared with the trail vertex shader.
    this.particleData = new Float32Array(N * 4);
    this.dataTex = new THREE.DataTexture(this.particleData, N, 1, THREE.RGBAFormat, THREE.FloatType);
    this.dataTex.magFilter = THREE.NearestFilter;
    this.dataTex.minFilter = THREE.NearestFilter;
    this.dataTex.needsUpdate = true;

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uParticles: { value: this.dataTex },
        uCount: { value: N },
        uHead: { value: 0 },
        uSlots: { value: SL },
        uFog: { value: 0.0135 },
        uNearFade: { value: 7.0 },
        uTaper: { value: 1.55 },
        uStrength: { value: 0 },
      },
      vertexShader: VERT,
      fragmentShader: FRAG,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthTest: false,
      depthWrite: false,
    });

    this.object = new THREE.LineSegments(g, this.material);
    this.object.frustumCulled = false;
    this.object.renderOrder = 5;

    this.head = 0;
    this.lastSampleTime = -1e9;
  }

  /** Collapse the whole ring onto the live positions (used on reset/seek). */
  resetToCurrent() {
    const { positions, N, slots } = this;
    const p = this.world.pos;
    for (let s = 0; s < slots; s++) {
      for (let e = 0; e < 2; e++) {
        const base = (s * 2 + e) * N * 3;
        positions.set(p.subarray(0, N * 3), base);
      }
    }
    this.head = 0;
    this.lastSampleTime = -1e9;
    if (this.posAttr) {
      this.posAttr.needsUpdate = true;
      this.posAttr.clearUpdateRanges?.();
    }
  }

  /**
   * Record a sample if enough simulated time has passed. Driven by
   * `world.simTime`, so a frozen simulation freezes the trail too.
   */
  maybeSample(upload = true) {
    const strideSeconds = (this.world.trailStride || 2) / 60;
    if (this.world.simTime - this.lastSampleTime < strideSeconds) return false;
    this.lastSampleTime = this.world.simTime;
    this.push(upload);
    return true;
  }

  push(upload = true) {
    const { N, slots } = this;
    const head = (this.head = (this.head + 1) % slots);
    const src = this.world.pos;

    const a = (head * 2 + 0) * N * 3;              // segment `head`, start end
    const prev = (head - 1 + slots) % slots;
    const b = (prev * 2 + 1) * N * 3;              // segment `head-1`, finish end

    this.positions.set(src.subarray(0, N * 3), a);
    this.positions.set(src.subarray(0, N * 3), b);

    this.material.uniforms.uHead.value = head;

    if (upload) {
      this.posAttr.clearUpdateRanges();
      this.posAttr.addUpdateRange(a, N * 3);
      this.posAttr.addUpdateRange(b, N * 3);
      this.posAttr.needsUpdate = true;
      this._pendingFull = false;
    } else {
      this._pendingFull = true;                    // seeking: upload once at the end
    }
  }

  /** Mirror the world's colour/alpha into the shared data texture. */
  syncParticleData(alphaScale = 1) {
    const { N, particleData } = this;
    const { color, alpha, trailWeight } = this.world;
    for (let i = 0; i < N; i++) {
      const i3 = i * 3, i4 = i * 4;
      particleData[i4] = color[i3];
      particleData[i4 + 1] = color[i3 + 1];
      particleData[i4 + 2] = color[i3 + 2];
      // The ring buffer keeps recording either way — this only decides
      // whether the trail is drawn, so suppressing it costs nothing and
      // scene 6 can still capture a path that was never shown.
      particleData[i4 + 3] = alpha[i] * alphaScale * (trailWeight ? trailWeight[i] : 1);
    }
    this.dataTex.needsUpdate = true;
  }

  /** Called once after a seek, to flush the whole ring in one upload. */
  flush() {
    if (!this._pendingFull) return;
    this.posAttr.clearUpdateRanges();
    this.posAttr.needsUpdate = true;
    this._pendingFull = false;
  }

  set strength(v) { this.material.uniforms.uStrength.value = v; }
  get strength() { return this.material.uniforms.uStrength.value; }
  set taper(v) { this.material.uniforms.uTaper.value = v; }
  set fog(v) { this.material.uniforms.uFog.value = v; }
}
