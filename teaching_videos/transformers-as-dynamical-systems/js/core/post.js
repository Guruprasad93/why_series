/**
 * post.js — the look.
 *
 * A physically-flavoured bloom (soft-knee bright pass, 13-tap dual-filter
 * pyramid, tent upsample) followed by a single grade pass: exposure,
 * ACES-ish tone map, radial chromatic aberration, vignette, deterministic
 * grain and a global fade. Written directly against render targets rather
 * than three's addon EffectComposer so the whole chain stays inspectable
 * and the project has no dependency beyond the core library.
 */

import * as THREE from '../../vendor/three.module.js';
import { POST } from './config.js';

const QUAD_VERT = /* glsl */`
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const BRIGHT_FRAG = /* glsl */`
  precision highp float;
  uniform sampler2D uTex;
  uniform float uThreshold;
  uniform float uKnee;
  varying vec2 vUv;

  void main() {
    vec3 c = texture2D(uTex, vUv).rgb;
    float l = max(c.r, max(c.g, c.b));
    // Quadratic soft knee: no hard edge where the bloom starts.
    float knee = max(uKnee, 1e-4);
    float soft = clamp(l - uThreshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee);
    float w = max(soft, l - uThreshold) / max(l, 1e-4);
    gl_FragColor = vec4(c * w, 1.0);
  }
`;

const DOWN_FRAG = /* glsl */`
  precision highp float;
  uniform sampler2D uTex;
  uniform vec2 uTexel;
  varying vec2 vUv;

  void main() {
    vec2 t = uTexel;
    vec3 a = texture2D(uTex, vUv + vec2(-2.0, 2.0) * t).rgb;
    vec3 b = texture2D(uTex, vUv + vec2( 0.0, 2.0) * t).rgb;
    vec3 c = texture2D(uTex, vUv + vec2( 2.0, 2.0) * t).rgb;
    vec3 d = texture2D(uTex, vUv + vec2(-2.0, 0.0) * t).rgb;
    vec3 e = texture2D(uTex, vUv).rgb;
    vec3 f = texture2D(uTex, vUv + vec2( 2.0, 0.0) * t).rgb;
    vec3 g = texture2D(uTex, vUv + vec2(-2.0,-2.0) * t).rgb;
    vec3 h = texture2D(uTex, vUv + vec2( 0.0,-2.0) * t).rgb;
    vec3 i = texture2D(uTex, vUv + vec2( 2.0,-2.0) * t).rgb;
    vec3 j = texture2D(uTex, vUv + vec2(-1.0, 1.0) * t).rgb;
    vec3 k = texture2D(uTex, vUv + vec2( 1.0, 1.0) * t).rgb;
    vec3 l = texture2D(uTex, vUv + vec2(-1.0,-1.0) * t).rgb;
    vec3 m = texture2D(uTex, vUv + vec2( 1.0,-1.0) * t).rgb;

    vec3 o = e * 0.125;
    o += (a + c + g + i) * 0.03125;
    o += (b + d + f + h) * 0.0625;
    o += (j + k + l + m) * 0.125;
    gl_FragColor = vec4(o, 1.0);
  }
`;

const UP_FRAG = /* glsl */`
  precision highp float;
  uniform sampler2D uTex;
  uniform vec2 uTexel;
  uniform float uRadius;
  varying vec2 vUv;

  void main() {
    vec2 t = uTexel * uRadius;
    vec3 o = texture2D(uTex, vUv + vec2(-1.0,  1.0) * t).rgb * 1.0;
    o += texture2D(uTex, vUv + vec2( 0.0,  1.0) * t).rgb * 2.0;
    o += texture2D(uTex, vUv + vec2( 1.0,  1.0) * t).rgb * 1.0;
    o += texture2D(uTex, vUv + vec2(-1.0,  0.0) * t).rgb * 2.0;
    o += texture2D(uTex, vUv).rgb * 4.0;
    o += texture2D(uTex, vUv + vec2( 1.0,  0.0) * t).rgb * 2.0;
    o += texture2D(uTex, vUv + vec2(-1.0, -1.0) * t).rgb * 1.0;
    o += texture2D(uTex, vUv + vec2( 0.0, -1.0) * t).rgb * 2.0;
    o += texture2D(uTex, vUv + vec2( 1.0, -1.0) * t).rgb * 1.0;
    gl_FragColor = vec4(o / 16.0, 1.0);
  }
`;

const COMPOSITE_FRAG = /* glsl */`
  precision highp float;
  uniform sampler2D uScene;
  uniform sampler2D uBloom;
  uniform float uBloomIntensity;
  uniform float uExposure;
  uniform float uVignette;
  uniform float uGrain;
  uniform float uChroma;
  uniform float uFade;
  uniform float uFrame;
  uniform sampler2D uNoise;
  uniform vec2  uNoiseOffset;
  uniform vec3  uTint;
  uniform vec2  uResolution;
  varying vec2 vUv;

  vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
  }

  vec3 linearToSRGB(vec3 c) {
    return mix(c * 12.92, 1.055 * pow(max(c, vec3(1e-5)), vec3(1.0 / 2.4)) - 0.055,
               step(vec3(0.0031308), c));
  }

  void main() {
    vec2 uv = vUv;
    vec2 d = uv - 0.5;
    float r2 = dot(d, d);

    // Chromatic aberration grows toward the corners, as a real lens does.
    vec2 ca = d * uChroma * r2 * 4.0;
    vec3 scene;
    scene.r = texture2D(uScene, uv + ca).r;
    scene.g = texture2D(uScene, uv).g;
    scene.b = texture2D(uScene, uv - ca).b;

    vec3 bloom;
    bloom.r = texture2D(uBloom, uv + ca * 1.6).r;
    bloom.g = texture2D(uBloom, uv).g;
    bloom.b = texture2D(uBloom, uv - ca * 1.6).b;

    vec3 col = scene + bloom * uBloomIntensity;
    col *= uExposure;
    col *= uTint;

    col = aces(col);

    float vig = 1.0 - uVignette * smoothstep(0.18, 0.78, r2 * 2.0);
    col *= vig;

    // Deterministic grain: keyed to the frame index, never to wall time.
    // Grain is sampled from a seeded noise tile, offset per frame. Analytic
    // hashes of integer pixel coordinates walk in regular steps and show up
    // as a lattice at 1080p; a tile cannot.
    float n = texture2D(uNoise, (gl_FragCoord.xy + uNoiseOffset) / 256.0).r;
    // Grain reads in the mid-tones, not in the blacks, as film does.
    col += (n - 0.5) * uGrain * (0.35 + 1.3 * smoothstep(0.0, 0.5, max(col.r, max(col.g, col.b))));

    col *= uFade;
    gl_FragColor = vec4(linearToSRGB(max(col, 0.0)), 1.0);
  }
`;

/** A seeded 256x256 noise tile — the grain source. */
function makeNoiseTexture(size = 256, seed = 1973) {
  const data = new Uint8Array(size * size * 4);
  let a = seed >>> 0;
  for (let i = 0; i < size * size; i++) {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    const v = ((t ^ (t >>> 14)) >>> 0) % 256;
    data[i * 4] = v; data[i * 4 + 1] = v; data[i * 4 + 2] = v; data[i * 4 + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function makeRT(w, h) {
  const rt = new THREE.WebGLRenderTarget(Math.max(1, Math.floor(w)), Math.max(1, Math.floor(h)), {
    type: THREE.HalfFloatType,
    format: THREE.RGBAFormat,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    depthBuffer: false,
    stencilBuffer: false,
    generateMipmaps: false,
  });
  rt.texture.colorSpace = THREE.LinearSRGBColorSpace;
  rt.texture.wrapS = rt.texture.wrapT = THREE.ClampToEdgeWrapping;
  return rt;
}

export class PostChain {
  constructor(renderer, width, height) {
    this.renderer = renderer;
    this.width = width;
    this.height = height;
    this.frame = 0;

    this.quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quadGeo = new THREE.PlaneGeometry(2, 2);
    this.quadMesh = new THREE.Mesh(this.quadGeo, null);
    this.quadScene = new THREE.Scene();
    this.quadScene.add(this.quadMesh);

    const mk = (frag, uniforms) => new THREE.ShaderMaterial({
      uniforms, vertexShader: QUAD_VERT, fragmentShader: frag,
      depthTest: false, depthWrite: false,
    });

    this.brightMat = mk(BRIGHT_FRAG, {
      uTex: { value: null },
      uThreshold: { value: POST.bloomThreshold },
      uKnee: { value: POST.bloomKnee },
    });
    this.downMat = mk(DOWN_FRAG, { uTex: { value: null }, uTexel: { value: new THREE.Vector2() } });
    this.upMat = mk(UP_FRAG, {
      uTex: { value: null },
      uTexel: { value: new THREE.Vector2() },
      uRadius: { value: POST.bloomRadius },
    });
    this.upMat.blending = THREE.CustomBlending;
    this.upMat.blendEquation = THREE.AddEquation;
    this.upMat.blendSrc = THREE.OneFactor;
    this.upMat.blendDst = THREE.OneFactor;
    this.upMat.transparent = true;

    this.compositeMat = mk(COMPOSITE_FRAG, {
      uScene: { value: null },
      uBloom: { value: null },
      uBloomIntensity: { value: POST.bloomIntensity },
      uExposure: { value: POST.exposure },
      uVignette: { value: POST.vignette },
      uGrain: { value: POST.grain },
      uChroma: { value: POST.chroma },
      uFade: { value: 1 },
      uFrame: { value: 0 },
      uNoise: { value: makeNoiseTexture() },
      uNoiseOffset: { value: new THREE.Vector2() },
      uTint: { value: new THREE.Vector3(1, 1, 1) },
      uResolution: { value: new THREE.Vector2(width, height) },
    });

    this._build(width, height);
  }

  _build(width, height) {
    this._dispose();
    this.sceneRT = makeRT(width, height);
    this.mips = [];
    let w = Math.floor(width / 2), h = Math.floor(height / 2);
    for (let i = 0; i < POST.mips; i++) {
      this.mips.push(makeRT(w, h));
      w = Math.max(2, Math.floor(w / 2));
      h = Math.max(2, Math.floor(h / 2));
    }
  }

  _dispose() {
    this.sceneRT?.dispose();
    if (this.mips) for (const m of this.mips) m.dispose();
  }

  setSize(width, height) {
    if (width === this.width && height === this.height) return;
    this.width = width; this.height = height;
    this.compositeMat.uniforms.uResolution.value.set(width, height);
    this._build(width, height);
  }

  _pass(material, target) {
    this.quadMesh.material = material;
    this.renderer.setRenderTarget(target || null);
    this.renderer.render(this.quadScene, this.quadCamera);
  }

  render(scene, camera) {
    const r = this.renderer;

    r.setRenderTarget(this.sceneRT);
    r.setClearColor(0x000000, 1);
    r.clear(true, true, true);
    r.render(scene, camera);

    // Bright pass into mip 0.
    this.brightMat.uniforms.uTex.value = this.sceneRT.texture;
    this._pass(this.brightMat, this.mips[0]);

    // Downsample pyramid.
    for (let i = 1; i < this.mips.length; i++) {
      const src = this.mips[i - 1];
      this.downMat.uniforms.uTex.value = src.texture;
      this.downMat.uniforms.uTexel.value.set(1 / src.width, 1 / src.height);
      this._pass(this.downMat, this.mips[i]);
    }

    // Tent upsample, accumulating additively back down the pyramid.
    for (let i = this.mips.length - 1; i > 0; i--) {
      const src = this.mips[i];
      this.upMat.uniforms.uTex.value = src.texture;
      this.upMat.uniforms.uTexel.value.set(1 / src.width, 1 / src.height);
      this._pass(this.upMat, this.mips[i - 1]);
    }

    this.compositeMat.uniforms.uScene.value = this.sceneRT.texture;
    this.compositeMat.uniforms.uBloom.value = this.mips[0].texture;
    this.compositeMat.uniforms.uFrame.value = this.frame;
    // Deterministic per-frame jitter of the grain tile.
    const f = this.frame;
    this.compositeMat.uniforms.uNoiseOffset.value.set(
      (f * 97) % 256, (f * 59 + ((f * 13) % 7) * 31) % 256);
    this._pass(this.compositeMat, null);

    this.frame++;
  }

  get u() { return this.compositeMat.uniforms; }
  set fade(v) { this.compositeMat.uniforms.uFade.value = v; }
  get fade() { return this.compositeMat.uniforms.uFade.value; }
  set bloom(v) { this.compositeMat.uniforms.uBloomIntensity.value = v; }
  set exposure(v) { this.compositeMat.uniforms.uExposure.value = v; }
}
