/**
 * points.js — the glowing particle cloud.
 *
 * One THREE.Points for the whole population. Size is perspective-correct
 * in world units, with a soft core + halo falloff and depth haze so the
 * volume reads as deep rather than flat.
 */

import * as THREE from '../../vendor/three.module.js';

const VERT = /* glsl */`
  attribute vec3 aColor;
  attribute float aAlpha;
  attribute float aSize;

  uniform float uSizeScale;   // projection factor * world size unit
  uniform float uFog;         // depth haze density
  uniform float uNearFade;    // soften particles that pass through the lens

  varying vec3  vColor;
  varying float vAlpha;

  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    float dist = -mv.z;
    gl_Position = projectionMatrix * mv;

    float px = aSize * uSizeScale / max(dist, 0.45);
    gl_PointSize = clamp(px, 0.7, 120.0);

    float haze = exp(-pow(max(dist - 12.0, 0.0) * uFog, 1.55));
    float near = smoothstep(0.0, uNearFade, dist);

    vColor = aColor;
    vAlpha = aAlpha * haze * near;
  }
`;

const FRAG = /* glsl */`
  precision highp float;
  uniform float uGlobalAlpha;
  uniform float uCoreGain;
  uniform float uHaloGain;

  varying vec3  vColor;
  varying float vAlpha;

  void main() {
    vec2 p = gl_PointCoord - 0.5;
    float d = length(p) * 2.0;
    if (d > 1.0) discard;

    // Tight core plus a wide, exponential halo — the shape of a real bokeh dot.
    float core = pow(1.0 - smoothstep(0.0, 0.62, d), 2.4);
    float halo = exp(-d * 2.85) * (1.0 - d);

    float a = (core * uCoreGain + halo * uHaloGain) * vAlpha * uGlobalAlpha;
    if (a <= 0.0005) discard;

    vec3 c = vColor * (core * 1.25 + halo * 0.7);
    c = mix(c, vec3(1.0) * length(c) * 0.42 + c * 0.75, core * 0.45); // hot centre
    gl_FragColor = vec4(c, a);
  }
`;

export class PointCloud {
  constructor(world) {
    this.world = world;
    const N = world.count;

    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(world.pos, 3));
    g.setAttribute('aColor', new THREE.BufferAttribute(world.color, 3));
    g.setAttribute('aAlpha', new THREE.BufferAttribute(world.alpha, 1));
    g.setAttribute('aSize', new THREE.BufferAttribute(world.size, 1));
    g.setDrawRange(0, N);
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 4000);

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uSizeScale: { value: 120 },
        uFog: { value: 0.0135 },
        uNearFade: { value: 5.0 },
        uGlobalAlpha: { value: 1 },
        uCoreGain: { value: 1.0 },
        uHaloGain: { value: 0.55 },
      },
      vertexShader: VERT,
      fragmentShader: FRAG,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthTest: false,
      depthWrite: false,
    });

    this.object = new THREE.Points(g, this.material);
    this.object.frustumCulled = false;
    this.object.renderOrder = 10;
    this.geometry = g;
  }

  /** Push the CPU-side world state to the GPU. */
  sync() {
    this.geometry.attributes.position.needsUpdate = true;
    this.geometry.attributes.aColor.needsUpdate = true;
    this.geometry.attributes.aAlpha.needsUpdate = true;
    this.geometry.attributes.aSize.needsUpdate = true;
  }

  /** Keep point size independent of output resolution and field of view. */
  setProjection(height, fovDeg, unit = 0.085) {
    const f = height / (2 * Math.tan((fovDeg * Math.PI) / 360));
    this.material.uniforms.uSizeScale.value = f * unit;
  }

  set alpha(v) { this.material.uniforms.uGlobalAlpha.value = v; }
  get alpha() { return this.material.uniforms.uGlobalAlpha.value; }
  set fog(v) { this.material.uniforms.uFog.value = v; }
}
