/**
 * arrows.js — instanced force arrows.
 *
 * Deliberately sparse: a handful of arrows reads as "these are the forces",
 * where a dense field reads as clutter. Shafts come from a DynamicLines
 * batch; this module only draws the heads.
 */

import * as THREE from '../../vendor/three.module.js';

export class Arrows {
  constructor(capacity = 96) {
    this.capacity = capacity;
    const cone = new THREE.ConeGeometry(0.30, 0.95, 12, 1, true);
    cone.translate(0, -0.47, 0);            // tip at the origin, body behind

    const mat = new THREE.MeshBasicMaterial({
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
      opacity: 1,
    });

    this.mesh = new THREE.InstancedMesh(cone, mat, capacity);
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 7;
    this.mesh.count = 0;
    this.object = this.mesh;
    this.material = mat;

    this._m = new THREE.Matrix4();
    this._q = new THREE.Quaternion();
    this._up = new THREE.Vector3(0, 1, 0);
    this._dir = new THREE.Vector3();
    this._pos = new THREE.Vector3();
    this._scl = new THREE.Vector3();
    this._col = new THREE.Color();
    this.count = 0;
  }

  begin() { this.count = 0; }

  /** Place a head at (x,y,z) pointing along (dx,dy,dz). */
  add(x, y, z, dx, dy, dz, scale, r, g, b, alpha) {
    if (this.count >= this.capacity || alpha <= 0.004) return;
    this._dir.set(dx, dy, dz);
    const len = this._dir.length();
    if (len < 1e-5) return;
    this._dir.divideScalar(len);
    this._q.setFromUnitVectors(this._up, this._dir);
    this._pos.set(x, y, z);
    this._scl.setScalar(scale);
    this._m.compose(this._pos, this._q, this._scl);
    this.mesh.setMatrixAt(this.count, this._m);
    this._col.setRGB(r * alpha, g * alpha, b * alpha, THREE.LinearSRGBColorSpace);
    this.mesh.setColorAt(this.count, this._col);
    this.count++;
  }

  end() {
    this.mesh.count = this.count;
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  set strength(v) { this.material.opacity = v; this.material.visible = v > 0.002; }
}
