/**
 * labels.js — token labels drawn as crisp canvas sprites in 3D.
 *
 * Typography is the only non-particle element in the film, so it is kept
 * deliberately plain: one weight, wide tracking, no boxes or leader lines.
 */

import * as THREE from '../../vendor/three.module.js';

const FONT_STACK = '"Inter", "Helvetica Neue", "Segoe UI", system-ui, sans-serif';

function textTexture(text, { size = 192, weight = 300, tracking = 0.08 } = {}) {
  const pad = size * 0.55;
  const probe = document.createElement('canvas').getContext('2d');
  probe.font = `${weight} ${size}px ${FONT_STACK}`;
  const letters = [...text];
  const spacing = size * tracking;
  let w = 0;
  for (const ch of letters) w += probe.measureText(ch).width + spacing;
  w -= spacing;

  const c = document.createElement('canvas');
  c.width = Math.ceil(w + pad * 2);
  c.height = Math.ceil(size * 1.9);
  const ctx = c.getContext('2d');
  ctx.font = `${weight} ${size}px ${FONT_STACK}`;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#ffffff';
  ctx.shadowColor = 'rgba(255,255,255,0.55)';
  ctx.shadowBlur = size * 0.16;

  let x = pad;
  const y = c.height / 2;
  for (const ch of letters) {
    ctx.fillText(ch, x, y);
    x += ctx.measureText(ch).width + spacing;
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.minFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  return { tex, aspect: c.width / c.height };
}

/** Glyph height as a fraction of the sprite's own height (see textTexture). */
export const SPRITE_GLYPH_FRACTION = 0.72 / 1.9;

export class Labels {
  constructor(words, { height = 2.9 } = {}) {
    this.group = new THREE.Group();
    this.object = this.group;
    this.items = [];

    for (const word of words) {
      const { tex, aspect } = textTexture(word);
      const mat = new THREE.SpriteMaterial({
        map: tex,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthTest: false,
        depthWrite: false,
        opacity: 0,
      });
      const sp = new THREE.Sprite(mat);
      sp.scale.set(height * aspect, height, 1);
      sp.renderOrder = 20;
      sp.frustumCulled = false;
      sp.visible = false;
      this.group.add(sp);
      this.items.push({ sprite: sp, word, aspect, height });
    }
  }

  /** @param color linear RGB triplet */
  set(i, x, y, z, alpha, color, scale = 1) {
    const it = this.items[i];
    if (!it) return;
    it.sprite.position.set(x, y, z);
    it.sprite.material.opacity = alpha;
    it.sprite.visible = alpha > 0.004;
    it.sprite.scale.set(it.height * it.aspect * scale, it.height * scale, 1);
    if (color) it.sprite.material.color.setRGB(color[0], color[1], color[2], THREE.LinearSRGBColorSpace);
  }

  /**
   * Place a label at a constant *apparent* size.
   *
   * Typography that scales with the camera turns into a lyric video the
   * moment the camera comes in close. Solving for the world height that
   * yields a fixed glyph height in pixels keeps it the same quiet size for
   * the whole film.
   */
  setScreenSized(i, x, y, z, glyphPx, camera, renderHeight, alpha, color) {
    const it = this.items[i];
    if (!it) return;
    const dist = Math.hypot(x - camera.position.x, y - camera.position.y, z - camera.position.z);
    const f = renderHeight / (2 * Math.tan((camera.fov * Math.PI) / 360));
    const worldHeight = (glyphPx * Math.max(dist, 0.5)) / (f * SPRITE_GLYPH_FRACTION);
    this.set(i, x, y, z, alpha, color, worldHeight / it.height);
  }

  hideAll() {
    for (const it of this.items) { it.sprite.visible = false; it.sprite.material.opacity = 0; }
  }
}
