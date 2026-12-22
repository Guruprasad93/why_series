/**
 * overlay.js — the film's typography.
 *
 * Text is DOM rather than rendered geometry: it stays perfectly crisp at
 * any export resolution and costs nothing per frame. Cues are declared
 * once with absolute timeline times; `update(t)` is a pure function of the
 * clock, so scrubbing and replay land on exactly the same frame.
 */

import { clamp, smootherstep } from './math.js';

export class Overlay {
  constructor(root) {
    this.root = root;
    this.cues = [];
    this.tokenRow = root.querySelector('#tokenRow');
    this.tokenEls = [];
    /**
     * The same composition shift the camera is using, in fractions of the
     * frame width. Typography has to travel with the space it annotates:
     * when the right margin opens for the instrument panel, a caption left
     * at x 0.5 is no longer centred under anything. Applied here rather
     * than written into each cue, so retiming the margin never means
     * retyping coordinates.
     */
    this.shift = 0;
  }

  /**
   * @param {object} c
   *   t      start time (seconds)
   *   in/out fade durations; hold = time at full opacity
   *   cls    style class: eyebrow | title | subtitle | caption | question | micro
   *   html   content
   *   x, y   stage coordinates (0..1 of 1920x1080) of the anchor point
   *   align  'center' | 'left' | 'right'
   *   rise   pixels of upward drift across the cue's life
   *   rule   draw a hairline under the text
   */
  cue(c) {
    const el = document.createElement('div');
    el.className = `cue ${c.cls || 'caption'}`;
    const inner = document.createElement('span');
    inner.className = 'inner';
    inner.innerHTML = c.html;
    el.appendChild(inner);
    if (c.rule) {
      const r = document.createElement('span');
      r.className = 'rule';
      el.appendChild(r);
      c._ruleEl = r;
    }

    const align = c.align || 'center';
    el.style.textAlign = align;
    if (c.width) el.style.width = `${c.width}px`;

    this.root.appendChild(el);
    this.cues.push({
      el,
      t: c.t,
      in: c.in ?? 1.1,
      hold: c.hold ?? 3.4,
      out: c.out ?? 1.1,
      x: c.x ?? 0.5,
      y: c.y ?? 0.5,
      align,
      rise: c.rise ?? 16,
      blur: c.blur ?? 7,
      ruleEl: c._ruleEl || null,
      width: c.width || null,
    });
    return this;
  }

  update(t) {
    for (const c of this.cues) {
      const tEnd = c.t + c.in + c.hold + c.out;
      if (t < c.t - 0.3 || t > tEnd + 0.3) {
        if (c.el.style.display !== 'none') c.el.style.display = 'none';
        continue;
      }
      if (c.el.style.display === 'none') c.el.style.display = '';

      const fin = smootherstep(c.t, c.t + c.in, t);
      const fout = 1 - smootherstep(c.t + c.in + c.hold, tEnd, t);
      const a = Math.min(fin, fout);

      // Drift and de-blur on the way in; the reverse on the way out.
      const prog = clamp((t - c.t) / Math.max(tEnd - c.t, 1e-3));
      const dy = (1 - fin) * c.rise - (1 - fout) * c.rise * 0.6;
      const blur = (1 - fin) * c.blur + (1 - fout) * c.blur * 0.5;

      const px = (c.x - this.shift) * 1920;
      const py = c.y * 1080 + dy;
      const tx = c.align === 'center' ? '-50%' : c.align === 'right' ? '-100%' : '0%';

      c.el.style.left = `${px}px`;
      c.el.style.top = `${py}px`;
      c.el.style.transform = `translate(${tx}, -50%)`;
      c.el.style.opacity = a.toFixed(4);
      c.el.style.filter = blur > 0.02 ? `blur(${blur.toFixed(2)}px)` : 'none';
      if (c.ruleEl) c.ruleEl.style.setProperty('--rule', smootherstep(c.t + c.in * 0.5, c.t + c.in + 0.9, t).toFixed(3));
      if (c.width) c.el.style.marginLeft = c.align === 'center' ? `0` : '';
    }
  }

  /* ------------------- scene 3: the sentence ------------------- */

  buildTokens(words) {
    this.tokenRow.innerHTML = '';
    this.tokenEls = words.map((w) => {
      const el = document.createElement('span');
      el.className = 'token';
      el.textContent = w;
      this.tokenRow.appendChild(el);
      return el;
    });
    // Measure once so the sentence can be laid out as a real line of text.
    this.tokenMetrics = this.tokenEls.map((el) => el.getBoundingClientRect().width);
    return this;
  }

  /** Place token i at stage pixel (x, y). */
  setToken(i, x, y, scale, alpha, color) {
    const el = this.tokenEls[i];
    if (!el) return;
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
    el.style.transform = `translate(-50%, -50%) scale(${scale.toFixed(4)})`;
    el.style.opacity = alpha.toFixed(4);
    if (color) el.style.color = color;
  }

  hideTokens() {
    for (const el of this.tokenEls) el.style.opacity = '0';
  }

  /** Natural layout of the sentence as one centred line, in stage pixels. */
  sentenceLayout(y = 0.5, gap = 22, scale = 1) {
    const widths = this.tokenEls.map((el) => el.offsetWidth || 90);
    const total = widths.reduce((a, b) => a + b, 0) + gap * (widths.length - 1);
    let x = 1920 / 2 - (total * scale) / 2;
    return widths.map((w, i) => {
      const cx = x + (w * scale) / 2;
      x += w * scale + gap * scale;
      return { x: cx, y: y * 1080, w };
    });
  }
}

/* ------------------------------------------------------------------ *
 * Export compositor
 *
 * The on-screen typography is DOM, which stays perfectly crisp and costs
 * nothing per frame — but a canvas export would miss it. Rather than keep
 * a second copy of the type design, this reads the live computed style of
 * each visible cue and reproduces it on a 2-D context, so PNG and WebM
 * exports match what is on screen.
 * ------------------------------------------------------------------ */

function px(value) { return parseFloat(value) || 0; }

/** Flatten a cue's markup into [{ text, color }] runs, split on <br>. */
function runsOf(el, baseColor) {
  const lines = [[]];
  const walk = (node, color) => {
    for (const child of node.childNodes) {
      if (child.nodeType === Node.TEXT_NODE) {
        const text = child.textContent.replace(/ /g, ' ');
        if (text) lines[lines.length - 1].push({ text, color });
      } else if (child.nodeName === 'BR') {
        lines.push([]);
      } else if (child.nodeType === Node.ELEMENT_NODE) {
        if (child.classList.contains('rule')) continue;
        walk(child, getComputedStyle(child).color || color);
      }
    }
  };
  walk(el, baseColor);
  return lines;
}

Overlay.prototype.drawToCanvas = function drawToCanvas(ctx2d) {
  const draw = (el, { center = true } = {}) => {
    const cs = getComputedStyle(el);
    const alpha = parseFloat(cs.opacity);
    if (!(alpha > 0.004) || cs.display === 'none' || cs.visibility === 'hidden') return;

    const inner = el.querySelector('.inner') || el;
    const innerCs = getComputedStyle(inner);
    const fontSize = px(innerCs.fontSize);
    const tracking = px(innerCs.letterSpacing);
    const transform = innerCs.textTransform;

    ctx2d.save();
    ctx2d.globalAlpha = alpha;
    const blur = /blur\(([\d.]+)px\)/.exec(cs.filter);
    if (blur && parseFloat(blur[1]) > 0.03) ctx2d.filter = `blur(${blur[1]}px)`;
    ctx2d.font = `${innerCs.fontWeight} ${fontSize}px ${innerCs.fontFamily}`;
    if ('letterSpacing' in ctx2d) ctx2d.letterSpacing = `${tracking}px`;
    ctx2d.textBaseline = 'middle';

    const lines = runsOf(inner, innerCs.color);
    const lineHeight = px(innerCs.lineHeight) || fontSize * 1.3;
    const x0 = px(el.style.left);
    const y0 = px(el.style.top);
    const total = (lines.length - 1) * lineHeight;

    lines.forEach((runs, li) => {
      const texts = runs.map((r) => (transform === 'uppercase' ? r.text.toUpperCase() : r.text));
      const widths = texts.map((t) => ctx2d.measureText(t).width);
      const lineWidth = widths.reduce((a, b) => a + b, 0) - (texts.length ? tracking : 0);
      let x = center ? x0 - lineWidth / 2 : x0;
      const y = y0 - total / 2 + li * lineHeight;
      runs.forEach((r, i) => {
        ctx2d.fillStyle = r.color;
        ctx2d.shadowColor = 'rgba(120, 190, 240, 0.25)';
        ctx2d.shadowBlur = fontSize * 0.5;
        ctx2d.fillText(texts[i], x, y);
        x += widths[i];
      });
    });

    // The hairline under a question, if the cue has one.
    const rule = el.querySelector('.rule');
    if (rule) {
      const scale = parseFloat(el.style.getPropertyValue('--rule')) || 0;
      if (scale > 0.01) {
        const w = Math.max(px(getComputedStyle(rule).width), 420);
        const y = y0 + total / 2 + px(getComputedStyle(rule).marginTop) + fontSize * 0.5;
        const g = ctx2d.createLinearGradient(x0 - w / 2, 0, x0 + w / 2, 0);
        g.addColorStop(0, 'rgba(95,216,255,0)');
        g.addColorStop(0.18, 'rgba(95,216,255,0.55)');
        g.addColorStop(0.82, 'rgba(95,216,255,0.55)');
        g.addColorStop(1, 'rgba(95,216,255,0)');
        ctx2d.shadowBlur = 0;
        ctx2d.fillStyle = g;
        ctx2d.fillRect(x0 - (w * scale) / 2, y, w * scale, 1);
      }
    }
    ctx2d.restore();
  };

  for (const c of this.cues) draw(c.el);

  // Scene 3's sentence, mid-flight between page and space.
  for (const el of this.tokenEls) {
    const alpha = parseFloat(el.style.opacity || '0');
    if (!(alpha > 0.004)) continue;
    const cs = getComputedStyle(el);
    const m = /scale\(([-\d.]+)\)/.exec(el.style.transform);
    const scale = m ? parseFloat(m[1]) : 1;
    const fontSize = px(cs.fontSize) * scale;
    ctx2d.save();
    ctx2d.globalAlpha = alpha;
    ctx2d.font = `${cs.fontWeight} ${fontSize}px ${cs.fontFamily}`;
    if ('letterSpacing' in ctx2d) ctx2d.letterSpacing = `${px(cs.letterSpacing) * scale}px`;
    ctx2d.textBaseline = 'middle';
    ctx2d.textAlign = 'center';
    ctx2d.fillStyle = cs.color;
    ctx2d.shadowColor = 'rgba(160, 210, 255, 0.35)';
    ctx2d.shadowBlur = fontSize * 0.45;
    ctx2d.fillText(el.textContent, px(el.style.left), px(el.style.top));
    ctx2d.restore();
  }
};
