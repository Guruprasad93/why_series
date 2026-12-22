/**
 * contact-sheet.js — a review aid, not part of the film.
 *
 * Renders a grid of frames from given timeline positions into one canvas,
 * so a whole act can be judged at a glance instead of scrubbing. Load it
 * from the console:  await import('/tools/contact-sheet.js')
 * then:              await sheet([5, 14, 22], 3)
 */

async function ready(timeoutMs = 15000) {
  const t0 = performance.now();
  while (!window.film && performance.now() - t0 < timeoutMs) {
    await new Promise((r) => setTimeout(r, 80));
  }
  if (!window.film) throw new Error('film did not boot');
  return window.film;
}

window.sheet = async function sheet(times, cols = 3, cellWidth = 640) {
  const { director: d, exporter: ex } = await ready();
  d.playing = false;
  document.getElementById('hud')?.classList.remove('visible');
  document.getElementById('transport')?.classList.add('hidden');

  const cw = cellWidth, ch = Math.round((cw * 1080) / 1920);
  const rows = Math.ceil(times.length / cols);

  let c = document.getElementById('sheet');
  if (!c) {
    c = document.createElement('canvas');
    c.id = 'sheet';
    Object.assign(c.style, { position: 'fixed', left: '0', top: '0', zIndex: '999', background: '#000' });
    document.body.appendChild(c);
  }
  c.style.display = '';
  c.width = cw * cols;
  c.height = ch * rows;
  // Fit the whole sheet in the viewport, or the bottom rows never get seen.
  const fit = Math.min(window.innerWidth / c.width, window.innerHeight / c.height, 1);
  c.style.width = `${Math.round(c.width * fit)}px`;
  c.style.height = `${Math.round(c.height * fit)}px`;

  const g = c.getContext('2d');
  g.fillStyle = '#000';
  g.fillRect(0, 0, c.width, c.height);

  const sorted = [...times].sort((a, b) => a - b);
  for (let k = 0; k < sorted.length; k++) {
    d.seek(sorted[k]);
    d.render();
    const img = ex.composite();
    const x = (k % cols) * cw, y = Math.floor(k / cols) * ch;
    g.drawImage(img, x, y, cw, ch);
    g.strokeStyle = 'rgba(120,180,230,0.28)';
    g.strokeRect(x + 0.5, y + 0.5, cw - 1, ch - 1);
    g.font = '13px ui-monospace, monospace';
    g.fillStyle = 'rgba(160,210,255,0.9)';
    g.fillText(`${sorted[k].toFixed(1)}s  ${d.sceneId}`, x + 9, y + 18);
  }
  return `sheet: ${sorted.length} frames`;
};

window.unsheet = () => { const c = document.getElementById('sheet'); if (c) c.style.display = 'none'; };
