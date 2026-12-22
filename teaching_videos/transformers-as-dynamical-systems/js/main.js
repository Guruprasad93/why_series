/**
 * main.js — boot, stage fitting, transport and the frame loop.
 *
 * The animation is a fixed 1920x1080 stage scaled to the viewport, so the
 * composition is identical on any display and a screen recording is
 * pixel-exact. The loop has two modes: free-running (wall clock, with a
 * capped catch-up) and locked (exactly one simulation step per rendered
 * frame), which is what recording and sequence export use.
 *
 * URL parameters:
 *   ?t=90       start at 90 seconds
 *   ?scene=4    start at the beginning of scene 4
 *   ?clean=1    hide the transport entirely (for screen recording)
 *   ?lock=1     one step per frame, regardless of wall time
 *   ?hud=1      show the diagnostic read-out
 *   ?paused=1   do not start playing
 */

import { RENDER, SCENES, TIMELINE_END } from './core/config.js';
import { Director } from './core/director.js';
import { Exporter } from './core/exporter.js';
import { registerCues } from './cues.js';
import { SceneUniverse } from './scenes/scene1-universe.js';
import { SceneForces } from './scenes/scene2-forces.js';
import { SceneTrajectories } from './scenes/scene2b-trajectories.js';
import { SceneEmbedding } from './scenes/scene3-embedding.js';
import { SceneAttention } from './scenes/scene4-attention.js';
import { SceneMLP } from './scenes/scene5-mlp.js';
import { SceneInverse } from './scenes/scene6-inverse.js';
import { clamp } from './core/math.js';

const qs = new URLSearchParams(location.search);
const canvas = document.getElementById('view');
const stage = document.getElementById('stage');
const transport = document.getElementById('transport');
const hud = document.getElementById('hud');
const loading = document.getElementById('loading');

const director = new Director(canvas);
registerCues(director.overlay);
director
  .register(new SceneUniverse())
  .register(new SceneForces())
  .register(new SceneTrajectories())
  .register(new SceneEmbedding())
  .register(new SceneAttention())
  .register(new SceneMLP())
  .register(new SceneInverse());

const exporter = new Exporter(director, canvas);
let locked = qs.get('lock') === '1';
let seeking = false;

/* ----------------------------- stage fit ----------------------------- */

function fitStage() {
  const vw = window.innerWidth, vh = window.innerHeight;
  const scale = Math.min(vw / RENDER.width, vh / RENDER.height);
  const w = RENDER.width * scale, h = RENDER.height * scale;
  stage.style.transform = `translate(${(vw - w) / 2}px, ${(vh - h) / 2}px) scale(${scale})`;
}
window.addEventListener('resize', fitStage);
fitStage();

/* ------------------------------ transport ----------------------------- */

const btnPlay = document.getElementById('btn-play');
const btnRestart = document.getElementById('btn-restart');
const btnFrame = document.getElementById('btn-frame');
const btnRecord = document.getElementById('btn-record');
const scrub = document.getElementById('scrub');
const scrubFill = document.getElementById('scrub-fill');
const scrubMarks = document.getElementById('scrub-marks');
const tc = document.getElementById('tc');
const sceneName = document.getElementById('scene-name');

if (qs.get('clean') === '1') transport.classList.add('hidden');
if (qs.get('hud') === '1') hud.classList.add('visible');

for (const s of SCENES) {
  const i = document.createElement('i');
  i.style.left = `${(s.start / TIMELINE_END) * 100}%`;
  scrubMarks.appendChild(i);
}

function setPlaying(v) {
  director.playing = v;
  btnPlay.textContent = v ? '❚❚' : '▶';
}

async function seekTo(t) {
  seeking = true;
  const wasPlaying = director.playing;
  director.playing = false;
  const ok = await director.seekAsync(t, (p) => {
    sceneName.textContent = `seeking ${Math.round(p * 100)}%`;
    scrubFill.style.width = `${(director.time / TIMELINE_END) * 100}%`;
  });
  if (!ok) return;            // a newer seek took over
  seeking = false;
  director.playing = wasPlaying;
  director.render();
}

btnPlay.addEventListener('click', () => setPlaying(!director.playing));
btnRestart.addEventListener('click', () => { director.restart(); setPlaying(true); });
btnFrame.addEventListener('click', () => exporter.snapshot());
btnRecord.addEventListener('click', toggleRecording);

function scrubToEvent(e) {
  const r = scrub.getBoundingClientRect();
  const u = clamp((e.clientX - r.left) / r.width);
  seekTo(u * TIMELINE_END);
}
let scrubbing = false;
scrub.addEventListener('pointerdown', (e) => { scrubbing = true; scrub.setPointerCapture(e.pointerId); scrubToEvent(e); });
scrub.addEventListener('pointermove', (e) => { if (scrubbing) scrubToEvent(e); });
scrub.addEventListener('pointerup', (e) => { scrubbing = false; scrub.releasePointerCapture(e.pointerId); });

function toggleRecording() {
  if (exporter.recording) {
    exporter.stopRecording();
    btnRecord.classList.remove('active');
    btnRecord.textContent = 'REC';
    locked = qs.get('lock') === '1';
  } else {
    if (!exporter.startRecording()) {
      btnRecord.textContent = 'N/A';
      return;
    }
    btnRecord.classList.add('active');
    btnRecord.textContent = '■';
    locked = true;              // one simulation step per captured frame
    setPlaying(true);
  }
}

async function exportSequence() {
  if (!exporter.canWriteSequence) {
    hud.classList.add('visible');
    hud.textContent = 'frame sequence export needs a Chromium browser';
    return;
  }
  setPlaying(false);
  hud.classList.add('visible');
  const res = await exporter.exportSequence({
    onProgress: (n, total) => {
      hud.textContent = `writing frames  ${n} / ${total}   (esc to stop)`;
    },
  });
  hud.textContent = res.ok ? `wrote ${res.written} frames` : `stopped after ${res.written || 0} frames`;
}

/* ------------------------------ hotkeys ------------------------------ */

window.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey) return;
  switch (e.key) {
    case ' ': e.preventDefault(); setPlaying(!director.playing); break;
    case 'r': case 'R': director.restart(); setPlaying(true); break;
    case 'ArrowRight': seekTo(Math.min(director.time + (e.shiftKey ? 10 : 2), TIMELINE_END - 0.05)); break;
    case 'ArrowLeft': seekTo(Math.max(director.time - (e.shiftKey ? 10 : 2), 0)); break;
    case 's': case 'S': exporter.snapshot(); break;
    case 'v': case 'V': toggleRecording(); break;
    case 'e': if (e.shiftKey) exportSequence(); break;
    case 'E': exportSequence(); break;
    case 'h': case 'H': hud.classList.toggle('visible'); break;
    case 'c': case 'C': transport.classList.toggle('hidden'); break;
    case 'l': case 'L': locked = !locked; break;
    case 'Escape': exporter.cancelSequence(); break;
    default:
      // Number keys jump to a scene.
      if (/^[1-9]$/.test(e.key) && SCENES[Number(e.key) - 1]) seekTo(SCENES[Number(e.key) - 1].start);
  }
});

/* --------------------------- idle chrome --------------------------- */

let idleTimer = 0;
function wake() {
  document.body.classList.remove('idle');
  if (!transport.classList.contains('hidden')) transport.classList.add('visible');
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => {
    document.body.classList.add('idle');
    transport.classList.remove('visible');
  }, 2600);
}
window.addEventListener('pointermove', wake);
window.addEventListener('keydown', wake);
wake();

/* ----------------------------- the loop ----------------------------- */

let last = performance.now();
let fpsAccum = 0, fpsFrames = 0, fps = 0;

function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - last) / 1000, 0.5);
  last = now;

  if (!seeking && !exporter.sequence) {
    if (locked) {
      if (director.playing) director.stepFrame();
    } else {
      director.advance(dt);
    }
    director.render();
    if (exporter.recording) exporter.captureFrame();
  }

  /* read-outs */
  fpsAccum += dt; fpsFrames++;
  if (fpsAccum >= 0.4) { fps = fpsFrames / fpsAccum; fpsAccum = 0; fpsFrames = 0; }

  const t = director.time;
  scrubFill.style.width = `${(t / TIMELINE_END) * 100}%`;
  const mm = String(Math.floor(t / 60)).padStart(2, '0');
  const ss = String(Math.floor(t % 60)).padStart(2, '0');
  const ff = String(Math.floor((t % 1) * 100)).padStart(2, '0');
  tc.textContent = `${mm}:${ss}.${ff}`;
  if (!seeking) sceneName.textContent = director.sceneId;

  if (hud.classList.contains('visible') && !exporter.sequence) {
    const info = director.renderer.info;
    hud.textContent =
      `t      ${t.toFixed(3)}s   frame ${director.frame}\n` +
      `scene  ${director.sceneId}\n` +
      `fps    ${fps.toFixed(1)}${locked ? '  (locked)' : ''}\n` +
      `calls  ${info.render.calls}   lines ${info.render.lines}   pts ${info.render.points}\n` +
      `simt   ${director.world.simTime.toFixed(2)}s   scale ${director.world.timeScale.toFixed(2)}`;
  }

  if (director.time >= TIMELINE_END && exporter.recording) toggleRecording();
}

/* ------------------------------- boot ------------------------------- */

// Warm the pipeline (shader compiles, texture uploads) before the first
// visible frame, so the opening does not stutter.
director.render();

const startT = qs.get('t') ? Number(qs.get('t'))
  : qs.get('scene') ? (SCENES[Number(qs.get('scene')) - 1]?.start ?? 0) : 0;
if (startT > 0) director.seek(startT);

setPlaying(qs.get('paused') !== '1');
requestAnimationFrame(frame);
setTimeout(() => loading.classList.add('done'), 260);
setTimeout(() => loading.remove(), 1200);

// Handy for poking at the film from the console.
window.film = { director, exporter };
