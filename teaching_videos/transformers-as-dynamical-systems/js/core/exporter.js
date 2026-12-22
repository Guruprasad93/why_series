/**
 * exporter.js — getting the film out of the browser.
 *
 * Three routes, in increasing order of fidelity:
 *
 *   PNG       one frame, composited with the typography
 *   WebM      real-time capture, one captured frame per rendered frame
 *   Sequence  numbered PNGs written straight to a folder (Chromium only),
 *             rendered one simulation step at a time regardless of how
 *             long each frame takes — the only route that is exactly 60 fps
 *
 * All three composite the WebGL canvas with the DOM typography first, so an
 * export always matches what is on screen.
 */

import { RENDER, TIMELINE_END } from './config.js';

export class Exporter {
  constructor(director, glCanvas) {
    this.d = director;
    this.gl = glCanvas;
    this.canvas = document.createElement('canvas');
    this.canvas.width = RENDER.width;
    this.canvas.height = RENDER.height;
    this.ctx = this.canvas.getContext('2d', { alpha: false });
    this.recording = false;
    this.sequence = null;
  }

  /** WebGL render + typography, flattened into one 1920x1080 canvas. */
  composite() {
    const c = this.ctx;
    c.filter = 'none';
    c.globalAlpha = 1;
    c.fillStyle = '#000';
    c.fillRect(0, 0, RENDER.width, RENDER.height);
    c.drawImage(this.gl, 0, 0, RENDER.width, RENDER.height);
    this.d.panel.drawToCanvas(c);
    this.d.overlay.drawToCanvas(c);
    return this.canvas;
  }

  async snapshot() {
    this.composite();
    const blob = await new Promise((r) => this.canvas.toBlob(r, 'image/png'));
    const frame = String(this.d.frame).padStart(5, '0');
    this._download(blob, `tads_frame_${frame}.png`);
    return true;
  }

  /* --------------------------- WebM --------------------------- */

  startRecording() {
    if (this.recording) return false;
    const types = [
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm',
    ];
    const mimeType = types.find((t) => MediaRecorder.isTypeSupported(t));
    if (!mimeType) return false;

    this.stream = this.canvas.captureStream(0);
    this.track = this.stream.getVideoTracks()[0];
    this.chunks = [];
    this.recorder = new MediaRecorder(this.stream, {
      mimeType,
      videoBitsPerSecond: 26_000_000,
    });
    this.recorder.ondataavailable = (e) => { if (e.data.size) this.chunks.push(e.data); };
    this.recorder.onstop = () => {
      const blob = new Blob(this.chunks, { type: 'video/webm' });
      this._download(blob, `transformers_as_dynamical_systems.webm`);
      this.chunks = [];
    };
    this.recorder.start();
    this.recording = true;
    return true;
  }

  /** Call once per rendered frame while recording. */
  captureFrame() {
    if (!this.recording) return;
    this.composite();
    this.track.requestFrame();
  }

  stopRecording() {
    if (!this.recording) return;
    this.recording = false;
    this.recorder.stop();
    this.track.stop();
  }

  /* ----------------------- PNG sequence ----------------------- */

  get canWriteSequence() { return typeof window.showDirectoryPicker === 'function'; }

  /**
   * Render [from, to] one fixed step at a time and write every frame.
   * Slow and enormous, but frame-exact: this is the master.
   */
  async exportSequence({ from = 0, to = TIMELINE_END, onProgress = null } = {}) {
    if (!this.canWriteSequence) return { ok: false, reason: 'unsupported' };
    let dir;
    try {
      dir = await window.showDirectoryPicker({ mode: 'readwrite' });
    } catch {
      return { ok: false, reason: 'cancelled' };
    }

    const d = this.d;
    const wasPlaying = d.playing;
    d.playing = false;
    d.seek(from);

    const total = Math.ceil((to - from) * RENDER.fps);
    this.sequence = { cancelled: false, written: 0, total };

    for (let n = 0; n < total; n++) {
      if (this.sequence.cancelled) break;
      d.render();
      this.composite();
      const blob = await new Promise((r) => this.canvas.toBlob(r, 'image/png'));
      const name = `frame_${String(n).padStart(5, '0')}.png`;
      const fh = await dir.getFileHandle(name, { create: true });
      const ws = await fh.createWritable();
      await ws.write(blob);
      await ws.close();
      this.sequence.written = n + 1;
      onProgress?.(n + 1, total);
      d.stepFrame();
      // Yield so the page stays responsive and cancellable.
      if (n % 4 === 3) await new Promise((r) => setTimeout(r, 0));
    }

    const done = this.sequence;
    this.sequence = null;
    d.playing = wasPlaying;
    return { ok: !done.cancelled, written: done.written, total };
  }

  cancelSequence() { if (this.sequence) this.sequence.cancelled = true; }

  _download(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }
}
