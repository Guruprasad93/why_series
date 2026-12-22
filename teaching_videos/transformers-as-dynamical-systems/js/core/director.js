/**
 * director.js — the deterministic spine of the film.
 *
 * Owns the clock, the single particle world, every render layer, and the
 * scene list. Two rules make the result reproducible frame for frame:
 *
 *   1. The simulation only ever advances in fixed 1/60 s steps.
 *   2. Seeking backwards re-runs the simulation from zero rather than
 *      interpolating, so any timeline position has exactly one state.
 */

import * as THREE from '../../vendor/three.module.js';
import { RENDER, SCENES, TIMELINE_END, PALETTE, SENTENCE, WORLD } from './config.js';
import { World } from './world.js';
import { PointCloud } from './points.js';
import { Trails } from './trails.js';
import { DynamicLines } from './lines.js';
import { Arrows } from './arrows.js';
import { Streaks, Wavefront, Haze } from './field-viz.js';
import { AxisFrame } from './axes.js';
import { Labels } from './labels.js';
import { Room } from './room.js';
import { GhostTrails } from './ghost-trails.js';
import { CameraRig } from './camera-rig.js';
import { PostChain } from './post.js';
import { Overlay } from './overlay.js';
import { Panel } from './panel.js';
import { LayerPath } from './layer-path.js';
import { Track } from './track.js';
import { clamp } from './math.js';

/* ------------------------------------------------------------------ *
 * Global, cross-scene visual tracks. Continuity lives here.
 * ------------------------------------------------------------------ */
const TRACKS = {
  fade: new Track([[0, 0], [2.2, 1], [208.5, 1], [214, 0]]),

  // Nearly nothing while the tank is established and the two forces are
  // named: the long paths are the *next* beat's subject, and showing them
  // early spends the reveal. 68 s on is where they become the point.
  trails: new Track([
    [0, 0], [10, 0.1], [32, 0.18], [52, 0.26], [64, 0.34], [68, 0.42],
    [76, 0.95], [86, 1.35], [100, 1.35],
    [108, 0.78], [114, 0.5], [120, 0.42], [129, 0.5], [140, 0.72], [154, 0.85],
    [166, 1.0], [179, 1.1], [188, 1.3], [195, 1.25], [200, 1.0], [208, 0.85], [214, 0.3],
  ]),

  // Long through the alternation: with the background trails gone, the six
  // that remain want to show a whole layer rather than the last second and
  // a half of one, and a coarser sample reads cleaner on a smooth path.
  trailStride: new Track([
    [0, 2], [68, 2], [76, 4], [104, 4], [110, 2], [133, 2], [138, 6], [174, 6],
    [178, 3], [186, 5], [214, 5],
  ]),

  // The recede-behind-the-trails beat is a global track on the point cloud;
  // dimming the particles themselves would take the trails with them.
  pointAlpha: new Track([
    [0, 1], [88, 1], [91, 0.34], [100, 0.34], [105, 1], [188, 1],
    [191, 0.34], [198, 0.4], [201, 1], [214, 1],
  ]),

  haze: new Track([
    [0, 0], [6, 0.05], [20, 0.12], [32, 0.19], [56, 0.21], [106, 0.17], [114, 0.14],
    [148, 0.13], [179, 0.15], [193, 0.17], [208, 0.14], [214, 0],
  ]),

  bloom: new Track([
    [0, 1.1], [14, 1.2], [32, 1.05], [58, 0.95], [98, 1.0], [110, 0.92], [129, 0.9],
    [154, 0.95], [186, 1.05], [198, 1.0], [214, 1.1],
  ]),

  // The opening is a 600-unit room, not a 60-unit volume: the film's own
  // haze curve would erase the far wall and every particle in the tank.
  // It closes to the normal density as the camera arrives inside the glass.
  fog: new Track([
    [0, 0.0012], [14, 0.0016], [24, 0.0048], [32, 0.0098], [68, 0.0108],
    [104, 0.0105], [114, 0.0082], [179, 0.0082], [194, 0.0066], [214, 0.0060],
  ]),

  // Particles are a fine shimmer across the room and resolve into distinct
  // points as the camera closes on the glass.
  pointUnit: new Track([
    [0, 0.21], [10, 0.185], [20, 0.135], [30, 0.088], [68, 0.088], [110, 0.094],
    [154, 0.094], [194, 0.088], [214, 0.085],
  ]),

  exposure: new Track([[0, 1.0], [16, 1.02], [32, 1.06], [114, 1.08], [179, 1.06], [214, 1.04]]),

  // The right margin, opened for the instrument panel of scenes 4 and 5 and
  // closed again before scene 6 needs the whole frame for two systems. In
  // fractions of the frame width; see CameraRig.shift.
  shift: new Track([
    [0, 0], [124.0, 0], [131.0, 0.100], [175.0, 0.100], [179.0, 0],
  ]),

  // The panel's own master opacity. It arrives a beat after the margin
  // starts opening, so the space has moved before anything fills the gap.
  panel: new Track([
    [0, 0], [131.5, 0], [135.0, 1], [174.0, 1], [177.5, 0], [214, 0],
  ]),
};

export class Director {
  constructor(canvas, { seed = 20251219 } = {}) {
    /* ---------------------------- renderer --------------------------- */
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: false,           // the bloom chain resolves edges better than MSAA here
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true, // needed for single-frame PNG export
    });
    this.renderer.setPixelRatio(RENDER.pixelRatioCap);
    this.renderer.setSize(RENDER.width, RENDER.height, false);
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace; // post does the encode
    this.renderer.autoClear = false;
    this.renderer.setClearColor(0x000000, 1);
    this.renderer.info.autoReset = false;   // accumulate across the post passes

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color().setHex(PALETTE.background, THREE.SRGBColorSpace);

    /* ------------------------------ world ---------------------------- */
    this.world = new World(seed);

    this.points = new PointCloud(this.world);
    this.trails = new Trails(this.world);
    this.links = new DynamicLines(Math.max(this.world.linkCount, 4096), { renderOrder: 6 });
    this.shafts = new DynamicLines(512, { renderOrder: 7 });
    // The layer-scale record of the six tokens: its own batch, because it
    // outlives any one frame's arrows and must not contend for their room.
    this.paths = new DynamicLines(1024, { renderOrder: 6 });
    this.beams = new DynamicLines(4096, { renderOrder: 8 });
    this.arrows = new Arrows(96);
    this.streaks = new Streaks([29, 16, 29], [11, 6, 11], 5);
    this.wavefront = new Wavefront({ size: 96, layers: 5, thickness: 7.0 });
    this.scanPlane = new Wavefront({ size: 130, layers: 3, thickness: 2.0, color: 0xffc277 });
    this.scanPlane.ripple = 0;
    this.haze = new Haze({ count: 16, extent: [44, 24, 44] });
    this.axes = new AxisFrame({ length: 27, ghosts: 0 });
    this.ghostAxes = new AxisFrame({ length: 30, axes: false, ghosts: 7, seed: 1222 });
    this.labels = new Labels(SENTENCE);
    // Free-body annotations. Separate from the token labels so the two
    // never contend for the same sprite.
    this.fbd = new Labels(['inter-particle force', 'gravity']);
    this.room = new Room();
    this.ghost = new GhostTrails(46000);
    this.ghostB = new GhostTrails(9000);

    // Everything that belongs to *this* particle system lives in one group,
    // so scene 6 can move the whole system aside and set a second one beside it.
    this.groupMain = new THREE.Group();
    this.scene.add(this.groupMain);
    for (const layer of [
      this.wavefront, this.streaks, this.axes, this.ghostAxes,
      this.ghost, this.trails, this.links, this.paths, this.shafts,
      this.beams, this.arrows, this.points, this.labels, this.fbd,
    ]) this.groupMain.add(layer.object);

    // Ambient / instrument layers are not part of any one system.
    // The room is not part of the particle system: scene 6 moves that group
    // aside, and the room must not travel with it.
    for (const layer of [this.room, this.haze, this.scanPlane]) this.scene.add(layer.object);

    /* ---------------------------- camera ----------------------------- */
    this.rig = new CameraRig(RENDER.width / RENDER.height);
    this.camera = this.rig.camera;

    /* ----------------------------- post ------------------------------ */
    this.post = new PostChain(this.renderer, RENDER.width, RENDER.height);

    /* ---------------------------- overlay ---------------------------- */
    this.overlay = new Overlay(document.getElementById('overlay'));
    this.overlay.buildTokens(SENTENCE);

    /* ----------------------------- panel ----------------------------- */
    this.panel = new Panel(document.getElementById('panel'));
    this.layerPath = new LayerPath(SENTENCE.length);

    /* ----------------------------- clock ----------------------------- */
    this.time = 0;
    this.frame = 0;
    this.playing = false;
    this.rate = 1;
    this._accum = 0;
    this.scenes = [];
    this.activeScene = null;
    this.state = {};       // shared scratch space for the scenes
    this.rendering = true;

    this._v = new THREE.Vector3();
  }

  register(scene) {
    const meta = SCENES.find((s) => s.id === scene.id);
    scene.start = meta.start;
    scene.end = meta.end;
    scene.pace = (meta.ref ?? (meta.end - meta.start)) / (meta.end - meta.start);
    this.scenes.push(scene);
    return this;
  }

  /* ------------------------------------------------------------------ *
   * Context handed to scenes
   * ------------------------------------------------------------------ */
  _ctx(scene) {
    const t = this.time;
    return {
      d: this,
      world: this.world,
      scene3d: this.scene,
      points: this.points,
      trails: this.trails,
      links: this.links,
      shafts: this.shafts,
      paths: this.paths,
      layerPath: this.layerPath,
      beams: this.beams,
      arrows: this.arrows,
      streaks: this.streaks,
      wavefront: this.wavefront,
      scanPlane: this.scanPlane,
      haze: this.haze,
      axes: this.axes,
      labels: this.labels,
      fbd: this.fbd,
      room: this.room,
      ghost: this.ghost,
      ghostB: this.ghostB,
      rig: this.rig,
      camera: this.camera,
      post: this.post,
      overlay: this.overlay,
      panel: this.panel,
      /* Master opacity for the instrument panel, and the matching margin.
       * A scene multiplies its own stage envelopes by this so the panel
       * can never outlive the gap it is drawn in. */
      panelAlpha: TRACKS.panel.at(t),
      state: this.state,
      t,                                  // absolute timeline seconds
      // Seconds since this scene began, scaled so a scene authored for one
      // span plays its choreography over whatever span it now occupies.
      local: (t - scene.start) * (scene.pace ?? 1),
      p: clamp((t - scene.start) / (scene.end - scene.start)),
      dt: RENDER.dt,
      rendering: this.rendering,
      project: (x, y, z) => this.project(x, y, z),
    };
  }

  /** World space -> stage pixels (1920x1080). Used for the token hand-off. */
  project(x, y, z) {
    this._v.set(x, y, z).project(this.camera);
    return {
      x: (this._v.x * 0.5 + 0.5) * RENDER.width,
      y: (-this._v.y * 0.5 + 0.5) * RENDER.height,
      behind: this._v.z > 1,
    };
  }

  /* ------------------------------------------------------------------ *
   * Simulation
   * ------------------------------------------------------------------ */
  step() {
    const t = this.time;
    const w = this.world;

    w.beginStep();
    w.trailStride = TRACKS.trailStride.at(t);

    // Pick the one active scene; run its exit/enter hooks on a change.
    let active = null;
    for (const s of this.scenes) {
      if (t >= s.start && t < s.end) { active = s; break; }
    }
    if (!active) active = t < this.scenes[0].start ? this.scenes[0] : this.scenes[this.scenes.length - 1];

    if (active !== this.activeScene) {
      this.activeScene?.exit?.(this._ctx(this.activeScene));
      this.activeScene = active;
      active.enter?.(this._ctx(active));
    }

    active.forces?.(this._ctx(active));

    w.integrate(RENDER.dt);
    this.trails.maybeSample(this.rendering);

    this.time += RENDER.dt;
    this.frame++;
  }

  /**
   * Turn every optional layer off before the active scene draws.
   *
   * Scenes assert what they want to be visible and say nothing about the
   * rest. Without this, anything a scene switched on stays on after a
   * restart or a backwards seek — which is how the second system's ring
   * ended up floating beside the opening cloud.
   */
  _resetLayers() {
    this.axes.strength = 0;
    this.ghostAxes.strength = 0;
    this.ghost.strength = 0;
    this.ghostB.strength = 0;
    this.wavefront.alpha = 0;
    this.scanPlane.alpha = 0;
    this.labels.hideAll();
    this.fbd.hideAll();
    this.room.draw({ room: 0, tank: 0 });
    this.overlay.hideTokens();
    this.panel.clear();
    this.arrows.begin(); this.arrows.end();
    for (const b of [this.links, this.shafts, this.beams, this.paths]) { b.begin(); b.end(); }
    // Trails are on for everything unless a scene says otherwise.
    this.world.trailWeight.fill(1);
    this.streaks.lines.begin(); this.streaks.lines.end();
    this.groupMain.position.set(0, 0, 0);
    this.groupMain.scale.setScalar(1);
  }

  /** Visual state that is a pure function of the clock. */
  _applyTracks() {
    const t = this.time;
    this.post.fade = TRACKS.fade.at(t);
    this.post.bloom = TRACKS.bloom.at(t);
    this.post.exposure = TRACKS.exposure.at(t);
    this.trails.strength = TRACKS.trails.at(t);
    this.points.alpha = TRACKS.pointAlpha.at(t);
    const fog = TRACKS.fog.at(t);
    this.points.fog = fog;
    this.trails.fog = fog;
    this.links.material.uniforms.uFog.value = fog;
    this.beams.material.uniforms.uFog.value = fog;
    this.shafts.material.uniforms.uFog.value = fog;
    this.streaks.lines.material.uniforms.uFog.value = fog * 0.8;
    this.haze.update(t, TRACKS.haze.at(t));
    this.points.setProjection(RENDER.height, this.camera.fov, TRACKS.pointUnit.at(t));
  }

  /** One displayed frame: draw pass for the active scene, then composite. */
  render() {
    this.renderer.info.reset();
    const scene = this.activeScene;
    this.rig.shift = TRACKS.shift.at(this.time);
    this.rig.update(this.time);
    this._resetLayers();
    if (scene) scene.draw?.(this._ctx(scene));
    this._applyTracks();

    this.points.sync();
    this.trails.syncParticleData();
    this.trails.flush();
    this.overlay.shift = this.rig.shift;
    this.overlay.update(this.time);

    this.post.render(this.scene, this.camera);
  }

  /* ------------------------------------------------------------------ *
   * Transport
   * ------------------------------------------------------------------ */
  advance(wallDt) {
    if (!this.playing) return;
    this._accum += Math.min(wallDt, 0.25) * this.rate;
    let steps = 0;
    while (this._accum >= RENDER.dt && steps < RENDER.maxCatchUpSteps) {
      this._accum -= RENDER.dt;
      this.step();
      steps++;
    }
    if (steps === RENDER.maxCatchUpSteps) this._accum = 0;   // drop the backlog
    if (this.time >= TIMELINE_END) {
      this.time = TIMELINE_END;
      this.playing = false;
    }
  }

  /** Advance exactly one frame (used by the locked/recording mode). */
  stepFrame() {
    if (this.time >= TIMELINE_END) { this.playing = false; return; }
    this.step();
  }

  restart() {
    this.world.reset();
    this.layerPath.reset();
    this.trails.resetToCurrent();
    this.ghost.clear();
    this.ghostB.clear();
    this.ghost.strength = 0;
    this.ghostB.strength = 0;
    this.state = {};
    this.groupMain.position.set(0, 0, 0);
    this.activeScene?.exit?.(this._ctx(this.activeScene));
    this.activeScene = null;
    for (const s of this.scenes) s.reset?.(this._ctx(s));
    this.labels.hideAll();
    this.fbd.hideAll();
    this.overlay.hideTokens();
    this.time = 0;
    this.frame = 0;
    this._accum = 0;
    this.post.frame = 0;
  }

  /**
   * Deterministic seek. Backwards means replaying from zero — slower, but
   * it guarantees that time `t` always looks identical however you got there.
   */
  seek(t) {
    t = clamp(t, 0, TIMELINE_END - RENDER.dt);
    if (t < this.time) this.restart();
    const wasRendering = this.rendering;
    this.rendering = false;
    let guard = 0;
    while (this.time < t && guard++ < 40000) this.step();
    this.rendering = wasRendering;
    this.trails.flush();
    this._accum = 0;
  }

  /**
   * The same seek, in slices, so scrubbing does not lock the page.
   *
   * A backwards seek replays from zero — at roughly 0.3 ms a step that is
   * seconds of work for a late timecode — so it has to yield and report.
   * A newer call supersedes an older one.
   */
  async seekAsync(t, onProgress = null) {
    const target = clamp(t, 0, TIMELINE_END - RENDER.dt);
    const token = (this._seekToken = (this._seekToken || 0) + 1);
    if (target < this.time) this.restart();

    const from = this.time;
    const span = Math.max(target - from, 1e-6);
    const wasRendering = this.rendering;
    this.rendering = false;

    while (this.time < target) {
      if (token !== this._seekToken) { this.rendering = wasRendering; return false; }
      const until = Math.min(target, this.time + 0.9);
      let guard = 0;
      while (this.time < until && guard++ < 400) this.step();
      onProgress?.(clamp((this.time - from) / span));
      await new Promise((r) => setTimeout(r, 0));
    }

    this.rendering = wasRendering;
    this.trails.flush();
    this._accum = 0;
    onProgress?.(1);
    return true;
  }

  get sceneId() { return this.activeScene?.id ?? SCENES[0].id; }
}

export { TRACKS };
