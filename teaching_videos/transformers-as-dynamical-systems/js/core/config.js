/**
 * config.js — single source of truth for look, timing and scale.
 *
 * Every tunable in the production lives here: palette, particle counts,
 * simulation constants, the scene timetable and the camera track key times.
 * Nothing else in the codebase should hard-code a colour or a duration.
 */

export const RENDER = {
  width: 1920,
  height: 1080,
  fps: 60,
  dt: 1 / 60,          // fixed simulation step — the timeline is frame-exact
  maxCatchUpSteps: 4,  // guard against spiral-of-death on a slow frame
  pixelRatioCap: 1,    // internal buffer is always 1920x1080; CSS scales it
};

/* ------------------------------------------------------------------ *
 * Palette. Authored in sRGB hex; converted to linear-sRGB at load.
 * ------------------------------------------------------------------ */
export const PALETTE = {
  background: 0x04060e,
  cyan:       0x5fd8ff,
  teal:       0x35c6b0,
  violet:     0x8f7bff,
  deepViolet: 0x5b4bc4,
  gold:       0xffc277,
  ice:        0xd8e8ff,
  dust:       0x2f5c86,
  ember:      0xff9a5a,
};

/* Token accents, in sentence order: The / cat / sat / on / the / mat */
export const TOKEN_COLORS = [
  0x7fd9ff, // The
  0x5fe0c8, // cat
  0xffc277, // sat   — the focus token of scene 4
  0x9d8bff, // on
  0x7fd9ff, // the
  0x6fe2b0, // mat
];

export const SENTENCE = ['The', 'cat', 'sat', 'on', 'the', 'mat'];

/* ------------------------------------------------------------------ *
 * The particle world
 * ------------------------------------------------------------------ */
export const WORLD = {
  count: 3000,              // total persistent particles — identity is preserved
  tokenCount: 6,            // promoted to token embeddings in scene 3
  axisCount: 108,           // recruited to draw the coordinate frame in scene 3
  radius: 30,               // nominal radius of the opening volume
  volume: [30, 17, 30],     // ellipsoid half-extents of the opening cloud
  neighborLinks: 3,         // candidate links per particle (k-nearest, precomputed)
  linkMaxDistance: 4.6,     // links only render while this close
  trailSlots: 84,          // ring-buffer length per particle
  trailStride: 2,           // write a trail sample every N simulation steps
};

export const SIM = {
  flowScale: 0.055,         // spatial frequency of the ABC background flow
  flowSpeed: 0.085,         // temporal drift of the flow
  flowStrength: 7.0,
  damping: 0.955,
  homePull: 0.55,
  maxSpeed: 26,
};

/* ------------------------------------------------------------------ *
 * Scene timetable (seconds). One continuous timeline; scenes overlap
 * at the seams because each ramps its own visuals in and out.
 * ------------------------------------------------------------------ */
/*
 * `ref` is the span a scene's internal choreography was authored against.
 * The director hands the scene `local` seconds scaled by ref/(end-start),
 * so a scene can be stretched to fit narration without rewriting the
 * hand-placed beat times inside it. Omit it to mean "authored at this span".
 */
export const SCENES = [
  { id: 'universe',     start:   0.0, end:  30.0 },
  { id: 'forces',       start:  30.0, end:  68.0 },
  { id: 'trajectories', start:  68.0, end: 104.0 },
  { id: 'embedding',    start: 104.0, end: 129.0, ref: 25 },
  { id: 'attention',    start: 129.0, end: 154.0, ref: 25 },
  { id: 'mlp',          start: 154.0, end: 179.0, ref: 25 },
  { id: 'inverse',      start: 179.0, end: 211.0, ref: 32 },
];

export const TIMELINE_END = 214.0;   // includes the closing fade to black

/* ------------------------------------------------------------------ *
 * The room, and the tank on the table in it.
 *
 * World units are shared with the particle volume: the tank's inner
 * glass sits just outside WORLD.volume, so the cloud fills it. Everything
 * else is sized outward from there, which is why the room is enormous in
 * world units — the particles are the thing that defines the scale.
 * ------------------------------------------------------------------ */
export const TANK = {
  half: [33, 20, 33],      // inner glass half-extents
  rim: 1.6,                // depth of the glass lip drawn at the top
  table: {
    top: -20,              // the tank stands on this; == -half[1]
    apron: -29,
    half: [155, 108],      // x, z half-extents of the table top
    legInset: 14,
    legFoot: -205,
  },
  room: {
    floor: -205,
    ceiling: 320,
    back: -560,
    wall: 540,
    window: { x: [205, 415], y: [10, 205] },    // on the back wall, clear of the tank
  },
};

/* ------------------------------------------------------------------ *
 * Post-processing
 * ------------------------------------------------------------------ */
export const POST = {
  bloomThreshold: 0.42,
  bloomKnee: 0.45,
  bloomIntensity: 0.95,
  bloomRadius: 1.0,
  mips: 5,
  vignette: 0.42,
  grain: 0.022,
  chroma: 0.0016,
  exposure: 1.06,
};

export const CAMERA = {
  fov: 42,
  near: 0.1,
  far: 900,
  driftAmplitude: 0.42,     // deterministic handheld micro-motion
  driftSpeed: 0.11,
};
